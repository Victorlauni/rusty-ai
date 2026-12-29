use anyhow::Context;
use clap::{Args, Subcommand};
use rusty_ai_core::config::{resolve_relative, EnvStore, WorkspacePaths};
use rusty_ai_core::release::ReleaseManifest;
use rusty_ai_db::StateDb;
use rusty_ai_memory::{resolve_embedder_selection, EmbedderKind};
use rusty_ai_proactive::{
    run_explore, ExploreOptions, DEFAULT_EXPLORE_ENDPOINT, DEFAULT_FETCH_TIMEOUT,
    DEFAULT_MAX_SOURCES, DEFAULT_MODEL_ALIAS, HARD_CAP_MAX_SOURCES,
};
use rusty_ai_supervisor::effective_inference_api_key;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

#[derive(Debug, Args)]
pub struct ExploreArgs {
    /// Preview selected curiosity, gathered sources, and prompt size without calling LLM or mutating state.
    #[arg(long)]
    pub dry_run: bool,
    /// Optional explicit topic to enqueue (owner-sourced) and explore immediately.
    #[arg(long)]
    pub topic: Option<String>,
    /// Optional curiosity item ID to explore.
    #[arg(long)]
    pub curiosity_id: Option<i64>,
    /// Skip all external web/RSS fetching.
    #[arg(long)]
    pub no_web: bool,
    /// Maximum external web/RSS sources to fetch (hard-capped at 5).
    #[arg(long, default_value_t = DEFAULT_MAX_SOURCES)]
    pub max_sources: usize,
    /// Override loopback proxy OpenAI-compatible base endpoint.
    #[arg(long, default_value = DEFAULT_EXPLORE_ENDPOINT)]
    pub endpoint: String,
    /// Override model alias.
    #[arg(long)]
    pub model: Option<String>,
    /// Override path to memory/ repository.
    #[arg(long)]
    pub memory_dir: Option<PathBuf>,
    /// Override path to memory-index.db.
    #[arg(long)]
    pub index_db: Option<PathBuf>,
    /// Embedder backend: auto, hash, or onnx.
    #[arg(long)]
    pub embedder: Option<String>,
    /// Force offline pure-Rust HashEmbedder.
    #[arg(long)]
    pub offline: bool,
    /// Optional workspace root or agent directory override.
    #[arg(long, global = true)]
    pub root: Option<PathBuf>,
    /// Override path to state.db.
    #[arg(long, global = true)]
    pub db: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: Option<ExploreCommands>,
}

#[derive(Debug, Subcommand)]
pub enum ExploreCommands {
    /// List recent autonomous exploration runs (strictly read-only).
    History(ExploreHistoryArgs),
}

#[derive(Debug, Args)]
pub struct ExploreHistoryArgs {
    /// Maximum number of runs to display.
    #[arg(long, default_value_t = 20)]
    pub limit: usize,
}

fn load_ws_and_env(root: Option<&Path>) -> anyhow::Result<(Option<WorkspacePaths>, EnvStore)> {
    match WorkspacePaths::resolve(root) {
        Ok(base) => {
            let env = EnvStore::load(&base.env_file)?;
            Ok((Some(base.with_env(&env)), env))
        }
        Err(_) if root.is_none() => Ok((None, EnvStore::default())),
        Err(err) => Err(err.into()),
    }
}

fn parse_feed_urls(env: &EnvStore) -> Vec<String> {
    env.get_prefixed("EXPLORE_FEEDS")
        .map(|raw| {
            raw.split([',', ';', '\n'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn parse_read_roots(env: &EnvStore, ws_root: Option<&Path>) -> Vec<PathBuf> {
    let Some(raw) = env.get_prefixed("EXPLORE_READ_ROOTS") else {
        return Vec::new();
    };
    std::env::split_paths(&raw)
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| {
            if p.is_absolute() {
                p
            } else if let Some(base) = ws_root {
                resolve_relative(&p.to_string_lossy(), base)
            } else {
                p
            }
        })
        .collect()
}

pub fn run(args: ExploreArgs) -> anyhow::Result<()> {
    let json_out = args.json;
    if let Some(ExploreCommands::History(hist)) = args.command {
        let (ws, _env) = if args.db.is_none() {
            load_ws_and_env(args.root.as_deref())?
        } else {
            (None, EnvStore::default())
        };
        let state_db = args
            .db
            .or_else(|| ws.as_ref().map(|p| p.state_db.clone()))
            .context("could not determine --db")?;
        let runs = match StateDb::open_read_only_if_exists(&state_db)? {
            Some(db) => db.exploration_list(hist.limit)?,
            None => Vec::new(),
        };
        if json_out {
            println!("{}", serde_json::to_string_pretty(&runs)?);
        } else if runs.is_empty() {
            println!("No exploration runs recorded yet.");
        } else {
            for r in runs {
                let nov = r
                    .novelty_score
                    .map(|n| format!("novelty={n}"))
                    .unwrap_or_else(|| "novelty=-".to_owned());
                let j = r.journal_rel_path.as_deref().unwrap_or("-");
                let summary = r
                    .thought_summary
                    .as_deref()
                    .or(r.error_text.as_deref())
                    .unwrap_or("");
                println!(
                    "#{}  [{:<9}]  {nov:<11}  followups={}  journal={j}  {summary}",
                    r.id, r.status, r.followups_spawned
                );
            }
        }
        return Ok(());
    }

    let (ws, env) = load_ws_and_env(args.root.as_deref())?;
    let memory_dir = args
        .memory_dir
        .or_else(|| ws.as_ref().map(|p| p.memory_dir.clone()))
        .context("could not determine --memory-dir")?;
    let state_db = args
        .db
        .or_else(|| ws.as_ref().map(|p| p.state_db.clone()))
        .context("could not determine --db")?;
    let memory_index_db = args
        .index_db
        .or_else(|| ws.as_ref().map(|p| p.memory_index_db.clone()))
        .context("could not determine --index-db")?;
    let manifest = ws
        .as_ref()
        .and_then(|p| ReleaseManifest::load(&p.release_manifest).ok());
    let model = args.model.unwrap_or_else(|| {
        manifest
            .as_ref()
            .map(|m| m.inference.model_alias.clone())
            .unwrap_or_else(|| DEFAULT_MODEL_ALIAS.to_owned())
    });
    let send_chat_template_kwargs = manifest
        .as_ref()
        .map(|m| m.inference.should_send_chat_template_kwargs())
        .unwrap_or(true);
    let cli_emb = match args.embedder.as_deref() {
        Some(raw) => Some(EmbedderKind::from_str(raw)?),
        None => None,
    };
    let embedder = resolve_embedder_selection(cli_emb, args.offline, None, None, &env)?;
    let backend = manifest
        .as_ref()
        .and_then(|m| m.inference.backend().ok())
        .unwrap_or_default();
    let auth_key = effective_inference_api_key(backend, &env).map(|s| s.expose().to_owned());
    let ws_root = ws.as_ref().map(|p| p.workspace_root.clone());
    let feed_urls = parse_feed_urls(&env);
    let read_roots = parse_read_roots(&env, ws_root.as_deref());

    let rt = tokio::runtime::Runtime::new()?;
    let report = rt.block_on(run_explore(ExploreOptions {
        workspace_root: ws_root,
        memory_dir,
        state_db,
        memory_index_db,
        endpoint: args.endpoint,
        model,
        api_key: auth_key,
        send_chat_template_kwargs,
        curiosity_id: args.curiosity_id,
        topic: args.topic,
        dry_run: args.dry_run,
        no_web: args.no_web,
        max_sources: args.max_sources.min(HARD_CAP_MAX_SOURCES),
        feed_urls,
        read_roots,
        embedder,
        http_timeout: Duration::from_secs(120),
        fetch_timeout: DEFAULT_FETCH_TIMEOUT,
        date_override: None,
    }))?;

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== rusty-ai explore ({}) ===",
            report.status.to_ascii_uppercase()
        );
        if let Some(topic) = &report.topic {
            println!("Topic     : {topic}");
        }
        if let Some(q) = &report.question {
            println!("Question  : {q}");
        }
        println!("Sources   : {}", report.sources.len());
        for src in &report.sources {
            println!("  - [{}] {}", src.kind, src.reference);
        }
        if let Some(ps) = &report.prompt_summary {
            println!("Prompt    : {ps}");
        }
        if let Some(j) = &report.journal_rel_path {
            println!("Journal   : {j}");
        }
        if let Some(score) = report.novelty_score {
            println!("Novelty   : {score}/100");
        }
        if let Some(sum) = &report.thought_summary {
            println!("Summary   : {sum}");
        }
        if let Some(teaser) = &report.teaser {
            println!("Teaser    : {teaser}");
        }
        if !report.dry_run && report.status == "completed" {
            println!(
                "Updates   : belief={} | mind_state={} | followups={} | reindexed={}",
                report.belief_updated,
                report.mind_state_updated,
                report.followups_spawned,
                report.reindexed
            );
        }
        if !report.warnings.is_empty() {
            println!("Warnings:");
            for w in &report.warnings {
                println!("  - {w}");
            }
        }
    }
    Ok(())
}
