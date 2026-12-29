use anyhow::Context;
use clap::Args;
use rusty_ai_core::config::{resolve_relative, EnvStore, WorkspacePaths};
use rusty_ai_core::release::ReleaseManifest;
use rusty_ai_memory::{resolve_embedder_selection, EmbedderKind};
use rusty_ai_proactive::{
    run_heartbeat, HeartbeatOptions, InitiativeOutcome, InitiativeOverrides,
    DEFAULT_EXPLORE_ENDPOINT, DEFAULT_FETCH_TIMEOUT, DEFAULT_MAX_SOURCES, DEFAULT_MODEL_ALIAS,
    DEFAULT_PRECHECK_TIMEOUT, HARD_CAP_MAX_SOURCES,
};
use rusty_ai_supervisor::effective_inference_api_key;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

#[derive(Debug, Args)]
pub struct HeartbeatArgs {
    /// Optional zero-LLM allowlisted precheck command executed before explore/initiative.
    #[arg(long)]
    pub precheck: Option<String>,
    /// Hard timeout in seconds for --precheck.
    #[arg(long, default_value_t = DEFAULT_PRECHECK_TIMEOUT.as_secs())]
    pub precheck_timeout_secs: u64,
    /// Run one bounded curiosity exploration pulse before evaluating the initiative gate.
    #[arg(long)]
    pub explore: bool,
    /// Skip external web/RSS fetching when --explore is set.
    #[arg(long)]
    pub no_web: bool,
    /// Maximum external web/RSS sources when --explore is set (hard-capped at 5).
    #[arg(long, default_value_t = DEFAULT_MAX_SOURCES)]
    pub max_sources: usize,
    /// Preview suppressors, candidate ranking, and assembled prompt without LLM or disk/DB mutations.
    #[arg(long)]
    pub dry_run: bool,
    /// Bypass cooldown, unread backlog, daily cap, quiet hours, and score threshold.
    #[arg(long)]
    pub force: bool,
    /// Bypass quiet hours only.
    #[arg(long)]
    pub ignore_quiet_hours: bool,
    /// Do not update mind-state.json last_ping_at after queueing a ping.
    #[arg(long)]
    pub no_mind_write: bool,
    /// Override loopback proxy OpenAI-compatible base endpoint.
    #[arg(long, default_value = DEFAULT_EXPLORE_ENDPOINT)]
    pub endpoint: String,
    /// Override model alias.
    #[arg(long)]
    pub model: Option<String>,
    /// Embedder backend for --explore: auto, hash, or onnx.
    #[arg(long)]
    pub embedder: Option<String>,
    /// Force offline pure-Rust HashEmbedder when --explore is set.
    #[arg(long)]
    pub offline: bool,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Override path to memory/ repository.
    #[arg(long)]
    pub memory_dir: Option<PathBuf>,
    /// Override path to state.db.
    #[arg(long)]
    pub db: Option<PathBuf>,
    /// Override path to memory-index.db.
    #[arg(long)]
    pub index_db: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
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

pub fn run(args: HeartbeatArgs) -> anyhow::Result<()> {
    let (ws, env) = load_ws_and_env(args.root.as_deref())?;
    let workspace_root = ws
        .as_ref()
        .map(|p| p.workspace_root.clone())
        .or_else(|| args.root.clone())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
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
    let overrides = InitiativeOverrides::from_env(&env)?;
    let backend = manifest
        .as_ref()
        .and_then(|m| m.inference.backend().ok())
        .unwrap_or_default();
    let auth_key = effective_inference_api_key(backend, &env).map(|s| s.expose().to_owned());
    let feed_urls = parse_feed_urls(&env);
    let read_roots = parse_read_roots(&env, Some(&workspace_root));

    let rt = tokio::runtime::Runtime::new()?;
    let report = rt.block_on(run_heartbeat(HeartbeatOptions {
        workspace_root,
        memory_dir,
        state_db,
        memory_index_db,
        precheck: args.precheck,
        precheck_timeout: Duration::from_secs(args.precheck_timeout_secs.max(1)),
        explore: args.explore,
        no_web: args.no_web,
        max_sources: args.max_sources.min(HARD_CAP_MAX_SOURCES),
        feed_urls,
        read_roots,
        embedder,
        dry_run: args.dry_run,
        force: args.force,
        ignore_quiet_hours: args.ignore_quiet_hours,
        no_mind_write: args.no_mind_write,
        endpoint: args.endpoint,
        model,
        api_key: auth_key,
        send_chat_template_kwargs,
        overrides,
        http_timeout: Duration::from_secs(120),
        fetch_timeout: DEFAULT_FETCH_TIMEOUT,
        stale_dispatch_ms: rusty_ai_db::DEFAULT_STALE_DISPATCH_MS,
        now_ms: None,
        now_local_hm: None,
    }))?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== rusty-ai heartbeat ({}) ===",
            report.status.to_ascii_uppercase()
        );
        if report.skipped_precheck {
            let exit = report
                .precheck
                .as_ref()
                .and_then(|p| p.exit_code)
                .map(|c| c.to_string())
                .unwrap_or_else(|| "timeout".to_owned());
            println!("Precheck  : skipped (exit={exit}); GPU/explore/initiative untouched");
        }
        if let Some(exp) = &report.explore {
            println!(
                "Explore   : status={} topic={}",
                exp.status,
                exp.topic.as_deref().unwrap_or("-")
            );
        }
        if let Some(init) = &report.initiative {
            println!(
                "Rhythm    : {} (threshold={}, cooldown={}m, daily_cap={}, unread_cap={})",
                init.rhythm.profile,
                init.rhythm.score_threshold,
                init.rhythm.cooldown_mins,
                init.rhythm.max_daily_pings,
                init.rhythm.max_unread_backlog
            );
            println!(
                "State     : local={} pending={} last_24h={} candidates={}",
                init.local_time_hm,
                init.pending_count,
                init.count_last_24h,
                init.candidates.len()
            );
            match &init.outcome {
                InitiativeOutcome::Suppressed { reason, details } => {
                    println!("Outcome   : suppressed ({reason:?}) — {details}");
                }
                InitiativeOutcome::BelowThreshold {
                    best_score,
                    threshold,
                    reason,
                } => {
                    println!(
                        "Outcome   : below threshold (best={best_score:?} < {threshold}) — {reason}"
                    );
                }
                InitiativeOutcome::DryRunReady {
                    candidate,
                    threshold,
                } => {
                    println!(
                        "Outcome   : dry-run ready [{} score={}/100 >= {threshold}] {}",
                        candidate.trigger_kind, candidate.score, candidate.title
                    );
                }
                InitiativeOutcome::ModelQuiet { candidate } => {
                    println!("Outcome   : NO_REPLY for '{}'", candidate.title);
                }
                InitiativeOutcome::Queued {
                    message,
                    mind_state_updated,
                    ..
                } => {
                    println!(
                        "Outcome   : queued outbox ping #{} [{} score={}] mind_state_updated={mind_state_updated}",
                        message.id, message.trigger_kind, message.score
                    );
                    println!("Message   : {}", message.message);
                }
            }
            if args.dry_run {
                if let Some(preview) = &init.prompt_preview {
                    println!("\n--- Prompt Preview ---\n{preview}");
                }
            }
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
