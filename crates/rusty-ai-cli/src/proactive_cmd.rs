use anyhow::Context;
use clap::{Args, Subcommand};
use rusty_ai_core::config::{EnvStore, WorkspacePaths};
use rusty_ai_core::release::ReleaseManifest;
use rusty_ai_memory::write_lf_atomic;
use rusty_ai_proactive::{
    parse_utc_date, render_schedules, run_brief, run_reflect, today_utc_date, BriefBackend,
    BriefConfig, ReflectConfig, ScheduleOs, DEFAULT_MAX_TRACES, DEFAULT_MODEL_ALIAS,
    DEFAULT_PRECHECK_TIMEOUT, DEFAULT_PROXY_CHAT_URL,
};
use rusty_ai_supervisor::effective_inference_api_key;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

#[derive(Debug, Args)]
pub struct ReflectArgs {
    /// Validate and print planned diff without mutating memory/ or creating branches/items.
    #[arg(long)]
    pub dry_run: bool,
    /// Target UTC date (YYYY-MM-DD); defaults to today UTC.
    #[arg(long)]
    pub date: Option<String>,
    /// Override loopback proxy chat completions URL.
    #[arg(long, default_value = DEFAULT_PROXY_CHAT_URL)]
    pub proxy_url: String,
    /// Override model alias.
    #[arg(long)]
    pub model: Option<String>,
    /// Maximum number of traces to inspect for the target date.
    #[arg(long, default_value_t = DEFAULT_MAX_TRACES)]
    pub max_traces: usize,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Override path to memory/ repository.
    #[arg(long)]
    pub memory_dir: Option<PathBuf>,
    /// Override path to state.db.
    #[arg(long)]
    pub db: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct BriefArgs {
    /// Read-only allowlisted precheck command executed before contacting any LLM.
    #[arg(long)]
    pub precheck: Option<String>,
    /// Hard timeout in seconds for --precheck.
    #[arg(long, default_value_t = DEFAULT_PRECHECK_TIMEOUT.as_secs())]
    pub precheck_timeout_secs: u64,
    /// Preview precheck + prompt without calling the LLM or recording a completed run.
    #[arg(long)]
    pub dry_run: bool,
    /// Execution backend: proxy (default) or dsh (--profile headless).
    #[arg(long, default_value = "proxy")]
    pub backend: String,
    /// Override loopback proxy chat completions URL.
    #[arg(long, default_value = DEFAULT_PROXY_CHAT_URL)]
    pub proxy_url: String,
    /// Override model alias.
    #[arg(long)]
    pub model: Option<String>,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Override path to memory/ repository.
    #[arg(long)]
    pub memory_dir: Option<PathBuf>,
    /// Override path to state.db.
    #[arg(long)]
    pub db: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ScheduleArgs {
    #[command(subcommand)]
    pub command: ScheduleCommands,
}

#[derive(Debug, Subcommand)]
pub enum ScheduleCommands {
    /// Generate-only OS scheduler templates (never registers or enables tasks).
    Render(ScheduleRenderArgs),
}

#[derive(Debug, Args)]
pub struct ScheduleRenderArgs {
    /// Target OS format: linux, windows, or macos (defaults to current OS).
    #[arg(long)]
    pub os: Option<String>,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Optional override for rusty-ai binary path embedded in rendered templates.
    #[arg(long)]
    pub binary: Option<PathBuf>,
    /// Optional directory to write rendered template files (LF line endings).
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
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

pub fn run_reflect_cmd(args: ReflectArgs) -> anyhow::Result<()> {
    let need_ws = args.memory_dir.is_none() || args.db.is_none() || args.model.is_none();
    let (ws, env) = if need_ws {
        load_ws_and_env(args.root.as_deref())?
    } else {
        (None, EnvStore::default())
    };
    let memory_dir = args
        .memory_dir
        .or_else(|| ws.as_ref().map(|p| p.memory_dir.clone()))
        .context("could not determine --memory-dir")?;
    let state_db = args
        .db
        .or_else(|| ws.as_ref().map(|p| p.state_db.clone()))
        .context("could not determine --db")?;
    let model = args.model.unwrap_or_else(|| {
        ws.as_ref()
            .and_then(|p| ReleaseManifest::load(&p.release_manifest).ok())
            .map(|m| m.inference.model_alias)
            .unwrap_or_else(|| DEFAULT_MODEL_ALIAS.to_owned())
    });
    let date = match args.date.as_deref() {
        Some(raw) => parse_utc_date(raw)?,
        None => today_utc_date(),
    };
    let inf_backend = ws
        .as_ref()
        .and_then(|p| ReleaseManifest::load(&p.release_manifest).ok())
        .and_then(|m| m.inference.backend().ok())
        .unwrap_or_default();
    let auth_key = effective_inference_api_key(inf_backend, &env).map(|s| s.expose().to_owned());

    let rt = tokio::runtime::Runtime::new()?;
    let report = rt.block_on(run_reflect(ReflectConfig {
        memory_dir,
        state_db,
        date,
        proxy_url: args.proxy_url,
        model,
        api_key: auth_key,
        dry_run: args.dry_run,
        max_traces: args.max_traces,
        http_timeout: Duration::from_secs(120),
    }))?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let mode = if report.dry_run { "DRY-RUN" } else { "LIVE" };
        println!(
            "=== rusty-ai reflect ({}, {}) ===",
            report.date, mode
        );
        println!(
            "Traces inspected: {} | Migrated status lines: {} | Validated ops: {} | Net loss: {}/{}",
            report.traces_inspected,
            report.migrated_status_lines.len(),
            report.validated_ops,
            report.net_lines_removed,
            report.original_non_empty_lines
        );
        if let Some(br) = &report.branch {
            println!("Target branch: {br}");
        }
        if !report.modified_files.is_empty() {
            println!("Files: {}", report.modified_files.join(", "));
        }
        if !report.summary.is_empty() {
            println!("Summary: {}", report.summary);
        }
        if !report.migrated_status_lines.is_empty() {
            println!("Transient status lines -> journal/:");
            for l in &report.migrated_status_lines {
                println!("  {l}");
            }
        }
        if !report.diff_preview.is_empty() {
            println!("Diff preview:\n{}", report.diff_preview);
        }
        if let Some(item_id) = report.item_id {
            println!("Created needs_you review item: #{item_id}");
        }
    }
    Ok(())
}

pub fn run_brief_cmd(args: BriefArgs) -> anyhow::Result<()> {
    let backend = BriefBackend::from_str(&args.backend)?;
    let need_ws = args.memory_dir.is_none() || args.db.is_none() || args.model.is_none();
    let (ws, env) = if need_ws {
        load_ws_and_env(args.root.as_deref())?
    } else {
        (None, EnvStore::default())
    };
    let workspace_root = ws
        .as_ref()
        .map(|p| p.workspace_root.clone())
        .or_else(|| args.root.clone())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let agent_dir = ws
        .as_ref()
        .map(|p| p.agent_dir.clone())
        .unwrap_or_else(|| workspace_root.clone());
    let memory_dir = args
        .memory_dir
        .or_else(|| ws.as_ref().map(|p| p.memory_dir.clone()))
        .context("could not determine --memory-dir")?;
    let state_db = args
        .db
        .or_else(|| ws.as_ref().map(|p| p.state_db.clone()))
        .context("could not determine --db")?;
    let model = args.model.unwrap_or_else(|| {
        ws.as_ref()
            .and_then(|p| ReleaseManifest::load(&p.release_manifest).ok())
            .map(|m| m.inference.model_alias)
            .unwrap_or_else(|| DEFAULT_MODEL_ALIAS.to_owned())
    });
    let inf_backend = ws
        .as_ref()
        .and_then(|p| ReleaseManifest::load(&p.release_manifest).ok())
        .and_then(|m| m.inference.backend().ok())
        .unwrap_or_default();
    let auth_key = effective_inference_api_key(inf_backend, &env).map(|s| s.expose().to_owned());

    let rt = tokio::runtime::Runtime::new()?;
    let report = rt.block_on(run_brief(BriefConfig {
        workspace_root,
        agent_dir,
        memory_dir,
        state_db,
        precheck: args.precheck,
        precheck_timeout: Duration::from_secs(args.precheck_timeout_secs.max(1)),
        dry_run: args.dry_run,
        backend,
        proxy_url: args.proxy_url,
        model,
        api_key: auth_key,
        llm_timeout: Duration::from_secs(120),
    }))?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if report.skipped_precheck {
        let exit = report
            .precheck
            .as_ref()
            .and_then(|p| p.exit_code)
            .map(|c| c.to_string())
            .unwrap_or_else(|| "timeout".to_owned());
        println!("Brief skipped by precheck gate (exit={exit}); LLM not contacted.");
    } else if report.dry_run {
        println!("=== rusty-ai brief (DRY-RUN, {}) ===", report.backend.as_str());
        if let Some(p) = &report.prompt_preview {
            println!("{p}");
        }
    } else if report.quiet {
        println!("NO_REPLY (quiet brief recorded in proactive_runs)");
    } else if let Some(text) = &report.response_text {
        println!("{text}");
    }
    Ok(())
}

pub fn run_schedule_cmd(args: ScheduleArgs) -> anyhow::Result<()> {
    match args.command {
        ScheduleCommands::Render(r) => {
            let os = match r.os.as_deref() {
                Some(raw) => ScheduleOs::from_str(raw)?,
                None => ScheduleOs::current(),
            };
            let ws_root = match r.root.as_deref() {
                Some(p) => WorkspacePaths::resolve(Some(p))
                    .map(|w| w.workspace_root)
                    .unwrap_or_else(|_| p.to_path_buf()),
                None => WorkspacePaths::resolve(None)
                    .map(|w| w.workspace_root)
                    .unwrap_or_else(|_| std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))),
            };
            let binary = match r.binary {
                Some(b) => b,
                None => std::env::current_exe().context("failed to determine current executable path")?,
            };
            let bundle = render_schedules(os, &binary, &ws_root);

            if let Some(out_dir) = &r.out_dir {
                for f in &bundle.files {
                    write_lf_atomic(&out_dir.join(&f.filename), &f.content)?;
                }
            }

            if r.json {
                println!("{}", serde_json::to_string_pretty(&bundle)?);
            } else {
                println!(
                    "=== rusty-ai schedule render ({}, generate-only; NO tasks registered) ===",
                    bundle.os.as_str()
                );
                for f in &bundle.files {
                    println!("\n--- {} ({}) ---", f.filename, f.install_hint);
                    print!("{}", f.content);
                }
                println!("\nManual registration commands (review before running):");
                for c in &bundle.commands {
                    println!("  {c}");
                }
            }
            Ok(())
        }
    }
}
