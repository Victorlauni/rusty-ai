use anyhow::Context;
use clap::{Args, Subcommand};
use rusty_ai_core::config::{display_path, EnvStore, WorkspacePaths};
use rusty_ai_core::identity::{assemble_system_prompt, IdentityBundle, PromptMode};
use rusty_ai_db::{CuriosityStatus, StateDb};
use rusty_ai_memory::{
    probe_embedder, resolve_embedder_selection, utc_timestamp_from_ms, EmbedderKind, EmbedderProbe,
};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Debug, Args)]
pub struct MindArgs {
    #[command(subcommand)]
    pub command: MindCommands,
}

#[derive(Debug, Subcommand)]
pub enum MindCommands {
    /// Inspect Rusty's loaded identity files, live mind state, counts, and active embedder (read-only).
    Status(MindStatusArgs),
    /// Print the exact assembled system prompt Rusty sees for a given mode.
    Prompt(MindPromptArgs),
}

#[derive(Debug, Args)]
pub struct MindStatusArgs {
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Override path to the memory/ repository directory.
    #[arg(long)]
    pub memory_dir: Option<PathBuf>,
    /// Force offline pure-Rust HashEmbedder probe.
    #[arg(long)]
    pub offline: bool,
    /// Embedder backend override: auto, hash, or onnx.
    #[arg(long)]
    pub embedder: Option<String>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct MindPromptArgs {
    /// Prompt mode: chat, brief, reflect, explore, or reach_out.
    #[arg(long, default_value = "chat")]
    pub mode: String,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Override path to the memory/ repository directory.
    #[arg(long)]
    pub memory_dir: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct MindStatusReport {
    memory_dir: String,
    soul_present: bool,
    values_present: bool,
    beliefs_present: bool,
    mind_state_present: bool,
    mind_state_error: Option<String>,
    name: String,
    mood: String,
    energy: String,
    proactive_rhythm: String,
    active_obsessions: Vec<String>,
    running_jokes: Vec<String>,
    recent_callbacks: Vec<String>,
    curiosity_domains: Vec<String>,
    belief_count: usize,
    episode_count: usize,
    episode_files: Vec<String>,
    queued_curiosities: usize,
    exploration_runs: usize,
    pending_pings: usize,
    last_ping_at: Option<String>,
    active_embedder: EmbedderProbe,
    warnings: Vec<String>,
    truncated_sections: Vec<String>,
}

#[derive(Debug, Serialize)]
struct MindPromptReport {
    mode: String,
    memory_dir: String,
    byte_len: usize,
    prompt: String,
    warnings: Vec<String>,
}

fn resolve_ws_and_env(root: Option<&Path>) -> anyhow::Result<(Option<WorkspacePaths>, EnvStore)> {
    match WorkspacePaths::resolve(root) {
        Ok(base) => {
            let env = EnvStore::load(&base.env_file)?;
            Ok((Some(base.with_env(&env)), env))
        }
        Err(_) if root.is_none() => Ok((None, EnvStore::default())),
        Err(err) => Err(err.into()),
    }
}

pub fn run(args: MindArgs) -> anyhow::Result<()> {
    match args.command {
        MindCommands::Status(s) => run_status(s),
        MindCommands::Prompt(p) => run_prompt(p),
    }
}

fn run_status(args: MindStatusArgs) -> anyhow::Result<()> {
    let (ws, env) = resolve_ws_and_env(args.root.as_deref())?;
    let memory_dir = args
        .memory_dir
        .or_else(|| ws.as_ref().map(|p| p.memory_dir.clone()))
        .context("could not determine --memory-dir (run inside workspace or pass --root)")?;
    let ws_root = ws
        .as_ref()
        .map(|p| p.workspace_root.as_path())
        .or(args.root.as_deref());

    let cli_emb = match args.embedder.as_deref() {
        Some(raw) => Some(EmbedderKind::from_str(raw)?),
        None => None,
    };
    let emb_sel = resolve_embedder_selection(cli_emb, args.offline, None, None, &env)?;
    let probe = probe_embedder(ws_root, &emb_sel);
    let bundle = IdentityBundle::load(&memory_dir);
    let (queued_curiosities, exploration_runs, pending_pings, db_last_ping_ms) =
        match ws.as_ref().map(|p| &p.state_db) {
            Some(db_path) => match StateDb::open_read_only_if_exists(db_path)? {
                Some(db) => (
                    db.curiosity_count_by_status(CuriosityStatus::Queued)?,
                    db.exploration_count()?,
                    db.outbox_pending_count()?,
                    db.outbox_last_ping_at_ms()?,
                ),
                None => (0, 0, 0, None),
            },
            None => (0, 0, 0, None),
        };
    let last_ping_at = db_last_ping_ms
        .map(utc_timestamp_from_ms)
        .or(bundle.mind_state.last_ping_at);

    let report = MindStatusReport {
        memory_dir: display_path(&memory_dir),
        soul_present: bundle.soul_present,
        values_present: bundle.values_present,
        beliefs_present: bundle.beliefs_present,
        mind_state_present: bundle.mind_state_present,
        mind_state_error: bundle.mind_state_error,
        name: bundle.mind_state.name,
        mood: bundle.mind_state.mood,
        energy: bundle.mind_state.energy,
        proactive_rhythm: bundle.mind_state.proactive_rhythm,
        active_obsessions: bundle.mind_state.active_obsessions,
        running_jokes: bundle.mind_state.running_jokes,
        recent_callbacks: bundle.mind_state.recent_callbacks,
        curiosity_domains: bundle.mind_state.curiosity_domains,
        belief_count: bundle.belief_count,
        episode_count: bundle.episode_count,
        episode_files: bundle.episode_files,
        queued_curiosities,
        exploration_runs,
        pending_pings,
        last_ping_at,
        active_embedder: probe,
        warnings: bundle.warnings,
        truncated_sections: bundle.truncated_sections,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let yn = |b: bool| if b { "present" } else { "missing" };
        println!("=== rusty-ai Mind Status ({}) ===", report.name);
        println!("Memory dir       : {}", report.memory_dir);
        println!(
            "Core files       : SOUL.md={} | VALUES.md={} | BELIEFS.md={} | mind-state.json={}",
            yn(report.soul_present),
            yn(report.values_present),
            yn(report.beliefs_present),
            yn(report.mind_state_present),
        );
        if let Some(err) = &report.mind_state_error {
            println!("Mind-state error : {err}");
        }
        println!(
            "Mood / Energy    : {} / {} (rhythm={})",
            report.mood, report.energy, report.proactive_rhythm
        );
        println!(
            "Counts           : {} belief(s) | {} episode(s) | {} queued curiosities | {} exploration run(s) | {} pending ping(s)",
            report.belief_count,
            report.episode_count,
            report.queued_curiosities,
            report.exploration_runs,
            report.pending_pings
        );
        println!(
            "Last ping at     : {}",
            report.last_ping_at.as_deref().unwrap_or("(never)")
        );
        if !report.active_obsessions.is_empty() {
            println!("Obsessions       : {}", report.active_obsessions.join("; "));
        }
        if !report.running_jokes.is_empty() {
            println!("Running jokes    : {}", report.running_jokes.join("; "));
        }
        if !report.recent_callbacks.is_empty() {
            println!("Recent callbacks : {}", report.recent_callbacks.join("; "));
        }
        println!(
            "Active embedder  : {} (dim={}, onnx_feature={}, assets_ready={}, fallback={})",
            report.active_embedder.active_name,
            report.active_embedder.active_dim,
            report.active_embedder.onnx_feature_compiled,
            report.active_embedder.onnx_assets_ready,
            report.active_embedder.fallback_to_hash
        );
        println!("Embedder detail  : {}", report.active_embedder.diagnostic);
        if !report.warnings.is_empty() {
            println!("Warnings:");
            for w in &report.warnings {
                println!("  - {w}");
            }
        }
    }
    Ok(())
}

fn run_prompt(args: MindPromptArgs) -> anyhow::Result<()> {
    let mode = PromptMode::from_str(&args.mode)?;
    let (ws, _env) = resolve_ws_and_env(args.root.as_deref())?;
    let memory_dir = args
        .memory_dir
        .or_else(|| ws.as_ref().map(|p| p.memory_dir.clone()))
        .context("could not determine --memory-dir (run inside workspace or pass --root)")?;

    let bundle = IdentityBundle::load(&memory_dir);
    let prompt = assemble_system_prompt(&bundle, mode, &[]);
    if args.json {
        let rep = MindPromptReport {
            mode: mode.as_str().to_owned(),
            memory_dir: display_path(&memory_dir),
            byte_len: prompt.len(),
            prompt,
            warnings: bundle.warnings,
        };
        println!("{}", serde_json::to_string_pretty(&rep)?);
    } else {
        println!("{prompt}");
    }
    Ok(())
}
