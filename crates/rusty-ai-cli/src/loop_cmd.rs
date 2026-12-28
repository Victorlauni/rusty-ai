use anyhow::Context;
use clap::{Args, Subcommand};
use rusty_ai_core::config::{EnvStore, WorkspacePaths};
use rusty_ai_db::{
    CheckpointLoopRunRequest, ListLoopRunsFilter, LoopMode, LoopRun, LoopStatus, StateDb,
};
use rusty_ai_proactive::loop_engine::WorkingMemory;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Debug, Args)]
pub struct LoopArgs {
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
    pub command: LoopCommands,
}

#[derive(Debug, Subcommand)]
pub enum LoopCommands {
    /// List loop runs recorded in state.db (strictly read-only).
    List(LoopListArgs),
    /// Show aggregate loop run status, recent runs, KV hit rate, and rot score.
    Status,
    /// Inspect a single loop run with working memory, steps, and artifacts.
    Inspect(LoopIdArgs),
    /// Validate and resume a resumable loop run (paused_hitl, halted_budget, running, waiting_user).
    Resume(LoopIdArgs),
}

#[derive(Debug, Args)]
pub struct LoopListArgs {
    /// Optional status filter (running, waiting_user, paused_hitl, completed, skipped_precheck, halted_budget, halted_breaker, failed, or all).
    #[arg(long)]
    pub status: Option<String>,
    /// Optional mode filter (chat, explore, heartbeat, reflect, brief, task, or all).
    #[arg(long)]
    pub mode: Option<String>,
    /// Maximum number of runs to return.
    #[arg(long, default_value_t = 25)]
    pub limit: usize,
}

#[derive(Debug, Args)]
pub struct LoopIdArgs {
    /// Loop run identifier.
    pub run_id: String,
}

#[derive(Debug, Serialize)]
struct LoopStatusSummary {
    total_runs: usize,
    counts_by_status: BTreeMap<String, usize>,
    avg_kv_hit_rate_bps: Option<i64>,
    avg_rot_score: Option<f64>,
    recent_runs: Vec<LoopRun>,
}

fn resolve_state_db(root: Option<&Path>, db_override: Option<&Path>) -> anyhow::Result<PathBuf> {
    if let Some(p) = db_override {
        return Ok(p.to_path_buf());
    }
    let base = WorkspacePaths::resolve(root)?;
    let env = EnvStore::load(&base.env_file)?;
    Ok(base.with_env(&env).state_db)
}

fn validate_run_id(run_id: &str) -> anyhow::Result<&str> {
    let trimmed = run_id.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        anyhow::bail!("invalid run_id length (expected 1..=128 bytes)");
    }
    if trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        anyhow::bail!("invalid run_id: control characters are not allowed");
    }
    Ok(trimmed)
}

fn parse_optional_status(raw: Option<&str>) -> anyhow::Result<Option<LoopStatus>> {
    match raw {
        None => Ok(None),
        Some(s) if s.trim().is_empty() || s.trim().eq_ignore_ascii_case("all") => Ok(None),
        Some(s) => Ok(Some(LoopStatus::from_str(s)?)),
    }
}

fn parse_optional_mode(raw: Option<&str>) -> anyhow::Result<Option<LoopMode>> {
    match raw {
        None => Ok(None),
        Some(s) if s.trim().is_empty() || s.trim().eq_ignore_ascii_case("all") => Ok(None),
        Some(s) => Ok(Some(LoopMode::from_str(s)?)),
    }
}

fn mean_i64(values: impl Iterator<Item = i64>) -> Option<i64> {
    let mut sum: i128 = 0;
    let mut count: i128 = 0;
    for v in values {
        sum += i128::from(v);
        count += 1;
    }
    if count == 0 {
        None
    } else {
        Some((sum / count) as i64)
    }
}

fn mean_f64(values: impl Iterator<Item = i64>) -> Option<f64> {
    let mut sum: f64 = 0.0;
    let mut count: usize = 0;
    for v in values {
        sum += v as f64;
        count += 1;
    }
    if count == 0 {
        None
    } else {
        Some((sum / count as f64 * 100.0).round() / 100.0)
    }
}

pub fn run(args: LoopArgs) -> anyhow::Result<()> {
    let json_out = args.json;
    let db_path = resolve_state_db(args.root.as_deref(), args.db.as_deref())
        .context("could not resolve state.db path (run inside workspace or pass --root / --db)")?;

    match args.command {
        LoopCommands::List(l) => {
            let status_filter = parse_optional_status(l.status.as_deref())?;
            let mode_filter = parse_optional_mode(l.mode.as_deref())?;
            let limit = l.limit.max(1);
            let runs = match StateDb::open_read_only_if_exists(&db_path)? {
                Some(db) => {
                    // Fetch up to max when filtering by mode in Rust so we do not under-return.
                    let fetch_limit = if mode_filter.is_some() {
                        rusty_ai_db::MAX_LOOP_LIST_LIMIT
                    } else {
                        limit
                    };
                    let mut all = db.list_loop_runs(ListLoopRunsFilter {
                        status: status_filter,
                        session_id: None,
                        limit: fetch_limit,
                    })?;
                    if let Some(m) = mode_filter {
                        all.retain(|r| r.mode == m);
                    }
                    all.truncate(limit);
                    all
                }
                None => Vec::new(),
            };
            if json_out {
                println!("{}", serde_json::to_string_pretty(&runs)?);
            } else if runs.is_empty() {
                println!("No loop runs found.");
            } else {
                for r in runs {
                    let rot = r
                        .rot_score
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "-".to_owned());
                    let kv = r
                        .avg_kv_hit_rate_bps
                        .map(|v| format!("{v}bps"))
                        .unwrap_or_else(|| "-".to_owned());
                    println!(
                        "{}  [{:<16}]  {:<9}  step={:<3}  kv={:<8}  rot={}",
                        r.run_id,
                        r.status.as_str(),
                        r.mode.as_str(),
                        r.step_index,
                        kv,
                        rot
                    );
                }
            }
        }
        LoopCommands::Status => {
            let all_runs = match StateDb::open_read_only_if_exists(&db_path)? {
                Some(db) => db.list_loop_runs(ListLoopRunsFilter {
                    status: None,
                    session_id: None,
                    limit: rusty_ai_db::MAX_LOOP_LIST_LIMIT,
                })?,
                None => Vec::new(),
            };
            let mut counts_by_status: BTreeMap<String, usize> = BTreeMap::new();
            for r in &all_runs {
                *counts_by_status
                    .entry(r.status.as_str().to_owned())
                    .or_insert(0) += 1;
            }
            let avg_kv_hit_rate_bps =
                mean_i64(all_runs.iter().filter_map(|r| r.avg_kv_hit_rate_bps));
            let avg_rot_score = mean_f64(all_runs.iter().filter_map(|r| r.rot_score));
            let recent_runs: Vec<LoopRun> = all_runs.iter().take(10).cloned().collect();
            let summary = LoopStatusSummary {
                total_runs: all_runs.len(),
                counts_by_status,
                avg_kv_hit_rate_bps,
                avg_rot_score,
                recent_runs,
            };
            if json_out {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!("Total loop runs: {}", summary.total_runs);
                for (st, count) in &summary.counts_by_status {
                    println!("  {st}: {count}");
                }
                println!(
                    "Avg KV hit rate: {}",
                    summary
                        .avg_kv_hit_rate_bps
                        .map(|v| format!("{v} bps"))
                        .unwrap_or_else(|| "n/a".to_owned())
                );
                println!(
                    "Avg rot score: {}",
                    summary
                        .avg_rot_score
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "n/a".to_owned())
                );
            }
        }
        LoopCommands::Inspect(id_args) => {
            let run_id = validate_run_id(&id_args.run_id)?;
            let db = StateDb::open_read_only_if_exists(&db_path)?.ok_or_else(|| {
                anyhow::anyhow!("loop run '{run_id}' not found (state.db absent)")
            })?;
            let run = db.get_loop_run(run_id)?;
            let steps = db.list_loop_steps(run_id, None)?;
            let artifacts = db.list_loop_artifacts(run_id)?;
            let working_memory: Value = serde_json::from_str(&run.working_memory_json)
                .unwrap_or_else(|_| Value::String(run.working_memory_json.clone()));
            if json_out {
                let payload = serde_json::json!({
                    "run": run,
                    "working_memory": working_memory,
                    "steps": steps,
                    "artifacts": artifacts,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!(
                    "Run {} [mode={}, status={}, version={}, step={}/{}]",
                    run.run_id, run.mode, run.status, run.version, run.step_index, run.max_steps
                );
                println!(
                    "Prefix SHA-256: {}  KV hit: {}  Rot score: {}",
                    run.static_prefix_sha256,
                    run.avg_kv_hit_rate_bps
                        .map(|v| format!("{v} bps"))
                        .unwrap_or_else(|| "n/a".to_owned()),
                    run.rot_score
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "n/a".to_owned())
                );
                if let Some(reason) = &run.halt_reason {
                    println!("Halt reason: {reason}");
                }
                println!("Steps: {}  Artifacts: {}", steps.len(), artifacts.len());
            }
        }
        LoopCommands::Resume(id_args) => {
            let run_id = validate_run_id(&id_args.run_id)?;
            if !db_path.is_file() {
                anyhow::bail!("loop run '{run_id}' not found (state.db absent)");
            }
            let mut db = StateDb::open(&db_path)?;
            let run = db.get_loop_run(run_id)?;
            match run.status {
                LoopStatus::PausedHitl
                | LoopStatus::HaltedBudget
                | LoopStatus::Running
                | LoopStatus::WaitingUser => {}
                other => {
                    anyhow::bail!(
                        "loop run '{run_id}' has terminal or non-resumable status '{other}'"
                    );
                }
            }
            // Validate working memory JSON is parseable (preferring strict WorkingMemory).
            let parsed_working_memory: Value =
                if let Ok(wm) = serde_json::from_str::<WorkingMemory>(&run.working_memory_json) {
                    serde_json::to_value(wm)?
                } else {
                    serde_json::from_str::<Value>(&run.working_memory_json).with_context(|| {
                        format!("loop run '{run_id}' has corrupted working_memory_json")
                    })?
                };
            let previous_status = run.status;
            let updated = db.checkpoint_loop_run(CheckpointLoopRunRequest {
                run_id: run.run_id.clone(),
                expected_version: run.version,
                status: Some(LoopStatus::Running),
                step_index: run.step_index,
                static_prefix_sha256: None,
                working_memory_json: run.working_memory_json.clone(),
                total_spillovers: run.total_spillovers,
                total_retries: run.total_retries,
                halt_reason: None,
                hitl_item_id: run.hitl_item_id,
                updated_at_ms: None,
            })?;
            if json_out {
                let payload = serde_json::json!({
                    "resumed": true,
                    "previous_status": previous_status,
                    "run": updated,
                    "working_memory": parsed_working_memory,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!(
                    "Resumed loop run {} ({} -> {}, version={}, step={})",
                    updated.run_id,
                    previous_status,
                    updated.status,
                    updated.version,
                    updated.step_index
                );
            }
        }
    }
    Ok(())
}
