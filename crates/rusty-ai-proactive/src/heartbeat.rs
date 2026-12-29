use crate::catchup::DEFAULT_GRACE_WINDOW_MS;
use crate::error::ProactiveError;
use crate::explore::{
    run as run_explore, ExploreOptions, ExploreReport, DEFAULT_EXPLORE_ENDPOINT,
    DEFAULT_MAX_SOURCES,
};
use crate::initiative::{
    run as run_initiative, InitiativeOptions, InitiativeOutcome, InitiativeOverrides,
    InitiativeReport,
};
use crate::precheck::{run_precheck, PrecheckOutcome, DEFAULT_PRECHECK_TIMEOUT};
use crate::reflect::DEFAULT_MODEL_ALIAS;
use crate::sandbox_fetch::DEFAULT_FETCH_TIMEOUT;
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_db::{
    CreateLoopRunRequest, FinishLoopRunRequest, LiveSlotClaim, LoopMode, LoopStatus,
    ProactiveRunState, StateDb, TransitionProactiveRunRequest, DEFAULT_STALE_DISPATCH_MS,
};
use rusty_ai_memory::EmbedderSelection;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const HEARTBEAT_JOB_NAME: &str = "heartbeat";

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct HeartbeatOptions {
    pub workspace_root: PathBuf,
    pub memory_dir: PathBuf,
    pub state_db: PathBuf,
    pub memory_index_db: PathBuf,
    pub precheck: Option<String>,
    pub precheck_timeout: Duration,
    pub explore: bool,
    pub no_web: bool,
    pub max_sources: usize,
    pub feed_urls: Vec<String>,
    pub read_roots: Vec<PathBuf>,
    pub embedder: EmbedderSelection,
    pub dry_run: bool,
    pub force: bool,
    pub ignore_quiet_hours: bool,
    pub no_mind_write: bool,
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub send_chat_template_kwargs: bool,
    pub overrides: InitiativeOverrides,
    pub http_timeout: Duration,
    pub fetch_timeout: Duration,
    pub stale_dispatch_ms: i64,
    pub now_ms: Option<i64>,
    pub now_local_hm: Option<(u8, u8)>,
    #[cfg(test)]
    pub(crate) allow_loopback_fetch_for_tests: bool,
}

impl Default for HeartbeatOptions {
    fn default() -> Self {
        Self {
            workspace_root: PathBuf::from("."),
            memory_dir: PathBuf::from("../memory"),
            state_db: PathBuf::from("data/state.db"),
            memory_index_db: PathBuf::from("data/memory-index.db"),
            precheck: None,
            precheck_timeout: DEFAULT_PRECHECK_TIMEOUT,
            explore: false,
            no_web: false,
            max_sources: DEFAULT_MAX_SOURCES,
            feed_urls: Vec::new(),
            read_roots: Vec::new(),
            embedder: EmbedderSelection::default(),
            dry_run: false,
            force: false,
            ignore_quiet_hours: false,
            no_mind_write: false,
            endpoint: DEFAULT_EXPLORE_ENDPOINT.to_owned(),
            model: DEFAULT_MODEL_ALIAS.to_owned(),
            api_key: None,
            send_chat_template_kwargs: true,
            overrides: InitiativeOverrides::default(),
            http_timeout: Duration::from_secs(120),
            fetch_timeout: DEFAULT_FETCH_TIMEOUT,
            stale_dispatch_ms: DEFAULT_STALE_DISPATCH_MS,
            now_ms: None,
            now_local_hm: None,
            #[cfg(test)]
            allow_loopback_fetch_for_tests: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeartbeatReport {
    pub status: String,
    pub dry_run: bool,
    pub run_id: Option<i64>,
    pub already_running_run_id: Option<i64>,
    pub skipped_precheck: bool,
    pub precheck: Option<PrecheckOutcome>,
    pub explore: Option<ExploreReport>,
    pub initiative: Option<InitiativeReport>,
    pub warnings: Vec<String>,
}

fn finish_heartbeat_loop(
    state_db: &Path,
    loop_run_id: Option<&str>,
    status: LoopStatus,
    halt_reason: Option<String>,
) {
    let Some(rid) = loop_run_id else {
        return;
    };
    if let Ok(mut db) = StateDb::open(state_db) {
        let _ = db.finish_loop_run(FinishLoopRunRequest {
            run_id: rid.to_owned(),
            status,
            expected_version: None,
            rot_score: None,
            avg_kv_hit_rate_bps: None,
            halt_reason: halt_reason.map(|s| redact_secret_like(&s).redacted_text),
            hitl_item_id: None,
            finished_at_ms: Some(now_ms()),
        });
    }
}

fn finish_heartbeat_run(
    state_db: &Path,
    run_id: Option<i64>,
    to_state: ProactiveRunState,
    precheck_exit: Option<i32>,
    summary: String,
    quiet: bool,
) {
    let Some(id) = run_id else {
        return;
    };
    if let Ok(mut db) = StateDb::open(state_db) {
        let _ = db.transition_proactive_run(TransitionProactiveRunRequest {
            id,
            expected_from: Some(ProactiveRunState::Dispatching),
            to_state,
            precheck_exit,
            summary: Some(redact_secret_like(&summary).redacted_text),
            quiet: Some(quiet),
            finished_at_ms: Some(now_ms()),
        });
    }
}

/// Run one unified autonomous heartbeat pulse:
/// 1. Single-slot live concurrency / stale recovery guard (`proactive_runs`, `job_name = "heartbeat"`).
/// 2. Optional zero-LLM `--precheck <cmd>` gate (allowlisted, bounded timeout, tree-kill).
/// 3. Optional bounded Slice 2 `--explore` pulse.
/// 4. Deterministic Initiative Gate (`initiative::run`).
pub async fn run(opts: HeartbeatOptions) -> Result<HeartbeatReport, ProactiveError> {
    let now = opts.now_ms.unwrap_or_else(now_ms);
    let mut warnings = Vec::new();
    let mut run_id: Option<i64> = None;
    let mut loop_run_id: Option<String> = None;

    if !opts.dry_run {
        let mut db = StateDb::open(&opts.state_db)?;
        let claim = db.claim_live_proactive_slot(
            HEARTBEAT_JOB_NAME,
            now,
            opts.stale_dispatch_ms,
            DEFAULT_GRACE_WINDOW_MS,
            Some(format!("heartbeat explore={} dry_run=false", opts.explore)),
        )?;
        match claim {
            LiveSlotClaim::AlreadyRunning { active_run } => {
                return Ok(HeartbeatReport {
                    status: "already_running".to_owned(),
                    dry_run: false,
                    run_id: None,
                    already_running_run_id: Some(active_run.id),
                    skipped_precheck: false,
                    precheck: None,
                    explore: None,
                    initiative: None,
                    warnings: vec![format!(
                        "heartbeat run #{} is already dispatching; skipping overlap",
                        active_run.id
                    )],
                });
            }
            LiveSlotClaim::Claimed {
                run,
                stranded_stale_ids,
                ..
            } => {
                if !stranded_stale_ids.is_empty() {
                    warnings.push(format!(
                        "marked stale heartbeat run(s) stranded: {:?}",
                        stranded_stale_ids
                    ));
                }
                let lrid = format!("heartbeat-{}", run.id);
                let init_wm = serde_json::json!({
                    "goal_anchor": "autonomous heartbeat pulse",
                    "explore": opts.explore,
                    "proactive_run_id": run.id,
                })
                .to_string();
                let _ = db.create_loop_run(CreateLoopRunRequest {
                    run_id: lrid.clone(),
                    session_id: None,
                    mode: LoopMode::Heartbeat,
                    status: Some(LoopStatus::Running),
                    max_steps: 2,
                    active_step_token_cap: 12_288,
                    static_prefix_sha256: "heartbeat-precheck".to_owned(),
                    working_memory_json: init_wm,
                    created_at_ms: Some(now),
                });
                loop_run_id = Some(lrid);
                run_id = Some(run.id);
            }
        }
    }

    // 1. Optional zero-LLM --precheck gate.
    let mut precheck_outcome: Option<PrecheckOutcome> = None;
    if let Some(ref cmd) = opts.precheck {
        let outcome = match run_precheck(cmd, &opts.workspace_root, opts.precheck_timeout) {
            Ok(o) => o,
            Err(err) => {
                finish_heartbeat_run(
                    &opts.state_db,
                    run_id,
                    ProactiveRunState::Failed,
                    None,
                    err.to_string(),
                    false,
                );
                finish_heartbeat_loop(
                    &opts.state_db,
                    loop_run_id.as_deref(),
                    LoopStatus::Failed,
                    Some(err.to_string()),
                );
                return Err(err);
            }
        };
        if !outcome.passed {
            let msg = if outcome.timed_out {
                format!("precheck timed out: {}", outcome.command)
            } else {
                format!(
                    "precheck exited {:?}: {}",
                    outcome.exit_code, outcome.command
                )
            };
            finish_heartbeat_run(
                &opts.state_db,
                run_id,
                ProactiveRunState::SkippedPrecheck,
                outcome.exit_code,
                msg.clone(),
                true,
            );
            finish_heartbeat_loop(
                &opts.state_db,
                loop_run_id.as_deref(),
                LoopStatus::SkippedPrecheck,
                Some(msg),
            );
            return Ok(HeartbeatReport {
                status: "skipped_precheck".to_owned(),
                dry_run: opts.dry_run,
                run_id,
                already_running_run_id: None,
                skipped_precheck: true,
                precheck: Some(outcome),
                explore: None,
                initiative: None,
                warnings,
            });
        }
        precheck_outcome = Some(outcome);
    }

    let precheck_exit = precheck_outcome.as_ref().and_then(|p| p.exit_code);

    // 2. Optional bounded Slice 2 exploration step.
    let explore_report = if opts.explore {
        let exp_opts = ExploreOptions {
            workspace_root: Some(opts.workspace_root.clone()),
            memory_dir: opts.memory_dir.clone(),
            state_db: opts.state_db.clone(),
            memory_index_db: opts.memory_index_db.clone(),
            endpoint: opts.endpoint.clone(),
            model: opts.model.clone(),
            api_key: opts.api_key.clone(),
            send_chat_template_kwargs: opts.send_chat_template_kwargs,
            curiosity_id: None,
            topic: None,
            dry_run: opts.dry_run,
            no_web: opts.no_web,
            max_sources: opts.max_sources,
            feed_urls: opts.feed_urls.clone(),
            read_roots: opts.read_roots.clone(),
            embedder: opts.embedder.clone(),
            http_timeout: opts.http_timeout,
            fetch_timeout: opts.fetch_timeout,
            date_override: None,
            #[cfg(test)]
            allow_loopback_fetch_for_tests: opts.allow_loopback_fetch_for_tests,
        };
        match run_explore(exp_opts).await {
            Ok(rep) => {
                warnings.extend(rep.warnings.clone());
                Some(rep)
            }
            Err(err) => {
                finish_heartbeat_run(
                    &opts.state_db,
                    run_id,
                    ProactiveRunState::Failed,
                    precheck_exit,
                    format!("explore step failed: {err}"),
                    false,
                );
                finish_heartbeat_loop(
                    &opts.state_db,
                    loop_run_id.as_deref(),
                    LoopStatus::Failed,
                    Some(format!("explore step failed: {err}")),
                );
                return Err(err);
            }
        }
    } else {
        None
    };

    // 3. Initiative gate step (always runs even if explore queue was empty/skipped).
    let init_report = match run_initiative(InitiativeOptions {
        memory_dir: opts.memory_dir,
        state_db: opts.state_db.clone(),
        endpoint: opts.endpoint,
        model: opts.model,
        api_key: opts.api_key,
        dry_run: opts.dry_run,
        force: opts.force,
        ignore_quiet_hours: opts.ignore_quiet_hours,
        no_mind_write: opts.no_mind_write,
        overrides: opts.overrides,
        http_timeout: opts.http_timeout,
        now_ms: opts.now_ms,
        now_local_hm: opts.now_local_hm,
    })
    .await
    {
        Ok(rep) => {
            warnings.extend(rep.warnings.clone());
            rep
        }
        Err(err) => {
            finish_heartbeat_run(
                &opts.state_db,
                run_id,
                ProactiveRunState::Failed,
                precheck_exit,
                format!("initiative step failed: {err}"),
                false,
            );
            finish_heartbeat_loop(
                &opts.state_db,
                loop_run_id.as_deref(),
                LoopStatus::Failed,
                Some(format!("initiative step failed: {err}")),
            );
            return Err(err);
        }
    };

    if opts.dry_run {
        return Ok(HeartbeatReport {
            status: "dry_run".to_owned(),
            dry_run: true,
            run_id: None,
            already_running_run_id: None,
            skipped_precheck: false,
            precheck: precheck_outcome,
            explore: explore_report,
            initiative: Some(init_report),
            warnings,
        });
    }

    let (status, quiet, summary) = match &init_report.outcome {
        InitiativeOutcome::Queued { message, .. } => (
            "completed".to_owned(),
            false,
            format!(
                "heartbeat queued outbox ping #{} ({}, score={})",
                message.id,
                message.trigger_kind.as_str(),
                message.score
            ),
        ),
        InitiativeOutcome::Suppressed { reason, details } => (
            "quiet".to_owned(),
            true,
            format!("heartbeat suppressed ({reason:?}): {details}"),
        ),
        InitiativeOutcome::BelowThreshold {
            best_score,
            threshold,
            reason,
        } => (
            "quiet".to_owned(),
            true,
            format!(
                "heartbeat below threshold (best={best_score:?} < {threshold}): {reason}"
            ),
        ),
        InitiativeOutcome::ModelQuiet { candidate } => (
            "quiet".to_owned(),
            true,
            format!(
                "heartbeat model stayed quiet (NO_REPLY) for '{}'",
                candidate.title
            ),
        ),
        InitiativeOutcome::DryRunReady { .. } => (
            "dry_run".to_owned(),
            true,
            "heartbeat dry-run ready".to_owned(),
        ),
    };

    let loop_status = match &init_report.outcome {
        InitiativeOutcome::Suppressed { .. } | InitiativeOutcome::BelowThreshold { .. } => {
            LoopStatus::SkippedPrecheck
        }
        InitiativeOutcome::Queued { .. }
        | InitiativeOutcome::ModelQuiet { .. }
        | InitiativeOutcome::DryRunReady { .. } => LoopStatus::Completed,
    };
    finish_heartbeat_run(
        &opts.state_db,
        run_id,
        ProactiveRunState::Completed,
        precheck_exit,
        summary.clone(),
        quiet,
    );
    finish_heartbeat_loop(
        &opts.state_db,
        loop_run_id.as_deref(),
        loop_status,
        if loop_status == LoopStatus::SkippedPrecheck {
            Some(summary)
        } else {
            None
        },
    );

    Ok(HeartbeatReport {
        status,
        dry_run: false,
        run_id,
        already_running_run_id: None,
        skipped_precheck: false,
        precheck: precheck_outcome,
        explore: explore_report,
        initiative: Some(init_report),
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};
    use rusty_ai_db::ListLoopRunsFilter;
    use std::fs;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use tempfile::TempDir;
    use tokio::net::TcpListener;

    fn seed_memory(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("SOUL.md"), "# SOUL\nStay helpful.\n").unwrap();
        fs::write(dir.join("VALUES.md"), "# VALUES\nBe honest.\n").unwrap();
        fs::write(dir.join("BELIEFS.md"), "# BELIEFS\n").unwrap();
        fs::write(dir.join("MEMORY.md"), "# MEMORY\n").unwrap();
        fs::write(
            dir.join("mind-state.json"),
            r#"{
  "schema_version": 1,
  "name": "Rusty",
  "mood": "steady",
  "energy": "high",
  "active_obsessions": [],
  "running_jokes": [],
  "recent_callbacks": [],
  "curiosity_domains": ["ai_tech"],
  "proactive_rhythm": "chatty_friend",
  "last_ping_at": null,
  "updated_at": "2026-12-26T00:00:00Z"
}"#,
        )
        .unwrap();
    }

    async fn mock_llm() -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let c = Arc::clone(&calls_c);
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    Json(serde_json::json!({
                        "id": "hb-unexpected",
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": "NO_REPLY" } }]
                    }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}/v1"), calls, handle)
    }

    #[tokio::test]
    async fn heartbeat_precheck_failure_records_skipped_precheck_with_zero_llm_calls() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        fs::create_dir_all(&ws).unwrap();
        let mem = tmp.path().join("memory");
        seed_memory(&mem);
        let db_path = tmp.path().join("state.db");
        let (endpoint, calls, server) = mock_llm().await;

        // Allowlisted read-only command that fails cleanly in a non-git directory.
        let report = run(HeartbeatOptions {
            workspace_root: ws,
            memory_dir: mem,
            state_db: db_path.clone(),
            memory_index_db: tmp.path().join("index.db"),
            precheck: Some("git status --short".to_owned()),
            endpoint,
            ..HeartbeatOptions::default()
        })
        .await
        .unwrap();
        server.abort();

        assert_eq!(report.status, "skipped_precheck");
        assert!(report.skipped_precheck);
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let db = StateDb::open(&db_path).unwrap();
        let runs = db
            .list_loop_runs(ListLoopRunsFilter {
                status: None,
                session_id: None,
                limit: 10,
            })
            .unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].mode, LoopMode::Heartbeat);
        assert_eq!(runs[0].status, LoopStatus::SkippedPrecheck);
    }

    #[tokio::test]
    async fn heartbeat_initiative_suppressed_records_skipped_precheck_with_zero_llm_calls() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        fs::create_dir_all(&ws).unwrap();
        let mem = tmp.path().join("memory");
        seed_memory(&mem);
        let db_path = tmp.path().join("state.db");
        let (endpoint, calls, server) = mock_llm().await;

        // 03:00 local time falls inside default quiet hours -> initiative suppressed.
        let report = run(HeartbeatOptions {
            workspace_root: ws,
            memory_dir: mem,
            state_db: db_path.clone(),
            memory_index_db: tmp.path().join("index.db"),
            no_web: true,
            endpoint,
            now_local_hm: Some((3, 0)),
            ..HeartbeatOptions::default()
        })
        .await
        .unwrap();
        server.abort();

        assert_eq!(report.status, "quiet");
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let db = StateDb::open(&db_path).unwrap();
        let runs = db
            .list_loop_runs(ListLoopRunsFilter {
                status: None,
                session_id: None,
                limit: 10,
            })
            .unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].mode, LoopMode::Heartbeat);
        assert_eq!(runs[0].status, LoopStatus::SkippedPrecheck);
    }
}
