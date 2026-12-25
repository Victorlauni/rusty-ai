use axum::{
    extract::State,
    routing::post,
    Json, Router,
};
use rusty_ai_db::{
    InsertTraceRequest, ItemStatus, ListItemsFilter, ListProactiveRunsFilter, ProactiveRunState,
    StateDb,
};
use rusty_ai_proactive::{
    number_and_hash_memory_lines, parse_utc_date, run_brief, run_reflect, BriefBackend,
    BriefConfig, ReflectConfig,
};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::Duration;
use tempfile::TempDir;
use tokio::net::TcpListener;

#[derive(Clone)]
struct MockState {
    hits: Arc<AtomicUsize>,
    last_body: Arc<Mutex<Option<Value>>>,
    reply_content: Arc<Mutex<String>>,
}

async fn start_mock_llm(initial_reply: String) -> (String, MockState, tokio::task::JoinHandle<()>) {
    let state = MockState {
        hits: Arc::new(AtomicUsize::new(0)),
        last_body: Arc::new(Mutex::new(None)),
        reply_content: Arc::new(Mutex::new(initial_reply)),
    };
    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(|State(st): State<MockState>, Json(body): Json<Value>| async move {
                st.hits.fetch_add(1, Ordering::SeqCst);
                *st.last_body.lock().unwrap() = Some(body);
                let reply = st.reply_content.lock().unwrap().clone();
                Json(json!({
                    "id": "mock-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": reply },
                        "finish_reason": "stop"
                    }]
                }))
            }),
        )
        .with_state(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/v1/chat/completions"), state, handle)
}

fn git_in(repo: &Path, args: &[&str]) {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .expect("git must execute");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn init_memory_repo(branch: &str, memory_md: &str) -> TempDir {
    let dir = TempDir::new().unwrap();
    git_in(dir.path(), &["init", "-b", branch]);
    git_in(dir.path(), &["config", "user.name", "Test"]);
    git_in(dir.path(), &["config", "user.email", "test@example.invalid"]);
    fs::write(dir.path().join("MEMORY.md"), memory_md).unwrap();
    git_in(dir.path(), &["add", "MEMORY.md"]);
    git_in(dir.path(), &["commit", "-m", "init memory"]);
    dir
}

#[tokio::test]
async fn reflect_live_applies_memory_first_on_non_main_branch_and_opens_item() {
    let initial_md = "\
# Memory
- Rule: Keep LLM 100% in VRAM.
- **Prefers:** concise answers
- 2026-12-01 PR #42 commit 1a2b3c4 CI green waiting
- 2026-12-20 Benchmarked Q5_K_M at 64 tok/s.
- 2026-12-21 Tested q8_0 KV cache stability.
- 2026-12-22 Verified loopback proxy streaming.
- 2026-12-23 Draft note for retirement.
- Undated durable hardware baseline.
";
    let mem_repo = init_memory_repo("bootstrap/test", initial_md);
    let state_dir = TempDir::new().unwrap();
    let state_db = state_dir.path().join("state.db");
    let date = parse_utc_date("2026-12-24").unwrap();
    let (day_start, _) = date.day_range_ms();

    {
        let mut db = StateDb::open(&state_db).unwrap();
        db.insert_trace(InsertTraceRequest {
            created_at_ms: Some(day_start + 10_000),
            session_id: Some("reflect-t1".to_owned()),
            source: "proxy".to_owned(),
            model: Some("Qwen3.5-9B-Q5_K_M".to_owned()),
            endpoint: Some("/v1/chat/completions".to_owned()),
            request_json: Some(r#"{"messages":[{"role":"user","content":"status?"}]}"#.to_owned()),
            response_text: Some("All green.".to_owned()),
            tool_calls_json: None,
            prompt_tokens: Some(10),
            completion_tokens: Some(4),
            ttft_ms: Some(20),
            total_ms: Some(60),
            free_vram_mib: Some(9500),
            truncated: false,
            status: "ok".to_owned(),
            error_text: None,
        })
        .unwrap();
    }

    // Compute refs on POST-migration MEMORY.md (line 4 transient PR line will be migrated first).
    let post_mig = rusty_ai_memory::extract_transient_status_lines(initial_md).remaining_content;
    let lines = number_and_hash_memory_lines(&post_mig);
    let retire_ref = lines
        .iter()
        .find(|l| l.text.contains("Draft note for retirement"))
        .unwrap()
        .ref_id
        .clone();
    let demote_ref = lines
        .iter()
        .find(|l| l.text.contains("Benchmarked Q5_K_M"))
        .unwrap()
        .ref_id
        .clone();

    let plan_json = json!({
        "summary": "Retire stale draft and demote benchmark note.",
        "ops": [
            { "op": "retire", "target": retire_ref, "reason": "obsolete" },
            { "op": "demote", "target": demote_ref, "topic": "benchmarks", "reason": "topic archive" }
        ]
    })
    .to_string();

    let (mock_url, mock_state, handle) = start_mock_llm(plan_json).await;

    // 1. Dry-run does NOT mutate memory/ or create branch or items.
    let dry = run_reflect(ReflectConfig {
        memory_dir: mem_repo.path().to_path_buf(),
        state_db: state_db.clone(),
        date,
        proxy_url: mock_url.clone(),
        dry_run: true,
        ..ReflectConfig::default()
    })
    .await
    .unwrap();
    assert!(dry.dry_run);
    assert_eq!(dry.traces_inspected, 1);
    assert_eq!(dry.migrated_status_lines.len(), 1);
    assert_eq!(dry.validated_ops, 2);
    assert!(dry.item_id.is_none());
    assert!(!mem_repo.path().join("archive.md").exists());
    assert!(!mem_repo.path().join("memory/benchmarks.md").exists());

    // Confirm request was strictly tool-free (reply-only).
    let sent = mock_state.last_body.lock().unwrap().clone().unwrap();
    assert!(sent.get("tools").is_none());
    assert!(sent.get("tool_choice").is_none());
    assert!(sent.get("functions").is_none());

    // 2. Live run switches to agent/memory-2026-12-24, writes journal + topic + archive + MEMORY.md, opens needs_you item.
    let live = run_reflect(ReflectConfig {
        memory_dir: mem_repo.path().to_path_buf(),
        state_db: state_db.clone(),
        date,
        proxy_url: mock_url,
        dry_run: false,
        ..ReflectConfig::default()
    })
    .await
    .unwrap();
    handle.abort();

    assert!(!live.dry_run);
    assert_eq!(live.branch.as_deref(), Some("agent/memory-2026-12-24"));
    assert!(!live.quiet);
    let item_id = live.item_id.expect("expected needs_you item id");

    let active_branch = String::from_utf8_lossy(
        &Command::new("git")
            .arg("-C")
            .arg(mem_repo.path())
            .args(["symbolic-ref", "--short", "HEAD"])
            .output()
            .unwrap()
            .stdout,
    )
    .trim()
    .to_owned();
    assert_eq!(active_branch, "agent/memory-2026-12-24");

    assert!(fs::read_to_string(mem_repo.path().join("journal/2026-12.md"))
        .unwrap()
        .contains("PR #42 commit 1a2b3c4"));
    assert!(fs::read_to_string(mem_repo.path().join("archive.md"))
        .unwrap()
        .contains("Draft note for retirement."));
    assert!(fs::read_to_string(mem_repo.path().join("memory/benchmarks.md"))
        .unwrap()
        .contains("Benchmarked Q5_K_M"));
    let updated_mem = fs::read_to_string(mem_repo.path().join("MEMORY.md")).unwrap();
    assert!(updated_mem.contains("Rule: Keep LLM 100% in VRAM."));
    assert!(!updated_mem.contains("Draft note for retirement."));
    assert!(!updated_mem.contains("Benchmarked Q5_K_M"));
    assert!(!updated_mem.contains("PR #42"));

    let db = StateDb::open(&state_db).unwrap();
    let items = db.list_items(ListItemsFilter::default()).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].id, item_id);
    assert_eq!(items[0].status, ItemStatus::NeedsYou);
    let runs = db
        .list_proactive_runs(ListProactiveRunsFilter {
            job_name: Some("reflect".to_owned()),
            state: None,
            limit: 10,
        })
        .unwrap();
    assert_eq!(runs[0].state, ProactiveRunState::Completed);
    assert!(!runs[0].quiet);
}

#[tokio::test]
async fn brief_precheck_skip_never_contacts_llm_and_records_state() {
    let mem_repo = init_memory_repo("bootstrap/test", "# Memory\n");
    let state_dir = TempDir::new().unwrap();
    let state_db = state_dir.path().join("state.db");
    let (mock_url, mock_state, handle) = start_mock_llm("Should never be called".to_owned()).await;

    // `git rev-parse --verify definitely-missing-ref` deterministically exits non-zero -> skipped_precheck, 0 LLM hits.
    let report = run_brief(BriefConfig {
        workspace_root: mem_repo.path().to_path_buf(),
        agent_dir: mem_repo.path().to_path_buf(),
        memory_dir: mem_repo.path().to_path_buf(),
        state_db: state_db.clone(),
        precheck: Some("git rev-parse --verify definitely-missing-ref".to_owned()),
        precheck_timeout: Duration::from_secs(10),
        dry_run: false,
        backend: BriefBackend::Proxy,
        proxy_url: mock_url,
        ..BriefConfig::default()
    })
    .await
    .unwrap();
    handle.abort();

    assert!(report.skipped_precheck);
    assert!(report.quiet);
    assert_eq!(mock_state.hits.load(Ordering::SeqCst), 0);

    let db = StateDb::open(&state_db).unwrap();
    let run = db.get_proactive_run(report.run_id.unwrap()).unwrap();
    assert_eq!(run.state, ProactiveRunState::SkippedPrecheck);
    assert!(run.precheck_exit.is_some_and(|c| c != 0));
    assert!(run.quiet);
}

#[tokio::test]
async fn brief_detects_wrapped_no_reply_as_quiet_and_non_quiet_prose() {
    let mem_repo = init_memory_repo("bootstrap/test", "# Memory\n");
    let state_dir = TempDir::new().unwrap();
    let state_db = state_dir.path().join("state.db");
    let (mock_url, mock_state, handle) = start_mock_llm("  **NO_REPLY**  ".to_owned()).await;

    let quiet_rep = run_brief(BriefConfig {
        workspace_root: mem_repo.path().to_path_buf(),
        agent_dir: mem_repo.path().to_path_buf(),
        memory_dir: mem_repo.path().to_path_buf(),
        state_db: state_db.clone(),
        backend: BriefBackend::Proxy,
        proxy_url: mock_url.clone(),
        ..BriefConfig::default()
    })
    .await
    .unwrap();
    assert!(quiet_rep.quiet);
    assert!(!quiet_rep.skipped_precheck);
    assert_eq!(mock_state.hits.load(Ordering::SeqCst), 1);

    *mock_state.reply_content.lock().unwrap() = "Morning brief: 1 item needs review.".to_owned();
    let loud_rep = run_brief(BriefConfig {
        workspace_root: mem_repo.path().to_path_buf(),
        agent_dir: mem_repo.path().to_path_buf(),
        memory_dir: mem_repo.path().to_path_buf(),
        state_db: state_db.clone(),
        backend: BriefBackend::Proxy,
        proxy_url: mock_url,
        ..BriefConfig::default()
    })
    .await
    .unwrap();
    handle.abort();

    assert!(!loud_rep.quiet);
    let db = StateDb::open(&state_db).unwrap();
    assert!(db.get_proactive_run(quiet_rep.run_id.unwrap()).unwrap().quiet);
    let r2 = db.get_proactive_run(loud_rep.run_id.unwrap()).unwrap();
    assert_eq!(r2.state, ProactiveRunState::Completed);
    assert!(!r2.quiet);
}
