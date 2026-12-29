use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use rusty_ai_memory::{EmbedderSelection, HashEmbedder, MemoryIndex};
use rusty_ai_db::{
    AddCuriosityRequest, CuriosityDomain, CuriositySourceKind, ExplorationRunStatus,
    FinishExplorationRequest, InsertTraceRequest, NewOutboxMessage, OutboxStatus,
    OutboxTriggerKind, RhythmProfile, StartExplorationRequest, StateDb,
};
use rusty_ai_web::{
    is_proxy_url_loopback, normalize_proxy_base_url, validate_bind_addr, validate_host_header,
    validate_origin_for_request, validate_origin_header, WebConfig, WebServer, WebState,
    CSP_POLICY, MAX_BODY_BYTES,
};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio_stream::wrappers::ReceiverStream;

fn fake_openai_key() -> String {
    ["sk", "-", "1234567890abcdefghijklmnop"].concat()
}

fn init_memory_git_repo(mem_dir: &Path) {
    fs::create_dir_all(mem_dir.join("episodes")).unwrap();
    fs::create_dir_all(mem_dir.join("explorations")).unwrap();
    fs::write(mem_dir.join("SOUL.md"), "# Rusty\nSharp, curious, direct.\n").unwrap();
    fs::write(mem_dir.join("VALUES.md"), "# Values\nZero secret leaks.\n").unwrap();
    fs::write(
        mem_dir.join("BELIEFS.md"),
        "# Beliefs\n- Local-first AI beats cloud lock-in.\n",
    )
    .unwrap();
    fs::write(
        mem_dir.join("mind-state.json"),
        serde_json::to_string_pretty(&json!({
            "schema_version": 1,
            "name": "Rusty",
            "mood": "focused",
            "energy": "high",
            "active_obsessions": ["local inference"],
            "running_jokes": ["zero VRAM left"],
            "recent_callbacks": ["Amadeus"],
            "curiosity_domains": ["AI/agents"],
            "proactive_rhythm": "chatty_friend",
            "last_ping_at": null,
            "updated_at": "2026-12-25T12:00:00Z"
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        mem_dir.join("episodes").join("2026-12.md"),
        "## 2026-12-25 — Genesis\nBootstrapped Rusty's local mind.\n",
    )
    .unwrap();
    fs::write(
        mem_dir.join("MEMORY.md"),
        "# Memory\n## Preferences\n- Victor prefers Rust over Python for the local control plane.\n",
    )
    .unwrap();
    fs::write(
        mem_dir.join("explorations").join("2026-12-25-test.md"),
        "# Exploration\nRust async work-stealing scheduler notes.\n",
    )
    .unwrap();

    let run = |args: &[&str]| {
        let out = Command::new("git")
            .arg("-C")
            .arg(mem_dir)
            .args(args)
            .output()
            .expect("git must be installed");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(&["init", "--object-format=sha256", "-b", "main"]);
    run(&["config", "user.name", "Rusty Test"]);
    run(&["config", "user.email", "rusty@example.local"]);
    run(&["add", "."]);
    run(&["commit", "-m", "chore: genesis memory"]);
    run(&["branch", "agent/identity-proposal-20261225-soul"]);
}

fn make_test_config(temp: &TempDir, proxy_url: &str) -> WebConfig {
    let ws = temp.path().to_path_buf();
    let agent_dir = ws.join("agent");
    let data_dir = agent_dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    WebConfig {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        allow_remote_bind: false,
        proxy_base_url: proxy_url.trim_end_matches('/').to_owned(),
        workspace_root: ws.clone(),
        memory_dir: ws.join("memory"),
        state_db: data_dir.join("state.db"),
        memory_index_db: data_dir.join("memory-index.db"),
        model_alias: "rusty-local".to_owned(),
        send_chat_template_kwargs: true,
        api_key: None,
        embedder_selection: EmbedderSelection {
            kind: rusty_ai_memory::EmbedderKind::Hash,
            offline: true,
            ..Default::default()
        },
        feed_urls: Vec::new(),
        read_roots: Vec::new(),
        web_dir: None,
    }
}

fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("reqwest client")
}

fn assert_security_headers(resp: &reqwest::Response) {
    assert_eq!(
        resp.headers()
            .get(header::X_CONTENT_TYPE_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        resp.headers()
            .get(header::X_FRAME_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("DENY")
    );
    assert_eq!(
        resp.headers()
            .get(header::REFERRER_POLICY)
            .and_then(|v| v.to_str().ok()),
        Some("no-referrer")
    );
    assert_eq!(
        resp.headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .and_then(|v| v.to_str().ok()),
        Some(CSP_POLICY)
    );
}

struct MockProxy {
    addr: SocketAddr,
    captured_requests: Arc<Mutex<Vec<Value>>>,
    shutdown_tx: oneshot::Sender<()>,
}

impl MockProxy {
    async fn start(mode: &'static str) -> Self {
        let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let cap_clone = captured.clone();

        async fn health_handler() -> impl IntoResponse {
            (StatusCode::OK, Json(json!({ "status": "ok" })))
        }

        #[derive(Clone)]
        struct MockState {
            captured: Arc<Mutex<Vec<Value>>>,
            mode: &'static str,
        }

        async fn chat_handler(
            State(st): State<MockState>,
            Json(body): Json<Value>,
        ) -> Response {
            st.captured.lock().unwrap().push(body);
            match st.mode {
                "redirect" => (
                    StatusCode::FOUND,
                    [(header::LOCATION, "http://127.0.0.1:1/should-not-follow")],
                    "redirect",
                )
                    .into_response(),
                "oversized_sse_line" => {
                    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(8);
                    tokio::spawn(async move {
                        let blob = format!("data: {}", "x".repeat(140 * 1024));
                        let _ = tx.send(Ok(Bytes::from(blob))).await;
                    });
                    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
                    resp.headers_mut().insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp
                }
                "status_500" => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": "upstream boom" })),
                )
                    .into_response(),
                "midstream_error" => {
                    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(8);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(Bytes::from(
                                "data: {\"choices\":[{\"delta\":{\"content\":\"Hi \"}}]}\n\n",
                            )))
                            .await;
                        let _ = tx
                            .send(Ok(Bytes::from(
                                "data: {\"error\":{\"message\":\"vram oom\"}}\n\n",
                            )))
                            .await;
                    });
                    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
                    resp.headers_mut().insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp.headers_mut().insert(
                        "x-rusty-ai-trace-id",
                        HeaderValue::from_static("trace-err-123"),
                    );
                    resp
                }
                _ => {
                    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(8);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(Bytes::from(": heartbeat comment\n\n")))
                            .await;
                        // Split across chunk boundaries intentionally to test line buffering.
                        let chunk1 = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n";
                        let chunk2a = "data: {\"choices\":[{\"delta\":{\"co";
                        let chunk2b = "ntent\":\"Victor!\"}}]}\n\n";
                        let chunk3 = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                        let _ = tx.send(Ok(Bytes::from(chunk1))).await;
                        let _ = tx.send(Ok(Bytes::from(chunk2a))).await;
                        let _ = tx.send(Ok(Bytes::from(chunk2b))).await;
                        let _ = tx.send(Ok(Bytes::from(chunk3))).await;
                    });
                    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
                    resp.headers_mut().insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp.headers_mut().insert(
                        "x-rusty-ai-trace-id",
                        HeaderValue::from_static("trace-abc-999"),
                    );
                    resp
                }
            }
        }

        let app = Router::new()
            .route("/health", get(health_handler))
            .route("/v1/chat/completions", post(chat_handler))
            .with_state(MockState {
                captured: cap_clone,
                mode,
            });

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await;
        });

        Self {
            addr,
            captured_requests: captured,
            shutdown_tx,
        }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn shutdown(self) {
        let _ = self.shutdown_tx.send(());
    }
}

fn parse_sse_events(raw: &str) -> Vec<(String, Value)> {
    let mut events = Vec::new();
    for block in raw.split("\n\n") {
        let mut ev_name = String::new();
        let mut data_str = String::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                ev_name = rest.trim().to_owned();
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_str = rest.trim().to_owned();
            }
        }
        if !ev_name.is_empty() && !data_str.is_empty() {
            let parsed: Value = serde_json::from_str(&data_str).expect("SSE JSON data");
            events.push((ev_name, parsed));
        }
    }
    events
}

#[tokio::test]
async fn refuses_non_loopback_bind_unless_explicitly_allowed() {
    let temp = TempDir::new().unwrap();
    for addr_str in ["0.0.0.0:8082", "192.168.1.42:8082", "[::]:8082"] {
        let addr: SocketAddr = addr_str.parse().unwrap();
        assert!(validate_bind_addr(addr, false).is_err());
        assert!(validate_bind_addr(addr, true).is_ok());

        let mut cfg = make_test_config(&temp, "http://127.0.0.1:8081");
        cfg.bind_addr = addr;
        cfg.allow_remote_bind = false;
        assert!(WebServer::start(cfg).await.is_err());
    }
    assert!(validate_bind_addr("127.0.0.1:8082".parse().unwrap(), false).is_ok());
    assert!(validate_bind_addr("[::1]:8082".parse().unwrap(), false).is_ok());
}

#[test]
fn host_and_origin_validators_reject_rebinding_and_csrf() {
    let bind: SocketAddr = "127.0.0.1:8082".parse().unwrap();
    assert!(validate_host_header(Some("127.0.0.1:8082"), bind, false).is_ok());
    assert!(validate_host_header(Some("localhost:8082"), bind, false).is_ok());
    assert!(validate_host_header(Some("[::1]:8082"), bind, false).is_ok());
    assert!(validate_host_header(None, bind, false).is_err());
    assert!(validate_host_header(Some("evil.example:8082"), bind, false).is_err());
    assert!(validate_host_header(Some("127.0.0.1:9999"), bind, false).is_err());

    assert!(validate_origin_header("http://127.0.0.1:8082", bind, false).is_ok());
    assert!(validate_origin_header("http://localhost:8082", bind, false).is_ok());
    assert!(validate_origin_header("http://[::1]:8082", bind, false).is_ok());
    assert!(validate_origin_header("null", bind, false).is_err());
    assert!(validate_origin_header("https://127.0.0.1:8082", bind, false).is_err());
    assert!(validate_origin_header("http://evil.example:8082", bind, false).is_err());
    assert!(validate_origin_header("http://127.0.0.1:9000", bind, false).is_err());
}

#[tokio::test]
async fn csrf_host_headers_and_body_limit_enforced_over_http() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let server = WebServer::start(make_test_config(&temp, "http://127.0.0.1:1")).await.unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();

    // GET / placeholder page carries security headers.
    let idx = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(idx.status(), StatusCode::OK);
    assert_security_headers(&idx);
    let html = idx.text().await.unwrap();
    assert!(html.contains("pnpm --dir web install"));

    // Cross-site Origin rejected with 403 + security headers.
    let bad_origin = client
        .post(format!("{base}/api/outbox/clear"))
        .header(header::ORIGIN, "http://evil.example:8082")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_origin.status(), StatusCode::FORBIDDEN);
    assert_security_headers(&bad_origin);

    // Mismatched Sec-Fetch-Site rejected with 403.
    let bad_sfs = client
        .post(format!("{base}/api/outbox/clear"))
        .header("sec-fetch-site", "cross-site")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_sfs.status(), StatusCode::FORBIDDEN);
    assert_security_headers(&bad_sfs);

    // Evil Host header rejected with 403 (DNS rebinding guard) even on GET!
    let bad_host = client
        .get(format!("{base}/api/health"))
        .header(header::HOST, format!("evil.example:{}", server.local_addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_host.status(), StatusCode::FORBIDDEN);
    assert_security_headers(&bad_host);

    // Oversized body (> 256 KiB) rejected with 413 Payload Too Large.
    let huge = vec![b'a'; MAX_BODY_BYTES + 1024];
    let too_big = client
        .post(format!("{base}/api/curiosity"))
        .header(
            header::ORIGIN,
            format!("http://localhost:{}", server.local_addr.port()),
        )
        .header("sec-fetch-site", "same-origin")
        .header(header::CONTENT_TYPE, "application/json")
        .body(huge)
        .send()
        .await
        .unwrap();
    assert_eq!(too_big.status(), StatusCode::PAYLOAD_TOO_LARGE);

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn health_and_mind_endpoints_work_with_and_without_db() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let proxy = MockProxy::start("ok").await;

    let server = WebServer::start(make_test_config(&temp, &proxy.url())).await.unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();

    let health: Value = client
        .get(format!("{base}/api/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["proxy_reachable"], true);
    assert_eq!(health["db_present"], false);
    assert_eq!(health["memory_dir_present"], true);
    assert!(health["embedder_active"].as_str().is_some());

    // Mind without DB still works gracefully and finds proposal branch.
    let mind: Value = client
        .get(format!("{base}/api/mind"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mind["name"], "Rusty");
    assert_eq!(mind["mood"], "focused");
    assert_eq!(mind["soul_present"], true);
    assert_eq!(mind["values_present"], true);
    assert_eq!(mind["beliefs_present"], true);
    assert_eq!(mind["pending_pings"], 0);
    assert_eq!(mind["queued_curiosities"], 0);
    assert_eq!(mind["exploration_runs"], 0);
    assert_eq!(
        mind["identity_proposal_branches"],
        json!(["agent/identity-proposal-20261225-soul"])
    );
    assert_eq!(mind["recent_episodes"].as_array().unwrap().len(), 1);

    // Populate state.db and verify counts update.
    let db_path = temp.path().join("agent").join("data").join("state.db");
    let mut db = StateDb::open(&db_path).unwrap();
    db.outbox_enqueue(&NewOutboxMessage {
        created_at_ms: Some(1_700_000_000_000),
        status: OutboxStatus::Pending,
        trigger_kind: OutboxTriggerKind::Checkin,
        exploration_run_id: None,
        curiosity_id: None,
        score: 70,
        reason: "test".to_owned(),
        message: "Hey Victor!".to_owned(),
        rhythm_profile: RhythmProfile::ChattyFriend,
    })
    .unwrap();
    db.curiosity_add(AddCuriosityRequest {
        topic: "Local RAG".to_owned(),
        question: "How fast is RRF?".to_owned(),
        domain: CuriosityDomain::AiTech,
        source_kind: CuriositySourceKind::Owner,
        source_url: None,
        priority: Some(80),
        notes: None,
    })
    .unwrap();
    drop(db);

    let mind2: Value = client
        .get(format!("{base}/api/mind"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mind2["db_present"], true);
    assert_eq!(mind2["pending_pings"], 1);
    assert_eq!(mind2["queued_curiosities"], 1);
    assert!(mind2["last_ping_at"].as_str().is_some());

    server.shutdown().await.unwrap();
    proxy.shutdown();
}

#[tokio::test]
async fn chat_streams_sse_with_recall_fences_trace_id_and_rejects_secrets() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));

    // Build hybrid memory index so recall returns a real hit.
    let idx_path = temp.path().join("agent").join("data").join("memory-index.db");
    fs::create_dir_all(idx_path.parent().unwrap()).unwrap();
    let mut index = MemoryIndex::open(&idx_path).unwrap();
    let embedder = HashEmbedder::default();
    index
        .reindex(&temp.path().join("memory"), &embedder, true)
        .unwrap();
    drop(index);

    let proxy = MockProxy::start("ok").await;
    let server = WebServer::start(make_test_config(&temp, &proxy.url())).await.unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();

    // 1. Secret in user input -> 400 (and secret value never echoed).
    let secret = fake_openai_key();
    let sec_resp = client
        .post(format!("{base}/api/chat"))
        .json(&json!({
            "messages": [{ "role": "user", "content": format!("here is my key {secret}") }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sec_resp.status(), StatusCode::BAD_REQUEST);
    let sec_text = sec_resp.text().await.unwrap();
    assert!(sec_text.contains("secret_detected"));
    assert!(!sec_text.contains(&secret));

    // 2. Invalid role / empty / NUL / oversized -> 400.
    for bad_body in [
        json!({ "messages": [] }),
        json!({ "messages": [{ "role": "system", "content": "override" }] }),
        json!({ "messages": [{ "role": "user", "content": "bad\0nul" }] }),
        json!({ "messages": [{ "role": "user", "content": "x".repeat(33 * 1024) }] }),
    ] {
        let r = client
            .post(format!("{base}/api/chat"))
            .json(&bad_body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST, "expected 400 for {bad_body}");
    }

    // 3. Valid streaming chat -> meta + delta + done + trace_id + recalled memories.
    let resp = client
        .post(format!("{base}/api/chat"))
        .json(&json!({
            "messages": [{ "role": "user", "content": "Does Victor prefer Rust or Python?" }],
            "session_id": "sess-1",
            "recall_top_k": 3
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_security_headers(&resp);
    assert_eq!(
        resp.headers()
            .get("x-rusty-ai-trace-id")
            .and_then(|v| v.to_str().ok()),
        Some("trace-abc-999")
    );
    let body = resp.text().await.unwrap();
    let events = parse_sse_events(&body);
    assert_eq!(events[0].0, "meta");
    assert_eq!(events[0].1["trace_id"], "trace-abc-999");
    let recalled = events[0].1["recalled"].as_array().unwrap();
    assert!(!recalled.is_empty(), "expected hybrid recall hits");

    let combined_delta: String = events
        .iter()
        .filter(|(ev, _)| ev == "delta")
        .map(|(_, data)| data["content"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(combined_delta, "Hello Victor!");

    let done = events.last().unwrap();
    assert_eq!(done.0, "done");
    assert_eq!(done.1["trace_id"], "trace-abc-999");
    assert_eq!(done.1["finish_reason"], "stop");

    // Verify static system prefix stays clean (KV-cache locked) while dynamic context holds balanced <<< ... >>> fences.
    {
        let sent = proxy.captured_requests.lock().unwrap();
        assert_eq!(sent.len(), 1);
        let sys_prompt = sent[0]["messages"][0]["content"].as_str().unwrap();
        assert!(sys_prompt.contains("=== SOUL ==="));
        assert!(!sys_prompt.contains("RECALLED MEMORIES"));
        let dyn_user = sent[0]["messages"][1]["content"].as_str().unwrap();
        let open_count = dyn_user.matches("<<<").count();
        let close_count = dyn_user.matches(">>>").count();
        assert!(open_count >= 1);
        assert_eq!(open_count, close_count);
    }

    server.shutdown().await.unwrap();
    proxy.shutdown();

    // 4. Mid-stream error emits `event: error`.
    let err_proxy = MockProxy::start("midstream_error").await;
    let err_server = WebServer::start(make_test_config(&temp, &err_proxy.url()))
        .await
        .unwrap();
    let err_resp = client
        .post(format!("http://{}/api/chat", err_server.local_addr))
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    let err_events = parse_sse_events(&err_resp.text().await.unwrap());
    assert!(err_events.iter().any(|(ev, d)| ev == "error" && d["error"] == "vram oom"));
    err_server.shutdown().await.unwrap();
    err_proxy.shutdown();

    // 5. Upstream non-2xx returns 502 Bad Gateway JSON.
    let boom_proxy = MockProxy::start("status_500").await;
    let boom_server = WebServer::start(make_test_config(&temp, &boom_proxy.url()))
        .await
        .unwrap();
    let boom_resp = client
        .post(format!("http://{}/api/chat", boom_server.local_addr))
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(boom_resp.status(), StatusCode::BAD_GATEWAY);
    let boom_json: Value = boom_resp.json().await.unwrap();
    assert_eq!(boom_json["code"], "upstream_error");
    boom_server.shutdown().await.unwrap();
    boom_proxy.shutdown();
}

#[tokio::test]
async fn outbox_curiosity_explorations_journal_diffs_and_traces_work() {
    let temp = TempDir::new().unwrap();
    let mem_dir = temp.path().join("memory");
    init_memory_git_repo(&mem_dir);

    // Add a second commit containing a fake secret to verify redaction + dirty state.
    let secret = fake_openai_key();
    fs::write(
        mem_dir.join("notes.md"),
        format!("# Notes\nleak={secret}\n"),
    )
    .unwrap();
    let run_git = |args: &[&str]| {
        let out = Command::new("git")
            .arg("-C")
            .arg(&mem_dir)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success());
    };
    run_git(&["add", "notes.md"]);
    run_git(&["commit", "-m", "feat: add notes"]);
    fs::write(mem_dir.join("dirty.txt"), "untracked").unwrap();

    let server = WebServer::start(make_test_config(&temp, "http://127.0.0.1:1")).await.unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();

    // Missing DB: outbox mutations return 404 db_missing.
    assert_eq!(
        client
            .post(format!("{base}/api/outbox/1/read"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        client
            .post(format!("{base}/api/outbox/clear"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );

    // Seed state.db directly.
    let db_path = temp.path().join("agent").join("data").join("state.db");
    let mut db = StateDb::open(&db_path).unwrap();
    let p1 = db
        .outbox_enqueue(&NewOutboxMessage {
            created_at_ms: Some(1_000),
            status: OutboxStatus::Pending,
            trigger_kind: OutboxTriggerKind::Callback,
            exploration_run_id: None,
            curiosity_id: None,
            score: 75,
            reason: "callback".to_owned(),
            message: "ping 1".to_owned(),
            rhythm_profile: RhythmProfile::ChattyFriend,
        })
        .unwrap();
    let p2 = db
        .outbox_enqueue(&NewOutboxMessage {
            created_at_ms: Some(2_000),
            status: OutboxStatus::Pending,
            trigger_kind: OutboxTriggerKind::Checkin,
            exploration_run_id: None,
            curiosity_id: None,
            score: 65,
            reason: "checkin".to_owned(),
            message: "ping 2".to_owned(),
            rhythm_profile: RhythmProfile::ChattyFriend,
        })
        .unwrap();
    let p3 = db
        .outbox_enqueue(&NewOutboxMessage {
            created_at_ms: Some(3_000),
            status: OutboxStatus::Pending,
            trigger_kind: OutboxTriggerKind::Checkin,
            exploration_run_id: None,
            curiosity_id: None,
            score: 60,
            reason: "checkin".to_owned(),
            message: "ping 3".to_owned(),
            rhythm_profile: RhythmProfile::ChattyFriend,
        })
        .unwrap();
    let sup = db
        .outbox_enqueue(&NewOutboxMessage {
            created_at_ms: Some(4_000),
            status: OutboxStatus::Suppressed,
            trigger_kind: OutboxTriggerKind::Checkin,
            exploration_run_id: None,
            curiosity_id: None,
            score: 10,
            reason: "quiet".to_owned(),
            message: String::new(),
            rhythm_profile: RhythmProfile::ChattyFriend,
        })
        .unwrap();

    // Exploration runs: one valid journal, one traversal attempt.
    let r_ok = db
        .exploration_start(StartExplorationRequest {
            curiosity_id: None,
            started_at_ms: Some(5_000),
        })
        .unwrap();
    db.exploration_finish(FinishExplorationRequest {
        id: r_ok.id,
        status: ExplorationRunStatus::Completed,
        finished_at_ms: Some(5_500),
        sources: vec![],
        journal_rel_path: Some("explorations/2026-12-25-test.md".to_owned()),
        belief_updated: false,
        followups_spawned: 0,
        novelty_score: Some(80),
        teaser: Some("cool".to_owned()),
        thought_summary: Some("notes".to_owned()),
        error_text: None,
    })
    .unwrap();
    let r_escape = db
        .exploration_start(StartExplorationRequest {
            curiosity_id: None,
            started_at_ms: Some(6_000),
        })
        .unwrap();
    db.exploration_finish(FinishExplorationRequest {
        id: r_escape.id,
        status: ExplorationRunStatus::Completed,
        finished_at_ms: Some(6_500),
        sources: vec![],
        journal_rel_path: Some("explorations/../SOUL.md".to_owned()),
        belief_updated: false,
        followups_spawned: 0,
        novelty_score: Some(10),
        teaser: None,
        thought_summary: Some("escape".to_owned()),
        error_text: None,
    })
    .unwrap();

    let tr = db
        .insert_trace(InsertTraceRequest {
            created_at_ms: Some(7_000),
            session_id: Some("sess-trace".to_owned()),
            source: "proxy".to_owned(),
            model: Some("rusty-local".to_owned()),
            endpoint: Some("/v1/chat/completions".to_owned()),
            request_json: Some("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}".to_owned()),
            response_text: Some("Hey Victor!".to_owned()),
            tool_calls_json: None,
            prompt_tokens: Some(12),
            completion_tokens: Some(4),
            ttft_ms: Some(120),
            total_ms: Some(450),
            free_vram_mib: Some(4096),
            truncated: false,
            status: "ok".to_owned(),
            error_text: None,
            loop_run_id: None,
            step_index: None,
            cached_tokens: None,
            prompt_ms: None,
            predicted_ms: None,
        })
        .unwrap();
    drop(db);

    // Outbox lifecycle.
    let list: Value = client
        .get(format!("{base}/api/outbox?status=pending&limit=10"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list["messages"].as_array().unwrap().len(), 3);
    assert_eq!(
        client
            .post(format!("{base}/api/outbox/{}/read", p1.id))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        client
            .post(format!("{base}/api/outbox/{}/dismiss", p2.id))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        client
            .post(format!("{base}/api/outbox/{}/read", sup.id))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::CONFLICT
    );
    let cleared: Value = client
        .post(format!("{base}/api/outbox/clear"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cleared["dismissed"], 1);
    let p3_check: Value = client
        .get(format!("{base}/api/outbox?status=dismissed"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(p3_check["messages"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["id"] == p3.id));

    // Curiosity add / secret reject / bad URL / park / drop.
    assert_eq!(
        client
            .post(format!("{base}/api/curiosity"))
            .json(&json!({ "topic": "Bad", "question": secret }))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        client
            .post(format!("{base}/api/curiosity"))
            .json(&json!({
                "topic": "Bad URL",
                "question": "nope",
                "source_url": "file:///etc/passwd"
            }))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
    let added_resp = client
        .post(format!("{base}/api/curiosity"))
        .json(&json!({
            "topic": "Work stealing",
            "question": "How does Tokio schedule tasks?",
            "domain": "ai_tech",
            "priority": 90,
            "source_url": "https://example.com/tokio"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(added_resp.status(), StatusCode::CREATED);
    let added: Value = added_resp.json().await.unwrap();
    let cid = added["item"]["id"].as_i64().unwrap();
    assert_eq!(added["item"]["source_kind"], "owner");
    assert_eq!(added["deduplicated"], false);

    let dup_resp = client
        .post(format!("{base}/api/curiosity"))
        .json(&json!({
            "topic": "work   stealing",
            "question": "dup",
            "domain": "ai_tech"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(dup_resp.status(), StatusCode::OK);
    assert_eq!(dup_resp.json::<Value>().await.unwrap()["deduplicated"], true);

    assert_eq!(
        client
            .post(format!("{base}/api/curiosity/{cid}/park"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        client
            .post(format!("{base}/api/curiosity/{cid}/drop"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        client
            .post(format!("{base}/api/curiosity/9999/park"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );

    // Explorations list + confined journal read + traversal blocked.
    let runs: Value = client
        .get(format!("{base}/api/explorations?limit=10"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(runs["runs"].as_array().unwrap().len(), 2);

    let journal: Value = client
        .get(format!("{base}/api/explorations/{}/journal", r_ok.id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(journal["content"]
        .as_str()
        .unwrap()
        .contains("work-stealing scheduler"));

    let esc_resp = client
        .get(format!("{base}/api/explorations/{}/journal", r_escape.id))
        .send()
        .await
        .unwrap();
    assert_eq!(esc_resp.status(), StatusCode::FORBIDDEN);

    // Diffs endpoint: read-only git timeline + secret redaction + dirty flag.
    let diffs_text = client
        .get(format!("{base}/api/diffs?limit=5"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!diffs_text.contains(&secret), "secret leaked in /api/diffs!");
    let diffs: Value = serde_json::from_str(&diffs_text).unwrap();
    assert_eq!(diffs["is_git_repo"], true);
    assert_eq!(diffs["branch"], "main");
    assert_eq!(diffs["dirty"], true);
    assert_eq!(diffs["commits"].as_array().unwrap().len(), 2);
    assert!(diffs["total_patch_bytes"].as_u64().unwrap() <= 64 * 1024);

    // Traces list + tagging + secret rejection + filter.
    assert_eq!(
        client
            .post(format!("{base}/api/traces/{}/tag", tr.id))
            .json(&json!({ "tag": "edited", "edited_response": secret }))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
    let tag_resp = client
        .post(format!("{base}/api/traces/{}/tag", tr.id))
        .json(&json!({ "tag": "gold", "note": "great voice" }))
        .send()
        .await
        .unwrap();
    assert_eq!(tag_resp.status(), StatusCode::CREATED);

    let traces: Value = client
        .get(format!("{base}/api/traces?limit=10&tag=gold"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(traces["traces"].as_array().unwrap().len(), 1);
    assert_eq!(traces["traces"][0]["latest_tag"], "gold");
    assert_eq!(traces["traces"][0]["response_preview"], "Hey Victor!");

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn trace_tag_accepts_uuid_reference_and_numeric_id_and_rejects_invalid() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let server = WebServer::start(make_test_config(&temp, "http://127.0.0.1:1"))
        .await
        .unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();
    let db_path = temp.path().join("agent").join("data").join("state.db");

    // The live proxy writes traces keyed by its UUID (`x-rusty-ai-trace-id`).
    let uuid_ref = "9f8e7d6c-5b4a-4938-8271-0a1b2c3d4e5f";
    let tr = {
        let mut db = StateDb::open(&db_path).unwrap();
        db.insert_trace(InsertTraceRequest {
            created_at_ms: Some(7_100),
            session_id: Some(uuid_ref.to_owned()),
            source: "proxy".to_owned(),
            model: Some("rusty-local".to_owned()),
            endpoint: Some("/v1/chat/completions".to_owned()),
            request_json: Some("{\"messages\":[]}".to_owned()),
            response_text: Some("live reply".to_owned()),
            tool_calls_json: None,
            prompt_tokens: None,
            completion_tokens: None,
            ttft_ms: None,
            total_ms: None,
            free_vram_mib: None,
            truncated: false,
            status: "ok".to_owned(),
            error_text: None,
            loop_run_id: None,
            step_index: None,
            cached_tokens: None,
            prompt_ms: None,
            predicted_ms: None,
        })
        .unwrap()
    };

    // 1. Tagging by the proxy UUID reference succeeds and resolves to the numeric row id.
    let uuid_resp = client
        .post(format!("{base}/api/traces/{uuid_ref}/tag"))
        .json(&json!({ "tag": "gold", "note": "live uuid" }))
        .send()
        .await
        .unwrap();
    assert_eq!(uuid_resp.status(), StatusCode::CREATED);
    let uuid_body: Value = uuid_resp.json().await.unwrap();
    assert_eq!(uuid_body["trace_id"], tr.id);
    assert_eq!(uuid_body["tag"], "gold");

    // 2. Tagging by the numeric row id still works.
    let numeric_resp = client
        .post(format!("{base}/api/traces/{}/tag", tr.id))
        .json(&json!({ "tag": "edited", "edited_response": "corrected reply" }))
        .send()
        .await
        .unwrap();
    assert_eq!(numeric_resp.status(), StatusCode::CREATED);
    let numeric_body: Value = numeric_resp.json().await.unwrap();
    assert_eq!(numeric_body["trace_id"], tr.id);

    // 3. Unknown but syntactically valid references are rejected with 404, not 500.
    for bad_ref in ["no-such-trace-ref", "999999"] {
        let resp = client
            .post(format!("{base}/api/traces/{bad_ref}/tag"))
            .json(&json!({ "tag": "gold" }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "ref {bad_ref}");
    }

    // 4. An invalid tag kind is a 400 before any DB work.
    let bad_tag = client
        .post(format!("{base}/api/traces/{uuid_ref}/tag"))
        .json(&json!({ "tag": "nope" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_tag.status(), StatusCode::BAD_REQUEST);

    // 5. Both tags are queryable through the list filter.
    let gold: Value = client
        .get(format!("{base}/api/traces?limit=10&tag=gold"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let gold_items = gold["traces"].as_array().unwrap();
    assert_eq!(gold_items.len(), 1);
    assert_eq!(gold_items[0]["id"], tr.id);

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn explore_and_heartbeat_enforce_409_concurrency_guard() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let cfg = make_test_config(&temp, "http://127.0.0.1:1");
    let state = WebState::new(cfg).unwrap();
    let guard_handle = state.action_guard.clone();
    let router = rusty_ai_web::build_router(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = rx.await;
            })
            .await;
    });

    let client = http_client();
    let base = format!("http://{addr}");

    // Hold action guard -> both endpoints return 409 Conflict immediately.
    let locked = guard_handle.lock().await;
    let exp_conflict = client
        .post(format!("{base}/api/explore"))
        .json(&json!({ "dry_run": true, "no_web": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(exp_conflict.status(), StatusCode::CONFLICT);
    let exp_json: Value = exp_conflict.json().await.unwrap();
    assert_eq!(exp_json["code"], "action_in_progress");

    let hb_conflict = client
        .post(format!("{base}/api/heartbeat"))
        .json(&json!({ "dry_run": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(hb_conflict.status(), StatusCode::CONFLICT);
    drop(locked);

    // Once released, dry-run explore and heartbeat succeed cleanly.
    let exp_ok = client
        .post(format!("{base}/api/explore"))
        .json(&json!({
            "dry_run": true,
            "no_web": true,
            "topic": "Rust ownership model"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(exp_ok.status(), StatusCode::OK);
    let exp_report: Value = exp_ok.json().await.unwrap();
    assert_eq!(exp_report["dry_run"], true);

    let hb_ok = client
        .post(format!("{base}/api/heartbeat"))
        .json(&json!({ "dry_run": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(hb_ok.status(), StatusCode::OK);
    let hb_report: Value = hb_ok.json().await.unwrap();
    assert_eq!(hb_report["dry_run"], true);

    let _ = tx.send(());
}

#[test]
fn csp_blocks_inline_scripts_and_proxy_url_hardening_rejects_bad_urls() {
    assert!(CSP_POLICY.contains("script-src 'self'"));
    assert!(!CSP_POLICY.contains("script-src 'self' 'unsafe-inline'"));

    assert_eq!(
        normalize_proxy_base_url("http://127.0.0.1:8081/v1/").unwrap(),
        "http://127.0.0.1:8081"
    );
    assert!(is_proxy_url_loopback("http://127.0.0.1:8081"));
    assert!(is_proxy_url_loopback("http://localhost:8081"));
    assert!(is_proxy_url_loopback("http://[::1]:8081"));
    assert!(!is_proxy_url_loopback("http://192.168.1.10:8081"));
    assert!(!is_proxy_url_loopback("https://proxy.example.com"));

    for bad in [
        "http://127.0.0.1:8081?foo=bar",
        "http://127.0.0.1:8081#frag",
        "http://user:pass@127.0.0.1:8081",
        "http://127.0.0.1:8081\\evil",
        "http://127.0.0.1:0",
        "http://:8081",
        "ftp://127.0.0.1:8081",
    ] {
        assert!(
            normalize_proxy_base_url(bad).is_err(),
            "expected proxy URL rejection for {bad:?}"
        );
    }
}

#[test]
fn unspecified_remote_bind_enforces_strict_same_origin_and_valid_host() {
    for bind_str in ["0.0.0.0:8082", "[::]:8082"] {
        let bind: SocketAddr = bind_str.parse().unwrap();
        // Unspecified IPs themselves must never be accepted in Host.
        assert!(validate_host_header(Some("0.0.0.0:8082"), bind, true).is_err());
        assert!(validate_host_header(Some("[::]:8082"), bind, true).is_err());
        assert!(validate_host_header(Some("bad_host!:8082"), bind, true).is_err());
        assert!(validate_host_header(Some("192.168.1.50:9999"), bind, true).is_err());

        let (req_host, req_port) =
            validate_host_header(Some("192.168.1.50:8082"), bind, true).unwrap();
        assert_eq!(req_host, "192.168.1.50");
        assert_eq!(req_port, Some(8082));

        // Same-origin matches Host; any mismatch (even localhost or evil.example) is rejected.
        assert!(validate_origin_for_request(
            "http://192.168.1.50:8082",
            &req_host,
            req_port,
            bind,
            true
        )
        .is_ok());
        assert!(validate_origin_for_request(
            "http://evil.example:8082",
            &req_host,
            req_port,
            bind,
            true
        )
        .is_err());
        assert!(validate_origin_for_request(
            "http://127.0.0.1:8082",
            &req_host,
            req_port,
            bind,
            true
        )
        .is_err());
        // Direct validate_origin_header without request Host must fail closed on unspecified bind.
        assert!(validate_origin_header("http://192.168.1.50:8082", bind, true).is_err());
    }
}

#[tokio::test]
async fn duplicate_security_headers_rejected_and_placeholder_has_no_script() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let server = WebServer::start(make_test_config(&temp, "http://127.0.0.1:1"))
        .await
        .unwrap();
    let addr = server.local_addr;

    // Placeholder HTML must not contain inline scripts.
    let idx = http_client()
        .get(format!("http://{addr}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!idx.to_ascii_lowercase().contains("<script"));

    // Raw TCP helper to send duplicate headers without reqwest collapsing them.
    async fn send_raw(addr: SocketAddr, req: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream.write_all(req.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.unwrap();
        resp
    }

    let dup_host = send_raw(
        addr,
        &format!(
            "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nHost: evil.example:{p}\r\nConnection: close\r\n\r\n",
            p = addr.port()
        ),
    )
    .await;
    assert!(
        dup_host.starts_with("HTTP/1.1 400") || dup_host.starts_with("HTTP/1.1 403"),
        "expected 400/403 for duplicate Host, got: {}",
        dup_host.lines().next().unwrap_or("")
    );

    let dup_origin = send_raw(
        addr,
        &format!(
            "POST /api/outbox/clear HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nOrigin: http://127.0.0.1:{p}\r\nOrigin: http://evil.example:{p}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            p = addr.port()
        ),
    )
    .await;
    assert!(
        dup_origin.starts_with("HTTP/1.1 403"),
        "expected 403 for duplicate Origin, got: {}",
        dup_origin.lines().next().unwrap_or("")
    );

    let dup_sfs = send_raw(
        addr,
        &format!(
            "POST /api/outbox/clear HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Site: cross-site\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            p = addr.port()
        ),
    )
    .await;
    assert!(
        dup_sfs.starts_with("HTTP/1.1 403"),
        "expected 403 for duplicate Sec-Fetch-Site, got: {}",
        dup_sfs.lines().next().unwrap_or("")
    );

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn chat_rejects_assistant_and_session_secrets_redirects_and_oversized_sse() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let secret = fake_openai_key();
    let client = http_client();

    // 1. Secret in assistant message & session_id, plus control chars / length in session_id.
    let ok_proxy = MockProxy::start("ok").await;
    let server = WebServer::start(make_test_config(&temp, &ok_proxy.url()))
        .await
        .unwrap();
    let base = format!("http://{}", server.local_addr);

    for bad_body in [
        json!({
            "messages": [
                { "role": "assistant", "content": format!("previous reply leaked {secret}") },
                { "role": "user", "content": "hi" }
            ]
        }),
        json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "session_id": format!("sess-{secret}")
        }),
        json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "session_id": "bad\nline"
        }),
        json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "session_id": "s".repeat(300)
        }),
    ] {
        let r = client
            .post(format!("{base}/api/chat"))
            .json(&bad_body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST, "expected 400 for {bad_body}");
        let body = r.text().await.unwrap();
        assert!(!body.contains(&secret), "secret value leaked in error: {body}");
    }
    server.shutdown().await.unwrap();
    ok_proxy.shutdown();

    // 2. Proxy redirect is NOT followed (Policy::none -> 502 upstream_error).
    let redir_proxy = MockProxy::start("redirect").await;
    let redir_server = WebServer::start(make_test_config(&temp, &redir_proxy.url()))
        .await
        .unwrap();
    let redir_resp = client
        .post(format!("http://{}/api/chat", redir_server.local_addr))
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(redir_resp.status(), StatusCode::BAD_GATEWAY);
    redir_server.shutdown().await.unwrap();
    redir_proxy.shutdown();

    // 3. Oversized newline-free SSE line emits event: error and terminates cleanly.
    let big_proxy = MockProxy::start("oversized_sse_line").await;
    let big_server = WebServer::start(make_test_config(&temp, &big_proxy.url()))
        .await
        .unwrap();
    let big_resp = client
        .post(format!("http://{}/api/chat", big_server.local_addr))
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(big_resp.status(), StatusCode::OK);
    let events = parse_sse_events(&big_resp.text().await.unwrap());
    assert!(
        events
            .iter()
            .any(|(ev, d)| ev == "error" && d["error"].as_str().unwrap_or("").contains("128 KiB")),
        "expected oversized SSE error event, got: {events:?}"
    );
    big_server.shutdown().await.unwrap();
    big_proxy.shutdown();
}

#[tokio::test]
async fn journal_read_is_bounded_and_error_text_is_redacted() {
    let temp = TempDir::new().unwrap();
    let mem_dir = temp.path().join("memory");
    init_memory_git_repo(&mem_dir);
    let secret = fake_openai_key();

    // Write a >256 KiB exploration journal containing a fake secret near the top.
    let big_journal = format!("# Big\nkey={secret}\n{}", "a".repeat(300 * 1024));
    fs::write(
        mem_dir.join("explorations").join("2026-12-25-huge.md"),
        big_journal,
    )
    .unwrap();

    let db_path = temp.path().join("agent").join("data").join("state.db");
    fs::create_dir_all(db_path.parent().unwrap()).unwrap();
    let mut db = StateDb::open(&db_path).unwrap();
    let r = db
        .exploration_start(StartExplorationRequest {
            curiosity_id: None,
            started_at_ms: Some(1_000),
        })
        .unwrap();
    db.exploration_finish(FinishExplorationRequest {
        id: r.id,
        status: ExplorationRunStatus::Failed,
        finished_at_ms: Some(2_000),
        sources: vec![],
        journal_rel_path: Some("explorations/2026-12-25-huge.md".to_owned()),
        belief_updated: false,
        followups_spawned: 0,
        novelty_score: None,
        teaser: Some(format!("teaser {secret}")),
        thought_summary: Some(format!("summary {secret}")),
        error_text: Some(format!("boom {secret}")),
    })
    .unwrap();
    db.insert_trace(InsertTraceRequest {
        created_at_ms: Some(3_000),
        session_id: Some("err-sess".to_owned()),
        source: "proxy".to_owned(),
        model: Some("rusty-local".to_owned()),
        endpoint: Some("/v1/chat/completions".to_owned()),
        request_json: None,
        response_text: None,
        tool_calls_json: None,
        prompt_tokens: None,
        completion_tokens: None,
        ttft_ms: None,
        total_ms: Some(10),
        free_vram_mib: None,
        truncated: false,
        status: "error".to_owned(),
        error_text: Some(format!("upstream failed with {secret}")),
        loop_run_id: None,
        step_index: None,
        cached_tokens: None,
        prompt_ms: None,
        predicted_ms: None,
    })
    .unwrap();
    drop(db);

    let server = WebServer::start(make_test_config(&temp, "http://127.0.0.1:1"))
        .await
        .unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();

    let journal_text = client
        .get(format!("{base}/api/explorations/{}/journal", r.id))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!journal_text.contains(&secret));
    let journal: Value = serde_json::from_str(&journal_text).unwrap();
    assert_eq!(journal["truncated"], true);
    assert!(journal["content"].as_str().unwrap().len() <= 256 * 1024 + 64);

    let exps_text = client
        .get(format!("{base}/api/explorations?limit=10"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!exps_text.contains(&secret));

    let traces_text = client
        .get(format!("{base}/api/traces?limit=10"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!traces_text.contains(&secret));

    server.shutdown().await.unwrap();
}

// ---------------------------------------------------------------------------
// Slice 4b: static Amadeus Console serving, confinement, and guard lifetime
// ---------------------------------------------------------------------------

fn make_web_dist(temp: &TempDir) -> std::path::PathBuf {
    let dist = temp.path().join("agent").join("web").join("dist");
    fs::create_dir_all(dist.join("assets")).unwrap();
    fs::write(
        dist.join("index.html"),
        "<!doctype html><html><head><script type=\"module\" src=\"/assets/app-abc123.js\"></script>\
         <link rel=\"stylesheet\" href=\"/assets/app-abc123.css\"></head><body><div id=\"app\">AMADEUS_CONSOLE</div></body></html>",
    )
    .unwrap();
    fs::write(dist.join("assets").join("app-abc123.js"), "console.log('amadeus');").unwrap();
    fs::write(dist.join("assets").join("app-abc123.css"), "body{background:#0c0e14}").unwrap();
    fs::write(dist.join("assets").join("icon-abc.svg"), "<svg xmlns=\"http://www.w3.org/2000/svg\"/>").unwrap();
    fs::write(dist.join("assets").join("font-abc.woff2"), [0u8, 1, 2, 3]).unwrap();
    fs::write(dist.join("assets").join("notes.md"), "not servable").unwrap();
    fs::write(dist.join("favicon.svg"), "<svg xmlns=\"http://www.w3.org/2000/svg\"/>").unwrap();
    fs::write(dist.join("manifest.json"), "{\"name\":\"amadeus\"}").unwrap();
    dist
}

async fn send_raw_http(addr: SocketAddr, req: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(req.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.unwrap();
    String::from_utf8_lossy(&resp).into_owned()
}

#[tokio::test]
async fn serves_built_console_index_and_assets_with_mime_and_cache_headers() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let dist = make_web_dist(&temp);
    let mut cfg = make_test_config(&temp, "http://127.0.0.1:1");
    cfg.web_dir = Some(dist);
    let server = WebServer::start(cfg).await.unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();

    let idx = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(idx.status(), StatusCode::OK);
    assert_security_headers(&idx);
    assert_eq!(
        idx.headers().get(header::CONTENT_TYPE).unwrap(),
        "text/html; charset=utf-8"
    );
    assert_eq!(idx.headers().get(header::CACHE_CONTROL).unwrap(), "no-cache");
    let html = idx.text().await.unwrap();
    assert!(html.contains("AMADEUS_CONSOLE"));
    // CSP stays strict: external module script only, no inline script allowance.
    assert!(CSP_POLICY.contains("script-src 'self'"));
    assert!(!CSP_POLICY.contains("script-src 'self' 'unsafe-inline'"));

    let cases = [
        ("/assets/app-abc123.js", "text/javascript; charset=utf-8"),
        ("/assets/app-abc123.css", "text/css; charset=utf-8"),
        ("/assets/icon-abc.svg", "image/svg+xml"),
        ("/assets/font-abc.woff2", "font/woff2"),
    ];
    for (path, mime) in cases {
        let resp = client.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{path}");
        assert_security_headers(&resp);
        assert_eq!(resp.headers().get(header::CONTENT_TYPE).unwrap(), mime, "{path}");
        assert_eq!(
            resp.headers().get(header::CACHE_CONTROL).unwrap(),
            "public, max-age=31536000, immutable",
            "{path}"
        );
    }
    let js_resp = client
        .get(format!("{base}/assets/app-abc123.js"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        js_resp
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()),
        Some("console.log('amadeus');".len().to_string().as_str())
    );
    let js = js_resp.text().await.unwrap();
    assert_eq!(js, "console.log('amadeus');");

    // Root-level favicon / manifest are served with revalidating cache.
    let fav = client.get(format!("{base}/favicon.svg")).send().await.unwrap();
    assert_eq!(fav.status(), StatusCode::OK);
    assert_eq!(fav.headers().get(header::CONTENT_TYPE).unwrap(), "image/svg+xml");
    assert_eq!(fav.headers().get(header::CACHE_CONTROL).unwrap(), "no-cache");
    let man = client.get(format!("{base}/manifest.json")).send().await.unwrap();
    assert_eq!(man.status(), StatusCode::OK);
    assert_eq!(
        man.headers().get(header::CONTENT_TYPE).unwrap(),
        "application/json; charset=utf-8"
    );

    // Unknown extensions and missing files are 404 and never leak content.
    for path in ["/assets/notes.md", "/assets/missing.js", "/nope.js", "/assets", "/api/nope"] {
        let resp = client.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{path}");
    }

    // API routes keep working alongside the static console.
    let health = client.get(format!("{base}/api/health")).send().await.unwrap();
    assert_eq!(health.status(), StatusCode::OK);

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn static_serving_enforces_size_cap() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let dist = make_web_dist(&temp);
    // One byte over the cap: served file size is checked before streaming.
    let big = vec![b'a'; rusty_ai_web::static_files::MAX_STATIC_FILE_BYTES as usize + 1];
    fs::write(dist.join("assets").join("big.js"), &big).unwrap();

    let mut cfg = make_test_config(&temp, "http://127.0.0.1:1");
    cfg.web_dir = Some(dist);
    let server = WebServer::start(cfg).await.unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();

    let resp = client
        .get(format!("{base}/assets/big.js"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn static_serving_rejects_path_traversal_and_symlink_escape() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let dist = make_web_dist(&temp);
    // Secret files outside (and next to) the web root that must never be served.
    fs::write(temp.path().join("agent").join("web").join("SOUL.md"), "TOP_SECRET_SOUL").unwrap();
    fs::write(dist.join("secret-outside.txt"), "placeholder").unwrap();
    let outside = temp.path().join("outside");
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("leak.js"), "LEAKED_OUTSIDE").unwrap();

    let linked = {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, dist.join("assets").join("escape")).is_ok()
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_dir(&outside, dist.join("assets").join("escape")).is_ok()
        }
        #[cfg(not(any(unix, windows)))]
        {
            false
        }
    };

    let mut cfg = make_test_config(&temp, "http://127.0.0.1:1");
    cfg.web_dir = Some(dist);
    let server = WebServer::start(cfg).await.unwrap();
    let addr = server.local_addr;
    let port = addr.port();

    let raw_paths = [
        "/assets/../../SOUL.md",
        "/assets/../../../memory/SOUL.md",
        "/assets/%2e%2e/%2e%2e/SOUL.md",
        "/assets/%2e%2e%2f%2e%2e%2fSOUL.md",
        "/assets/..%5c..%5cSOUL.md",
        "/assets/a%00.js",
        "/assets/C:/Windows/win.ini",
        "/assets//app-abc123.js",
        "/%2e%2e/SOUL.md",
        "/SOUL.md",
    ];
    for path in raw_paths {
        let resp = send_raw_http(
            addr,
            &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
        )
        .await;
        let status_line = resp.lines().next().unwrap_or("");
        assert!(
            status_line.contains(" 403 ") || status_line.contains(" 404 ") || status_line.contains(" 400 "),
            "{path} -> {status_line}"
        );
        assert!(!resp.contains("TOP_SECRET_SOUL"), "{path} leaked SOUL.md");
    }

    if linked {
        let resp = send_raw_http(
            addr,
            &format!(
                "GET /assets/escape/leak.js HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        let status_line = resp.lines().next().unwrap_or("");
        assert!(
            status_line.contains(" 403 ") || status_line.contains(" 404 "),
            "symlink escape -> {status_line}"
        );
        assert!(!resp.contains("LEAKED_OUTSIDE"), "symlink escape leaked file");
    } else {
        eprintln!("symlink creation unavailable on this host; skipped symlink-escape assertion");
    }

    // Library-level confinement check (covers `..`, symlinks, and valid files directly).
    let dist_dir = temp.path().join("agent").join("web").join("dist");
    assert!(rusty_ai_web::static_files::resolve_confined(&dist_dir, "assets/app-abc123.js").is_ok());
    assert!(rusty_ai_web::static_files::resolve_confined(&dist_dir, "../SOUL.md").is_err());
    assert!(rusty_ai_web::static_files::resolve_confined(&dist_dir, "assets/../../SOUL.md").is_err());

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn falls_back_to_builtin_status_page_when_dist_is_absent() {
    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    let cfg_missing_dir = {
        let mut cfg = make_test_config(&temp, "http://127.0.0.1:1");
        cfg.web_dir = Some(temp.path().join("agent").join("web").join("dist"));
        cfg
    };
    let server = WebServer::start(cfg_missing_dir).await.unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();

    let idx = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(idx.status(), StatusCode::OK);
    assert_eq!(idx.headers().get(header::CACHE_CONTROL).unwrap(), "no-store");
    assert_security_headers(&idx);
    let html = idx.text().await.unwrap();
    assert!(html.contains("pnpm --dir web install"));
    assert!(html.contains("pnpm --dir web build"));
    assert!(!html.to_ascii_lowercase().contains("<script"));

    // Assets 404 gracefully (JSON error), API keeps working.
    let asset = client
        .get(format!("{base}/assets/app.js"))
        .send()
        .await
        .unwrap();
    assert_eq!(asset.status(), StatusCode::NOT_FOUND);
    assert_eq!(client.get(format!("{base}/api/health")).send().await.unwrap().status(), StatusCode::OK);
    server.shutdown().await.unwrap();

    // A dist directory without index.html also falls back.
    let temp2 = TempDir::new().unwrap();
    init_memory_git_repo(&temp2.path().join("memory"));
    let empty_dist = temp2.path().join("empty-dist");
    fs::create_dir_all(empty_dist.join("assets")).unwrap();
    let mut cfg = make_test_config(&temp2, "http://127.0.0.1:1");
    cfg.web_dir = Some(empty_dist);
    let server = WebServer::start(cfg).await.unwrap();
    let html = client
        .get(format!("http://{}/", server.local_addr))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(html.contains("pnpm --dir web build"));
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn explore_guard_stays_held_inside_spawn_blocking_after_client_disconnect() {
    // Mock proxy whose chat endpoint stalls until released, so the explore blocking task is
    // still running after the HTTP client has disconnected.
    #[derive(Clone)]
    struct StallState {
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }
    async fn stall_chat(State(st): State<StallState>, Json(_b): Json<Value>) -> Response {
        st.entered.notify_one();
        st.release.notified().await;
        (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": "released" }))).into_response()
    }
    let stall = StallState {
        entered: Arc::new(tokio::sync::Notify::new()),
        release: Arc::new(tokio::sync::Notify::new()),
    };
    let mock = Router::new()
        .route("/v1/chat/completions", post(stall_chat))
        .with_state(stall.clone());
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(mock_listener, mock).await;
    });

    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));
    // Live (non-dry-run) explore refuses to write on main/master.
    let co = Command::new("git")
        .arg("-C")
        .arg(temp.path().join("memory"))
        .args(["checkout", "-b", "feat/explore-guard-test"])
        .output()
        .unwrap();
    assert!(co.status.success(), "git checkout failed");
    let cfg = make_test_config(&temp, &format!("http://{mock_addr}"));
    let server = WebServer::start(cfg).await.unwrap();
    let base = format!("http://{}", server.local_addr);
    let client = http_client();

    // Fire a real (non-dry-run) explore and abandon the HTTP request as soon as the blocking
    // work has reached the upstream model call.
    let first = {
        let client = client.clone();
        let url = format!("{base}/api/explore");
        tokio::spawn(async move {
            client
                .post(url)
                .json(&json!({ "no_web": true, "topic": "Rust ownership model" }))
                .timeout(std::time::Duration::from_secs(60))
                .send()
                .await
        })
    };
    let mut first = first;
    tokio::select! {
        _ = stall.entered.notified() => {}
        early = &mut first => {
            let resp = early.unwrap().unwrap();
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            panic!("explore finished before reaching the stalled upstream model call: {status} {body}");
        }
        _ = tokio::time::sleep(std::time::Duration::from_secs(20)) => {
            panic!("explore never reached the stalled upstream model call");
        }
    }
    first.abort(); // client disconnects mid-request
    let _ = first.await;
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;

    // The guard is owned by the blocking task, so both triggers still see the slot as busy.
    let busy_explore = client
        .post(format!("{base}/api/explore"))
        .json(&json!({ "dry_run": true, "no_web": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(busy_explore.status(), StatusCode::CONFLICT);
    let busy_hb = client
        .post(format!("{base}/api/heartbeat"))
        .json(&json!({ "dry_run": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(busy_hb.status(), StatusCode::CONFLICT);

    // Release the stalled model call; the guard frees once the blocking work completes.
    stall.release.notify_waiters();
    stall.release.notify_one();
    let mut freed = false;
    for _ in 0..100 {
        let resp = client
            .post(format!("{base}/api/explore"))
            .json(&json!({ "dry_run": true, "no_web": true }))
            .send()
            .await
            .unwrap();
        if resp.status() != StatusCode::CONFLICT {
            freed = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert!(freed, "guard was never released after blocking work finished");
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn chat_long_session_compaction_bounds_tokens() {
    use rusty_ai_core::budget::estimate_tokens_fallback;

    type RecordedStreamCall = (Option<String>, Option<String>, Value);

    #[derive(Clone)]
    struct ReplayState {
        stream_calls: Arc<Mutex<Vec<RecordedStreamCall>>>,
        distill_calls: Arc<Mutex<usize>>,
        distill_mode: Arc<Mutex<&'static str>>,
    }

    async fn mock_replay_chat(
        State(st): State<ReplayState>,
        headers: axum::http::HeaderMap,
        Json(body): Json<Value>,
    ) -> Response {
        let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        if !is_stream {
            let mode = {
                let mut cnt = st.distill_calls.lock().unwrap();
                *cnt += 1;
                *st.distill_mode.lock().unwrap()
            };
            return match mode {
                "bad_json" => (
                    StatusCode::OK,
                    Json(json!({
                        "choices": [{ "message": { "content": "{not valid json" } }]
                    })),
                )
                    .into_response(),
                "http_500" => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": "worker busy" })),
                )
                    .into_response(),
                _ => (
                    StatusCode::OK,
                    Json(json!({
                        "choices": [{
                            "message": {
                                "content": r#"{"summary":"Distilled chat turns cleanly.","facts":["fact-alpha"],"constraints":[]}"#
                            }
                        }]
                    })),
                )
                    .into_response(),
            };
        }

        let run_hdr = headers
            .get("x-rusty-ai-loop-run-id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let step_hdr = headers
            .get("x-rusty-ai-step-index")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let turn_no = {
            let mut calls = st.stream_calls.lock().unwrap();
            calls.push((run_hdr, step_hdr, body));
            calls.len()
        };

        let chunks = vec![
            Ok::<Bytes, Infallible>(Bytes::from(format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"Reply {turn_no}\"}}}}]}}\n\n"
            ))),
            Ok(Bytes::from(format!(
                "data: {{\"choices\":[{{\"finish_reason\":\"stop\",\"delta\":{{}}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":8}},\"timings\":{{\"cache_n\":600}}}}\n\n",
                1200 + (turn_no.min(6) * 50)
            ))),
            Ok(Bytes::from("data: [DONE]\n\n")),
        ];
        let mut resp = Response::new(Body::from_stream(tokio_stream::iter(chunks)));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        resp.headers_mut().insert(
            "x-rusty-ai-trace-id",
            HeaderValue::from_str(&format!("trace-t{turn_no}")).unwrap(),
        );
        resp
    }

    let temp = TempDir::new().unwrap();
    init_memory_git_repo(&temp.path().join("memory"));

    let st = ReplayState {
        stream_calls: Arc::new(Mutex::new(Vec::new())),
        distill_calls: Arc::new(Mutex::new(0)),
        distill_mode: Arc::new(Mutex::new("ok")),
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new()
        .route("/v1/chat/completions", post(mock_replay_chat))
        .with_state(st.clone());
    let upstream_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let server = WebServer::start(make_test_config(&temp, &format!("http://{addr}")))
        .await
        .unwrap();
    let base = format!("http://{}/api", server.local_addr);
    let client = reqwest::Client::new();

    // Negative case: invalid session_id (CRLF / >128 bytes) -> 400 Bad Request.
    for bad_sid in ["bad\r\nsid".to_owned(), "s".repeat(129)] {
        let bad = client
            .post(format!("{base}/chat"))
            .json(&json!({
                "session_id": bad_sid,
                "messages": [{ "role": "user", "content": "hi" }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    }

    // Replay a 24-turn cumulative conversation with a locked constraint on turn 1.
    // Exercise ok -> bad_json -> http_500 Worker distiller modes across compaction boundaries.
    let session_id = "sess-ac5-24";
    let constraint_text = "Constraint: Always answer using numbered Rust facts.";
    let mut history: Vec<Value> = Vec::new();
    for turn in 1..=24 {
        let mode = match turn {
            12 => "bad_json",
            18 => "http_500",
            _ => "ok",
        };
        *st.distill_mode.lock().unwrap() = mode;

        let user_text = if turn == 1 {
            format!("{constraint_text}\nUNIQUE_MARKER_TURN_01 initial question about memory layout.")
        } else {
            format!(
                "UNIQUE_MARKER_TURN_{turn:02} {}",
                "padding words describing local inference context budget ".repeat(18)
            )
        };
        history.push(json!({ "role": "user", "content": user_text }));

        let resp = client
            .post(format!("{base}/chat"))
            .json(&json!({
                "session_id": session_id,
                "messages": history
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "turn {turn} failed");
        let sse = resp.text().await.unwrap();
        assert!(sse.contains("event: done"), "turn {turn} missing done event");

        history.push(json!({ "role": "assistant", "content": format!("Reply {turn}") }));
    }

    // Verify upstream captured all 24 turns with identical static system prefix,
    // bounded tokens <= 12,288, loop headers attached, and turns 1..=18 raw messages absent on turn 24.
    let (turn24_serialized, turn24_msg_count) = {
        let calls = st.stream_calls.lock().unwrap();
        assert_eq!(calls.len(), 24);
        let baseline_sys = calls[0].2["messages"][0]["content"].as_str().unwrap();
        assert!(baseline_sys.contains("=== SOUL ==="));
        for (idx, (run_hdr, step_hdr, payload)) in calls.iter().enumerate() {
            assert_eq!(run_hdr.as_deref(), Some("chat-sess-ac5-24"));
            assert_eq!(step_hdr.as_deref(), Some(idx.to_string().as_str()));
            let sys = payload["messages"][0]["content"].as_str().unwrap();
            assert_eq!(sys, baseline_sys, "system prefix drifted on turn {}", idx + 1);
        }

        let msgs24 = calls[23].2["messages"].as_array().unwrap();
        let serialized = serde_json::to_string(msgs24).unwrap();
        // Raw turns 1..=18 must be dropped (only turns 19..=24 remain: <= 12 messages total,
        // instead of 48 raw messages).
        assert!(
            msgs24.len() <= 13,
            "expected compacted turn 24 message count <= 13, got {}",
            msgs24.len()
        );
        for old_turn in 1..=18 {
            let full_marker = format!(
                "UNIQUE_MARKER_TURN_{old_turn:02} padding words describing local inference context budget padding words describing local inference context budget padding words"
            );
            assert!(
                !serialized.contains(&full_marker),
                "compacted raw message from turn {old_turn} leaked into turn 24 payload"
            );
        }
        (serialized, msgs24.len())
    };
    let est_turn24_tokens = estimate_tokens_fallback(&turn24_serialized);
    assert!(
        est_turn24_tokens <= 12_288,
        "turn 24 estimated tokens {est_turn24_tokens} exceeded 12,288 (msgs={turn24_msg_count})"
    );
    assert!(turn24_serialized.contains("UNIQUE_MARKER_TURN_24"));
    assert!(turn24_serialized.contains(constraint_text));
    assert!(*st.distill_calls.lock().unwrap() >= 3);

    // Inspector API: GET /api/loops, GET /api/loops/:id, GET /api/loops/nonexistent -> 404.
    let list_json: Value = client
        .get(format!("{base}/loops?session_id={session_id}&limit=10"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let runs = list_json["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0]["run_id"], "chat-sess-ac5-24");
    assert_eq!(runs[0]["status"], "waiting_user");

    let detail: Value = client
        .get(format!("{base}/loops/chat-sess-ac5-24"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let wm: Value = serde_json::from_str(detail["run"]["working_memory_json"].as_str().unwrap()).unwrap();
    assert!(wm["compacted_through_turn"].as_u64().unwrap() >= 18);
    assert!(
        wm["locked_constraints"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().unwrap_or("").contains("numbered Rust facts")),
        "turn 1 locked constraint was lost: {wm}"
    );
    assert_eq!(detail["steps"].as_array().unwrap().len(), 24);

    let missing = client
        .get(format!("{base}/loops/nonexistent"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);

    server.shutdown().await.unwrap();
    upstream_task.abort();
}
