use axum::http::header;
use bytes::Bytes;
use rusty_ai_memory::EmbedderSelection;
use rusty_ai_web::{WebConfig, WebServer, CSP_POLICY};
use serde_json::{json, Value};
use std::fs;
use std::time::Duration;
use tempfile::TempDir;

fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("reqwest client")
}

fn make_config(temp: &TempDir, dist: std::path::PathBuf) -> WebConfig {
    let ws = temp.path().to_path_buf();
    let data_dir = ws.join("agent").join("data");
    fs::create_dir_all(&data_dir).unwrap();
    WebConfig {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        allow_remote_bind: false,
        proxy_base_url: "http://127.0.0.1:1".to_owned(),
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
        web_dir: Some(dist),
    }
}

struct TestServer {
    _temp: TempDir,
    server: WebServer,
    base: String,
    client: reqwest::Client,
}

impl TestServer {
    async fn start() -> Self {
        let temp = TempDir::new().unwrap();
        let dist = temp.path().join("dist");
        fs::create_dir_all(dist.join("avatar")).unwrap();
        fs::write(
            dist.join("index.html"),
            "<!doctype html><html><body>AMADEUS_CONSOLE</body></html>",
        )
        .unwrap();
        // A root-level model that traversal attempts must never reach.
        fs::write(dist.join("index.vrm"), b"ROOT-INDEX-VRM").unwrap();
        fs::write(
            dist.join("avatar").join("placeholder.vrm"),
            b"VRM-PLACEHOLDER-BYTES",
        )
        .unwrap();
        fs::write(dist.join("avatar").join("clip.vrma"), b"VRMA-CLIP-BYTES").unwrap();
        fs::write(dist.join("avatar").join("evil.txt"), b"not allowed").unwrap();
        // Sparse file just over the 16 MiB static cap.
        let big = fs::File::create(dist.join("avatar").join("big.vrm")).unwrap();
        big.set_len(16 * 1024 * 1024 + 1).unwrap();

        let cfg = make_config(&temp, dist);
        let server = WebServer::start(cfg).await.unwrap();
        let base = format!("http://{}", server.local_addr);
        let client = http_client();
        Self {
            _temp: temp,
            server,
            base,
            client,
        }
    }

    async fn shutdown(self) {
        self.server.shutdown().await.unwrap();
    }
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

#[tokio::test]
async fn ac7_security_headers_and_static_allowlist() {
    let ts = TestServer::start().await;

    // Exact pinned CSP policy (spec §8.2): blob: for media/img/connect only; strict script-src.
    assert_eq!(
        CSP_POLICY,
        "default-src 'self'; connect-src 'self' blob:; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self'"
    );
    assert!(CSP_POLICY.contains("script-src 'self'"));
    assert!(!CSP_POLICY.contains("script-src 'self' 'unsafe-inline'"));
    assert!(!CSP_POLICY.contains("unsafe-eval"));

    let idx = ts.client.get(format!("{}/", ts.base)).send().await.unwrap();
    assert_eq!(idx.status(), 200);
    assert_security_headers(&idx);
    assert_eq!(
        idx.headers().get(header::CONTENT_SECURITY_POLICY).unwrap(),
        CSP_POLICY
    );

    let caps_resp = ts
        .client
        .get(format!("{}/api/avatar/capabilities", ts.base))
        .send()
        .await
        .unwrap();
    assert_eq!(caps_resp.status(), 200);
    assert_security_headers(&caps_resp);
    assert_eq!(
        caps_resp.headers().get(header::CACHE_CONTROL).unwrap(),
        "no-store"
    );
    let caps: Value = caps_resp.json().await.unwrap();
    assert_eq!(caps, rusty_ai_avatar::catalog::capabilities());

    // `.vrm` and `.vrma` are served from the confined /avatar route with the glTF MIME type.
    let vrm = ts
        .client
        .get(format!("{}/avatar/placeholder.vrm", ts.base))
        .send()
        .await
        .unwrap();
    assert_eq!(vrm.status(), 200);
    assert_security_headers(&vrm);
    assert_eq!(
        vrm.headers().get(header::CONTENT_TYPE).unwrap(),
        "model/gltf-binary"
    );
    assert_eq!(
        vrm.headers().get(header::CACHE_CONTROL).unwrap(),
        "no-cache"
    );
    assert_eq!(
        vrm.bytes().await.unwrap(),
        Bytes::from_static(b"VRM-PLACEHOLDER-BYTES")
    );

    let vrma = ts
        .client
        .get(format!("{}/avatar/clip.vrma", ts.base))
        .send()
        .await
        .unwrap();
    assert_eq!(vrma.status(), 200);
    assert_eq!(
        vrma.headers().get(header::CONTENT_TYPE).unwrap(),
        "model/gltf-binary"
    );

    // Unknown extension on the avatar route is rejected (allowlist is .vrm/.vrma only).
    let evil_txt = ts
        .client
        .get(format!("{}/avatar/evil.txt", ts.base))
        .send()
        .await
        .unwrap();
    assert_eq!(evil_txt.status(), 404);

    // Traversal attempts never leak confined files.
    for path in [
        "/avatar/..%2findex.vrm",
        "/avatar/%2e%2e%2findex.vrm",
        "/avatar/..%2f..%2fetc%2fpasswd",
    ] {
        let resp = ts
            .client
            .get(format!("{}{path}", ts.base))
            .send()
            .await
            .unwrap();
        assert!(
            resp.status() == 403 || resp.status() == 404,
            "{path} unexpectedly returned {}",
            resp.status()
        );
        let body = resp.bytes().await.unwrap();
        assert_ne!(body, Bytes::from_static(b"ROOT-INDEX-VRM"));
    }

    // A model over the 16 MiB cap returns 413 file_too_large.
    let big = ts
        .client
        .get(format!("{}/avatar/big.vrm", ts.base))
        .send()
        .await
        .unwrap();
    assert_eq!(big.status(), 413);
    let body: Value = big.json().await.unwrap();
    assert_eq!(body["code"], "file_too_large");

    // Bad Host header is rejected on both avatar API and MCP routes.
    for path in ["/api/avatar/capabilities", "/mcp"] {
        let bad_host = ts
            .client
            .get(format!("{}{path}", ts.base))
            .header("host", "evil.example:8082")
            .send()
            .await
            .unwrap();
        assert_eq!(bad_host.status(), 403, "{path}");
        let body: Value = bad_host.json().await.unwrap();
        assert_eq!(body["code"], "invalid_host");
    }

    ts.shutdown().await;
}

#[tokio::test]
async fn ac3_routes_enforce_host_csrf_and_body_limits() {
    let ts = TestServer::start().await;
    let origin = ts.base.clone();

    // Cross-origin / cross-site ack is rejected before touching state.
    let ack = json!({
        "v": 1, "type": "avatar_ack", "seq": 1, "call_id": "call-1",
        "status": "applied", "reason": null, "applied_at_ms": 10
    });
    let bad_origin = ts
        .client
        .post(format!("{}/api/avatar/ack", ts.base))
        .header("origin", "http://evil.example")
        .json(&ack)
        .send()
        .await
        .unwrap();
    assert_eq!(bad_origin.status(), 403);
    let body: Value = bad_origin.json().await.unwrap();
    assert_eq!(body["code"], "csrf_rejected");

    let bad_sfs = ts
        .client
        .post(format!("{}/api/avatar/ack", ts.base))
        .header("sec-fetch-site", "cross-site")
        .json(&ack)
        .send()
        .await
        .unwrap();
    assert_eq!(bad_sfs.status(), 403);
    let body: Value = bad_sfs.json().await.unwrap();
    assert_eq!(body["code"], "csrf_rejected");

    // Same-origin valid ack -> 204.
    let ok = ts
        .client
        .post(format!("{}/api/avatar/ack", ts.base))
        .header("origin", &origin)
        .json(&ack)
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), 204);

    // Malformed / unknown-field / oversized acks with same-origin Origin.
    let malformed = ts
        .client
        .post(format!("{}/api/avatar/ack", ts.base))
        .header("origin", &origin)
        .header("content-type", "application/json")
        .body("{bad")
        .send()
        .await
        .unwrap();
    assert_eq!(malformed.status(), 400);
    let body: Value = malformed.json().await.unwrap();
    assert_eq!(body["code"], "invalid_ack");

    let mut extra = ack.clone();
    extra["extra"] = json!(true);
    let unknown_field = ts
        .client
        .post(format!("{}/api/avatar/ack", ts.base))
        .header("origin", &origin)
        .json(&extra)
        .send()
        .await
        .unwrap();
    assert_eq!(unknown_field.status(), 400);
    let body: Value = unknown_field.json().await.unwrap();
    assert_eq!(body["code"], "invalid_ack");

    for size in [4097usize, 300_000] {
        let oversized = ts
            .client
            .post(format!("{}/api/avatar/ack", ts.base))
            .header("origin", &origin)
            .header("content-type", "application/json")
            .body(vec![b' '; size])
            .send()
            .await
            .unwrap();
        assert_eq!(oversized.status(), 413, "ack size {size}");
        assert_eq!(
            oversized.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json",
            "ack size {size} must return JSON envelope"
        );
        let body: Value = oversized.json().await.unwrap();
        assert_eq!(body["code"], "body_too_large", "ack size {size}");
    }

    // Cross-origin POST /mcp is rejected by the same CSRF middleware.
    let mcp_bad_origin = ts
        .client
        .post(format!("{}/mcp", ts.base))
        .header("origin", "http://evil.example")
        .header("accept", "application/json, text/event-stream")
        .header("content-type", "application/json")
        .header("mcp-protocol-version", "2025-03-26")
        .body(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_bad_origin.status(), 403);

    // MCP Streamable HTTP is mounted behind the security headers, shares the host bus, and
    // drives the SSE stream.
    let mcp_tools = ts
        .client
        .post(format!("{}/mcp", ts.base))
        .header("accept", "application/json, text/event-stream")
        .header("content-type", "application/json")
        .header("mcp-protocol-version", "2025-03-26")
        .body(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_tools.status(), 200);
    assert_security_headers(&mcp_tools);
    let tools_body: Value = mcp_tools.json().await.unwrap();
    assert_eq!(tools_body["result"]["tools"].as_array().unwrap().len(), 5);

    // /mcp enforces the 256 KiB body cap before rmcp buffers (DefaultBodyLimit does not apply
    // to rmcp's own BodyExt::collect path).
    let over_mcp_cap = ts
        .client
        .post(format!("{}/mcp", ts.base))
        .header("accept", "application/json, text/event-stream")
        .header("content-type", "application/json")
        .header("mcp-protocol-version", "2025-03-26")
        .body(vec![b' '; 300_000])
        .send()
        .await
        .unwrap();
    assert_eq!(over_mcp_cap.status(), 413);
    assert_eq!(
        over_mcp_cap.headers().get(header::CONTENT_TYPE).unwrap(),
        "application/json"
    );
    let body: Value = over_mcp_cap.json().await.unwrap();
    assert_eq!(body["code"], "body_too_large");

    // A body under the cap still reaches rmcp (padded JSON whitespace is valid JSON).
    let mut padded = String::from(r#"{"jsonrpc":"2.0","id":9,"method":"tools/list"}"#);
    padded.push_str(&" ".repeat(100_000));
    let under_cap = ts
        .client
        .post(format!("{}/mcp", ts.base))
        .header("accept", "application/json, text/event-stream")
        .header("content-type", "application/json")
        .header("mcp-protocol-version", "2025-03-26")
        .body(padded)
        .send()
        .await
        .unwrap();
    assert_eq!(under_cap.status(), 200);
    let body: Value = under_cap.json().await.unwrap();
    assert_eq!(body["result"]["tools"].as_array().unwrap().len(), 5);

    let mcp_call = ts
        .client
        .post(format!("{}/mcp", ts.base))
        .header("accept", "application/json, text/event-stream")
        .header("content-type", "application/json")
        .header("mcp-protocol-version", "2025-03-26")
        .body(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"express_emotion","arguments":{"emotion":"happy"}}}"#,
        )
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_call.status(), 200);
    let call_body: Value = mcp_call.json().await.unwrap();
    assert_eq!(call_body["result"]["isError"], false);
    let call_text = call_body["result"]["content"][0]["text"].as_str().unwrap();
    let call_json: Value = serde_json::from_str(call_text).unwrap();
    assert_eq!(call_json["accepted"], true);
    assert_eq!(call_json["delivered"]["bus_seq"], 1);

    // SSE stream on the same web server emits the snapshot reflecting that MCP call.
    let mut sse = ts
        .client
        .get(format!("{}/api/avatar/events", ts.base))
        .send()
        .await
        .unwrap();
    assert_eq!(sse.status(), 200);
    assert_security_headers(&sse);
    assert_eq!(
        sse.headers().get(header::CONTENT_TYPE).unwrap(),
        "text/event-stream"
    );
    assert_eq!(
        sse.headers().get(header::CACHE_CONTROL).unwrap(),
        "no-cache"
    );
    let mut buf = String::new();
    let first = tokio::time::timeout(Duration::from_secs(3), async {
        while !buf.contains("\n\n") {
            let chunk = sse.chunk().await.unwrap().expect("SSE chunk");
            buf.push_str(&String::from_utf8_lossy(&chunk));
        }
        buf.clone()
    })
    .await
    .expect("timed out waiting for SSE snapshot");
    assert!(first.contains("event: avatar_snapshot"), "{first}");
    assert!(first.contains("\"last_seq\":1"), "{first}");
    assert!(first.contains("\"emotion\":\"happy\""), "{first}");
    assert!(first.contains("\"subscribers\":1"), "{first}");
    assert!(
        !first.contains("\nid:"),
        "snapshot must not carry id: {first}"
    );
    drop(sse);

    ts.shutdown().await;
}

#[tokio::test]
async fn ac3_rejects_cross_origin_and_bad_ack() {
    let ts = TestServer::start().await;
    let origin = ts.base.clone();

    // Cross-origin rejected with ApiError shape and no state mutation.
    let resp = ts
        .client
        .post(format!("{}/api/avatar/ack", ts.base))
        .header("origin", "http://evil.example")
        .json(&json!({"v":1,"type":"avatar_ack","seq":1,"call_id":"call-1","status":"applied","applied_at_ms":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["code"], "csrf_rejected");

    // Bad ack with same-origin rejected as invalid_ack.
    let resp = ts
        .client
        .post(format!("{}/api/avatar/ack", ts.base))
        .header("origin", &origin)
        .json(&json!({"v":1,"type":"avatar_ack","seq":0,"call_id":"call-1","status":"applied","applied_at_ms":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["code"], "invalid_ack");

    ts.shutdown().await;
}
