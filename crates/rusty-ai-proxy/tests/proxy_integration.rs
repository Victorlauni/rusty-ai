use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use rusty_ai_db::{ListTracesFilter, StateDb};
use rusty_ai_proxy::{ProxyConfig, ProxyError, ProxyServer};
use serde_json::{json, Value};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use tempfile::TempDir;
use tokio::net::TcpListener;

#[derive(Clone)]
struct MockState {
    secret_echo: String,
    oversized_body: String,
}

async fn mock_health() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

async fn mock_models() -> impl IntoResponse {
    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": [{ "id": "mock-qwen" }]
        })),
    )
}

async fn mock_chat(State(state): State<MockState>, Json(payload): Json<Value>) -> Response {
    let stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let user_msg = payload["messages"][0]["content"]
        .as_str()
        .unwrap_or("");

    if stream {
        let chunks = if user_msg.contains("THINK_STREAM") {
            vec![
                Ok::<Bytes, std::io::Error>(Bytes::from(
                    "data: {\"id\":\"cmpl-t\",\"model\":\"mock-qwen\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Step 1. \"}}]}\n\n",
                )),
                Ok(Bytes::from(
                    "data: {\"id\":\"cmpl-t\",\"model\":\"mock-qwen\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Step 2.\"}}]}\n\n",
                )),
                Ok(Bytes::from(
                    "data: {\"id\":\"cmpl-t\",\"model\":\"mock-qwen\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Final answer.\"}}]}\n\n",
                )),
                Ok(Bytes::from("data: [DONE]\n\n")),
            ]
        } else if user_msg.contains("KV_STREAM") {
            vec![
                Ok::<Bytes, std::io::Error>(Bytes::from(
                    "data: {\"id\":\"cmpl-kv\",\"model\":\"mock-qwen\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Cached \"}}]}\n\n",
                )),
                Ok(Bytes::from(
                    "data: {\"id\":\"cmpl-kv\",\"model\":\"mock-qwen\",\"choices\":[],\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":6},\"timings\":{\"cache_n\":225,\"prompt_ms\":18.6,\"predicted_ms\":74.2}}\n\n",
                )),
                Ok(Bytes::from("data: [DONE]\n\n")),
            ]
        } else {
            vec![
                Ok::<Bytes, std::io::Error>(Bytes::from(
                    "data: {\"id\":\"cmpl-1\",\"model\":\"mock-qwen\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello \"}}]}\n\n",
                )),
                Ok(Bytes::from(
                    "data: {\"id\":\"cmpl-1\",\"model\":\"mock-qwen\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"stream!\"}}]}\n\n",
                )),
                Ok(Bytes::from(
                    "data: {\"id\":\"cmpl-1\",\"model\":\"mock-qwen\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc_1\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\\\"hi\\\"}\"}}]}}],\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":9}}\n\n",
                )),
                Ok(Bytes::from("data: [DONE]\n\n")),
            ]
        };
        let body = Body::from_stream(tokio_stream::iter(chunks));
        let mut resp = Response::new(body);
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        return resp;
    }

    if user_msg.contains("THINK_ONLY") {
        let reasoning = format!("Analyzing with secret {}", state.secret_echo);
        return (
            StatusCode::OK,
            Json(json!({
                "id": "chatcmpl-think",
                "model": "mock-qwen",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": reasoning
                    },
                    "finish_reason": "length"
                }],
                "usage": { "prompt_tokens": 9, "completion_tokens": 16 }
            })),
        )
            .into_response();
    }

    let content = if user_msg.contains("MAKE_HUGE") {
        state.oversized_body.clone()
    } else if user_msg.contains("ECHO_SECRET") {
        format!("Leaked: {}", state.secret_echo)
    } else {
        "pong from mock".to_owned()
    };

    if user_msg.contains("KV_USAGE") {
        return (
            StatusCode::OK,
            Json(json!({
                "id": "chatcmpl-kv-usage",
                "model": "mock-qwen",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "kv usage reply" },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 20,
                    "prompt_tokens_details": { "cached_tokens": 410 }
                },
                "timings": { "cache_n": 390, "prompt_ms": 11.4, "predicted_ms": 95.8 }
            })),
        )
            .into_response();
    }

    if user_msg.contains("KV_TIMINGS") {
        return (
            StatusCode::OK,
            Json(json!({
                "id": "chatcmpl-kv-timings",
                "model": "mock-qwen",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "kv timings reply" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 400, "completion_tokens": 12 },
                "timings": { "cache_n": 300, "prompt_ms": 22.9, "predicted_ms": 60.1 }
            })),
        )
            .into_response();
    }

    (
        StatusCode::OK,
        Json(json!({
            "id": "chatcmpl-1",
            "model": "mock-qwen",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": content },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 11, "completion_tokens": 7 }
        })),
    )
        .into_response()
}

async fn spawn_mock_upstream(secret_echo: String) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = MockState {
        secret_echo,
        oversized_body: "X".repeat(8192),
    };
    let app = Router::new()
        .route("/health", get(mock_health))
        .route("/v1/models", get(mock_models))
        .route("/v1/chat/completions", post(mock_chat))
        .with_state(state);
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

#[tokio::test]
async fn rejects_non_loopback_bind_address() {
    let temp = TempDir::new().unwrap();
    let cfg = ProxyConfig::new(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8081),
        "http://127.0.0.1:8080".to_owned(),
        temp.path().join("state.db"),
    );
    let err = ProxyServer::bind(cfg).await.err().expect("must fail");
    assert!(matches!(err, ProxyError::NonLoopbackBind(_)));
}

#[tokio::test]
async fn forwards_non_streaming_streaming_redacts_truncates_and_drains() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("state.db");

    // Dynamically construct fake secrets so pre-commit hook never sees raw token literals.
    let fake_req_secret = ["sk", "-", "ant", "-", "reqABCDEFGHIJKLMNOPQRSTUVWXYZ"].concat();
    let fake_resp_secret = ["hf", "_", "respabcdefghijklmnopqrstuvwxyz1234"].concat();
    let shutdown_token = "tok-test-shutdown-123".to_owned();

    let (upstream_url, mock_handle) = spawn_mock_upstream(fake_resp_secret.clone()).await;

    let mut cfg = ProxyConfig::new(
        "127.0.0.1:0".parse().unwrap(),
        upstream_url,
        db_path.clone(),
    );
    cfg.capture_limit_bytes = 512;
    cfg.shutdown_token = Some(shutdown_token.clone());
    cfg.vram_sampler = Some(Arc::new(|| Some(9400)));

    let server = ProxyServer::bind(cfg).await.unwrap();
    let proxy_addr = server.local_addr();
    let base = format!("http://{proxy_addr}");
    let proxy_task = tokio::spawn(async move { server.run_until_shutdown().await });

    let client = reqwest::Client::new();

    // 1. /health and /v1/models
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["upstream"]["status_code"], 200);

    let models: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"][0]["id"], "mock-qwen");

    // 2. Non-streaming JSON forwarding + X-Rusty-AI-Trace-Id
    let r1 = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-qwen",
            "messages": [{ "role": "user", "content": "ping" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let tid1 = r1
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let b1: Value = r1.json().await.unwrap();
    assert_eq!(b1["choices"][0]["message"]["content"], "pong from mock");

    // 3. SSE streaming forwarding + assembled output + tool call + TTFT
    let r2 = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-qwen",
            "stream": true,
            "messages": [{ "role": "user", "content": "stream me" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let tid2 = r2
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let sse_text = r2.text().await.unwrap();
    assert!(sse_text.contains("Hello "));
    assert!(sse_text.contains("stream!"));
    assert!(sse_text.contains("[DONE]"));

    // 4. Secret redaction in request and response
    let r3 = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-qwen",
            "messages": [{ "role": "user", "content": format!("ECHO_SECRET {fake_req_secret}") }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    let tid3 = r3
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let _ = r3.text().await.unwrap();

    // 5. Oversized payload truncation (caller still receives full body)
    let r4 = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-qwen",
            "messages": [{ "role": "user", "content": "MAKE_HUGE" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r4.status(), StatusCode::OK);
    let tid4 = r4
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let b4: Value = r4.json().await.unwrap();
    assert_eq!(b4["choices"][0]["message"]["content"].as_str().unwrap().len(), 8192);

    // 6. Authenticated /_internal/shutdown (reject missing/wrong token)
    let bad_stop = client
        .post(format!("{base}/_internal/shutdown"))
        .header("Authorization", "Bearer wrong-token")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_stop.status(), StatusCode::UNAUTHORIZED);

    let ok_stop = client
        .post(format!("{base}/_internal/shutdown"))
        .header("Authorization", format!("Bearer {shutdown_token}"))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_stop.status(), StatusCode::OK);

    let stats = proxy_task.await.unwrap().unwrap();
    assert_eq!(stats.written, 4);
    assert_eq!(stats.failed, 0);
    mock_handle.abort();

    // Verify persisted SQLite rows.
    let db = StateDb::open(&db_path).unwrap();
    let traces = db
        .list_traces(ListTracesFilter {
            limit: 10,
            tag: None,
        })
        .unwrap();
    assert_eq!(traces.len(), 4);

    let find = |sid: &str| {
        traces
            .iter()
            .find(|t| t.trace.session_id.as_deref() == Some(sid))
            .unwrap()
    };

    let t1 = &find(&tid1).trace;
    assert_eq!(t1.status, "ok");
    assert_eq!(t1.response_text.as_deref(), Some("pong from mock"));
    assert_eq!(t1.prompt_tokens, Some(11));
    assert_eq!(t1.completion_tokens, Some(7));
    assert_eq!(t1.free_vram_mib, Some(9400));
    assert!(!t1.truncated);

    let t2 = &find(&tid2).trace;
    assert_eq!(t2.status, "ok");
    assert_eq!(t2.response_text.as_deref(), Some("Hello stream!"));
    assert!(t2.ttft_ms.is_some());
    assert_eq!(t2.prompt_tokens, Some(14));
    assert_eq!(t2.completion_tokens, Some(9));
    assert!(t2.tool_calls_json.as_deref().unwrap().contains("lookup"));

    let t3 = &find(&tid3).trace;
    assert!(!t3.request_json.as_deref().unwrap().contains(&fake_req_secret));
    assert!(t3
        .request_json
        .as_deref()
        .unwrap()
        .contains("[REDACTED:anthropic_api_key]"));
    assert!(!t3.response_text.as_deref().unwrap().contains(&fake_resp_secret));
    assert!(t3
        .response_text
        .as_deref()
        .unwrap()
        .contains("[REDACTED:huggingface_token]"));

    let t4 = &find(&tid4).trace;
    assert!(t4.truncated);
    assert!(t4.response_text.as_deref().unwrap().len() <= 512);
}

#[tokio::test]
async fn captures_reasoning_content_non_streaming_and_sse_with_redaction() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("state.db");
    let fake_resp_secret = ["hf", "_", "thinksecretabcdefghijklmnop1234"].concat();
    let shutdown_token = "tok-think-shutdown-456".to_owned();

    let (upstream_url, mock_handle) = spawn_mock_upstream(fake_resp_secret.clone()).await;
    let mut cfg = ProxyConfig::new(
        "127.0.0.1:0".parse().unwrap(),
        upstream_url,
        db_path.clone(),
    );
    cfg.shutdown_token = Some(shutdown_token.clone());

    let server = ProxyServer::bind(cfg).await.unwrap();
    let base = format!("http://{}", server.local_addr());
    let proxy_task = tokio::spawn(async move { server.run_until_shutdown().await });
    let client = reqwest::Client::new();

    let r1 = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-qwen",
            "messages": [{ "role": "user", "content": "THINK_ONLY" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let tid1 = r1
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let _ = r1.text().await.unwrap();

    let r2 = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-qwen",
            "stream": true,
            "messages": [{ "role": "user", "content": "THINK_STREAM" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let tid2 = r2
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let _ = r2.text().await.unwrap();

    let stop = client
        .post(format!("{base}/_internal/shutdown"))
        .header("Authorization", format!("Bearer {shutdown_token}"))
        .send()
        .await
        .unwrap();
    assert_eq!(stop.status(), StatusCode::OK);

    let stats = proxy_task.await.unwrap().unwrap();
    assert_eq!(stats.written, 2);
    assert_eq!(stats.failed, 0);
    mock_handle.abort();

    let db = StateDb::open(&db_path).unwrap();
    let traces = db
        .list_traces(ListTracesFilter {
            limit: 10,
            tag: None,
        })
        .unwrap();
    let find = |sid: &str| {
        traces
            .iter()
            .find(|t| t.trace.session_id.as_deref() == Some(sid))
            .unwrap()
    };

    let t1 = &find(&tid1).trace;
    let r1_text = t1.response_text.as_deref().unwrap();
    assert!(!r1_text.contains(&fake_resp_secret));
    assert_eq!(
        r1_text,
        "<think>Analyzing with secret [REDACTED:huggingface_token]</think>"
    );

    let t2 = &find(&tid2).trace;
    assert!(t2.ttft_ms.is_some());
    assert_eq!(
        t2.response_text.as_deref(),
        Some("<think>Step 1. Step 2.</think>\nFinal answer.")
    );
}

#[tokio::test]
async fn redacts_multiline_pem_blocks_and_boundary_secrets_in_traces() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("state.db");
    let rsa_begin = ["-----BEGIN ", "RSA ", "PRIVATE KEY-----"].concat();
    let rsa_end = ["-----END ", "RSA ", "PRIVATE KEY-----"].concat();
    let enc_begin = ["-----BEGIN ", "ENCRYPTED ", "PRIVATE KEY-----"].concat();
    let enc_end = ["-----END ", "ENCRYPTED ", "PRIVATE KEY-----"].concat();
    let b64_line = "MIIEowIBAAKCAQEAsecretPEMbodyLine123456";
    let pem_resp = format!("{enc_begin}\n{b64_line}\n{enc_end}");
    let shutdown_token = "tok-pem-shutdown-789".to_owned();

    let (upstream_url, mock_handle) = spawn_mock_upstream(pem_resp).await;
    let mut cfg = ProxyConfig::new(
        "127.0.0.1:0".parse().unwrap(),
        upstream_url,
        db_path.clone(),
    );
    cfg.capture_limit_bytes = 128;
    cfg.shutdown_token = Some(shutdown_token.clone());

    let server = ProxyServer::bind(cfg).await.unwrap();
    let base = format!("http://{}", server.local_addr());
    let proxy_task = tokio::spawn(async move { server.run_until_shutdown().await });
    let client = reqwest::Client::new();

    let req_pem = format!("{rsa_begin}\n{b64_line}\n{rsa_end}");
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-qwen",
            "messages": [{ "role": "user", "content": format!("ECHO_SECRET {req_pem}") }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let tid = resp
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let _ = resp.text().await.unwrap();

    let stop = client
        .post(format!("{base}/_internal/shutdown"))
        .header("Authorization", format!("Bearer {shutdown_token}"))
        .send()
        .await
        .unwrap();
    assert_eq!(stop.status(), StatusCode::OK);
    let _ = proxy_task.await.unwrap().unwrap();
    mock_handle.abort();

    let db = StateDb::open(&db_path).unwrap();
    let trace_id = db.resolve_trace_id(&tid).unwrap();
    let detail = db.get_trace(trace_id).unwrap();
    let req_saved = detail.trace.request_json.unwrap();
    let resp_saved = detail.trace.response_text.unwrap();
    assert!(!req_saved.contains(b64_line), "PEM body leaked in request: {req_saved}");
    assert!(!resp_saved.contains(b64_line), "PEM body leaked in response: {resp_saved}");
    assert!(req_saved.contains("[REDACTED:private_key_block]"));
    assert!(resp_saved.contains("[REDACTED:private_key_block]"));
}

#[tokio::test]
async fn captures_kv_timings_and_loop_linkage_headers_with_safe_fallback() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("state.db");
    let shutdown_token = "tok-kv-shutdown-123".to_owned();

    let (upstream_url, mock_handle) = spawn_mock_upstream("unused".to_owned()).await;
    let mut cfg = ProxyConfig::new(
        "127.0.0.1:0".parse().unwrap(),
        upstream_url,
        db_path.clone(),
    );
    cfg.shutdown_token = Some(shutdown_token.clone());

    let server = ProxyServer::bind(cfg).await.unwrap();
    let base = format!("http://{}", server.local_addr());
    let proxy_task = tokio::spawn(async move { server.run_until_shutdown().await });
    let client = reqwest::Client::new();

    // 1. Non-streaming with usage.prompt_tokens_details.cached_tokens + valid loop headers.
    let r1 = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-rusty-ai-loop-run-id", "run-kv-001")
        .header("x-rusty-ai-step-index", "3")
        .json(&json!({
            "model": "mock-qwen",
            "messages": [{ "role": "user", "content": "KV_USAGE" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let tid1 = r1
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let _ = r1.text().await.unwrap();

    // 2. Non-streaming with timings.cache_n fallback + malformed/negative headers (must succeed & store None).
    let r2 = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-rusty-ai-loop-run-id", "bad run id with spaces")
        .header("x-rusty-ai-step-index", "-2")
        .json(&json!({
            "model": "mock-qwen",
            "messages": [{ "role": "user", "content": "KV_TIMINGS" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let tid2 = r2
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let _ = r2.text().await.unwrap();

    // 3. Streaming SSE with timings chunk (no choices) + valid loop headers.
    let r3 = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-rusty-ai-loop-run-id", "run-kv-002")
        .header("x-rusty-ai-step-index", "0")
        .json(&json!({
            "model": "mock-qwen",
            "stream": true,
            "messages": [{ "role": "user", "content": "KV_STREAM" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    let tid3 = r3
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let _ = r3.text().await.unwrap();

    // 4. Non-streaming without timings + oversized run_id (>128) (must succeed & store None).
    let r4 = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-rusty-ai-loop-run-id", "x".repeat(129))
        .header("x-rusty-ai-step-index", "abc")
        .json(&json!({
            "model": "mock-qwen",
            "messages": [{ "role": "user", "content": "plain" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r4.status(), StatusCode::OK);
    let tid4 = r4
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let _ = r4.text().await.unwrap();

    let stop = client
        .post(format!("{base}/_internal/shutdown"))
        .header("Authorization", format!("Bearer {shutdown_token}"))
        .send()
        .await
        .unwrap();
    assert_eq!(stop.status(), StatusCode::OK);
    let stats = proxy_task.await.unwrap().unwrap();
    assert_eq!(stats.written, 4);
    assert_eq!(stats.failed, 0);
    mock_handle.abort();

    let db = StateDb::open(&db_path).unwrap();
    let get = |sid: &str| {
        let id = db.resolve_trace_id(sid).unwrap();
        db.get_trace(id).unwrap().trace
    };

    let t1 = get(&tid1);
    assert_eq!(t1.loop_run_id.as_deref(), Some("run-kv-001"));
    assert_eq!(t1.step_index, Some(3));
    assert_eq!(t1.cached_tokens, Some(410));
    assert_eq!(t1.prompt_ms, Some(11));
    assert_eq!(t1.predicted_ms, Some(96));

    let t2 = get(&tid2);
    assert_eq!(t2.loop_run_id, None);
    assert_eq!(t2.step_index, None);
    assert_eq!(t2.cached_tokens, Some(300));
    assert_eq!(t2.prompt_ms, Some(23));
    assert_eq!(t2.predicted_ms, Some(60));

    let t3 = get(&tid3);
    assert_eq!(t3.loop_run_id.as_deref(), Some("run-kv-002"));
    assert_eq!(t3.step_index, Some(0));
    assert_eq!(t3.cached_tokens, Some(225));
    assert_eq!(t3.prompt_ms, Some(19));
    assert_eq!(t3.predicted_ms, Some(74));

    let t4 = get(&tid4);
    assert_eq!(t4.loop_run_id, None);
    assert_eq!(t4.step_index, None);
    assert_eq!(t4.cached_tokens, None);
    assert_eq!(t4.prompt_ms, None);
    assert_eq!(t4.predicted_ms, None);
}

#[tokio::test]
async fn supports_custom_health_path_and_model_override_for_streaming_and_non_streaming() {
    use std::sync::Mutex;

    #[derive(Clone, Default)]
    struct SeenModels(Arc<Mutex<Vec<String>>>);

    async fn custom_health() -> impl IntoResponse {
        (StatusCode::OK, Json(json!({ "status": "strata-ready" })))
    }

    async fn echo_chat(State(seen): State<SeenModels>, Json(payload): Json<Value>) -> Response {
        let model = payload["model"].as_str().unwrap_or("").to_owned();
        seen.0.lock().unwrap().push(model.clone());
        let stream = payload.get("stream").and_then(Value::as_bool).unwrap_or(false);
        if stream {
            let chunk = format!(
                "data: {{\"id\":\"s1\",\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"streamed\"}}}}]}}\n\n"
            );
            let chunks = vec![
                Ok::<Bytes, std::io::Error>(Bytes::from(chunk)),
                Ok(Bytes::from("data: [DONE]\n\n")),
            ];
            let mut resp = Response::new(Body::from_stream(tokio_stream::iter(chunks)));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            resp
        } else {
            (
                StatusCode::OK,
                Json(json!({
                    "id": "c1",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "ok" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 5, "completion_tokens": 2 }
                })),
            )
                .into_response()
        }
    }

    let seen = SeenModels::default();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = listener.local_addr().unwrap();
    let up_app = Router::new()
        .route("/v1/ready", get(custom_health))
        .route("/v1/chat/completions", post(echo_chat))
        .with_state(seen.clone());
    let up_task = tokio::spawn(async move {
        let _ = axum::serve(listener, up_app).await;
    });

    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("state.db");
    let mut cfg = ProxyConfig::new(
        "127.0.0.1:0".parse().unwrap(),
        format!("http://{up_addr}"),
        db_path.clone(),
    );
    cfg.upstream_health_path = "/v1/ready".to_owned();
    cfg.upstream_model_override = Some("strata-exact-id".to_owned());
    cfg.shutdown_token = Some("tok-override".to_owned());

    let server = ProxyServer::bind(cfg).await.unwrap();
    let base = format!("http://{}", server.local_addr());
    let proxy_task = tokio::spawn(async move { server.run_until_shutdown().await });

    let client = reqwest::Client::new();
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["upstream"]["status_code"], 200);
    assert_eq!(health["upstream"]["body"]["status"], "strata-ready");

    let non_stream_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "client-alias",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    let tid_non_stream = non_stream_resp
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let non_stream_json: Value = non_stream_resp.json().await.unwrap();
    assert_eq!(non_stream_json["model"], "strata-exact-id");

    let stream_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "client-alias",
            "messages": [{ "role": "user", "content": "hi stream" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    let tid_stream = stream_resp
        .headers()
        .get("x-rusty-ai-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let stream_text = stream_resp.text().await.unwrap();
    assert!(stream_text.contains("\"model\":\"strata-exact-id\""));
    assert!(stream_text.contains("streamed"));

    assert_eq!(
        *seen.0.lock().unwrap(),
        vec!["strata-exact-id".to_owned(), "strata-exact-id".to_owned()]
    );

    client
        .post(format!("{base}/_internal/shutdown"))
        .bearer_auth("tok-override")
        .send()
        .await
        .unwrap();
    let stats = proxy_task.await.unwrap().unwrap();
    assert_eq!(stats.written, 2);
    up_task.abort();

    let db = StateDb::open(&db_path).unwrap();
    for sid in [&tid_non_stream, &tid_stream] {
        let id = db.resolve_trace_id(sid).unwrap();
        let detail = db.get_trace(id).unwrap();
        assert_eq!(detail.trace.model.as_deref(), Some("strata-exact-id"));
    }
}
