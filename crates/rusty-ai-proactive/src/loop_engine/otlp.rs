use rusty_ai_core::release::is_loopback_http_url;
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_db::{LoopMode, LoopStatus};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const OTLP_ENDPOINT_ENV: &str = "RUSTY_AI_OTLP_ENDPOINT";
pub const OTLP_HTTP_TIMEOUT_MS: u64 = 500;

#[derive(Debug, Clone)]
pub struct LoopSpanPayload {
    pub run_id: String,
    pub mode: LoopMode,
    pub status: LoopStatus,
    pub rot_score: i64,
    pub avg_kv_hit_rate_bps: Option<i64>,
    pub total_retries: u32,
    pub total_spillovers: u32,
    pub steps_executed: u32,
    pub halt_reason: Option<String>,
    pub start_time_unix_nano: u64,
    pub end_time_unix_nano: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OtlpEmitResult {
    SkippedUnset,
    RejectedNonLoopback(String),
    Emitted { url: String, status: u16 },
    Failed(String),
}

pub fn now_unix_nano() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

fn derive_hex_id(seed: &str, len_chars: usize) -> String {
    let mut hasher = Sha256::new();
    hasher.update(seed.as_bytes());
    let digest = hex::encode(hasher.finalize());
    digest.chars().take(len_chars).collect()
}

pub fn normalize_otlp_traces_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("OTLP endpoint is empty".to_owned());
    }
    if !is_loopback_http_url(trimmed) {
        return Err(format!(
            "refusing non-loopback or invalid OTLP endpoint '{trimmed}'"
        ));
    }
    let no_trail = trimmed.trim_end_matches('/');
    if no_trail.ends_with("/v1/traces") {
        Ok(no_trail.to_owned())
    } else {
        Ok(format!("{no_trail}/v1/traces"))
    }
}

pub fn build_otlp_span_json(span: &LoopSpanPayload) -> Value {
    let trace_id = derive_hex_id(&format!("trace:{}", span.run_id), 32);
    let span_id = derive_hex_id(&format!("span:{}", span.run_id), 16);

    let mut attrs = vec![
        json!({ "key": "loop.run_id", "value": { "stringValue": span.run_id } }),
        json!({ "key": "loop.mode", "value": { "stringValue": span.mode.as_str() } }),
        json!({ "key": "loop.status", "value": { "stringValue": span.status.as_str() } }),
        json!({ "key": "loop.rot_score", "value": { "intValue": span.rot_score.to_string() } }),
        json!({ "key": "loop.total_retries", "value": { "intValue": span.total_retries.to_string() } }),
        json!({ "key": "loop.total_spillovers", "value": { "intValue": span.total_spillovers.to_string() } }),
        json!({ "key": "loop.steps_executed", "value": { "intValue": span.steps_executed.to_string() } }),
    ];
    if let Some(kv_bps) = span.avg_kv_hit_rate_bps {
        attrs.push(json!({
            "key": "loop.avg_kv_hit_rate_bps",
            "value": { "intValue": kv_bps.to_string() }
        }));
    }
    if let Some(reason) = span.halt_reason.as_deref() {
        let safe_reason = redact_secret_like(reason).redacted_text;
        attrs.push(json!({
            "key": "loop.halt_reason",
            "value": { "stringValue": safe_reason }
        }));
    }

    let status_code = match span.status {
        LoopStatus::Failed | LoopStatus::HaltedBreaker | LoopStatus::HaltedBudget => 2,
        _ => 1,
    };

    json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    { "key": "service.name", "value": { "stringValue": "rusty-ai" } }
                ]
            },
            "scopeSpans": [{
                "scope": { "name": "rusty-ai-loop-engine" },
                "spans": [{
                    "traceId": trace_id,
                    "spanId": span_id,
                    "name": "loop.run",
                    "kind": 1,
                    "startTimeUnixNano": span.start_time_unix_nano.to_string(),
                    "endTimeUnixNano": span.end_time_unix_nano.max(span.start_time_unix_nano).to_string(),
                    "attributes": attrs,
                    "status": { "code": status_code }
                }]
            }]
        }]
    })
}

/// Emit one OTLP/HTTP JSON span best-effort to an explicit endpoint.
/// Never fails the calling loop run.
pub async fn emit_loop_span_to(endpoint: Option<&str>, span: &LoopSpanPayload) -> OtlpEmitResult {
    let Some(raw) = endpoint.map(str::trim).filter(|s| !s.is_empty()) else {
        return OtlpEmitResult::SkippedUnset;
    };
    let url = match normalize_otlp_traces_url(raw) {
        Ok(u) => u,
        Err(msg) => {
            eprintln!("WARN: OTLP span skipped: {msg}");
            return OtlpEmitResult::RejectedNonLoopback(msg);
        }
    };
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_millis(OTLP_HTTP_TIMEOUT_MS))
        .no_proxy()
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("failed to build OTLP HTTP client: {err}");
            eprintln!("WARN: {msg}");
            return OtlpEmitResult::Failed(msg);
        }
    };
    let payload = build_otlp_span_json(span);
    match client
        .post(&url)
        .header("content-type", "application/json")
        .json(&payload)
        .send()
        .await
    {
        Ok(resp) => {
            let status = resp.status().as_u16();
            if !resp.status().is_success() {
                eprintln!("WARN: OTLP collector returned HTTP {status} for {url}");
            }
            OtlpEmitResult::Emitted { url, status }
        }
        Err(err) => {
            let msg = format!("OTLP emit failed for {url}: {err}");
            eprintln!("WARN: {msg}");
            OtlpEmitResult::Failed(msg)
        }
    }
}

/// Read `RUSTY_AI_OTLP_ENDPOINT` and emit a loop span best-effort when set.
/// Zero network or client overhead when the env var is unset or empty.
pub async fn emit_loop_span_from_env(span: &LoopSpanPayload) -> OtlpEmitResult {
    let endpoint = std::env::var(OTLP_ENDPOINT_ENV).ok();
    emit_loop_span_to(endpoint.as_deref(), span).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{http::HeaderMap, routing::post, Json, Router};
    use std::sync::{Arc, Mutex};
    use tokio::net::TcpListener;

    fn sample_span() -> LoopSpanPayload {
        LoopSpanPayload {
            run_id: "loop-otlp-test-1".to_owned(),
            mode: LoopMode::Task,
            status: LoopStatus::Completed,
            rot_score: 12,
            avg_kv_hit_rate_bps: Some(7_800),
            total_retries: 1,
            total_spillovers: 2,
            steps_executed: 3,
            halt_reason: None,
            start_time_unix_nano: 1_700_000_000_000_000_000,
            end_time_unix_nano: 1_700_000_001_000_000_000,
        }
    }

    #[tokio::test]
    async fn otlp_noop_when_unset_and_rejects_non_loopback() {
        let span = sample_span();
        assert_eq!(
            emit_loop_span_to(None, &span).await,
            OtlpEmitResult::SkippedUnset
        );
        assert_eq!(
            emit_loop_span_to(Some("   "), &span).await,
            OtlpEmitResult::SkippedUnset
        );

        for bad in [
            "http://example.com:4318",
            "https://collector.remote.invalid/v1/traces",
            "http://127.0.0.1:4318\r\nX-Inject: 1",
            "http://127.0.0.1:4318 /bad",
        ] {
            match emit_loop_span_to(Some(bad), &span).await {
                OtlpEmitResult::RejectedNonLoopback(_) => {}
                other => panic!("expected RejectedNonLoopback for {bad:?}, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn otlp_emits_valid_json_span_to_loopback_collector_and_handles_unreachable() {
        let received = Arc::new(Mutex::new(Vec::<(Option<String>, Value)>::new()));
        let rec_c = Arc::clone(&received);
        let app = Router::new().route(
            "/v1/traces",
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let rec = Arc::clone(&rec_c);
                async move {
                    let ct = headers
                        .get("content-type")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    rec.lock().unwrap().push((ct, body));
                    Json(json!({ "partialSuccess": {} }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let fake_secret = ["sk", "-", "ant", "-", "api03", "-", "OTLPSECRET999888777"].concat();
        let mut span = sample_span();
        span.halt_reason = Some(format!("halted near {fake_secret}"));

        let ep = format!("http://{addr}");
        match emit_loop_span_to(Some(&ep), &span).await {
            OtlpEmitResult::Emitted { url, status } => {
                assert_eq!(url, format!("http://{addr}/v1/traces"));
                assert_eq!(status, 200);
            }
            other => panic!("expected Emitted, got {other:?}"),
        }
        server.abort();

        {
            let captured = received.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert!(captured[0]
                .0
                .as_deref()
                .unwrap_or("")
                .starts_with("application/json"));
            let body = &captured[0].1;
            let span_obj = &body["resourceSpans"][0]["scopeSpans"][0]["spans"][0];
            assert_eq!(span_obj["name"], "loop.run");
            assert_eq!(span_obj["traceId"].as_str().unwrap().len(), 32);
            assert_eq!(span_obj["spanId"].as_str().unwrap().len(), 16);
            let body_str = body.to_string();
            assert!(
                !body_str.contains(&fake_secret),
                "OTLP span leaked raw secret"
            );
            assert!(body_str.contains("loop.run_id"));
            assert!(body_str.contains("loop.rot_score"));
            assert!(body_str.contains("loop.avg_kv_hit_rate_bps"));
        }

        // Unreachable loopback port returns Failed without panicking.
        match emit_loop_span_to(Some(&ep), &span).await {
            OtlpEmitResult::Failed(_) => {}
            other => panic!("expected Failed on closed port, got {other:?}"),
        }
    }
}
