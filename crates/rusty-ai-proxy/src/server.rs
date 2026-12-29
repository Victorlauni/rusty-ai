use crate::capture::{
    build_redacted_trace_request, parse_non_streaming_response, BoundedCapture, SseAccumulator,
    TraceBuildParams, DEFAULT_CAPTURE_LIMIT_BYTES,
};
use crate::writer::{TraceWriter, TraceWriterHandle, TraceWriterStats, DEFAULT_TRACE_CHANNEL_CAPACITY};
use axum::body::Body;
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::Stream;
use rusty_ai_core::config::SecretValue;
use rusty_ai_db::DbError;
use serde::Deserialize;
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::watch;
use uuid::Uuid;

pub const DEFAULT_PROXY_BIND: &str = "127.0.0.1:8081";
pub const DEFAULT_UPSTREAM_URL: &str = "http://127.0.0.1:8080";
pub const DEFAULT_UPSTREAM_HEALTH_PATH: &str = "/health";
pub const TRACE_ID_HEADER: &str = "x-rusty-ai-trace-id";
pub const LOOP_RUN_ID_HEADER: &str = "x-rusty-ai-loop-run-id";
pub const STEP_INDEX_HEADER: &str = "x-rusty-ai-step-index";
pub const MAX_LOOP_RUN_ID_LEN: usize = 128;

pub fn parse_loop_run_id_header(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(LOOP_RUN_ID_HEADER)?.to_str().ok()?.trim();
    if raw.is_empty() || raw.len() > MAX_LOOP_RUN_ID_LEN {
        return None;
    }
    if !raw.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return None;
    }
    Some(raw.to_owned())
}

pub fn parse_step_index_header(headers: &HeaderMap) -> Option<i64> {
    let raw = headers.get(STEP_INDEX_HEADER)?.to_str().ok()?.trim();
    if raw.is_empty() {
        return None;
    }
    raw.parse::<u32>().ok().map(|v| v as i64)
}

#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("refusing to bind proxy to non-loopback address '{0}' (M1 requires loopback only)")]
    NonLoopbackBind(SocketAddr),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("database error: {0}")]
    Db(#[from] DbError),
    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),
}

pub fn validate_loopback_bind(addr: SocketAddr) -> Result<(), ProxyError> {
    if !addr.ip().is_loopback() {
        return Err(ProxyError::NonLoopbackBind(addr));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownTarget {
    All,
    Inference,
    Proxy,
}

impl ShutdownTarget {
    fn from_opt(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("inference") => Self::Inference,
            Some("proxy") => Self::Proxy,
            _ => Self::All,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Inference => "inference",
            Self::Proxy => "proxy",
        }
    }
}

pub type VramSampler = Arc<dyn Fn() -> Option<u64> + Send + Sync>;
pub type ShutdownCallback = Arc<dyn Fn(ShutdownTarget) + Send + Sync>;

pub struct ProxyConfig {
    pub bind_addr: SocketAddr,
    pub upstream_base_url: String,
    pub upstream_health_path: String,
    pub upstream_model_override: Option<String>,
    pub db_path: PathBuf,
    pub capture_limit_bytes: usize,
    pub shutdown_token: Option<String>,
    pub upstream_api_key: Option<SecretValue>,
    pub vram_sampler: Option<VramSampler>,
    pub shutdown_callback: Option<ShutdownCallback>,
}

impl ProxyConfig {
    pub fn new(bind_addr: SocketAddr, upstream_base_url: String, db_path: PathBuf) -> Self {
        Self {
            bind_addr,
            upstream_base_url,
            upstream_health_path: DEFAULT_UPSTREAM_HEALTH_PATH.to_owned(),
            upstream_model_override: None,
            db_path,
            capture_limit_bytes: DEFAULT_CAPTURE_LIMIT_BYTES,
            shutdown_token: None,
            upstream_api_key: None,
            vram_sampler: None,
            shutdown_callback: None,
        }
    }
}

fn normalize_health_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        DEFAULT_UPSTREAM_HEALTH_PATH.to_owned()
    } else if trimmed.starts_with('/') {
        trimmed.to_owned()
    } else {
        format!("/{trimmed}")
    }
}

fn rewrite_request_model(body: Bytes, override_model: Option<&str>) -> (Bytes, Option<String>) {
    let target = override_model.map(str::trim).filter(|s| !s.is_empty());
    let Ok(mut val) = serde_json::from_slice::<Value>(&body) else {
        return (body, None);
    };
    let original_model = val.get("model").and_then(Value::as_str).map(str::to_owned);
    if let Some(model_id) = target {
        if let Some(obj) = val.as_object_mut() {
            obj.insert("model".to_owned(), Value::String(model_id.to_owned()));
            if let Ok(encoded) = serde_json::to_vec(&val) {
                return (Bytes::from(encoded), Some(model_id.to_owned()));
            }
        }
    }
    (body, original_model)
}

#[derive(Clone)]
struct AppState {
    client: reqwest::Client,
    upstream_base_url: String,
    upstream_health_path: String,
    upstream_model_override: Option<String>,
    writer: TraceWriter,
    capture_limit_bytes: usize,
    shutdown_token: Option<String>,
    upstream_api_key: Option<SecretValue>,
    vram_sampler: Option<VramSampler>,
    shutdown_tx: watch::Sender<bool>,
    shutdown_callback: Option<ShutdownCallback>,
}

#[derive(Clone)]
struct ControlState {
    shutdown_token: String,
    shutdown_tx: watch::Sender<bool>,
    shutdown_callback: Option<ShutdownCallback>,
}

#[derive(Debug, Default, Deserialize)]
struct ShutdownQuery {
    component: Option<String>,
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut diff: u8 = if ab.len() == bb.len() { 0 } else { 1 };
    let len = ab.len().max(bb.len());
    for i in 0..len {
        let x = ab.get(i).copied().unwrap_or(0);
        let y = bb.get(i).copied().unwrap_or(0);
        diff |= x ^ y;
    }
    diff == 0
}

fn verify_bearer_token(headers: &HeaderMap, expected: Option<&str>) -> bool {
    let Some(exp) = expected.filter(|s| !s.is_empty()) else {
        return false;
    };
    let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Some(token) = auth.strip_prefix("Bearer ") else {
        return false;
    };
    constant_time_eq(token, exp)
}

fn attach_trace_id(resp: &mut Response, trace_id: &str) {
    if let Ok(val) = HeaderValue::from_str(trace_id) {
        resp.headers_mut().insert(TRACE_ID_HEADER, val);
    }
}

fn sample_free_vram(sampler: &Option<VramSampler>) -> Option<i64> {
    sampler.as_ref().and_then(|f| f()).map(|v| v as i64)
}

fn resolve_upstream_auth(
    headers: &HeaderMap,
    upstream_api_key: Option<&SecretValue>,
) -> Option<String> {
    if let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let trimmed = auth.trim();
        let is_placeholder = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
            .is_some_and(|tok| tok.trim().eq_ignore_ascii_case("local-no-auth"));
        if !trimmed.is_empty() {
            if is_placeholder && upstream_api_key.is_some() {
                return upstream_api_key.map(|k| format!("Bearer {}", k.expose()));
            }
            return Some(trimmed.to_owned());
        }
    }
    upstream_api_key.map(|k| format!("Bearer {}", k.expose()))
}

async fn handle_health(State(state): State<AppState>) -> impl IntoResponse {
    let url = format!("{}{}", state.upstream_base_url, state.upstream_health_path);
    let upstream = match state
        .client
        .get(&url)
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        Ok(resp) => {
            let status_code = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            let body = serde_json::from_str::<Value>(&text).ok();
            json!({
                "reachable": true,
                "status_code": status_code,
                "body": body,
                "error": null,
            })
        }
        Err(err) => json!({
            "reachable": false,
            "status_code": null,
            "body": null,
            "error": err.to_string(),
        }),
    };

    let upstream_ok = upstream["status_code"]
        .as_u64()
        .is_some_and(|c| (200..300).contains(&c));
    let overall = if upstream_ok { "ok" } else { "degraded" };
    (
        StatusCode::OK,
        Json(json!({
            "status": overall,
            "proxy": "ok",
            "upstream_url": state.upstream_base_url,
            "upstream": upstream,
        })),
    )
}

async fn handle_models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let url = format!("{}/v1/models", state.upstream_base_url);
    let mut req = state.client.get(&url);
    if let Some(auth) = resolve_upstream_auth(&headers, state.upstream_api_key.as_ref()) {
        req = req.header(header::AUTHORIZATION, auth);
    }
    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(StatusCode::BAD_GATEWAY);
            let content_type = resp.headers().get(header::CONTENT_TYPE).cloned();
            match resp.bytes().await {
                Ok(body) => {
                    let mut out = Response::new(Body::from(body));
                    *out.status_mut() = status;
                    if let Some(ct) = content_type {
                        out.headers_mut().insert(header::CONTENT_TYPE, ct);
                    }
                    out
                }
                Err(err) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": { "message": format!("failed reading upstream /v1/models: {err}") } })),
                )
                    .into_response(),
            }
        }
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": { "message": format!("upstream /v1/models unreachable: {err}") } })),
        )
            .into_response(),
    }
}

async fn handle_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    forward_completion(state, "/v1/chat/completions", headers, body).await
}

async fn handle_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    forward_completion(state, "/v1/completions", headers, body).await
}

struct SseTraceRecorder {
    writer: TraceWriter,
    session_id: String,
    loop_run_id: Option<String>,
    step_index: Option<i64>,
    endpoint: String,
    request_model: Option<String>,
    request_json: Option<String>,
    request_truncated: bool,
    started_at: Instant,
    ttft_ms: Option<i64>,
    free_vram_mib: Option<i64>,
    accumulator: SseAccumulator,
    upstream_status: u16,
    stream_error: Option<String>,
    flushed: bool,
}

impl SseTraceRecorder {
    fn flush(&mut self) {
        if self.flushed {
            return;
        }
        self.flushed = true;
        self.accumulator.finish();
        let total_ms = self.started_at.elapsed().as_millis() as i64;
        let model = self.accumulator.model.take().or_else(|| self.request_model.take());
        let tool_calls_json = self.accumulator.tool_calls_json();
        let (response_text, resp_truncated) = self.accumulator.take_response_text();
        let truncated = self.request_truncated
            || resp_truncated
            || self.accumulator.tool_calls_truncated;
        let status = if self.stream_error.is_some() || self.upstream_status >= 400 {
            "error"
        } else {
            "ok"
        };

        let req = build_redacted_trace_request(TraceBuildParams {
            session_id: std::mem::take(&mut self.session_id),
            endpoint: &self.endpoint,
            model,
            request_json: self.request_json.take(),
            response_text,
            tool_calls_json,
            prompt_tokens: self.accumulator.prompt_tokens,
            completion_tokens: self.accumulator.completion_tokens,
            cached_tokens: self.accumulator.cached_tokens,
            prompt_ms: self.accumulator.prompt_ms,
            predicted_ms: self.accumulator.predicted_ms,
            loop_run_id: self.loop_run_id.take(),
            step_index: self.step_index.take(),
            ttft_ms: self.ttft_ms,
            total_ms,
            free_vram_mib: self.free_vram_mib,
            truncated,
            status,
            error_text: self.stream_error.take(),
        });
        let _ = self.writer.try_send(req);
    }
}

impl Drop for SseTraceRecorder {
    fn drop(&mut self) {
        self.flush();
    }
}

struct TeeSseStream {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
    recorder: SseTraceRecorder,
}

impl Stream for TeeSseStream {
    type Item = Result<Bytes, reqwest::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                let first_output = self.recorder.accumulator.feed_bytes(&chunk);
                if first_output && self.recorder.ttft_ms.is_none() {
                    self.recorder.ttft_ms =
                        Some(self.recorder.started_at.elapsed().as_millis() as i64);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(err))) => {
                self.recorder.stream_error = Some(err.to_string());
                self.recorder.flush();
                Poll::Ready(Some(Err(err)))
            }
            Poll::Ready(None) => {
                self.recorder.flush();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

async fn forward_completion(
    state: AppState,
    endpoint: &'static str,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let trace_uuid = Uuid::new_v4().to_string();
    let loop_run_id = parse_loop_run_id_header(&headers);
    let step_index = parse_step_index_header(&headers);
    let started_at = Instant::now();
    let free_vram_mib = sample_free_vram(&state.vram_sampler);

    let (body, request_model) =
        rewrite_request_model(body, state.upstream_model_override.as_deref());
    let req_cap = BoundedCapture::from_redacted_bytes(&body, state.capture_limit_bytes);
    let request_truncated = req_cap.truncated;
    let request_json = req_cap.into_non_empty();

    let url = format!("{}{endpoint}", state.upstream_base_url);
    let mut upstream_req = state
        .client
        .post(&url)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body);
    if let Some(auth) = resolve_upstream_auth(&headers, state.upstream_api_key.as_ref()) {
        upstream_req = upstream_req.header(header::AUTHORIZATION, auth);
    }

    let resp = match upstream_req.send().await {
        Ok(r) => r,
        Err(err) => {
            let total_ms = started_at.elapsed().as_millis() as i64;
            let err_msg = format!("upstream {endpoint} unreachable: {err}");
            let _ = state.writer.try_send(build_redacted_trace_request(TraceBuildParams {
                session_id: trace_uuid.clone(),
                endpoint,
                model: request_model,
                request_json,
                response_text: None,
                tool_calls_json: None,
                prompt_tokens: None,
                completion_tokens: None,
                cached_tokens: None,
                prompt_ms: None,
                predicted_ms: None,
                loop_run_id,
                step_index,
                ttft_ms: None,
                total_ms,
                free_vram_mib,
                truncated: request_truncated,
                status: "error",
                error_text: Some(err_msg.clone()),
            }));
            let mut out = (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "message": err_msg } })),
            )
                .into_response();
            attach_trace_id(&mut out, &trace_uuid);
            return out;
        }
    };

    let upstream_status = resp.status();
    let status_code =
        StatusCode::from_u16(upstream_status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = resp.headers().get(header::CONTENT_TYPE).cloned();
    let is_sse = content_type
        .as_ref()
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

    if is_sse {
        let recorder = SseTraceRecorder {
            writer: state.writer.clone(),
            session_id: trace_uuid.clone(),
            loop_run_id,
            step_index,
            endpoint: endpoint.to_owned(),
            request_model,
            request_json,
            request_truncated,
            started_at,
            ttft_ms: None,
            free_vram_mib,
            accumulator: SseAccumulator::new(state.capture_limit_bytes),
            upstream_status: upstream_status.as_u16(),
            stream_error: None,
            flushed: false,
        };
        let tee = TeeSseStream {
            inner: Box::pin(resp.bytes_stream()),
            recorder,
        };
        let mut out = Response::new(Body::from_stream(tee));
        *out.status_mut() = status_code;
        if let Some(ct) = content_type {
            out.headers_mut().insert(header::CONTENT_TYPE, ct);
        }
        out.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        attach_trace_id(&mut out, &trace_uuid);
        return out;
    }

    let resp_bytes = match resp.bytes().await {
        Ok(b) => b,
        Err(err) => {
            let total_ms = started_at.elapsed().as_millis() as i64;
            let err_msg = format!("failed reading upstream response: {err}");
            let _ = state.writer.try_send(build_redacted_trace_request(TraceBuildParams {
                session_id: trace_uuid.clone(),
                endpoint,
                model: request_model,
                request_json,
                response_text: None,
                tool_calls_json: None,
                prompt_tokens: None,
                completion_tokens: None,
                cached_tokens: None,
                prompt_ms: None,
                predicted_ms: None,
                loop_run_id,
                step_index,
                ttft_ms: None,
                total_ms,
                free_vram_mib,
                truncated: request_truncated,
                status: "error",
                error_text: Some(err_msg.clone()),
            }));
            let mut out = (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "message": err_msg } })),
            )
                .into_response();
            attach_trace_id(&mut out, &trace_uuid);
            return out;
        }
    };

    let total_ms = started_at.elapsed().as_millis() as i64;
    let parsed = parse_non_streaming_response(&resp_bytes, state.capture_limit_bytes);
    let is_error = upstream_status.as_u16() >= 400;
    let truncated = request_truncated || parsed.truncated;
    let error_text = if is_error {
        parsed.response_text.clone()
    } else {
        None
    };

    let _ = state.writer.try_send(build_redacted_trace_request(TraceBuildParams {
        session_id: trace_uuid.clone(),
        endpoint,
        model: parsed.model.or(request_model),
        request_json,
        response_text: parsed.response_text,
        tool_calls_json: parsed.tool_calls_json,
        prompt_tokens: parsed.prompt_tokens,
        completion_tokens: parsed.completion_tokens,
        cached_tokens: parsed.cached_tokens,
        prompt_ms: parsed.prompt_ms,
        predicted_ms: parsed.predicted_ms,
        loop_run_id,
        step_index,
        ttft_ms: if is_error { None } else { Some(total_ms) },
        total_ms,
        free_vram_mib,
        truncated,
        status: if is_error { "error" } else { "ok" },
        error_text,
    }));

    let mut out = Response::new(Body::from(resp_bytes));
    *out.status_mut() = status_code;
    if let Some(ct) = content_type {
        out.headers_mut().insert(header::CONTENT_TYPE, ct);
    }
    attach_trace_id(&mut out, &trace_uuid);
    out
}

async fn handle_internal_shutdown(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ShutdownQuery>,
) -> impl IntoResponse {
    if !verify_bearer_token(&headers, state.shutdown_token.as_deref()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "unauthorized" })),
        );
    }
    let target = ShutdownTarget::from_opt(query.component.as_deref());
    if let Some(cb) = &state.shutdown_callback {
        cb(target);
    }
    if matches!(target, ShutdownTarget::All | ShutdownTarget::Proxy) {
        let _ = state.shutdown_tx.send(true);
    }
    (
        StatusCode::OK,
        Json(json!({
            "status": "shutting_down",
            "component": target.as_str(),
        })),
    )
}

async fn handle_control_shutdown(
    State(state): State<ControlState>,
    headers: HeaderMap,
    Query(query): Query<ShutdownQuery>,
) -> impl IntoResponse {
    if !verify_bearer_token(&headers, Some(&state.shutdown_token)) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "unauthorized" })),
        );
    }
    let target = ShutdownTarget::from_opt(query.component.as_deref());
    if let Some(cb) = &state.shutdown_callback {
        cb(target);
    }
    let _ = state.shutdown_tx.send(true);
    (
        StatusCode::OK,
        Json(json!({
            "status": "shutting_down",
            "component": target.as_str(),
        })),
    )
}

pub struct ProxyServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    app: Router,
    shutdown_tx: watch::Sender<bool>,
    shutdown_rx: watch::Receiver<bool>,
    writer_handle: TraceWriterHandle,
}

impl ProxyServer {
    pub async fn bind(config: ProxyConfig) -> Result<Self, ProxyError> {
        validate_loopback_bind(config.bind_addr)?;
        let (writer, writer_handle) =
            TraceWriterHandle::start(&config.db_path, DEFAULT_TRACE_CHANNEL_CAPACITY)?;
        let client = reqwest::Client::builder().build()?;
        let listener = TcpListener::bind(config.bind_addr).await?;
        let local_addr = listener.local_addr()?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let state = AppState {
            client,
            upstream_base_url: config.upstream_base_url.trim_end_matches('/').to_owned(),
            upstream_health_path: normalize_health_path(&config.upstream_health_path),
            upstream_model_override: config
                .upstream_model_override
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
            writer,
            capture_limit_bytes: config.capture_limit_bytes,
            shutdown_token: config.shutdown_token,
            upstream_api_key: config.upstream_api_key,
            vram_sampler: config.vram_sampler,
            shutdown_tx: shutdown_tx.clone(),
            shutdown_callback: config.shutdown_callback,
        };

        let app = Router::new()
            .route("/health", get(handle_health))
            .route("/v1/models", get(handle_models))
            .route("/v1/chat/completions", post(handle_chat_completions))
            .route("/v1/completions", post(handle_completions))
            .route("/_internal/shutdown", post(handle_internal_shutdown))
            .with_state(state);

        Ok(Self {
            listener,
            local_addr,
            app,
            shutdown_tx,
            shutdown_rx,
            writer_handle,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn shutdown_sender(&self) -> watch::Sender<bool> {
        self.shutdown_tx.clone()
    }

    pub async fn run_until_shutdown(self) -> Result<TraceWriterStats, ProxyError> {
        let mut rx = self.shutdown_rx;
        let app = self.app;
        let listener = self.listener;
        let writer_handle = self.writer_handle;

        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                while !*rx.borrow() {
                    if rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await?;

        // All request handlers and AppState clones have now dropped; drain writer queue.
        let stats = tokio::task::spawn_blocking(move || writer_handle.shutdown_and_drain())
            .await
            .unwrap_or_default();
        Ok(stats)
    }
}

pub struct ControlServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    app: Router,
    shutdown_tx: watch::Sender<bool>,
    shutdown_rx: watch::Receiver<bool>,
}

impl ControlServer {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn shutdown_sender(&self) -> watch::Sender<bool> {
        self.shutdown_tx.clone()
    }

    pub async fn run_until_shutdown(self) -> Result<(), ProxyError> {
        let mut rx = self.shutdown_rx;
        axum::serve(self.listener, self.app)
            .with_graceful_shutdown(async move {
                while !*rx.borrow() {
                    if rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await?;
        Ok(())
    }
}

/// Bind a minimal loopback-only `/_internal/shutdown` control server (used by `--only inference`).
pub async fn start_minimal_control_server(
    bind_addr: SocketAddr,
    shutdown_token: String,
    shutdown_callback: Option<ShutdownCallback>,
) -> Result<ControlServer, ProxyError> {
    validate_loopback_bind(bind_addr)?;
    let listener = TcpListener::bind(bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let state = ControlState {
        shutdown_token,
        shutdown_tx: shutdown_tx.clone(),
        shutdown_callback,
    };
    let app = Router::new()
        .route("/_internal/shutdown", post(handle_control_shutdown))
        .with_state(state);
    Ok(ControlServer {
        listener,
        local_addr,
        app,
        shutdown_tx,
        shutdown_rx,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_upstream_auth_overrides_local_no_auth_placeholder() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer local-no-auth"),
        );
        let key = SecretValue::new("real-upstream-key".to_owned());
        assert_eq!(
            resolve_upstream_auth(&headers, Some(&key)).as_deref(),
            Some("Bearer real-upstream-key")
        );

        let mut custom = HeaderMap::new();
        custom.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer caller-token"),
        );
        assert_eq!(
            resolve_upstream_auth(&custom, Some(&key)).as_deref(),
            Some("Bearer caller-token")
        );

        assert_eq!(
            resolve_upstream_auth(&headers, None).as_deref(),
            Some("Bearer local-no-auth")
        );
    }

    #[test]
    fn parses_and_sanitizes_loop_linkage_headers() {
        let mut h = HeaderMap::new();
        h.insert(LOOP_RUN_ID_HEADER, HeaderValue::from_static("run-abc_123"));
        h.insert(STEP_INDEX_HEADER, HeaderValue::from_static("7"));
        assert_eq!(parse_loop_run_id_header(&h).as_deref(), Some("run-abc_123"));
        assert_eq!(parse_step_index_header(&h), Some(7));

        // Oversized (>128) or space/non-ASCII run ID -> None.
        let mut bad = HeaderMap::new();
        bad.insert(
            LOOP_RUN_ID_HEADER,
            HeaderValue::from_str(&"a".repeat(MAX_LOOP_RUN_ID_LEN + 1)).unwrap(),
        );
        bad.insert(STEP_INDEX_HEADER, HeaderValue::from_static("-3"));
        assert_eq!(parse_loop_run_id_header(&bad), None);
        assert_eq!(parse_step_index_header(&bad), None);

        let mut bad2 = HeaderMap::new();
        bad2.insert(LOOP_RUN_ID_HEADER, HeaderValue::from_static("bad run id"));
        bad2.insert(STEP_INDEX_HEADER, HeaderValue::from_static("not-a-number"));
        assert_eq!(parse_loop_run_id_header(&bad2), None);
        assert_eq!(parse_step_index_header(&bad2), None);

        let mut bad3 = HeaderMap::new();
        bad3.insert(
            LOOP_RUN_ID_HEADER,
            HeaderValue::from_bytes(b"bad\x80id").unwrap(),
        );
        bad3.insert(STEP_INDEX_HEADER, HeaderValue::from_static("999999999999"));
        assert_eq!(parse_loop_run_id_header(&bad3), None);
        assert_eq!(parse_step_index_header(&bad3), None);

        let mut bad4 = HeaderMap::new();
        bad4.insert(
            LOOP_RUN_ID_HEADER,
            HeaderValue::from_bytes(b"bad\tid").unwrap(),
        );
        assert_eq!(parse_loop_run_id_header(&bad4), None);
    }

    #[test]
    fn normalizes_health_path_and_rewrites_model_override() {
        assert_eq!(normalize_health_path(""), "/health");
        assert_eq!(normalize_health_path("  "), "/health");
        assert_eq!(normalize_health_path("ready"), "/ready");
        assert_eq!(normalize_health_path("/v1/health"), "/v1/health");

        let raw = Bytes::from(
            serde_json::to_vec(&json!({ "model": "logical-alias", "messages": [] })).unwrap(),
        );
        let (unchanged, orig) = rewrite_request_model(raw.clone(), None);
        assert_eq!(orig.as_deref(), Some("logical-alias"));
        let unchanged_val: Value = serde_json::from_slice(&unchanged).unwrap();
        assert_eq!(unchanged_val["model"], "logical-alias");

        let (rewritten, eff) = rewrite_request_model(raw, Some("strata/qwen4-35b-a3b"));
        assert_eq!(eff.as_deref(), Some("strata/qwen4-35b-a3b"));
        let rewritten_val: Value = serde_json::from_slice(&rewritten).unwrap();
        assert_eq!(rewritten_val["model"], "strata/qwen4-35b-a3b");

        // Non-JSON and JSON array payloads pass through unchanged.
        let non_json = Bytes::from_static(b"not valid json");
        let (out_raw, out_model) = rewrite_request_model(non_json.clone(), Some("override-m"));
        assert_eq!(out_raw, non_json);
        assert_eq!(out_model, None);

        let arr_json = Bytes::from_static(b"[1,2,3]");
        let (out_arr, out_arr_model) = rewrite_request_model(arr_json.clone(), Some("override-m"));
        assert_eq!(out_arr, arr_json);
        assert_eq!(out_arr_model, None);
    }
}
