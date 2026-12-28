use crate::error::ApiError;
use crate::routes::chat_loop::{finalize_chat_turn, prepare_chat_turn};
use crate::state::WebState;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use axum::Json;
use bytes::Bytes;
use futures_util::StreamExt;
use rusty_ai_core::identity::{assemble_split_prompt, IdentityBundle, PromptMode};
use rusty_ai_core::secrets::{redact_secret_like, scan_text_strict};
use rusty_ai_db::StateDb;
use rusty_ai_memory::{build_embedder_auto, MemoryIndex, SearchMode};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub const MAX_CHAT_MESSAGES: usize = 64;
pub const MAX_CHAT_MESSAGE_BYTES: usize = 32 * 1024;
pub const MAX_SESSION_ID_BYTES: usize = 128;
pub const MAX_SSE_LINE_BYTES: usize = 128 * 1024;
pub const DEFAULT_RECALL_TOP_K: usize = 4;
pub const MAX_RECALL_TOP_K: usize = 10;
const TRACE_ID_HEADER: &str = "x-rusty-ai-trace-id";
const LOOP_RUN_ID_HEADER: &str = "x-rusty-ai-loop-run-id";
const STEP_INDEX_HEADER: &str = "x-rusty-ai-step-index";

#[derive(Debug, Deserialize)]
pub struct ChatMessageInput {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessageInput>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub recall_top_k: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecalledMemoryMeta {
    pub rel_path: String,
    pub heading: String,
    pub kind: String,
    pub score: f64,
    pub snippet: String,
}

fn validate_chat_request(req: &ChatRequest) -> Result<(Vec<Value>, String, usize), ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request(
            "invalid_messages",
            "messages must not be empty",
        ));
    }
    if req.messages.len() > MAX_CHAT_MESSAGES {
        return Err(ApiError::bad_request(
            "invalid_messages",
            format!("messages count exceeds maximum of {MAX_CHAT_MESSAGES}"),
        ));
    }

    if let Some(sid) = req.session_id.as_deref() {
        if sid.len() > MAX_SESSION_ID_BYTES {
            return Err(ApiError::bad_request(
                "invalid_session_id",
                format!("session_id exceeds {MAX_SESSION_ID_BYTES} byte limit"),
            ));
        }
        if sid.chars().any(|c| c == '\0' || c.is_control()) {
            return Err(ApiError::bad_request(
                "invalid_session_id",
                "session_id must not contain NUL or control characters",
            ));
        }
        let findings = scan_text_strict(sid);
        if !findings.is_empty() {
            let rules: Vec<&str> = findings.iter().map(|f| f.rule_id.as_str()).collect();
            return Err(ApiError::bad_request(
                "secret_detected",
                format!(
                    "session_id rejected because secret-like content was detected ({})",
                    rules.join(", ")
                ),
            ));
        }
    }

    let mut sanitized = Vec::with_capacity(req.messages.len());
    let mut latest_user: Option<String> = None;

    for (idx, msg) in req.messages.iter().enumerate() {
        let role = msg.role.trim().to_ascii_lowercase();
        if !matches!(role.as_str(), "user" | "assistant") {
            return Err(ApiError::bad_request(
                "invalid_role",
                format!("message[{idx}] has unsupported role '{}' (only 'user' or 'assistant' allowed)", msg.role),
            ));
        }
        if msg.content.contains('\0') {
            return Err(ApiError::bad_request(
                "invalid_content",
                format!("message[{idx}] content must not contain NUL bytes"),
            ));
        }
        if msg.content.trim().is_empty() {
            return Err(ApiError::bad_request(
                "invalid_content",
                format!("message[{idx}] content must not be empty"),
            ));
        }
        if msg.content.len() > MAX_CHAT_MESSAGE_BYTES {
            return Err(ApiError::bad_request(
                "message_too_large",
                format!("message[{idx}] exceeds {MAX_CHAT_MESSAGE_BYTES} byte limit"),
            ));
        }
        let findings = scan_text_strict(&msg.content);
        if !findings.is_empty() {
            let rules: Vec<&str> = findings.iter().map(|f| f.rule_id.as_str()).collect();
            return Err(ApiError::bad_request(
                "secret_detected",
                format!(
                    "{role} message[{idx}] rejected because secret-like content was detected ({})",
                    rules.join(", ")
                ),
            ));
        }
        if role == "user" {
            latest_user = Some(msg.content.clone());
        }
        sanitized.push(json!({
            "role": role,
            "content": msg.content,
        }));
    }

    let Some(query) = latest_user else {
        return Err(ApiError::bad_request(
            "missing_user_message",
            "messages must contain at least one 'user' message",
        ));
    };

    let recall_top_k = req
        .recall_top_k
        .unwrap_or(DEFAULT_RECALL_TOP_K)
        .min(MAX_RECALL_TOP_K);

    Ok((sanitized, query, recall_top_k))
}

fn recall_memories_sync(
    state: &WebState,
    query: &str,
    top_k: usize,
) -> (Vec<RecalledMemoryMeta>, Vec<String>) {
    if top_k == 0 || !state.config.memory_index_db.is_file() {
        return (Vec::new(), Vec::new());
    }
    let Ok(index) = MemoryIndex::open(&state.config.memory_index_db) else {
        return (Vec::new(), Vec::new());
    };
    if !index.has_indexed_files().unwrap_or(false) {
        return (Vec::new(), Vec::new());
    }
    let Ok((embedder, _probe)) = build_embedder_auto(
        Some(&state.config.workspace_root),
        &state.config.embedder_selection,
    ) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(resp) = index.search(query, top_k, SearchMode::Hybrid, embedder.as_ref()) else {
        return (Vec::new(), Vec::new());
    };

    let mut metas = Vec::with_capacity(resp.hits.len());
    let mut snippets = Vec::with_capacity(resp.hits.len());
    for hit in resp.hits {
        let safe_snippet = redact_secret_like(&hit.snippet).redacted_text;
        snippets.push(format!(
            "[{} — {}]\n{}",
            hit.rel_path, hit.heading, safe_snippet
        ));
        metas.push(RecalledMemoryMeta {
            rel_path: hit.rel_path,
            heading: hit.heading,
            kind: hit.kind.as_str().to_owned(),
            score: hit.score,
            snippet: safe_snippet,
        });
    }
    (metas, snippets)
}

fn format_sse_event(event: &str, payload: &Value) -> Bytes {
    let data = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_owned());
    Bytes::from(format!("event: {event}\ndata: {data}\n\n"))
}

pub async fn handle_chat(
    State(state): State<WebState>,
    Json(req): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let (user_messages, latest_user_query, recall_top_k) = validate_chat_request(&req)?;

    let state_for_blocking = state.clone();
    let session_id_for_loop = req.session_id.clone();
    let messages_for_loop = user_messages.clone();
    let (recalled_meta, upstream_messages, prepared_loop) = tokio::task::spawn_blocking(move || {
        let (metas, snippets) =
            recall_memories_sync(&state_for_blocking, &latest_user_query, recall_top_k);
        let snippet_refs: Vec<&str> = snippets.iter().map(String::as_str).collect();
        let bundle = IdentityBundle::load(&state_for_blocking.config.memory_dir);
        let split = assemble_split_prompt(&bundle, PromptMode::Chat, &snippet_refs);

        let prepared = if let Some(sid) = session_id_for_loop
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            match StateDb::open(&state_for_blocking.config.state_db) {
                Ok(mut db) if !db.is_read_only() => {
                    prepare_chat_turn(&mut db, Some(sid), &split, &messages_for_loop)?
                }
                _ => None,
            }
        } else {
            None
        };

        let upstream = if let Some(ref p) = prepared {
            p.upstream_messages.clone()
        } else {
            let mut msgs = Vec::with_capacity(messages_for_loop.len() + 1);
            msgs.push(json!({
                "role": "system",
                "content": split.static_system_prefix,
            }));
            if let Some((first, rest)) = messages_for_loop.split_first() {
                if first.get("role").and_then(Value::as_str) == Some("user")
                    && !split.dynamic_step_context.trim().is_empty()
                {
                    let content = first.get("content").and_then(Value::as_str).unwrap_or("");
                    msgs.push(json!({
                        "role": "user",
                        "content": format!("{}\n\n{content}", split.dynamic_step_context.trim()),
                    }));
                } else {
                    if !split.dynamic_step_context.trim().is_empty() {
                        msgs.push(json!({
                            "role": "user",
                            "content": split.dynamic_step_context.trim(),
                        }));
                    }
                    msgs.push(first.clone());
                }
                msgs.extend(rest.iter().cloned());
            } else if !split.dynamic_step_context.trim().is_empty() {
                msgs.push(json!({
                    "role": "user",
                    "content": split.dynamic_step_context.trim(),
                }));
            }
            msgs
        };

        Ok::<_, ApiError>((metas, upstream, prepared))
    })
    .await
    .map_err(|err| ApiError::internal("internal_error", format!("prompt assembly failed: {err}")))??;

    let mut payload = json!({
        "model": state.config.model_alias,
        "messages": upstream_messages,
        "stream": true,
    });
    if let Some(sid) = req.session_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("user".to_owned(), Value::String(sid.to_owned()));
        }
    }

    let url = state.proxy_chat_completions_url();
    let started_at = Instant::now();
    let mut upstream_req = state
        .chat_client
        .post(&url)
        .header(header::CONTENT_TYPE, "application/json")
        .json(&payload);
    if let Some(ref p) = prepared_loop {
        upstream_req = upstream_req
            .header(LOOP_RUN_ID_HEADER, &p.state.run_id)
            .header(STEP_INDEX_HEADER, p.active_step_index.to_string());
    }
    if let Some(key) = state.config.api_key.as_deref().filter(|k| !k.is_empty()) {
        upstream_req = upstream_req.bearer_auth(key);
    }

    let upstream_resp = upstream_req.send().await.map_err(|err| {
        ApiError::bad_gateway(
            "upstream_unreachable",
            format!(
                "failed to reach local proxy: {}",
                redact_secret_like(&err.to_string()).redacted_text
            ),
        )
    })?;

    let trace_id = upstream_resp
        .headers()
        .get(TRACE_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let upstream_status = upstream_resp.status();
    if !upstream_status.is_success() {
        let body_text = upstream_resp.text().await.unwrap_or_default();
        let redacted = redact_secret_like(&body_text).redacted_text;
        return Err(ApiError::bad_gateway(
            "upstream_error",
            format!("proxy returned HTTP {}: {}", upstream_status.as_u16(), redacted),
        ));
    }

    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(32);
    let trace_id_for_header = trace_id.clone();
    let state_for_finalize = state.clone();

    tokio::spawn(async move {
        let meta = json!({
            "trace_id": trace_id,
            "recalled": recalled_meta,
        });
        if tx.send(Ok(format_sse_event("meta", &meta))).await.is_err() {
            return;
        }

        let mut byte_stream = upstream_resp.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::new();
        let mut finish_reason: Option<String> = None;
        let mut errored = false;
        let mut assistant_acc = String::new();
        let mut ttft_ms: Option<i64> = None;
        let mut prompt_tokens_actual: Option<i64> = None;
        let mut completion_tokens_actual: Option<i64> = None;
        let mut cached_tokens_actual: Option<i64> = None;

        let process_line = |line: &str,
                            finish_reason: &mut Option<String>,
                            out: &mut Vec<Bytes>,
                            errored: &mut bool,
                            assistant_acc: &mut String,
                            ttft_ms: &mut Option<i64>,
                            prompt_tokens_actual: &mut Option<i64>,
                            completion_tokens_actual: &mut Option<i64>,
                            cached_tokens_actual: &mut Option<i64>| {
            let trimmed = line.strip_suffix('\r').unwrap_or(line);
            if trimmed.is_empty() || trimmed.starts_with(':') {
                return;
            }
            let Some(data_raw) = trimmed.strip_prefix("data:") else {
                return;
            };
            let data = data_raw.trim_start();
            if data == "[DONE]" {
                return;
            }
            let Ok(parsed) = serde_json::from_str::<Value>(data) else {
                return;
            };
            if let Some(usage) = parsed.get("usage") {
                if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_i64) {
                    *prompt_tokens_actual = Some(pt);
                }
                if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_i64) {
                    *completion_tokens_actual = Some(ct);
                }
                if let Some(c) = usage
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(Value::as_i64)
                {
                    *cached_tokens_actual = Some(c);
                }
            }
            if cached_tokens_actual.is_none() {
                if let Some(c) = parsed
                    .get("timings")
                    .and_then(|t| t.get("cache_n"))
                    .and_then(Value::as_i64)
                {
                    *cached_tokens_actual = Some(c);
                }
            }
            if let Some(err_val) = parsed.get("error") {
                let err_msg = err_val
                    .get("message")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| err_val.to_string());
                *errored = true;
                out.push(format_sse_event(
                    "error",
                    &json!({ "error": redact_secret_like(&err_msg).redacted_text }),
                ));
                return;
            }
            if let Some(choice) = parsed
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
            {
                if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                    if !reason.is_empty() {
                        *finish_reason = Some(reason.to_owned());
                    }
                }
                if let Some(content) = choice
                    .get("delta")
                    .and_then(|d| d.get("content"))
                    .and_then(Value::as_str)
                {
                    if !content.is_empty() {
                        if ttft_ms.is_none() {
                            *ttft_ms = Some(started_at.elapsed().as_millis() as i64);
                        }
                        if assistant_acc.len() < MAX_CHAT_MESSAGE_BYTES {
                            assistant_acc.push_str(content);
                        }
                        out.push(format_sse_event("delta", &json!({ "content": content })));
                    }
                }
            }
        };

        while let Some(chunk_res) = byte_stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    // Reject unbounded newline-free chunks before letting line_buf grow freely.
                    let mut remaining = &chunk[..];
                    while !remaining.is_empty() {
                        if let Some(pos) = remaining.iter().position(|&b| b == b'\n') {
                            if line_buf.len().saturating_add(pos) > MAX_SSE_LINE_BYTES {
                                let _ = tx
                                    .send(Ok(format_sse_event(
                                        "error",
                                        &json!({ "error": "upstream SSE line exceeded 128 KiB limit" }),
                                    )))
                                    .await;
                                return;
                            }
                            line_buf.extend_from_slice(&remaining[..pos]);
                            remaining = &remaining[pos + 1..];
                            let line = String::from_utf8_lossy(&line_buf);
                            let mut events = Vec::new();
                            process_line(
                                &line,
                                &mut finish_reason,
                                &mut events,
                                &mut errored,
                                &mut assistant_acc,
                                &mut ttft_ms,
                                &mut prompt_tokens_actual,
                                &mut completion_tokens_actual,
                                &mut cached_tokens_actual,
                            );
                            line_buf.clear();
                            for ev in events {
                                if tx.send(Ok(ev)).await.is_err() {
                                    return;
                                }
                            }
                            if errored {
                                return;
                            }
                        } else {
                            if line_buf.len().saturating_add(remaining.len()) > MAX_SSE_LINE_BYTES {
                                let _ = tx
                                    .send(Ok(format_sse_event(
                                        "error",
                                        &json!({ "error": "upstream SSE line exceeded 128 KiB limit" }),
                                    )))
                                    .await;
                                return;
                            }
                            line_buf.extend_from_slice(remaining);
                            remaining = &[];
                        }
                    }
                }
                Err(err) => {
                    let msg = redact_secret_like(&err.to_string()).redacted_text;
                    let _ = tx
                        .send(Ok(format_sse_event(
                            "error",
                            &json!({ "error": format!("upstream stream interrupted: {msg}") }),
                        )))
                        .await;
                    return;
                }
            }
        }

        if !line_buf.is_empty() {
            if line_buf.len() > MAX_SSE_LINE_BYTES {
                let _ = tx
                    .send(Ok(format_sse_event(
                        "error",
                        &json!({ "error": "upstream SSE line exceeded 128 KiB limit" }),
                    )))
                    .await;
                return;
            }
            let line = String::from_utf8_lossy(&line_buf);
            let mut events = Vec::new();
            process_line(
                &line,
                &mut finish_reason,
                &mut events,
                &mut errored,
                &mut assistant_acc,
                &mut ttft_ms,
                &mut prompt_tokens_actual,
                &mut completion_tokens_actual,
                &mut cached_tokens_actual,
            );
            for ev in events {
                if tx.send(Ok(ev)).await.is_err() {
                    return;
                }
            }
            if errored {
                return;
            }
        }

        if let Some(prepared) = prepared_loop {
            let total_ms = started_at.elapsed().as_millis() as i64;
            if let Err(err) = finalize_chat_turn(
                &state_for_finalize,
                prepared,
                &assistant_acc,
                prompt_tokens_actual,
                completion_tokens_actual,
                cached_tokens_actual,
                ttft_ms,
                total_ms,
            )
            .await
            {
                eprintln!("WARNING: chat loop finalize failed: {err}");
            }
        }

        let done = json!({
            "trace_id": trace_id,
            "finish_reason": finish_reason,
        });
        let _ = tx.send(Ok(format_sse_event("done", &done))).await;
    });

    let mut response = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    response.headers_mut().insert(
        "x-accel-buffering",
        HeaderValue::from_static("no"),
    );
    if let Some(tid) = trace_id_for_header {
        if let Ok(hv) = HeaderValue::from_str(&tid) {
            response.headers_mut().insert(TRACE_ID_HEADER, hv);
        }
    }
    Ok(response)
}
