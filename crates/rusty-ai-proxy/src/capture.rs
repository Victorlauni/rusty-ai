use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_db::InsertTraceRequest;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const DEFAULT_CAPTURE_LIMIT_BYTES: usize = 64 * 1024;
const MAX_SSE_LINE_BUFFER_BYTES: usize = 256 * 1024;

/// UTF-8-safe bounded floor char boundary helper (stable on rustc 1.84).
pub fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[derive(Debug, Clone)]
pub struct BoundedCapture {
    limit_bytes: usize,
    buffer: String,
    pub truncated: bool,
}

impl BoundedCapture {
    pub fn new(limit_bytes: usize) -> Self {
        Self {
            limit_bytes,
            buffer: String::new(),
            truncated: false,
        }
    }

    pub fn from_bytes(bytes: &[u8], limit_bytes: usize) -> Self {
        let mut cap = Self::new(limit_bytes);
        if bytes.len() <= limit_bytes {
            let text = String::from_utf8_lossy(bytes);
            cap.push_str(&text);
        } else {
            let prefix = String::from_utf8_lossy(&bytes[..limit_bytes]);
            cap.push_str(&prefix);
            cap.truncated = true;
        }
        cap
    }

    pub fn push_str(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if self.buffer.len() >= self.limit_bytes {
            self.truncated = true;
            return;
        }
        let remaining = self.limit_bytes - self.buffer.len();
        if chunk.len() <= remaining {
            self.buffer.push_str(chunk);
        } else {
            let end = floor_char_boundary(chunk, remaining);
            self.buffer.push_str(&chunk[..end]);
            self.truncated = true;
        }
    }

    pub fn as_str(&self) -> &str {
        &self.buffer
    }

    pub fn into_non_empty(self) -> Option<String> {
        if self.buffer.is_empty() {
            None
        } else {
            Some(self.buffer)
        }
    }
}

#[derive(Debug, Clone, Default)]
struct ToolCallAcc {
    id: Option<String>,
    kind: Option<String>,
    name: Option<String>,
    arguments: String,
}

#[derive(Debug)]
pub struct SseAccumulator {
    partial_line: Vec<u8>,
    dropping_oversized_line: bool,
    pub model: Option<String>,
    pub content: BoundedCapture,
    tool_calls: BTreeMap<usize, ToolCallAcc>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub saw_first_output: bool,
    pub tool_calls_truncated: bool,
    limit_bytes: usize,
}

impl SseAccumulator {
    pub fn new(limit_bytes: usize) -> Self {
        Self {
            partial_line: Vec::new(),
            dropping_oversized_line: false,
            model: None,
            content: BoundedCapture::new(limit_bytes),
            tool_calls: BTreeMap::new(),
            prompt_tokens: None,
            completion_tokens: None,
            saw_first_output: false,
            tool_calls_truncated: false,
            limit_bytes,
        }
    }

    /// Feed a raw SSE byte chunk. Returns `true` if this chunk triggered the first output delta.
    pub fn feed_bytes(&mut self, chunk: &[u8]) -> bool {
        let was_seen = self.saw_first_output;
        for &b in chunk {
            if b == b'\n' {
                if !self.dropping_oversized_line {
                    let line_bytes = std::mem::take(&mut self.partial_line);
                    self.process_line(&line_bytes);
                } else {
                    self.partial_line.clear();
                    self.dropping_oversized_line = false;
                }
            } else if !self.dropping_oversized_line {
                if self.partial_line.len() < MAX_SSE_LINE_BUFFER_BYTES {
                    self.partial_line.push(b);
                } else {
                    self.partial_line.clear();
                    self.dropping_oversized_line = true;
                    self.content.truncated = true;
                }
            }
        }
        !was_seen && self.saw_first_output
    }

    pub fn finish(&mut self) {
        if !self.dropping_oversized_line && !self.partial_line.is_empty() {
            let line_bytes = std::mem::take(&mut self.partial_line);
            self.process_line(&line_bytes);
        }
    }

    fn process_line(&mut self, raw: &[u8]) {
        let text = String::from_utf8_lossy(raw);
        let line = text.trim_end_matches('\r');
        if line.is_empty() || line.starts_with(':') {
            return;
        }
        let Some(rest) = line.strip_prefix("data:") else {
            return;
        };
        let payload = rest.trim_start();
        if payload.is_empty() || payload == "[DONE]" {
            return;
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return;
        };
        self.process_json_event(&value);
    }

    fn process_json_event(&mut self, value: &Value) {
        if self.model.is_none() {
            if let Some(m) = value.get("model").and_then(Value::as_str) {
                self.model = Some(m.to_owned());
            }
        }
        if let Some(usage) = value.get("usage") {
            if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_i64) {
                self.prompt_tokens = Some(pt);
            }
            if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_i64) {
                self.completion_tokens = Some(ct);
            }
        }
        let Some(choice) = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        else {
            return;
        };

        if let Some(delta) = choice.get("delta") {
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                if !c.is_empty() {
                    self.saw_first_output = true;
                    self.content.push_str(c);
                }
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    self.saw_first_output = true;
                    let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let entry = self.tool_calls.entry(idx).or_default();
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        entry.id = Some(id.to_owned());
                    }
                    if let Some(kind) = tc.get("type").and_then(Value::as_str) {
                        entry.kind = Some(kind.to_owned());
                    }
                    if let Some(func) = tc.get("function") {
                        if let Some(name) = func.get("name").and_then(Value::as_str) {
                            entry.name = Some(name.to_owned());
                        }
                        if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                            if entry.arguments.len() + args.len() <= self.limit_bytes {
                                entry.arguments.push_str(args);
                            } else {
                                let rem = self.limit_bytes.saturating_sub(entry.arguments.len());
                                let end = floor_char_boundary(args, rem);
                                entry.arguments.push_str(&args[..end]);
                                self.tool_calls_truncated = true;
                            }
                        }
                    }
                }
            }
        } else if let Some(text) = choice.get("text").and_then(Value::as_str) {
            if !text.is_empty() {
                self.saw_first_output = true;
                self.content.push_str(text);
            }
        }
    }

    pub fn tool_calls_json(&mut self) -> Option<String> {
        if self.tool_calls.is_empty() {
            return None;
        }
        let arr: Vec<Value> = self
            .tool_calls
            .values()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": tc.kind.as_deref().unwrap_or("function"),
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                })
            })
            .collect();
        let raw = serde_json::to_string(&arr).ok()?;
        let cap = BoundedCapture::from_bytes(raw.as_bytes(), self.limit_bytes);
        if cap.truncated {
            self.tool_calls_truncated = true;
        }
        cap.into_non_empty()
    }
}

#[derive(Debug, Clone, Default)]
pub struct ParsedNonStreamingResponse {
    pub model: Option<String>,
    pub response_text: Option<String>,
    pub tool_calls_json: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub truncated: bool,
}

pub fn parse_non_streaming_response(
    body: &[u8],
    limit_bytes: usize,
) -> ParsedNonStreamingResponse {
    if let Ok(value) = serde_json::from_slice::<Value>(body) {
        let model = value.get("model").and_then(Value::as_str).map(str::to_owned);
        let usage = value.get("usage");
        let prompt_tokens = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(Value::as_i64);
        let completion_tokens = usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(Value::as_i64);

        let choice = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first());

        let mut truncated = false;
        let response_text = choice
            .and_then(|c| {
                c.get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_str)
                    .or_else(|| c.get("text").and_then(Value::as_str))
            })
            .and_then(|text| {
                let cap = BoundedCapture::from_bytes(text.as_bytes(), limit_bytes);
                if cap.truncated {
                    truncated = true;
                }
                cap.into_non_empty()
            });

        let tool_calls_json = choice
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("tool_calls"))
            .and_then(|tc| serde_json::to_string(tc).ok())
            .and_then(|raw| {
                let cap = BoundedCapture::from_bytes(raw.as_bytes(), limit_bytes);
                if cap.truncated {
                    truncated = true;
                }
                cap.into_non_empty()
            });

        return ParsedNonStreamingResponse {
            model,
            response_text,
            tool_calls_json,
            prompt_tokens,
            completion_tokens,
            truncated,
        };
    }

    let cap = BoundedCapture::from_bytes(body, limit_bytes);
    let truncated = cap.truncated;
    ParsedNonStreamingResponse {
        model: None,
        response_text: cap.into_non_empty(),
        tool_calls_json: None,
        prompt_tokens: None,
        completion_tokens: None,
        truncated,
    }
}

pub struct TraceBuildParams<'a> {
    pub session_id: String,
    pub endpoint: &'a str,
    pub model: Option<String>,
    pub request_json: Option<String>,
    pub response_text: Option<String>,
    pub tool_calls_json: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub ttft_ms: Option<i64>,
    pub total_ms: i64,
    pub free_vram_mib: Option<i64>,
    pub truncated: bool,
    pub status: &'a str,
    pub error_text: Option<String>,
}

fn redact_opt(opt: Option<String>) -> Option<String> {
    opt.map(|s| redact_secret_like(&s).redacted_text)
}

/// Apply `redact_secret_like` to all captured payloads before persistence to SQLite.
pub fn build_redacted_trace_request(p: TraceBuildParams<'_>) -> InsertTraceRequest {
    InsertTraceRequest {
        created_at_ms: None,
        session_id: Some(p.session_id),
        source: "proxy".to_owned(),
        model: p.model,
        endpoint: Some(p.endpoint.to_owned()),
        request_json: redact_opt(p.request_json),
        response_text: redact_opt(p.response_text),
        tool_calls_json: redact_opt(p.tool_calls_json),
        prompt_tokens: p.prompt_tokens,
        completion_tokens: p.completion_tokens,
        ttft_ms: p.ttft_ms,
        total_ms: Some(p.total_ms),
        free_vram_mib: p.free_vram_mib,
        truncated: p.truncated,
        status: p.status.to_owned(),
        error_text: redact_opt(p.error_text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_capture_truncates_utf8_safely() {
        let mut cap = BoundedCapture::new(5);
        cap.push_str("aé"); // 3 bytes
        cap.push_str("🚀b"); // 4-byte emoji exceeds remaining 2 bytes
        assert!(cap.truncated);
        assert_eq!(cap.as_str(), "aé");
    }

    #[test]
    fn sse_accumulator_assembles_content_tool_calls_and_usage() {
        let mut acc = SseAccumulator::new(1024);
        let c1 = b"data: {\"model\":\"qwen\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n";
        let c2 = b"data: {\"choices\":[{\"delta\":{\"content\":\"lo!\"}}]}\n\n";
        let c3 = b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"ping\",\"arguments\":\"{\\\"x\\\":\"}}]}}]}\n\n";
        let c4 = b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"1}\"}}]}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\ndata: [DONE]\n\n";

        assert!(acc.feed_bytes(c1));
        assert!(!acc.feed_bytes(c2));
        acc.feed_bytes(c3);
        acc.feed_bytes(c4);
        acc.finish();

        assert_eq!(acc.model.as_deref(), Some("qwen"));
        assert_eq!(acc.content.as_str(), "Hello!");
        assert_eq!(acc.prompt_tokens, Some(10));
        assert_eq!(acc.completion_tokens, Some(5));
        let tc = acc.tool_calls_json().unwrap();
        assert!(tc.contains("call_1"));
        assert!(tc.contains("ping"));
        assert!(tc.contains("{\\\"x\\\":1}"));
    }
}
