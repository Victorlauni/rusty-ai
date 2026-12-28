use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_db::InsertTraceRequest;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const DEFAULT_CAPTURE_LIMIT_BYTES: usize = 64 * 1024;
const MAX_SSE_LINE_BUFFER_BYTES: usize = 256 * 1024;
const REDACTION_OVERHANG_BYTES: usize = 8 * 1024;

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

    /// Redact secrets on the FULL payload BEFORE truncating to `limit_bytes`
    /// so secrets straddling the truncation boundary cannot be bisected.
    pub fn from_redacted_bytes(bytes: &[u8], limit_bytes: usize) -> Self {
        let text = String::from_utf8_lossy(bytes);
        let redacted = redact_secret_like(&text).redacted_text;
        let cap = Self::from_bytes(redacted.as_bytes(), limit_bytes);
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
    pub reasoning: BoundedCapture,
    tool_calls: BTreeMap<usize, ToolCallAcc>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    cached_tokens_from_usage: bool,
    pub prompt_ms: Option<i64>,
    pub predicted_ms: Option<i64>,
    pub saw_first_output: bool,
    pub tool_calls_truncated: bool,
    limit_bytes: usize,
}

fn parse_non_neg_i64(val: Option<&Value>) -> Option<i64> {
    val?.as_i64().filter(|&n| n >= 0)
}

fn parse_rounded_ms(val: Option<&Value>) -> Option<i64> {
    val?.as_f64()
        .filter(|x| x.is_finite() && *x >= 0.0)
        .map(|x| x.round() as i64)
}

pub fn combine_reasoning_and_content(
    content: Option<&str>,
    reasoning: Option<&str>,
    limit_bytes: usize,
    already_truncated: bool,
) -> (Option<String>, bool) {
    let content = content.filter(|s| !s.is_empty());
    let reasoning = reasoning.filter(|s| !s.is_empty());
    let combined = match (content, reasoning) {
        (Some(c), None) => c.to_owned(),
        (None, Some(r)) => format!("<think>{r}</think>"),
        (Some(c), Some(r)) => format!("<think>{r}</think>\n{c}"),
        (None, None) => return (None, already_truncated),
    };
    let redacted = redact_secret_like(&combined).redacted_text;
    let cap = BoundedCapture::from_bytes(redacted.as_bytes(), limit_bytes);
    let truncated = already_truncated || cap.truncated;
    (cap.into_non_empty(), truncated)
}

impl SseAccumulator {
    pub fn new(limit_bytes: usize) -> Self {
        let buffer_cap = limit_bytes.saturating_add(REDACTION_OVERHANG_BYTES);
        Self {
            partial_line: Vec::new(),
            dropping_oversized_line: false,
            model: None,
            content: BoundedCapture::new(buffer_cap),
            reasoning: BoundedCapture::new(buffer_cap),
            tool_calls: BTreeMap::new(),
            prompt_tokens: None,
            completion_tokens: None,
            cached_tokens: None,
            cached_tokens_from_usage: false,
            prompt_ms: None,
            predicted_ms: None,
            saw_first_output: false,
            tool_calls_truncated: false,
            limit_bytes,
        }
    }

    pub fn take_response_text(&mut self) -> (Option<String>, bool) {
        let content = std::mem::replace(&mut self.content, BoundedCapture::new(0));
        let reasoning = std::mem::replace(&mut self.reasoning, BoundedCapture::new(0));
        let already_truncated = content.truncated || reasoning.truncated;
        combine_reasoning_and_content(
            Some(content.as_str()),
            Some(reasoning.as_str()),
            self.limit_bytes,
            already_truncated,
        )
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
            if let Some(cached) = parse_non_neg_i64(
                usage
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens")),
            ) {
                self.cached_tokens = Some(cached);
                self.cached_tokens_from_usage = true;
            }
        }
        if let Some(timings) = value.get("timings") {
            if !self.cached_tokens_from_usage {
                if let Some(cache_n) = parse_non_neg_i64(timings.get("cache_n")) {
                    self.cached_tokens = Some(cache_n);
                }
            }
            if let Some(pm) = parse_rounded_ms(timings.get("prompt_ms")) {
                self.prompt_ms = Some(pm);
            }
            if let Some(pred) = parse_rounded_ms(timings.get("predicted_ms")) {
                self.predicted_ms = Some(pred);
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
            if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                if !r.is_empty() {
                    self.saw_first_output = true;
                    self.reasoning.push_str(r);
                }
            }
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
                            let arg_cap = self.limit_bytes.saturating_add(REDACTION_OVERHANG_BYTES);
                            if entry.arguments.len() + args.len() <= arg_cap {
                                entry.arguments.push_str(args);
                            } else {
                                let rem = arg_cap.saturating_sub(entry.arguments.len());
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
        let cap = BoundedCapture::from_redacted_bytes(raw.as_bytes(), self.limit_bytes);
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
    pub cached_tokens: Option<i64>,
    pub prompt_ms: Option<i64>,
    pub predicted_ms: Option<i64>,
    pub truncated: bool,
}

pub fn parse_non_streaming_response(
    body: &[u8],
    limit_bytes: usize,
) -> ParsedNonStreamingResponse {
    if let Ok(value) = serde_json::from_slice::<Value>(body) {
        let model = value.get("model").and_then(Value::as_str).map(str::to_owned);
        let usage = value.get("usage");
        let timings = value.get("timings");
        let prompt_tokens = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(Value::as_i64);
        let completion_tokens = usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(Value::as_i64);
        let cached_tokens = parse_non_neg_i64(
            usage
                .and_then(|u| u.get("prompt_tokens_details"))
                .and_then(|d| d.get("cached_tokens")),
        )
        .or_else(|| parse_non_neg_i64(timings.and_then(|t| t.get("cache_n"))));
        let prompt_ms = parse_rounded_ms(timings.and_then(|t| t.get("prompt_ms")));
        let predicted_ms = parse_rounded_ms(timings.and_then(|t| t.get("predicted_ms")));

        let choice = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first());

        let content_raw = choice.and_then(|c| {
            c.get("message")
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .or_else(|| c.get("text").and_then(Value::as_str))
        });
        let reasoning_raw = choice
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("reasoning_content"))
            .and_then(Value::as_str);

        let (response_text, mut truncated) =
            combine_reasoning_and_content(content_raw, reasoning_raw, limit_bytes, false);

        let tool_calls_json = choice
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("tool_calls"))
            .and_then(|tc| serde_json::to_string(tc).ok())
            .and_then(|raw| {
                let cap = BoundedCapture::from_redacted_bytes(raw.as_bytes(), limit_bytes);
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
            cached_tokens,
            prompt_ms,
            predicted_ms,
            truncated,
        };
    }

    let cap = BoundedCapture::from_redacted_bytes(body, limit_bytes);
    let truncated = cap.truncated;
    ParsedNonStreamingResponse {
        model: None,
        response_text: cap.into_non_empty(),
        tool_calls_json: None,
        prompt_tokens: None,
        completion_tokens: None,
        cached_tokens: None,
        prompt_ms: None,
        predicted_ms: None,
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
    pub cached_tokens: Option<i64>,
    pub prompt_ms: Option<i64>,
    pub predicted_ms: Option<i64>,
    pub loop_run_id: Option<String>,
    pub step_index: Option<i64>,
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
        loop_run_id: p.loop_run_id,
        step_index: p.step_index,
        cached_tokens: p.cached_tokens,
        prompt_ms: p.prompt_ms,
        predicted_ms: p.predicted_ms,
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

    #[test]
    fn non_streaming_captures_reasoning_only_and_reasoning_plus_content() {
        let thinking_only_empty = serde_json::json!({
            "model": "qwen3.5",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me analyze step 1..."
                },
                "finish_reason": "length"
            }]
        });
        let p1 = parse_non_streaming_response(thinking_only_empty.to_string().as_bytes(), 1024);
        assert_eq!(
            p1.response_text.as_deref(),
            Some("<think>Let me analyze step 1...</think>")
        );
        assert!(!p1.truncated);

        let thinking_only_null = serde_json::json!({
            "model": "qwen3.5",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "reasoning_content": "Only thought."
                }
            }]
        });
        let p2 = parse_non_streaming_response(thinking_only_null.to_string().as_bytes(), 1024);
        assert_eq!(p2.response_text.as_deref(), Some("<think>Only thought.</think>"));

        let both = serde_json::json!({
            "model": "qwen3.5",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "42",
                    "reasoning_content": "6 * 7 = 42"
                }
            }]
        });
        let p3 = parse_non_streaming_response(both.to_string().as_bytes(), 1024);
        assert_eq!(p3.response_text.as_deref(), Some("<think>6 * 7 = 42</think>\n42"));
    }

    #[test]
    fn sse_accumulator_captures_reasoning_content_and_triggers_ttft() {
        let mut only_think = SseAccumulator::new(1024);
        let t1 = b"data: {\"model\":\"qwen3.5\",\"choices\":[{\"delta\":{\"reasoning_content\":\"Hmm \"}}]}\n\n";
        let t2 = b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"still thinking\"}}]}\n\ndata: [DONE]\n\n";
        assert!(only_think.feed_bytes(t1));
        assert!(!only_think.feed_bytes(t2));
        only_think.finish();
        let (text1, trunc1) = only_think.take_response_text();
        assert_eq!(text1.as_deref(), Some("<think>Hmm still thinking</think>"));
        assert!(!trunc1);

        let mut both = SseAccumulator::new(1024);
        let b1 = b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"check\"}}]}\n\n";
        let b2 = b"data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n";
        assert!(both.feed_bytes(b1));
        assert!(!both.feed_bytes(b2));
        both.finish();
        let (text2, trunc2) = both.take_response_text();
        assert_eq!(text2.as_deref(), Some("<think>check</think>\ndone"));
        assert!(!trunc2);
    }

    #[test]
    fn redaction_runs_before_truncation_at_boundary() {
        let secret = ["sk", "-", "ant", "-", "boundarySECRET1234567890abcdef"].concat();
        let prefix = "A".repeat(40);
        let payload = format!("{prefix}{secret} tail");
        let cap = BoundedCapture::from_redacted_bytes(payload.as_bytes(), 55);
        assert!(cap.truncated);
        assert!(!cap.as_str().contains("sk-ant-"));
        assert!(!cap.as_str().contains("boundarySECRET"));
        assert!(cap.as_str().starts_with(&prefix));
        assert!(cap.as_str().contains("[REDACTED:"));
    }

    #[test]
    fn captures_llama_timings_and_cached_tokens_usage_precedence() {
        // Non-streaming with timings.cache_n fallback (no usage.prompt_tokens_details).
        let ns_timings = json!({
            "model": "qwen3.5",
            "choices": [{ "message": { "role": "assistant", "content": "ok" } }],
            "usage": { "prompt_tokens": 200, "completion_tokens": 10 },
            "timings": { "cache_n": 150, "prompt_ms": 42.7, "predicted_ms": 118.2 }
        });
        let p1 = parse_non_streaming_response(ns_timings.to_string().as_bytes(), 1024);
        assert_eq!(p1.cached_tokens, Some(150));
        assert_eq!(p1.prompt_ms, Some(43));
        assert_eq!(p1.predicted_ms, Some(118));

        // Non-streaming with explicit usage.prompt_tokens_details.cached_tokens wins over cache_n.
        let ns_usage = json!({
            "model": "qwen3.5",
            "choices": [{ "message": { "role": "assistant", "content": "ok" } }],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 10,
                "prompt_tokens_details": { "cached_tokens": 180 }
            },
            "timings": { "cache_n": 150, "prompt_ms": 10.4, "predicted_ms": 50.6 }
        });
        let p2 = parse_non_streaming_response(ns_usage.to_string().as_bytes(), 1024);
        assert_eq!(p2.cached_tokens, Some(180));
        assert_eq!(p2.prompt_ms, Some(10));
        assert_eq!(p2.predicted_ms, Some(51));

        // SSE chunk without choices still records timings & cached_tokens.
        let mut acc = SseAccumulator::new(1024);
        acc.feed_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");
        acc.feed_bytes(b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":2},\"timings\":{\"cache_n\":77,\"prompt_ms\":19.6,\"predicted_ms\":88.1}}\n\ndata: [DONE]\n\n");
        acc.finish();
        assert_eq!(acc.cached_tokens, Some(77));
        assert_eq!(acc.prompt_ms, Some(20));
        assert_eq!(acc.predicted_ms, Some(88));

        // Explicit usage.cached_tokens overrides prior timings.cache_n; later timings.cache_n does not overwrite usage.
        let mut acc2 = SseAccumulator::new(1024);
        acc2.feed_bytes(b"data: {\"choices\":[],\"timings\":{\"cache_n\":50}}\n\n");
        acc2.feed_bytes(b"data: {\"choices\":[],\"usage\":{\"prompt_tokens_details\":{\"cached_tokens\":88}}}\n\n");
        acc2.feed_bytes(b"data: {\"choices\":[],\"timings\":{\"cache_n\":12,\"prompt_ms\":-5.0,\"predicted_ms\":12.0}}\n\n");
        acc2.finish();
        assert_eq!(acc2.cached_tokens, Some(88));
        assert_eq!(acc2.prompt_ms, None); // negative ignored
        assert_eq!(acc2.predicted_ms, Some(12));
    }
}
