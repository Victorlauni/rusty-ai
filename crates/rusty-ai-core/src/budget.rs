use crate::release::{
    is_loopback_http_url, InferenceConfig, DEFAULT_ACTIVE_STEP_TOKEN_CAP,
    DEFAULT_HARD_RESET_TOKENS, DEFAULT_SOFT_COMPACT_TOKENS,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;

pub const DEFAULT_LLAMA_TOKENIZE_URL: &str = "http://127.0.0.1:8080/tokenize";
pub const DEFAULT_TEMPLATE_MARGIN_TOKENS: usize = 512;
pub const DEFAULT_GENERATION_RESERVE_TOKENS: usize = 3_500;
pub const DEFAULT_TOKENIZE_CACHE_CAPACITY: usize = 512;
pub const DEFAULT_TOKENIZE_TIMEOUT: Duration = Duration::from_millis(500);
const MAX_TOKENIZE_RESPONSE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BudgetError {
    #[error(
        "static prefix ({static_tokens} tokens) + max_tokens ({max_tokens}) + template margin ({template_margin}) exceeds active step cap ({active_step_cap})"
    )]
    StaticPrefixTooLarge {
        static_tokens: usize,
        max_tokens: usize,
        template_margin: usize,
        active_step_cap: usize,
    },
    #[error(
        "step budget exceeded: estimated prompt ({estimated_prompt_tokens}) + max_tokens ({max_tokens}) + template margin ({template_margin}) exceeds active step cap ({active_step_cap})"
    )]
    Exceeded {
        estimated_prompt_tokens: usize,
        max_tokens: usize,
        template_margin: usize,
        active_step_cap: usize,
    },
}

/// Conservative pure-Rust token count fallback: `ceil(bytes / 3.0)`.
///
/// Uses integer arithmetic so dense ASCII/JSON/code and UTF-8 payloads are not
/// underestimated and never suffer floating-point rounding drift.
pub fn estimate_tokens_fallback(text: &str) -> usize {
    text.len().div_ceil(3)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenSource {
    Exact,
    CacheHit,
    Fallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenCount {
    pub tokens: usize,
    pub source: TokenSource,
}

#[derive(Debug, Clone)]
struct ParsedLoopbackEndpoint {
    connect_host: String,
    host_header: String,
    port: u16,
    path: String,
}

fn parse_loopback_tokenize_url(raw: &str) -> Result<ParsedLoopbackEndpoint, String> {
    let trimmed = raw.trim();
    if trimmed
        .chars()
        .any(|c| c.is_ascii_control() || c.is_ascii_whitespace())
    {
        return Err(format!(
            "tokenize endpoint must not contain control characters or whitespace, got '{trimmed}'"
        ));
    }
    if !is_loopback_http_url(trimmed) {
        return Err(format!(
            "tokenize endpoint must be a strict loopback HTTP URL, got '{trimmed}'"
        ));
    }
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return Err(format!(
            "tokenize endpoint must use plain http:// on loopback, got '{trimmed}'"
        ));
    };

    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let clean_path = raw_path.split(['?', '#']).next().unwrap_or("");
    let path = if clean_path.is_empty() || clean_path == "/" {
        "/tokenize".to_owned()
    } else if clean_path.ends_with("/tokenize") {
        clean_path.to_owned()
    } else {
        format!("{}/tokenize", clean_path.trim_end_matches('/'))
    };

    let (connect_host, port) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6, after_close)) = after_open.split_once(']') else {
            return Err(format!("invalid IPv6 authority in '{trimmed}'"));
        };
        let port = if after_close.is_empty() {
            80
        } else {
            let Some(port_str) = after_close.strip_prefix(':') else {
                return Err(format!("invalid IPv6 port in '{trimmed}'"));
            };
            port_str
                .parse::<u16>()
                .map_err(|_| format!("invalid port '{port_str}' in '{trimmed}'"))?
        };
        (ipv6.to_owned(), port)
    } else {
        match authority.split_once(':') {
            Some((h, port_str)) => {
                let port = port_str
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port '{port_str}' in '{trimmed}'"))?;
                (h.to_owned(), port)
            }
            None => (authority.to_owned(), 80),
        }
    };

    Ok(ParsedLoopbackEndpoint {
        connect_host,
        host_header: authority.to_owned(),
        port,
        path,
    })
}

#[derive(Debug)]
struct LruTokenCache {
    capacity: usize,
    entries: HashMap<String, usize>,
    order: VecDeque<String>,
    hits: u64,
    misses: u64,
}

impl LruTokenCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            order: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    fn get(&mut self, key: &str) -> Option<usize> {
        let val = *self.entries.get(key)?;
        self.order.retain(|k| k != key);
        self.order.push_back(key.to_owned());
        self.hits = self.hits.saturating_add(1);
        Some(val)
    }

    fn record_miss(&mut self) {
        self.misses = self.misses.saturating_add(1);
    }

    fn insert(&mut self, key: String, value: usize) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.contains_key(&key) {
            self.order.retain(|k| k != &key);
        } else if self.entries.len() >= self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
    }

    fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity;
        while self.entries.len() > self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }
    }
}

/// Token counter backed by an optional loopback `llama-server /tokenize`
/// endpoint with a bounded SHA-256 LRU cache and conservative pure-Rust
/// `ceil(bytes / 3.0)` fallback when offline or unreachable.
#[derive(Debug, Clone)]
pub struct TokenEstimator {
    endpoint: Option<ParsedLoopbackEndpoint>,
    timeout: Duration,
    cache: Arc<Mutex<LruTokenCache>>,
}

impl Default for TokenEstimator {
    fn default() -> Self {
        Self::offline()
    }
}

impl TokenEstimator {
    pub fn offline() -> Self {
        Self {
            endpoint: None,
            timeout: DEFAULT_TOKENIZE_TIMEOUT,
            cache: Arc::new(Mutex::new(LruTokenCache::new(
                DEFAULT_TOKENIZE_CACHE_CAPACITY,
            ))),
        }
    }

    pub fn with_loopback_url(url: impl AsRef<str>) -> Result<Self, String> {
        let endpoint = parse_loopback_tokenize_url(url.as_ref())?;
        Ok(Self {
            endpoint: Some(endpoint),
            timeout: DEFAULT_TOKENIZE_TIMEOUT,
            cache: Arc::new(Mutex::new(LruTokenCache::new(
                DEFAULT_TOKENIZE_CACHE_CAPACITY,
            ))),
        })
    }

    pub fn with_cache_capacity(self, capacity: usize) -> Self {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.set_capacity(capacity);
        drop(guard);
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn cache_len(&self) -> usize {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).hits
    }

    pub fn cache_misses(&self) -> u64 {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).misses
    }

    pub fn count_tokens(&self, text: &str) -> usize {
        self.count_tokens_with_source(text).tokens
    }

    pub fn count_tokens_with_source(&self, text: &str) -> TokenCount {
        if text.is_empty() {
            return TokenCount {
                tokens: 0,
                source: TokenSource::Exact,
            };
        }

        let key = sha256_hex(text);
        {
            let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(tokens) = guard.get(&key) {
                return TokenCount {
                    tokens,
                    source: TokenSource::CacheHit,
                };
            }
            guard.record_miss();
        }

        if let Some(ref endpoint) = self.endpoint {
            if let Some(exact) = call_loopback_tokenize(endpoint, text, self.timeout) {
                let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                guard.insert(key, exact);
                return TokenCount {
                    tokens: exact,
                    source: TokenSource::Exact,
                };
            }
        }

        TokenCount {
            tokens: estimate_tokens_fallback(text),
            source: TokenSource::Fallback,
        }
    }
}

fn sha256_hex(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

fn resolve_loopback_addr(endpoint: &ParsedLoopbackEndpoint) -> Option<SocketAddr> {
    if endpoint.connect_host == "127.0.0.1" {
        return format!("127.0.0.1:{}", endpoint.port).parse().ok();
    }
    if endpoint.connect_host == "::1" {
        return format!("[::1]:{}", endpoint.port).parse().ok();
    }
    (endpoint.connect_host.as_str(), endpoint.port)
        .to_socket_addrs()
        .ok()?
        .find(|addr| addr.ip().is_loopback())
}

fn call_loopback_tokenize(
    endpoint: &ParsedLoopbackEndpoint,
    text: &str,
    timeout: Duration,
) -> Option<usize> {
    let addr = resolve_loopback_addr(endpoint)?;
    let body = serde_json::json!({ "content": text }).to_string();
    let request = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        endpoint.path,
        endpoint.host_header,
        body.len(),
        body
    );

    let mut stream = TcpStream::connect_timeout(&addr, timeout).ok()?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    stream.write_all(request.as_bytes()).ok()?;
    stream.flush().ok()?;

    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len().saturating_add(n) > MAX_TOKENIZE_RESPONSE_BYTES {
                    return None;
                }
                raw.extend_from_slice(&chunk[..n]);
            }
            Err(_) => return None,
        }
    }

    let resp_body = parse_http_200_body(&raw)?;
    let parsed: TokenizeResponse = serde_json::from_slice(&resp_body).ok()?;
    Some(parsed.tokens.len())
}

#[derive(Deserialize)]
struct TokenizeResponse {
    tokens: Vec<serde_json::Value>,
}

fn parse_http_200_body(raw: &[u8]) -> Option<Vec<u8>> {
    let header_end = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let header_bytes = &raw[..header_end];
    let body_bytes = &raw[header_end + 4..];

    let header_str = std::str::from_utf8(header_bytes).ok()?;
    let mut lines = header_str.lines();
    let status_line = lines.next()?;
    let status_code = status_line.split_whitespace().nth(1)?;
    if status_code != "200" {
        return None;
    }

    let is_chunked = lines.any(|line| {
        if let Some((name, val)) = line.split_once(':') {
            name.trim().eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
        } else {
            false
        }
    });

    if is_chunked {
        decode_chunked_body(body_bytes)
    } else {
        Some(body_bytes.to_vec())
    }
}

fn decode_chunked_body(mut input: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let crlf = input.windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&input[..crlf]).ok()?;
        let hex_part = size_line.split(';').next()?.trim();
        let size = usize::from_str_radix(hex_part, 16).ok()?;
        input = &input[crlf + 2..];
        if size == 0 {
            return Some(out);
        }
        let chunk_total = size.checked_add(2)?;
        if input.len() < chunk_total || out.len().saturating_add(size) > MAX_TOKENIZE_RESPONSE_BYTES
        {
            return None;
        }
        out.extend_from_slice(&input[..size]);
        if &input[size..chunk_total] != b"\r\n" {
            return None;
        }
        input = &input[chunk_total..];
    }
}

/// Hard per-step token budget envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepBudget {
    pub active_step_cap: usize,
    pub max_tokens: usize,
    pub template_margin: usize,
    pub soft_compact_tokens: usize,
    pub hard_reset_tokens: usize,
}

impl Default for StepBudget {
    fn default() -> Self {
        Self {
            active_step_cap: DEFAULT_ACTIVE_STEP_TOKEN_CAP as usize,
            max_tokens: DEFAULT_GENERATION_RESERVE_TOKENS,
            template_margin: DEFAULT_TEMPLATE_MARGIN_TOKENS,
            soft_compact_tokens: DEFAULT_SOFT_COMPACT_TOKENS as usize,
            hard_reset_tokens: DEFAULT_HARD_RESET_TOKENS as usize,
        }
    }
}

impl StepBudget {
    pub fn from_inference(cfg: &InferenceConfig, max_tokens: usize) -> Self {
        Self {
            active_step_cap: cfg.effective_active_step_token_cap() as usize,
            max_tokens,
            template_margin: DEFAULT_TEMPLATE_MARGIN_TOKENS,
            soft_compact_tokens: cfg.soft_compact_tokens as usize,
            hard_reset_tokens: cfg.hard_reset_tokens as usize,
        }
    }

    pub fn prompt_token_cap(&self) -> Option<usize> {
        let reserve = self.max_tokens.checked_add(self.template_margin)?;
        self.active_step_cap.checked_sub(reserve)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecalledHit {
    pub content: String,
    pub rrf_score: f64,
}

#[derive(Debug, Clone, Default)]
pub struct StepBudgetInput {
    pub static_prefix: String,
    pub state_header: String,
    pub completed_digests: Vec<String>,
    pub recall_hits: Vec<RecalledHit>,
    pub raw_turns: Vec<String>,
    pub active_task: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnforcedStepPrompt {
    pub static_prefix: String,
    pub dynamic_context: String,
    pub state_header: String,
    pub kept_completed_digests: Vec<String>,
    pub kept_recall_hits: Vec<RecalledHit>,
    pub kept_raw_turns: Vec<String>,
    pub active_task: String,
    pub static_tokens: usize,
    pub dynamic_tokens: usize,
    pub estimated_prompt_tokens: usize,
    pub max_tokens: usize,
    pub template_margin: usize,
    pub dropped_raw_turns: usize,
    pub dropped_recall_hits: usize,
    pub dropped_digests: usize,
    pub needs_soft_compact: bool,
    pub needs_hard_reset: bool,
}

fn render_dynamic_context(
    state_header: &str,
    completed_digests: &[String],
    recall_hits: &[RecalledHit],
    raw_turns: &[String],
    active_task: &str,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !state_header.trim().is_empty() {
        parts.push(state_header.trim().to_owned());
    }
    if !completed_digests.is_empty() {
        parts.push(completed_digests.join("\n"));
    }
    if !recall_hits.is_empty() {
        let joined = recall_hits
            .iter()
            .map(|h| h.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        parts.push(joined);
    }
    if !raw_turns.is_empty() {
        parts.push(raw_turns.join("\n\n"));
    }
    if !active_task.trim().is_empty() {
        parts.push(active_task.trim().to_owned());
    }
    parts.join("\n\n")
}

/// Find the lowest-RRF hit index deterministically; ties drop the later entry
/// first so earlier higher-priority hits survive.
fn lowest_rrf_index(hits: &[RecalledHit]) -> Option<usize> {
    let mut best_idx: Option<usize> = None;
    for (idx, hit) in hits.iter().enumerate() {
        match best_idx {
            None => best_idx = Some(idx),
            Some(prev) => {
                let ord = hit.rrf_score.total_cmp(&hits[prev].rrf_score);
                if ord.is_lt() || ord.is_eq() {
                    best_idx = Some(idx);
                }
            }
        }
    }
    best_idx
}

/// Enforce `est_prompt_tokens + max_tokens + template_margin <= active_step_cap`.
///
/// Deterministically trims whole dynamic items without bisecting `<<<...>>>`
/// fences in strict priority order:
/// 1. oldest raw turns (`raw_turns[0]`)
/// 2. lowest-RRF recall hits
/// 3. oldest completed digests (`completed_digests[0]`)
pub fn enforce_step_budget(
    input: &StepBudgetInput,
    budget: &StepBudget,
    estimator: &TokenEstimator,
) -> Result<EnforcedStepPrompt, BudgetError> {
    let static_tokens = estimator.count_tokens(&input.static_prefix);
    let Some(available_prompt_tokens) = budget.prompt_token_cap() else {
        return Err(BudgetError::StaticPrefixTooLarge {
            static_tokens,
            max_tokens: budget.max_tokens,
            template_margin: budget.template_margin,
            active_step_cap: budget.active_step_cap,
        });
    };

    if static_tokens > available_prompt_tokens {
        return Err(BudgetError::StaticPrefixTooLarge {
            static_tokens,
            max_tokens: budget.max_tokens,
            template_margin: budget.template_margin,
            active_step_cap: budget.active_step_cap,
        });
    }

    let mut kept_raw_turns = input.raw_turns.clone();
    let mut kept_recall_hits = input.recall_hits.clone();
    let mut kept_completed_digests = input.completed_digests.clone();

    let mut dropped_raw_turns = 0usize;
    let mut dropped_recall_hits = 0usize;
    let mut dropped_digests = 0usize;

    let mut dynamic_context = render_dynamic_context(
        &input.state_header,
        &kept_completed_digests,
        &kept_recall_hits,
        &kept_raw_turns,
        &input.active_task,
    );
    let mut dynamic_tokens = estimator.count_tokens(&dynamic_context);

    while static_tokens.saturating_add(dynamic_tokens) > available_prompt_tokens {
        if !kept_raw_turns.is_empty() {
            kept_raw_turns.remove(0);
            dropped_raw_turns += 1;
        } else if let Some(drop_idx) = lowest_rrf_index(&kept_recall_hits) {
            kept_recall_hits.remove(drop_idx);
            dropped_recall_hits += 1;
        } else if !kept_completed_digests.is_empty() {
            kept_completed_digests.remove(0);
            dropped_digests += 1;
        } else {
            return Err(BudgetError::Exceeded {
                estimated_prompt_tokens: static_tokens.saturating_add(dynamic_tokens),
                max_tokens: budget.max_tokens,
                template_margin: budget.template_margin,
                active_step_cap: budget.active_step_cap,
            });
        }

        dynamic_context = render_dynamic_context(
            &input.state_header,
            &kept_completed_digests,
            &kept_recall_hits,
            &kept_raw_turns,
            &input.active_task,
        );
        dynamic_tokens = estimator.count_tokens(&dynamic_context);
    }

    let estimated_prompt_tokens = static_tokens.saturating_add(dynamic_tokens);
    Ok(EnforcedStepPrompt {
        static_prefix: input.static_prefix.clone(),
        dynamic_context,
        state_header: input.state_header.clone(),
        kept_completed_digests,
        kept_recall_hits,
        kept_raw_turns,
        active_task: input.active_task.clone(),
        static_tokens,
        dynamic_tokens,
        estimated_prompt_tokens,
        max_tokens: budget.max_tokens,
        template_margin: budget.template_margin,
        dropped_raw_turns,
        dropped_recall_hits,
        dropped_digests,
        needs_soft_compact: estimated_prompt_tokens >= budget.soft_compact_tokens,
        needs_hard_reset: estimated_prompt_tokens >= budget.hard_reset_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::fence_untrusted;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn fallback_estimator_uses_ceil_bytes_over_three() {
        assert_eq!(estimate_tokens_fallback(""), 0);
        assert_eq!(estimate_tokens_fallback("a"), 1);
        assert_eq!(estimate_tokens_fallback("abc"), 1);
        assert_eq!(estimate_tokens_fallback("abcd"), 2);
        assert_eq!(estimate_tokens_fallback("abcdefghij"), 4);
        assert_eq!(estimate_tokens_fallback("🚀"), 2); // 4 UTF-8 bytes -> ceil(4/3) = 2
    }

    #[test]
    fn token_estimator_rejects_non_loopback_urls() {
        assert!(TokenEstimator::with_loopback_url("https://example.com/tokenize").is_err());
        assert!(TokenEstimator::with_loopback_url("http://127.0.0.1.evil.com:8080").is_err());
        assert!(TokenEstimator::with_loopback_url("http://user:pass@127.0.0.1:8080").is_err());
        assert!(TokenEstimator::with_loopback_url(
            "http://127.0.0.1:8080/x\r\nX-Injected: 1\r\n\r\nGET /tokenize"
        )
        .is_err());
        assert!(TokenEstimator::with_loopback_url("http://127.0.0.1:8080/bad\npath").is_err());
        assert!(TokenEstimator::with_loopback_url("http://127.0.0.1:8080/bad\0path").is_err());
        assert!(TokenEstimator::with_loopback_url("http://127.0.0.1:8080/bad path").is_err());
        assert!(TokenEstimator::with_loopback_url("http://127.0.0.1:8080/bad\tpath").is_err());
        assert!(TokenEstimator::with_loopback_url("http://127.0.0.1:8080").is_ok());
        assert!(TokenEstimator::with_loopback_url("http://localhost:8080/tokenize").is_ok());
        assert!(TokenEstimator::with_loopback_url("http://[::1]:8080").is_ok());
    }

    #[test]
    fn token_estimator_uses_mock_loopback_endpoint_and_caches_by_sha256() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);

        let handle = thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.starts_with("POST /tokenize HTTP/1.1"));
                let count = hits_srv.fetch_add(1, Ordering::SeqCst) + 1;
                let body = if count == 1 {
                    r#"{"tokens":[1,2,3,4,5]}"#
                } else {
                    r#"{"tokens":[10,20,30]}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let estimator = TokenEstimator::with_loopback_url(format!("http://{addr}"))
            .unwrap()
            .with_cache_capacity(2)
            .with_timeout(Duration::from_secs(2));

        let first = estimator.count_tokens_with_source("hello world exact");
        assert_eq!(first.tokens, 5);
        assert_eq!(first.source, TokenSource::Exact);
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // Same text -> SHA-256 cache hit without hitting HTTP server again.
        let cached = estimator.count_tokens_with_source("hello world exact");
        assert_eq!(cached.tokens, 5);
        assert_eq!(cached.source, TokenSource::CacheHit);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(estimator.cache_hits(), 1);
        assert_eq!(estimator.cache_misses(), 1);

        // Different text -> second HTTP request.
        let second = estimator.count_tokens_with_source("different text");
        assert_eq!(second.tokens, 3);
        assert_eq!(second.source, TokenSource::Exact);
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        assert_eq!(estimator.cache_len(), 2);

        handle.join().unwrap();
    }

    #[test]
    fn token_estimator_falls_back_when_offline_or_unreachable() {
        // Bind and immediately drop to guarantee connection refused on loopback.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let estimator = TokenEstimator::with_loopback_url(format!("http://{addr}"))
            .unwrap()
            .with_timeout(Duration::from_millis(200));

        let sample = "offline fallback sample text!!"; // 30 bytes -> 10 tokens
        let res = estimator.count_tokens_with_source(sample);
        assert_eq!(res.source, TokenSource::Fallback);
        assert_eq!(res.tokens, estimate_tokens_fallback(sample));
        assert_eq!(res.tokens, 10);
        // Fallback results must not poison the exact token cache.
        assert_eq!(estimator.cache_len(), 0);
    }

    #[test]
    fn chunked_tokenize_response_decodes_cleanly() {
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n14\r\n{\"tokens\":[1,2,3,4]}\r\n0\r\n\r\n";
        let body = parse_http_200_body(raw).unwrap();
        let parsed: TokenizeResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(parsed.tokens.len(), 4);
    }

    #[test]
    fn chunked_decode_rejects_overflow_sizes_without_panicking() {
        for size_hex in ["ffffffffffffffff", "fffffffffffffffe"] {
            let raw =
                format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{size_hex}\r\n");
            assert!(
                parse_http_200_body(raw.as_bytes()).is_none(),
                "expected None for overflowing chunk size {size_hex}"
            );
        }
    }

    #[test]
    fn enforce_step_budget_trims_in_priority_order_without_bisecting_fences() {
        let estimator = TokenEstimator::offline();
        let hit_low = RecalledHit {
            content: fence_untrusted("low rrf memory alpha beta gamma delta", 200).content,
            rrf_score: 0.01,
        };
        let hit_mid = RecalledHit {
            content: fence_untrusted("mid rrf memory epsilon zeta eta theta", 200).content,
            rrf_score: 0.05,
        };
        let hit_high = RecalledHit {
            content: fence_untrusted("high rrf memory iota kappa lambda mu", 200).content,
            rrf_score: 0.99,
        };

        let input = StepBudgetInput {
            static_prefix: "SOUL AND VALUES".to_owned(),
            state_header: "STATE".to_owned(),
            completed_digests: vec![
                "digest-1-oldest-summary-entry".to_owned(),
                "digest-2-newer-summary-entry".to_owned(),
            ],
            recall_hits: vec![hit_mid.clone(), hit_low.clone(), hit_high.clone()],
            raw_turns: vec![
                "turn-1-oldest raw conversation line padding".to_owned(),
                "turn-2-newer raw conversation line padding".to_owned(),
            ],
            active_task: "task".to_owned(),
        };

        let budget_full = StepBudget {
            active_step_cap: 500,
            max_tokens: 50,
            template_margin: 10,
            soft_compact_tokens: 40,
            hard_reset_tokens: 80,
        };
        let full = enforce_step_budget(&input, &budget_full, &estimator).unwrap();
        assert_eq!(full.dropped_raw_turns, 0);
        assert_eq!(full.dropped_recall_hits, 0);
        assert_eq!(full.dropped_digests, 0);

        // Tight cap: forces dropping all raw turns, then lowest-RRF recall hit(s), keeping high hit & digests.
        let target_prompt_cap = full.static_tokens
            + estimator.count_tokens(&render_dynamic_context(
                &input.state_header,
                &input.completed_digests,
                std::slice::from_ref(&hit_high),
                &[],
                &input.active_task,
            ));
        let budget_tight = StepBudget {
            active_step_cap: target_prompt_cap + 60,
            max_tokens: 50,
            template_margin: 10,
            soft_compact_tokens: 20,
            hard_reset_tokens: 40,
        };
        let trimmed = enforce_step_budget(&input, &budget_tight, &estimator).unwrap();
        assert!(
            trimmed.estimated_prompt_tokens + trimmed.max_tokens + trimmed.template_margin
                <= budget_tight.active_step_cap
        );
        assert_eq!(trimmed.dropped_raw_turns, 2);
        assert_eq!(trimmed.kept_raw_turns.len(), 0);
        assert!(trimmed.dropped_recall_hits >= 1);
        assert!(trimmed.kept_recall_hits.iter().any(|h| h.rrf_score == 0.99));
        assert!(!trimmed.kept_recall_hits.iter().any(|h| h.rrf_score == 0.01));
        assert_eq!(trimmed.dropped_digests, 0);
        assert!(trimmed.needs_soft_compact);
        assert!(trimmed.needs_hard_reset);

        // Verify all <<< ... >>> fences remain strictly balanced (never bisected).
        let open_count = trimmed
            .dynamic_context
            .lines()
            .filter(|l| *l == "<<<")
            .count();
        let close_count = trimmed
            .dynamic_context
            .lines()
            .filter(|l| *l == ">>>")
            .count();
        assert_eq!(open_count, close_count);
        assert!(open_count >= 1);

        // Even tighter: forces dropping digests too, leaving state + active_task only.
        let min_prompt_cap = full.static_tokens
            + estimator.count_tokens(&render_dynamic_context(
                &input.state_header,
                &[],
                &[],
                &[],
                &input.active_task,
            ));
        let budget_min = StepBudget {
            active_step_cap: min_prompt_cap + 60,
            max_tokens: 50,
            template_margin: 10,
            soft_compact_tokens: 100,
            hard_reset_tokens: 200,
        };
        let minimal = enforce_step_budget(&input, &budget_min, &estimator).unwrap();
        assert_eq!(minimal.dropped_raw_turns, 2);
        assert_eq!(minimal.dropped_recall_hits, 3);
        assert_eq!(minimal.dropped_digests, 2);
        assert!(
            minimal.estimated_prompt_tokens + minimal.max_tokens + minimal.template_margin
                <= budget_min.active_step_cap
        );
    }

    #[test]
    fn enforce_step_budget_errors_when_static_prefix_or_fixed_state_cannot_fit() {
        let estimator = TokenEstimator::offline();
        let big_static = "x".repeat(300); // 100 tokens
        let input = StepBudgetInput {
            static_prefix: big_static,
            state_header: "state".to_owned(),
            active_task: "task".to_owned(),
            ..Default::default()
        };
        let budget = StepBudget {
            active_step_cap: 120,
            max_tokens: 30,
            template_margin: 10,
            soft_compact_tokens: 50,
            hard_reset_tokens: 80,
        };
        assert!(matches!(
            enforce_step_budget(&input, &budget, &estimator),
            Err(BudgetError::StaticPrefixTooLarge { .. })
        ));

        let input_fixed_overflow = StepBudgetInput {
            static_prefix: "tiny".to_owned(),
            state_header: "s".repeat(300),
            active_task: "task".to_owned(),
            ..Default::default()
        };
        assert!(matches!(
            enforce_step_budget(&input_fixed_overflow, &budget, &estimator),
            Err(BudgetError::Exceeded { .. })
        ));
    }
}
