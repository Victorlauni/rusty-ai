use crate::catchup::{recover_and_claim, DEFAULT_GRACE_WINDOW_MS};
use crate::error::ProactiveError;
use crate::loop_engine::{compute_rot_score_0_100, compute_step_eval, strip_think_blocks, WorkingMemory};
use rusty_ai_core::budget::estimate_tokens_fallback;
use rusty_ai_core::identity::{
    assemble_split_prompt, is_protected_identity_path, IdentityBundle, PromptMode,
};
use rusty_ai_core::secrets::{redact_secret_like, scan_text_strict};
use rusty_ai_core::text::fence_untrusted;
use rusty_ai_db::{
    AddItemRequest, CreateLoopRunRequest, CreateProactiveRunRequest, FinishLoopRunRequest,
    InsertLoopStepRequest, ItemQuestion, ItemStatus, LinkItemRequest, LoopMode, LoopStatus,
    ProactiveRunState, SetItemRequest, StateDb, TraceDetail, TransitionProactiveRunRequest,
};
use rusty_ai_memory::{
    extract_transient_status_lines, has_imperative_keyword, has_typed_owner_prefix,
    is_heading_line as is_markdown_heading_line, migrate_transient_status_lines, protection_reason,
    sha256_hex, write_lf_atomic, FenceState,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_PROXY_CHAT_URL: &str = "http://127.0.0.1:8081/v1/chat/completions";
pub const DEFAULT_MODEL_ALIAS: &str = "Qwen3.5-9B-Q5_K_M";
pub const DEFAULT_MAX_TRACES: usize = 50;
pub const REFLECT_MAX_PROMPT_TOKENS: usize = 10_000;
const MAX_TRACE_BYTES: usize = 1_500;
const MAX_TOTAL_TRACES_BYTES: usize = 16 * 1024;
const MS_PER_DAY: i64 = 86_400_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UtcDate {
    pub year: i32,
    pub month: u32,
    pub day: u32,
}

impl UtcDate {
    pub fn format(self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }

    pub fn year_month(self) -> String {
        format!("{:04}-{:02}", self.year, self.month)
    }

    /// Inclusive UTC start ms and exclusive UTC end ms for this calendar day.
    pub fn day_range_ms(self) -> (i64, i64) {
        let days = days_from_civil(self.year, self.month, self.day);
        let start = days.saturating_mul(MS_PER_DAY);
        (start, start.saturating_add(MS_PER_DAY))
    }
}

/// Howard Hinnant's `days_from_civil` (days since 1970-01-01).
fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = y as i64 - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = m as u64;
    let d = d as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// Howard Hinnant's `civil_from_days`.
fn civil_from_days(z: i64) -> UtcDate {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (if m <= 2 { y + 1 } else { y }) as i32;
    UtcDate {
        year,
        month: m as u32,
        day: d as u32,
    }
}

pub fn parse_utc_date(raw: &str) -> Result<UtcDate, ProactiveError> {
    let s = raw.trim();
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3
        || parts[0].len() != 4
        || parts[1].len() != 2
        || parts[2].len() != 2
        || !parts.iter().all(|p| p.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err(ProactiveError::InvalidDate(raw.to_owned()));
    }
    let year = parts[0]
        .parse::<i32>()
        .map_err(|_| ProactiveError::InvalidDate(raw.to_owned()))?;
    let month = parts[1]
        .parse::<u32>()
        .map_err(|_| ProactiveError::InvalidDate(raw.to_owned()))?;
    let day = parts[2]
        .parse::<u32>()
        .map_err(|_| ProactiveError::InvalidDate(raw.to_owned()))?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(ProactiveError::InvalidDate(raw.to_owned()));
    }
    // Round-trip check rejects invalid dates such as 2026-02-30 or 2025-02-29.
    let roundtrip = civil_from_days(days_from_civil(year, month, day));
    if roundtrip.year != year || roundtrip.month != month || roundtrip.day != day {
        return Err(ProactiveError::InvalidDate(raw.to_owned()));
    }
    Ok(UtcDate { year, month, day })
}

pub fn today_utc_date() -> UtcDate {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    civil_from_days(secs.div_euclid(86_400))
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumberedLine {
    pub line_number: usize,
    pub short_hash: String,
    pub ref_id: String,
    pub text: String,
    pub in_fence: bool,
    pub protected_reason: Option<String>,
}

fn split_lf_lines(content: &str) -> (Vec<String>, bool) {
    let normalized = content.replace("\r\n", "\n");
    let had_trailing_newline = normalized.ends_with('\n');
    let mut lines: Vec<String> = normalized.split('\n').map(str::to_owned).collect();
    if had_trailing_newline && lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    (lines, had_trailing_newline)
}

pub fn line_short_hash(line: &str) -> String {
    let full = sha256_hex(line.as_bytes());
    full[..4].to_owned()
}

/// Produce 1-indexed `L<n>#<4-hex-sha256>` references for every line in `MEMORY.md`.
pub fn number_and_hash_memory_lines(content: &str) -> Vec<NumberedLine> {
    let (lines, _) = split_lf_lines(content);
    let mut fence = FenceState::new();
    let mut out = Vec::with_capacity(lines.len());
    for (idx, text) in lines.into_iter().enumerate() {
        let line_number = idx + 1;
        let in_fence = fence.step(&text);
        let short_hash = line_short_hash(&text);
        let ref_id = format!("L{line_number}#{short_hash}");
        let protected = if in_fence {
            Some("fenced code block".to_owned())
        } else {
            protection_reason(&text).map(str::to_owned)
        };
        out.push(NumberedLine {
            line_number,
            short_hash,
            ref_id,
            text,
            in_fence,
            protected_reason: protected,
        });
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ReflectOp {
    Merge {
        targets: Vec<String>,
        replacement: String,
        #[serde(default)]
        reason: String,
    },
    Retire {
        target: String,
        #[serde(default)]
        reason: String,
    },
    Demote {
        target: String,
        topic: String,
        #[serde(default)]
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflectPlan {
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub ops: Vec<ReflectOp>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedReflectPlan {
    pub summary: String,
    pub ops: Vec<ReflectOp>,
    pub updated_memory: String,
    pub archive_additions: Vec<String>,
    pub topic_additions: BTreeMap<String, Vec<String>>,
    pub original_non_empty_lines: usize,
    pub net_lines_removed: usize,
    pub diff_preview: String,
}

fn parse_line_ref(raw: &str) -> Result<(usize, String), ProactiveError> {
    let trimmed = raw.trim();
    let Some(rest) = trimmed.strip_prefix('L') else {
        return Err(ProactiveError::ReflectValidation(format!(
            "invalid line reference '{raw}' (expected L<n>#<4-hex>)"
        )));
    };
    let Some((num_str, hash_str)) = rest.split_once('#') else {
        return Err(ProactiveError::ReflectValidation(format!(
            "invalid line reference '{raw}' (missing '#' hash)"
        )));
    };
    let line_number = num_str.parse::<usize>().map_err(|_| {
        ProactiveError::ReflectValidation(format!("invalid line number in '{raw}'"))
    })?;
    if line_number == 0 {
        return Err(ProactiveError::ReflectValidation(format!(
            "line number must be >= 1 in '{raw}'"
        )));
    }
    let hash_lower = hash_str.to_ascii_lowercase();
    if hash_lower.len() != 4 || !hash_lower.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ProactiveError::ReflectValidation(format!(
            "line hash must be 4 hex chars in '{raw}'"
        )));
    }
    Ok((line_number, hash_lower))
}

fn sanitize_demote_topic(raw: &str) -> Result<String, ProactiveError> {
    let mut s = raw.trim().replace('\\', "/");
    if let Some(rest) = s.strip_prefix("memory/") {
        s = rest.to_owned();
    }
    if let Some(rest) = s.strip_suffix(".md") {
        s = rest.to_owned();
    }
    if s.is_empty() || s.len() > 64 {
        return Err(ProactiveError::ReflectValidation(format!(
            "invalid demote topic '{raw}' (must be 1..=64 ASCII slug chars)"
        )));
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(ProactiveError::ReflectValidation(format!(
            "invalid demote topic '{raw}' (only [A-Za-z0-9_-] allowed)"
        )));
    }
    Ok(format!("memory/{}.md", s.to_ascii_lowercase()))
}

fn ensure_no_secrets(label: &str, text: &str) -> Result<(), ProactiveError> {
    if let Some(hit) = scan_text_strict(text).into_iter().next() {
        return Err(ProactiveError::ReflectValidation(format!(
            "secret pattern detected in {label} ({})",
            hit.rule_id
        )));
    }
    Ok(())
}

fn is_heading_line(line: &str) -> bool {
    is_markdown_heading_line(line).is_some()
}

/// Strictly validate EVERY op in a reflection plan before mutating any file.
/// Enforces:
/// - exact `L<n>#<4-hex>` match
/// - no fenced lines, no out-of-range or duplicate/overlapping lines
/// - owner-rule immunity (`Rule:`/`Prefers:`/`Decided:`, imperatives, headings, undated facts for retire)
/// - strict `memory/<topic>.md` demotion confinement
/// - `<= 25%` net non-empty line loss cap (`net_removed * 4 <= original_non_empty`)
/// - zero secret patterns across summary, reasons, replacements, and routed lines
pub fn validate_reflect_plan(
    original_memory: &str,
    plan: &ReflectPlan,
) -> Result<ValidatedReflectPlan, ProactiveError> {
    let (raw_lines, had_trailing_newline) = split_lf_lines(original_memory);
    let numbered = number_and_hash_memory_lines(original_memory);
    let original_non_empty_lines = raw_lines.iter().filter(|l| !l.trim().is_empty()).count();

    ensure_no_secrets("plan.summary", &plan.summary)?;

    let mut used_lines: BTreeSet<usize> = BTreeSet::new();
    let mut removed_lines: BTreeSet<usize> = BTreeSet::new();
    let mut replacements: BTreeMap<usize, String> = BTreeMap::new();
    let mut archive_additions: Vec<String> = Vec::new();
    let mut topic_additions: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut diff_lines: Vec<String> = Vec::new();
    let mut net_lines_removed: usize = 0;

    let check_ref = |raw_ref: &str,
                     used: &mut BTreeSet<usize>|
     -> Result<&NumberedLine, ProactiveError> {
        let (ln, hash) = parse_line_ref(raw_ref)?;
        let Some(entry) = numbered.get(ln - 1) else {
            return Err(ProactiveError::ReflectValidation(format!(
                "line reference '{raw_ref}' is out of bounds (file has {} lines)",
                numbered.len()
            )));
        };
        if entry.short_hash != hash {
            return Err(ProactiveError::ReflectValidation(format!(
                "hash mismatch for line {ln}: expected #{}, got #{}",
                entry.short_hash, hash
            )));
        }
        if entry.in_fence {
            return Err(ProactiveError::ReflectValidation(format!(
                "cannot modify fenced code block line '{raw_ref}'"
            )));
        }
        if entry.text.trim().is_empty() {
            return Err(ProactiveError::ReflectValidation(format!(
                "cannot target blank line '{raw_ref}'"
            )));
        }
        if !used.insert(ln) {
            return Err(ProactiveError::ReflectValidation(format!(
                "duplicate or overlapping line target '{raw_ref}'"
            )));
        }
        Ok(entry)
    };

    for op in &plan.ops {
        match op {
            ReflectOp::Retire { target, reason } => {
                ensure_no_secrets("retire.reason", reason)?;
                let entry = check_ref(target, &mut used_lines)?;
                if let Some(why) = protection_reason(&entry.text) {
                    return Err(ProactiveError::ReflectValidation(format!(
                        "retire blocked on {} by owner-rule immunity ({why})",
                        entry.ref_id
                    )));
                }
                ensure_no_secrets("retire.target", &entry.text)?;
                removed_lines.insert(entry.line_number);
                archive_additions.push(entry.text.clone());
                net_lines_removed += 1;
                diff_lines.push(format!("- [retire -> archive.md] {}: {}", entry.ref_id, entry.text));
            }
            ReflectOp::Demote {
                target,
                topic,
                reason,
            } => {
                ensure_no_secrets("demote.reason", reason)?;
                let topic_rel = sanitize_demote_topic(topic)?;
                let entry = check_ref(target, &mut used_lines)?;
                if is_heading_line(&entry.text) {
                    return Err(ProactiveError::ReflectValidation(format!(
                        "demote blocked on heading {}",
                        entry.ref_id
                    )));
                }
                if has_typed_owner_prefix(&entry.text) {
                    return Err(ProactiveError::ReflectValidation(format!(
                        "demote blocked on {} (typed owner prefix)",
                        entry.ref_id
                    )));
                }
                if has_imperative_keyword(&entry.text) {
                    return Err(ProactiveError::ReflectValidation(format!(
                        "demote blocked on {} (standing imperative keyword)",
                        entry.ref_id
                    )));
                }
                ensure_no_secrets("demote.target", &entry.text)?;
                removed_lines.insert(entry.line_number);
                topic_additions
                    .entry(topic_rel.clone())
                    .or_default()
                    .push(entry.text.clone());
                net_lines_removed += 1;
                diff_lines.push(format!(
                    "- [demote -> {topic_rel}] {}: {}",
                    entry.ref_id, entry.text
                ));
            }
            ReflectOp::Merge {
                targets,
                replacement,
                reason,
            } => {
                ensure_no_secrets("merge.reason", reason)?;
                ensure_no_secrets("merge.replacement", replacement)?;
                if targets.len() < 2 {
                    return Err(ProactiveError::ReflectValidation(
                        "merge requires at least 2 target line references".to_owned(),
                    ));
                }
                let rep_clean = replacement.trim_end_matches(['\r', '\n']);
                if rep_clean.trim().is_empty() || rep_clean.contains('\n') || rep_clean.contains('\r')
                {
                    return Err(ProactiveError::ReflectValidation(
                        "merge replacement must be a single non-empty line".to_owned(),
                    ));
                }
                if FenceState::new().step(rep_clean) {
                    return Err(ProactiveError::ReflectValidation(
                        "merge replacement must not introduce a fenced code block delimiter"
                            .to_owned(),
                    ));
                }
                if is_heading_line(rep_clean) {
                    return Err(ProactiveError::ReflectValidation(
                        "merge replacement must not introduce a markdown heading".to_owned(),
                    ));
                }
                let mut target_nums = Vec::with_capacity(targets.len());
                for t in targets {
                    let entry = check_ref(t, &mut used_lines)?;
                    if is_heading_line(&entry.text) {
                        return Err(ProactiveError::ReflectValidation(format!(
                            "merge blocked on heading {}",
                            entry.ref_id
                        )));
                    }
                    if has_typed_owner_prefix(&entry.text) {
                        return Err(ProactiveError::ReflectValidation(format!(
                            "merge blocked on {} (typed owner prefix)",
                            entry.ref_id
                        )));
                    }
                    if has_imperative_keyword(&entry.text) {
                        return Err(ProactiveError::ReflectValidation(format!(
                            "merge blocked on {} (standing imperative keyword)",
                            entry.ref_id
                        )));
                    }
                    diff_lines.push(format!("- [merge] {}: {}", entry.ref_id, entry.text));
                    target_nums.push(entry.line_number);
                }
                target_nums.sort_unstable();
                let keep_ln = target_nums[0];
                replacements.insert(keep_ln, rep_clean.to_owned());
                for &ln in &target_nums[1..] {
                    removed_lines.insert(ln);
                    net_lines_removed += 1;
                }
                diff_lines.push(format!("+ [merge -> L{keep_ln}] {rep_clean}"));
            }
        }
    }

    // Exact integer <= 25% line loss cap (avoid floating-point rounding drift).
    if net_lines_removed.saturating_mul(4) > original_non_empty_lines {
        return Err(ProactiveError::ReflectValidation(format!(
            "line loss cap exceeded: removing {net_lines_removed} of {original_non_empty_lines} non-empty lines (> 25%)"
        )));
    }

    let mut new_lines = Vec::with_capacity(raw_lines.len());
    for (idx, line) in raw_lines.into_iter().enumerate() {
        let ln = idx + 1;
        if removed_lines.contains(&ln) {
            continue;
        }
        if let Some(rep) = replacements.get(&ln) {
            new_lines.push(rep.clone());
        } else {
            new_lines.push(line);
        }
    }
    let mut updated_memory = new_lines.join("\n");
    if had_trailing_newline && !new_lines.is_empty() {
        updated_memory.push('\n');
    }

    Ok(ValidatedReflectPlan {
        summary: plan.summary.trim().to_owned(),
        ops: plan.ops.clone(),
        updated_memory,
        archive_additions,
        topic_additions,
        original_non_empty_lines,
        net_lines_removed,
        diff_preview: diff_lines.join("\n"),
    })
}

pub fn normalize_chat_completions_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

pub fn strip_json_code_fence(raw: &str) -> &str {
    let s = raw.trim();
    if let Some(after_open) = s.strip_prefix("```") {
        let after_lang = if let Some(nl) = after_open.find('\n') {
            &after_open[nl + 1..]
        } else {
            after_open
        };
        if let Some(stripped) = after_lang.trim_end().strip_suffix("```") {
            return stripped.trim();
        }
    }
    s
}

#[derive(Debug, Clone)]
pub struct ReflectConfig {
    pub memory_dir: PathBuf,
    pub state_db: PathBuf,
    pub date: UtcDate,
    pub proxy_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub dry_run: bool,
    pub max_traces: usize,
    pub http_timeout: Duration,
}

impl Default for ReflectConfig {
    fn default() -> Self {
        Self {
            memory_dir: PathBuf::from("../memory"),
            state_db: PathBuf::from("data/state.db"),
            date: today_utc_date(),
            proxy_url: DEFAULT_PROXY_CHAT_URL.to_owned(),
            model: DEFAULT_MODEL_ALIAS.to_owned(),
            api_key: None,
            dry_run: false,
            max_traces: DEFAULT_MAX_TRACES,
            http_timeout: Duration::from_secs(120),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflectReport {
    pub date: String,
    pub dry_run: bool,
    pub branch: Option<String>,
    pub traces_inspected: usize,
    pub migrated_status_lines: Vec<String>,
    pub validated_ops: usize,
    pub net_lines_removed: usize,
    pub original_non_empty_lines: usize,
    pub modified_files: Vec<String>,
    pub summary: String,
    pub diff_preview: String,
    pub item_id: Option<i64>,
    pub run_id: Option<i64>,
    pub quiet: bool,
}

/// Format traces within an explicit token budget, deterministically dropping
/// oldest traces first so the newest traces stay intact and `<<<...>>>` fences
/// are never bisected. Returns `(formatted_block, kept_count, dropped_count)`.
pub fn format_budgeted_traces_for_reflect(
    traces: &[TraceDetail],
    max_trace_tokens: usize,
) -> (String, usize, usize) {
    let mut fenced_items: Vec<String> = Vec::with_capacity(traces.len());
    for detail in traces {
        let t = &detail.trace;
        let tags: Vec<String> = detail
            .tags
            .iter()
            .map(|tg| match tg.note.as_deref() {
                Some(n) if !n.is_empty() => format!("{} ({})", tg.tag, n),
                _ => tg.tag.to_string(),
            })
            .collect();
        let req = t.request_json.as_deref().unwrap_or("");
        let resp = t.response_text.as_deref().unwrap_or("");
        let raw_body = format!(
            "trace_id={} status={} model={} tags=[{}]\nrequest={}\nresponse={}",
            t.id,
            t.status,
            t.model.as_deref().unwrap_or("-"),
            tags.join(", "),
            req,
            resp
        );
        let redacted = redact_secret_like(&raw_body).redacted_text;
        let fenced = fence_untrusted(&redacted, MAX_TRACE_BYTES);
        fenced_items.push(fenced.content);
    }

    let total = fenced_items.len();
    let mut start = 0usize;
    let mut joined = fenced_items[start..].join("\n\n");
    while start < total && estimate_tokens_fallback(&joined) > max_trace_tokens {
        start += 1;
        joined = fenced_items[start..].join("\n\n");
    }

    let kept = total.saturating_sub(start);
    let dropped = start;
    if kept == 0 {
        ("(no traces fit within token budget)".to_owned(), 0, dropped)
    } else {
        (joined, kept, dropped)
    }
}

fn format_bounded_traces(traces: &[TraceDetail]) -> String {
    format_budgeted_traces_for_reflect(traces, MAX_TOTAL_TRACES_BYTES.div_ceil(3)).0
}

fn build_reflect_messages(
    date: UtcDate,
    system_prompt: &str,
    dynamic_step_context: &str,
    numbered_lines: &[NumberedLine],
    traces_block: &str,
) -> serde_json::Value {
    let memory_listing = numbered_lines
        .iter()
        .map(|l| {
            if let Some(reason) = &l.protected_reason {
                format!("{} [PROTECTED: {reason}] {}", l.ref_id, l.text)
            } else {
                format!("{} {}", l.ref_id, l.text)
            }
        })
        .collect::<Vec<_>>()
        .join("\n");

    let dynamic_section = if dynamic_step_context.trim().is_empty() {
        String::new()
    } else {
        format!("{}\n\n", dynamic_step_context.trim())
    };
    let user = format!(
        "{dynamic_section}Target UTC date: {}\n\n=== MEMORY.md (post status-line migration) ===\n{}\n\n=== Captured Traces (untrusted fenced data) ===\n{}",
        date.format(),
        memory_listing,
        traces_block
    );

    json!([
        { "role": "system", "content": system_prompt },
        { "role": "user", "content": user }
    ])
}

async fn call_tool_free_chat(
    proxy_url: &str,
    model: &str,
    api_key: Option<&str>,
    messages: serde_json::Value,
    timeout: Duration,
    loop_run_id: Option<&str>,
) -> Result<(String, Option<i64>, Option<i64>, Option<i64>, i64), ProactiveError> {
    let endpoint = normalize_chat_completions_url(proxy_url);
    let client = reqwest::Client::builder().timeout(timeout).build()?;

    // Explicitly tool-free (reply-only): omit `tools`, `tool_choice`, and `functions`.
    let body = json!({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "stream": false
    });

    let mut req = client.post(&endpoint).json(&body);
    if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
        req = req.bearer_auth(key.trim());
    }
    if let Some(rid) = loop_run_id {
        req = req
            .header("x-rusty-ai-loop-run-id", rid)
            .header("x-rusty-ai-step-index", "0");
    }

    let started = std::time::Instant::now();
    let resp = req.send().await?;
    let status = resp.status();
    let text = resp.text().await?;
    let total_ms = started.elapsed().as_millis() as i64;
    if !status.is_success() {
        return Err(ProactiveError::Execution(format!(
            "reflection endpoint '{endpoint}' returned HTTP {status}: {}",
            redact_secret_like(&text).redacted_text
        )));
    }
    let parsed: serde_json::Value = serde_json::from_str(&text)?;
    let content = parsed
        .pointer("/choices/0/message/content")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            ProactiveError::Execution(
                "reflection response missing choices[0].message.content".to_owned(),
            )
        })?;
    let usage = parsed.get("usage");
    let timings = parsed.get("timings");
    let pt = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(serde_json::Value::as_i64);
    let ct = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(serde_json::Value::as_i64);
    let cached = usage
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(|d| d.get("cached_tokens"))
        .and_then(serde_json::Value::as_i64)
        .or_else(|| {
            timings
                .and_then(|t| t.get("cache_n"))
                .and_then(serde_json::Value::as_i64)
        });
    Ok((content.to_owned(), pt, ct, cached, total_ms))
}

fn git_cmd(repo: &Path, args: &[&str]) -> Result<String, ProactiveError> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .map_err(|e| ProactiveError::Git(format!("failed to run git {:?}: {e}", args)))?;
    if !out.status.success() {
        return Err(ProactiveError::Git(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn ensure_reflection_branch(memory_dir: &Path, target_branch: &str) -> Result<String, ProactiveError> {
    if matches!(target_branch, "main" | "master") {
        return Err(ProactiveError::Git(format!(
            "refusing to write reflection output on '{target_branch}'"
        )));
    }
    let current = git_cmd(memory_dir, &["symbolic-ref", "--short", "HEAD"])?;
    if current != target_branch {
        let dirty = git_cmd(memory_dir, &["status", "--porcelain"])?;
        if !dirty.is_empty() {
            return Err(ProactiveError::Git(format!(
                "memory repo has uncommitted changes on '{current}'; refusing to switch to '{target_branch}'"
            )));
        }
        let branch_exists = Command::new("git")
            .arg("-C")
            .arg(memory_dir)
            .args([
                "show-ref",
                "--verify",
                "--quiet",
                &format!("refs/heads/{target_branch}"),
            ])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if branch_exists {
            git_cmd(memory_dir, &["checkout", target_branch])?;
        } else {
            git_cmd(memory_dir, &["checkout", "-b", target_branch])?;
        }
    }
    let verified = git_cmd(memory_dir, &["symbolic-ref", "--short", "HEAD"])?;
    if matches!(verified.as_str(), "main" | "master") || verified != target_branch {
        return Err(ProactiveError::Git(format!(
            "expected active memory branch '{target_branch}', got '{verified}'"
        )));
    }
    Ok(verified)
}

fn ensure_confined_write_path(memory_dir: &Path, rel_path: &str) -> Result<PathBuf, ProactiveError> {
    if is_protected_identity_path(rel_path) {
        return Err(ProactiveError::ReflectValidation(format!(
            "refusing to write protected core identity file '{rel_path}' during reflection"
        )));
    }
    let canon_root = memory_dir.canonicalize()?;
    let target = canon_root.join(rel_path);
    for anc in target.ancestors() {
        if anc == canon_root {
            break;
        }
        if anc.exists() {
            let canon_anc = anc.canonicalize()?;
            if !canon_anc.starts_with(&canon_root) {
                return Err(ProactiveError::ReflectValidation(format!(
                    "target '{rel_path}' escapes memory directory via symlink"
                )));
            }
            break;
        }
    }
    Ok(target)
}

fn append_lf_file(target: &Path, heading_if_new: &str, lines: &[String]) -> Result<(), ProactiveError> {
    let mut existing = if target.is_file() {
        fs::read_to_string(target)?.replace("\r\n", "\n")
    } else {
        format!("{heading_if_new}\n\n")
    };
    if !existing.is_empty() && !existing.ends_with('\n') {
        existing.push('\n');
    }
    for line in lines {
        existing.push_str(line);
        existing.push('\n');
    }
    write_lf_atomic(target, &existing)?;
    Ok(())
}

pub async fn run_reflect(cfg: ReflectConfig) -> Result<ReflectReport, ProactiveError> {
    let memory_path = cfg.memory_dir.join("MEMORY.md");
    if !memory_path.is_file() {
        return Err(ProactiveError::Execution(format!(
            "MEMORY.md not found in {}",
            cfg.memory_dir.display()
        )));
    }
    let original_bytes = fs::read(&memory_path)?;
    let original_sha = sha256_hex(&original_bytes);
    let original_memory = String::from_utf8_lossy(&original_bytes).replace("\r\n", "\n");

    // 1. Deterministic zero-LLM status-line migration preview (no disk mutation yet).
    let extraction = extract_transient_status_lines(&original_memory);
    let post_migration_memory = extraction.remaining_content.clone();
    let numbered = number_and_hash_memory_lines(&post_migration_memory);

    // 2. Load bounded traces for target UTC date (read-only if state.db exists).
    let (start_ms, end_ms) = cfg.date.day_range_ms();
    let traces = if cfg.state_db.is_file() {
        let db = StateDb::open(&cfg.state_db)?;
        db.list_traces_in_range(start_ms, end_ms, cfg.max_traces)?
    } else {
        Vec::new()
    };
    let traces_inspected = traces.len();

    let identity = IdentityBundle::load(&cfg.memory_dir);
    let split = assemble_split_prompt(&identity, PromptMode::Reflect, &[]);
    let system_prompt = split.static_system_prefix.clone();

    // Compute exact remaining token budget for traces so system + dynamic context + MEMORY.md + traces <= 10,000 tokens.
    let base_messages = build_reflect_messages(
        cfg.date,
        &system_prompt,
        &split.dynamic_step_context,
        &numbered,
        "",
    );
    let base_tokens = estimate_tokens_fallback(&base_messages.to_string());
    let trace_token_budget = REFLECT_MAX_PROMPT_TOKENS.saturating_sub(base_tokens);
    let (traces_block, _kept_traces, dropped_traces) =
        format_budgeted_traces_for_reflect(&traces, trace_token_budget);
    let _ = format_bounded_traces;

    // Live mode tracks run state in proactive_runs & loop_runs.
    let mut run_id: Option<i64> = None;
    let mut loop_run_id: Option<String> = None;
    if !cfg.dry_run {
        let mut db = StateDb::open(&cfg.state_db)?;
        let now = now_ms();
        let decision = recover_and_claim(&mut db, "reflect", now, DEFAULT_GRACE_WINDOW_MS, Vec::new())?;
        let rid = if let Some(claimed) = decision.claimed_run {
            claimed.id
        } else {
            let created = db.create_proactive_run(CreateProactiveRunRequest {
                job_name: "reflect".to_owned(),
                scheduled_for_ms: now,
                initial_state: ProactiveRunState::Dispatching,
                summary: Some(format!("reflect date={}", cfg.date.format())),
                created_at_ms: Some(now),
            })?;
            created.id
        };
        run_id = Some(rid);
        let lrid = format!("reflect-{rid}");
        let wm = WorkingMemory::new(&format!("reflect {}", cfg.date.format()));
        if db
            .create_loop_run(CreateLoopRunRequest {
                run_id: lrid.clone(),
                session_id: None,
                mode: LoopMode::Reflect,
                status: Some(LoopStatus::Running),
                max_steps: 2,
                active_step_token_cap: REFLECT_MAX_PROMPT_TOKENS as u32 as i64,
                static_prefix_sha256: split.static_prefix_sha256.clone(),
                working_memory_json: wm.to_json()?,
                created_at_ms: Some(now),
            })
            .is_ok()
        {
            loop_run_id = Some(lrid);
        }
    }

    let messages = build_reflect_messages(
        cfg.date,
        &system_prompt,
        &split.dynamic_step_context,
        &numbered,
        &traces_block,
    );
    let est_prompt_tokens = estimate_tokens_fallback(&messages.to_string()) as i64;
    let (raw_reply, actual_pt, actual_ct, actual_cached, total_ms) = match call_tool_free_chat(
        &cfg.proxy_url,
        &cfg.model,
        cfg.api_key.as_deref(),
        messages,
        cfg.http_timeout,
        loop_run_id.as_deref(),
    )
    .await
    {
        Ok(r) => r,
        Err(err) => {
            mark_run_failed(&cfg.state_db, run_id, &err.to_string());
            if let Some(ref lrid) = loop_run_id {
                if let Ok(mut db) = StateDb::open(&cfg.state_db) {
                    let _ = db.finish_loop_run(FinishLoopRunRequest {
                        run_id: lrid.clone(),
                        status: LoopStatus::Failed,
                        expected_version: None,
                        rot_score: Some(40),
                        avg_kv_hit_rate_bps: None,
                        halt_reason: Some(err.to_string()),
                        hitl_item_id: None,
                        finished_at_ms: Some(now_ms()),
                    });
                }
            }
            return Err(err);
        }
    };

    let cleaned_reply = strip_think_blocks(&raw_reply);
    let json_text = strip_json_code_fence(&cleaned_reply);
    let plan: ReflectPlan = match serde_json::from_str(json_text) {
        Ok(p) => p,
        Err(err) => {
            let msg = format!("reflection reply was not valid JSON plan: {err}");
            mark_run_failed(&cfg.state_db, run_id, &msg);
            if let Some(ref lrid) = loop_run_id {
                if let Ok(mut db) = StateDb::open(&cfg.state_db) {
                    let _ = db.finish_loop_run(FinishLoopRunRequest {
                        run_id: lrid.clone(),
                        status: LoopStatus::Failed,
                        expected_version: None,
                        rot_score: Some(50),
                        avg_kv_hit_rate_bps: None,
                        halt_reason: Some(msg.clone()),
                        hitl_item_id: None,
                        finished_at_ms: Some(now_ms()),
                    });
                }
            }
            return Err(ProactiveError::ReflectValidation(msg));
        }
    };

    let validated = match validate_reflect_plan(&post_migration_memory, &plan) {
        Ok(v) => v,
        Err(err) => {
            mark_run_failed(&cfg.state_db, run_id, &err.to_string());
            if let Some(ref lrid) = loop_run_id {
                if let Ok(mut db) = StateDb::open(&cfg.state_db) {
                    let _ = db.finish_loop_run(FinishLoopRunRequest {
                        run_id: lrid.clone(),
                        status: LoopStatus::Failed,
                        expected_version: None,
                        rot_score: Some(50),
                        avg_kv_hit_rate_bps: None,
                        halt_reason: Some(err.to_string()),
                        hitl_item_id: None,
                        finished_at_ms: Some(now_ms()),
                    });
                }
            }
            return Err(err);
        }
    };

    if let Some(ref lrid) = loop_run_id {
        let step_eval = compute_step_eval(
            actual_pt.or(Some(est_prompt_tokens)),
            actual_ct,
            actual_cached,
            REFLECT_MAX_PROMPT_TOKENS as u32,
            true,
            None,
            Some(total_ms),
            None,
            usize::from(dropped_traces > 0),
            0,
            0.0,
            1.0,
            true,
        );
        let rot = compute_rot_score_0_100(std::slice::from_ref(&step_eval), false, 0);
        if let Ok(mut db) = StateDb::open(&cfg.state_db) {
            let _ = db.insert_loop_step(InsertLoopStepRequest {
                run_id: lrid.clone(),
                step_index: 0,
                stage: "observe".to_owned(),
                action_sig: Some("reflect:plan".to_owned()),
                outcome: "ok".to_owned(),
                trace_id: None,
                prompt_tokens: step_eval.prompt_tokens,
                completion_tokens: step_eval.completion_tokens,
                cached_tokens: step_eval.cached_tokens,
                kv_hit_rate_bps: step_eval.kv_hit_rate_bps,
                prefix_stable: step_eval.prefix_stable,
                context_fill_bps: step_eval.context_fill_bps,
                ttft_ms: step_eval.ttft_ms,
                total_ms: step_eval.total_ms,
                free_vram_mib: None,
                spillover_count: step_eval.spillover_count,
                truncated_bytes: 0,
                repetition_bps: step_eval.repetition_bps,
                goal_retention_bps: step_eval.goal_retention_bps,
                grounding_ok: true,
                digest_text: Some(format!(
                    "dropped_traces={dropped_traces} ops={}",
                    validated.ops.len()
                )),
                created_at_ms: Some(now_ms()),
            });
            let _ = db.finish_loop_run(FinishLoopRunRequest {
                run_id: lrid.clone(),
                status: LoopStatus::Completed,
                expected_version: None,
                rot_score: Some(rot),
                avg_kv_hit_rate_bps: step_eval.kv_hit_rate_bps,
                halt_reason: None,
                hitl_item_id: None,
                finished_at_ms: Some(now_ms()),
            });
        }
    }

    let date_str = cfg.date.format();
    let ym = cfg.date.year_month();
    let target_branch = format!("agent/memory-{date_str}");

    let mut planned_files = Vec::new();
    if !extraction.extracted_lines.is_empty() {
        planned_files.push(format!("journal/{ym}.md"));
    }
    for topic in validated.topic_additions.keys() {
        planned_files.push(topic.clone());
    }
    if !validated.archive_additions.is_empty() {
        planned_files.push("archive.md".to_owned());
    }
    if !extraction.extracted_lines.is_empty() || !validated.ops.is_empty() {
        planned_files.push("MEMORY.md".to_owned());
    }

    let nothing_to_apply = extraction.extracted_lines.is_empty() && validated.ops.is_empty();

    if cfg.dry_run {
        return Ok(ReflectReport {
            date: date_str,
            dry_run: true,
            branch: if nothing_to_apply {
                None
            } else {
                Some(target_branch)
            },
            traces_inspected,
            migrated_status_lines: extraction.extracted_lines,
            validated_ops: validated.ops.len(),
            net_lines_removed: validated.net_lines_removed,
            original_non_empty_lines: validated.original_non_empty_lines,
            modified_files: planned_files,
            summary: validated.summary,
            diff_preview: validated.diff_preview,
            item_id: None,
            run_id: None,
            quiet: nothing_to_apply,
        });
    }

    if nothing_to_apply {
        mark_run_completed(
            &cfg.state_db,
            run_id,
            true,
            &format!("reflect {date_str}: no changes proposed"),
        );
        return Ok(ReflectReport {
            date: date_str,
            dry_run: false,
            branch: None,
            traces_inspected,
            migrated_status_lines: Vec::new(),
            validated_ops: 0,
            net_lines_removed: 0,
            original_non_empty_lines: validated.original_non_empty_lines,
            modified_files: Vec::new(),
            summary: validated.summary,
            diff_preview: String::new(),
            item_id: None,
            run_id,
            quiet: true,
        });
    }

    // 3. Switch to non-main branch `agent/memory-YYYY-MM-DD` (NEVER main/master).
    let active_branch = match ensure_reflection_branch(&cfg.memory_dir, &target_branch) {
        Ok(b) => b,
        Err(err) => {
            mark_run_failed(&cfg.state_db, run_id, &err.to_string());
            return Err(err);
        }
    };

    // Fail closed if MEMORY.md changed concurrently or differs on an existing reflection branch.
    let branch_memory_sha = sha256_hex(&fs::read(&memory_path)?);
    if branch_memory_sha != original_sha {
        let msg = format!(
            "CAS conflict on MEMORY.md after branch checkout '{active_branch}' (expected {original_sha}, actual {branch_memory_sha})"
        );
        mark_run_failed(&cfg.state_db, run_id, &msg);
        return Err(ProactiveError::ReflectValidation(msg));
    }

    // 4. Apply deterministic status-line migration (writes journal/YYYY-MM.md first, then MEMORY.md).
    if !extraction.extracted_lines.is_empty() {
        if let Err(err) = migrate_transient_status_lines(&cfg.memory_dir, false, Some(&ym)) {
            mark_run_failed(&cfg.state_db, run_id, &err.to_string());
            return Err(err.into());
        }
    }

    // 5. Re-read MEMORY.md SHA-256 for CAS check before applying validated LLM ops.
    let pre_ops_sha = sha256_hex(&fs::read(&memory_path)?);
    if !validated.ops.is_empty() {
        // Write memory/<topic>.md and archive.md FIRST (memory/-first ordering).
        for (topic_rel, lines) in &validated.topic_additions {
            let target_path = ensure_confined_write_path(&cfg.memory_dir, topic_rel)?;
            let heading = format!("# Memory Topic: {topic_rel}");
            if let Err(err) = append_lf_file(&target_path, &heading, lines) {
                mark_run_failed(&cfg.state_db, run_id, &err.to_string());
                return Err(err);
            }
        }
        if !validated.archive_additions.is_empty() {
            let archive_path = ensure_confined_write_path(&cfg.memory_dir, "archive.md")?;
            if let Err(err) =
                append_lf_file(&archive_path, "# Archived Memory Entries", &validated.archive_additions)
            {
                mark_run_failed(&cfg.state_db, run_id, &err.to_string());
                return Err(err);
            }
        }

        // CAS verification before updating MEMORY.md.
        let current_sha = sha256_hex(&fs::read(&memory_path)?);
        if current_sha != pre_ops_sha {
            let msg = format!(
                "CAS conflict on MEMORY.md during reflect (expected {pre_ops_sha}, actual {current_sha})"
            );
            mark_run_failed(&cfg.state_db, run_id, &msg);
            return Err(ProactiveError::ReflectValidation(msg));
        }
        if let Err(err) = write_lf_atomic(&memory_path, &validated.updated_memory) {
            mark_run_failed(&cfg.state_db, run_id, &err.to_string());
            return Err(err.into());
        }
    }

    // 6. Create a needs_you review item in state.db linking the branch and modified files.
    let mut db = StateDb::open(&cfg.state_db)?;
    let summary_clean = if validated.summary.is_empty() {
        format!(
            "Reflection proposed {} op(s) and {} migrated status line(s)",
            validated.ops.len(),
            extraction.extracted_lines.len()
        )
    } else {
        redact_secret_like(&validated.summary).redacted_text
    };
    let created = db.add_item(AddItemRequest {
        title: format!("Review overnight reflection ({date_str})"),
        done_means: Some(format!(
            "Review git diff on branch '{active_branch}' and approve/merge or discard"
        )),
        status: ItemStatus::Working,
        actor: "rusty-ai-proactive".to_owned(),
    })?;
    let mut current_item = db.set_item(SetItemRequest {
        id: created.id,
        status: ItemStatus::NeedsYou,
        expected_version: Some(created.version),
        comment: Some(summary_clean.clone()),
        question: Some(ItemQuestion {
            prompt: format!(
                "Approve memory reflection changes staged on branch '{active_branch}'?"
            ),
            options: vec![
                "Approve & commit/merge".to_owned(),
                "Request edits".to_owned(),
                "Discard".to_owned(),
            ],
            recommended: Some(0),
        }),
        wait_note: None,
        close_note: None,
        force: false,
        reason: None,
        actor: "rusty-ai-proactive".to_owned(),
    })?;

    let (after_branch, _) = db.link_item(LinkItemRequest {
        item_id: current_item.id,
        kind: "git_branch".to_owned(),
        target_ref: active_branch.clone(),
        label: Some("reflection branch".to_owned()),
        active: true,
        expected_version: Some(current_item.version),
        actor: "rusty-ai-proactive".to_owned(),
    })?;
    current_item = after_branch;
    for file in &planned_files {
        let (updated, _) = db.link_item(LinkItemRequest {
            item_id: current_item.id,
            kind: "memory_note".to_owned(),
            target_ref: file.clone(),
            label: Some(summary_clean.clone()),
            active: true,
            expected_version: Some(current_item.version),
            actor: "rusty-ai-proactive".to_owned(),
        })?;
        current_item = updated;
    }

    if let Some(id) = run_id {
        let _ = db.transition_proactive_run(TransitionProactiveRunRequest {
            id,
            expected_from: Some(ProactiveRunState::Dispatching),
            to_state: ProactiveRunState::Completed,
            precheck_exit: None,
            summary: Some(format!(
                "branch={active_branch} ops={} migrated={} item=#{}",
                validated.ops.len(),
                extraction.extracted_lines.len(),
                current_item.id
            )),
            quiet: Some(false),
            finished_at_ms: Some(now_ms()),
        });
    }

    Ok(ReflectReport {
        date: date_str,
        dry_run: false,
        branch: Some(active_branch),
        traces_inspected,
        migrated_status_lines: extraction.extracted_lines,
        validated_ops: validated.ops.len(),
        net_lines_removed: validated.net_lines_removed,
        original_non_empty_lines: validated.original_non_empty_lines,
        modified_files: planned_files,
        summary: summary_clean,
        diff_preview: validated.diff_preview,
        item_id: Some(current_item.id),
        run_id,
        quiet: false,
    })
}

fn mark_run_failed(state_db: &Path, run_id: Option<i64>, reason: &str) {
    let Some(id) = run_id else {
        return;
    };
    if let Ok(mut db) = StateDb::open(state_db) {
        let redacted = redact_secret_like(reason).redacted_text;
        let _ = db.transition_proactive_run(TransitionProactiveRunRequest {
            id,
            expected_from: Some(ProactiveRunState::Dispatching),
            to_state: ProactiveRunState::Failed,
            precheck_exit: None,
            summary: Some(redacted),
            quiet: Some(false),
            finished_at_ms: Some(now_ms()),
        });
    }
}

fn mark_run_completed(state_db: &Path, run_id: Option<i64>, quiet: bool, summary: &str) {
    let Some(id) = run_id else {
        return;
    };
    if let Ok(mut db) = StateDb::open(state_db) {
        let redacted = redact_secret_like(summary).redacted_text;
        let _ = db.transition_proactive_run(TransitionProactiveRunRequest {
            id,
            expected_from: Some(ProactiveRunState::Dispatching),
            to_state: ProactiveRunState::Completed,
            precheck_exit: None,
            summary: Some(redacted),
            quiet: Some(quiet),
            finished_at_ms: Some(now_ms()),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_for(md: &str, line_no: usize) -> String {
        number_and_hash_memory_lines(md)[line_no - 1].ref_id.clone()
    }

    #[test]
    fn date_parser_validates_calendar_dates() {
        let d = parse_utc_date("2026-12-24").unwrap();
        assert_eq!(d.format(), "2026-12-24");
        assert_eq!(d.year_month(), "2026-12");
        let (s, e) = d.day_range_ms();
        assert_eq!(e - s, MS_PER_DAY);
        assert!(parse_utc_date("2026-02-30").is_err());
        assert!(parse_utc_date("2025-02-29").is_err());
        assert!(parse_utc_date("2024-02-29").is_ok());
        assert!(parse_utc_date("26-12-24").is_err());
        for signed in ["+202-+1-+5", "+026-12-24", "2026-+2-24", "2026-12-+4"] {
            assert!(
                parse_utc_date(signed).is_err(),
                "expected rejection for signed date {signed:?}"
            );
        }
    }

    #[test]
    fn validate_reflect_plan_enforces_hashes_immunity_loss_cap_and_secrets() {
        let md = "\
# Memory
- Rule: Keep LLM in VRAM.
- **Prefers:** concise diffs
- [2026-12-01] Decided: use Rust
- 2026-12-01 Never commit secrets.
- Undated durable workstation fact.
- 2026-12-01 Note alpha.
- 2026-12-01 Note beta.
- 2026-12-01 Note gamma.
- 2026-12-01 Note delta.
```
- 2026-12-01 Fenced line.
```
";
        // 1. Hash mismatch rejected
        let bad_hash = ReflectPlan {
            summary: "test".to_owned(),
            ops: vec![ReflectOp::Retire {
                target: "L7#0000".to_owned(),
                reason: "bad".to_owned(),
            }],
        };
        assert!(validate_reflect_plan(md, &bad_hash)
            .unwrap_err()
            .to_string()
            .contains("hash mismatch"));

        // 2. Owner-rule immunity blocks Rule:, Prefers:, Decided:, imperative, undated, heading, fence
        for protected_line in [1, 2, 3, 4, 5, 6, 12] {
            let p = ReflectPlan {
                summary: "test".to_owned(),
                ops: vec![ReflectOp::Retire {
                    target: ref_for(md, protected_line),
                    reason: "try".to_owned(),
                }],
            };
            assert!(
                validate_reflect_plan(md, &p).is_err(),
                "expected protection on line {protected_line}"
            );
        }

        // 3. Invalid demote topic traversal rejected
        let bad_topic = ReflectPlan {
            summary: "test".to_owned(),
            ops: vec![ReflectOp::Demote {
                target: ref_for(md, 7),
                topic: "../escape".to_owned(),
                reason: "move".to_owned(),
            }],
        };
        assert!(validate_reflect_plan(md, &bad_topic).is_err());

        // 4. Secret in replacement or summary rejected
        let fake_tok = ["ghp", "_", "0123456789abcdefghijklmnopqrstuvwxyz"].concat();
        let bad_secret = ReflectPlan {
            summary: format!("leaked {fake_tok}"),
            ops: vec![],
        };
        assert!(validate_reflect_plan(md, &bad_secret)
            .unwrap_err()
            .to_string()
            .contains("secret"));

        // 4b. Opt-out markers MUST NOT bypass strict secret scanning in reflect plans.
        for marker in [
            "# suiai:allow-secret-example",
            "# rusty-ai:allow-secret-example",
        ] {
            let optout_secret = ReflectPlan {
                summary: "ok".to_owned(),
                ops: vec![ReflectOp::Merge {
                    targets: vec![ref_for(md, 9), ref_for(md, 10)],
                    replacement: format!("- 2026-12-01 token={fake_tok} {marker}"),
                    reason: "try bypass".to_owned(),
                }],
            };
            assert!(
                validate_reflect_plan(md, &optout_secret)
                    .unwrap_err()
                    .to_string()
                    .contains("secret"),
                "opt-out marker {marker} should not bypass reflect secret check"
            );
        }

        // 4c. Fence and heading injection in Merge.replacement must be rejected.
        for bad_rep in ["```bash", "~~~", "## Injected heading", "   # Top heading"] {
            let inj = ReflectPlan {
                summary: "inject".to_owned(),
                ops: vec![ReflectOp::Merge {
                    targets: vec![ref_for(md, 9), ref_for(md, 10)],
                    replacement: bad_rep.to_owned(),
                    reason: "try".to_owned(),
                }],
            };
            assert!(
                validate_reflect_plan(md, &inj).is_err(),
                "expected rejection for Merge.replacement={bad_rep:?}"
            );
        }

        // 5. Duplicate line target rejected
        let dup = ReflectPlan {
            summary: "dup".to_owned(),
            ops: vec![
                ReflectOp::Retire {
                    target: ref_for(md, 7),
                    reason: "a".to_owned(),
                },
                ReflectOp::Demote {
                    target: ref_for(md, 7),
                    topic: "notes".to_owned(),
                    reason: "b".to_owned(),
                },
            ],
        };
        assert!(validate_reflect_plan(md, &dup).is_err());

        // 6. Loss cap: 13 non-empty lines -> max floor(13/4) = 3 lines removed allowed, 4 rejected
        let valid_3 = ReflectPlan {
            summary: "ok".to_owned(),
            ops: vec![
                ReflectOp::Retire {
                    target: ref_for(md, 7),
                    reason: "stale".to_owned(),
                },
                ReflectOp::Demote {
                    target: ref_for(md, 8),
                    topic: "benchmarks".to_owned(),
                    reason: "topic".to_owned(),
                },
                ReflectOp::Merge {
                    targets: vec![ref_for(md, 9), ref_for(md, 10)],
                    replacement: "- 2026-12-01 Note gamma & delta.".to_owned(),
                    reason: "compact".to_owned(),
                },
            ],
        };
        let ok = validate_reflect_plan(md, &valid_3).unwrap();
        assert_eq!(ok.net_lines_removed, 3);
        assert_eq!(ok.archive_additions.len(), 1);
        assert!(ok.topic_additions.contains_key("memory/benchmarks.md"));
        assert!(ok.updated_memory.contains("- 2026-12-01 Note gamma & delta."));

        let over_cap = ReflectPlan {
            summary: "too much".to_owned(),
            ops: vec![
                ReflectOp::Retire {
                    target: ref_for(md, 7),
                    reason: "a".to_owned(),
                },
                ReflectOp::Retire {
                    target: ref_for(md, 8),
                    reason: "b".to_owned(),
                },
                ReflectOp::Retire {
                    target: ref_for(md, 9),
                    reason: "c".to_owned(),
                },
                ReflectOp::Retire {
                    target: ref_for(md, 10),
                    reason: "d".to_owned(),
                },
            ],
        };
        assert!(validate_reflect_plan(md, &over_cap)
            .unwrap_err()
            .to_string()
            .contains("line loss cap"));
    }

    #[tokio::test]
    async fn reflect_budgeted_traces_trims_oldest_and_persists_loop_telemetry() {
        use axum::{routing::post, Json, Router};
        use rusty_ai_db::{InsertTraceRequest, ListLoopRunsFilter};
        use serde_json::{json, Value};
        use std::sync::{Arc, Mutex};
        use tempfile::TempDir;
        use tokio::net::TcpListener;

        let tmp = TempDir::new().unwrap();
        let mem_dir = tmp.path().join("memory");
        fs::create_dir_all(&mem_dir).unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&mem_dir)
            .args(["init", "-b", "main"])
            .output()
            .unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&mem_dir)
            .args(["config", "user.name", "Test"])
            .output()
            .unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&mem_dir)
            .args(["config", "user.email", "test@example.invalid"])
            .output()
            .unwrap();
        fs::write(mem_dir.join("SOUL.md"), "# SOUL\nStay grounded.\n").unwrap();
        fs::write(mem_dir.join("VALUES.md"), "# VALUES\nBe honest.\n").unwrap();
        let mem_content = "\
# MEMORY
- Rule: Keep LLM in VRAM.
- 2026-12-01 Note alpha.
- 2026-12-01 Note beta.
- 2026-12-01 Note gamma.
- 2026-12-01 Note delta.
";
        fs::write(mem_dir.join("MEMORY.md"), mem_content).unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&mem_dir)
            .args(["add", "."])
            .output()
            .unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&mem_dir)
            .args(["commit", "-m", "seed"])
            .output()
            .unwrap();

        let db_path = tmp.path().join("state.db");
        let date = parse_utc_date("2026-12-26").unwrap();
        let (day_start, _) = date.day_range_ms();
        {
            let mut db = StateDb::open(&db_path).unwrap();
            // Insert 30 large traces totaling well over 10,000 tokens.
            for idx in 0..30usize {
                let marker = format!("TRACE-MARKER-{idx:02}");
                let body = format!("{marker} {}", "x".repeat(1_300));
                let _ = db
                    .insert_trace(InsertTraceRequest {
                        created_at_ms: Some(day_start + (idx as i64) * 1_000),
                        session_id: Some("sess-reflect".to_owned()),
                        source: "proxy".to_owned(),
                        model: Some(DEFAULT_MODEL_ALIAS.to_owned()),
                        endpoint: Some("http://127.0.0.1:8081/v1/chat/completions".to_owned()),
                        request_json: Some(
                            json!({"messages": [{"role": "user", "content": body}]}).to_string(),
                        ),
                        response_text: Some(marker),
                        tool_calls_json: None,
                        prompt_tokens: Some(400),
                        completion_tokens: Some(50),
                        ttft_ms: Some(5),
                        total_ms: Some(15),
                        free_vram_mib: Some(4_096),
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
            }
            let traces = db.list_traces_in_range(day_start, day_start + MS_PER_DAY, 50).unwrap();
            let (block, kept, dropped) = format_budgeted_traces_for_reflect(&traces, 2_000);
            assert!(dropped > 0, "expected oldest traces dropped");
            assert!(kept > 0, "expected newest traces kept");
            assert!(!block.contains("TRACE-MARKER-00"), "oldest trace should be dropped");
            assert!(block.contains("TRACE-MARKER-29"), "newest trace should be retained");
            assert_eq!(
                block.matches("<<<").count(),
                block.matches(">>>").count(),
                "<<<...>>> fences must stay balanced"
            );
        }

        // Mock proxy verifies prompt stays <= 10,000 tokens and returns a valid L<n>#<4-hex> plan.
        let retire_ref = ref_for(mem_content, 3);
        let seen_prompt_tokens = Arc::new(Mutex::new(Vec::<usize>::new()));
        let seen_hdr = Arc::new(Mutex::new(Option::<String>::None));
        let tokens_c = Arc::clone(&seen_prompt_tokens);
        let hdr_c = Arc::clone(&seen_hdr);

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: axum::http::HeaderMap, Json(body): Json<Value>| {
                let tokens = Arc::clone(&tokens_c);
                let hdr = Arc::clone(&hdr_c);
                let rref = retire_ref.clone();
                async move {
                    tokens
                        .lock()
                        .unwrap()
                        .push(estimate_tokens_fallback(&body["messages"].to_string()));
                    *hdr.lock().unwrap() = headers
                        .get("x-rusty-ai-loop-run-id")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    let reply = json!({
                        "summary": "Trimmed reflect test",
                        "ops": [{ "op": "retire", "target": rref, "reason": "stale" }]
                    })
                    .to_string();
                    Json(json!({
                        "id": "ref-0",
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": reply } }],
                        "usage": { "prompt_tokens": 6_500, "completion_tokens": 45 },
                        "timings": { "cache_n": 3_250 }
                    }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let report = run_reflect(ReflectConfig {
            memory_dir: mem_dir,
            state_db: db_path.clone(),
            proxy_url: format!("http://{addr}/v1/chat/completions"),
            model: DEFAULT_MODEL_ALIAS.to_owned(),
            api_key: None,
            date,
            dry_run: false,
            max_traces: 50,
            http_timeout: Duration::from_secs(10),
        })
        .await
        .unwrap();
        server.abort();

        assert!(!report.dry_run);
        assert_eq!(report.validated_ops, 1);
        let observed_tokens = seen_prompt_tokens.lock().unwrap();
        assert_eq!(observed_tokens.len(), 1);
        assert!(
            observed_tokens[0] <= REFLECT_MAX_PROMPT_TOKENS,
            "reflect prompt exceeded 10k cap: {} > {}",
            observed_tokens[0],
            REFLECT_MAX_PROMPT_TOKENS
        );
        assert!(
            seen_hdr.lock().unwrap().as_deref().unwrap_or("").starts_with("reflect-")
        );

        let db = StateDb::open(&db_path).unwrap();
        let runs = db
            .list_loop_runs(ListLoopRunsFilter {
                status: None,
                session_id: None,
                limit: 10,
            })
            .unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].mode, LoopMode::Reflect);
        assert_eq!(runs[0].status, LoopStatus::Completed);
        assert!(runs[0].rot_score.is_some());
        let steps = db.list_loop_steps(&runs[0].run_id, None).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].stage, "observe");
        assert_eq!(steps[0].spillover_count, 1);
    }
}
