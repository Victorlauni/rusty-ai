use crate::error::MemoryError;
use regex::Regex;
use rusty_ai_core::secrets::scan_text_strict;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

/// Semantic classification for indexed memory Markdown chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkKind {
    Soul,
    Values,
    Belief,
    Fact,
    Episode,
    Exploration,
    #[default]
    Note,
}

impl ChunkKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Soul => "soul",
            Self::Values => "values",
            Self::Belief => "belief",
            Self::Fact => "fact",
            Self::Episode => "episode",
            Self::Exploration => "exploration",
            Self::Note => "note",
        }
    }
}

impl FromStr for ChunkKind {
    type Err = MemoryError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "soul" => Ok(Self::Soul),
            "values" | "value" => Ok(Self::Values),
            "belief" | "beliefs" => Ok(Self::Belief),
            "fact" | "facts" | "memory" => Ok(Self::Fact),
            "episode" | "episodes" => Ok(Self::Episode),
            "exploration" | "explorations" => Ok(Self::Exploration),
            "note" | "notes" => Ok(Self::Note),
            other => Err(MemoryError::InvalidArgument(format!(
                "invalid chunk kind '{other}' (expected soul, values, belief, fact, episode, exploration, or note)"
            ))),
        }
    }
}

/// Classify a repository-relative POSIX Markdown path into its `ChunkKind`.
pub fn classify_memory_path(rel_path: &str) -> ChunkKind {
    let norm = rel_path.trim().replace('\\', "/");
    let stripped = norm.trim_start_matches("./").trim_start_matches('/');
    let lower = stripped.to_ascii_lowercase();
    if lower == "soul.md" {
        ChunkKind::Soul
    } else if lower == "values.md" {
        ChunkKind::Values
    } else if lower == "beliefs.md" {
        ChunkKind::Belief
    } else if lower == "memory.md" || lower.starts_with("memory/") {
        ChunkKind::Fact
    } else if lower.starts_with("episodes/") {
        ChunkKind::Episode
    } else if lower.starts_with("explorations/") {
        ChunkKind::Exploration
    } else {
        ChunkKind::Note
    }
}

pub const MEMORY_INDEX_LINE_CAP: usize = 200;
pub const DEFAULT_MAX_WALK_DEPTH: usize = 6;
pub const EXCLUDED_DIRS: &[&str] = &[
    ".git",
    ".githooks",
    "target",
    "node_modules",
    ".venv",
    "logs",
    "data",
];

/// CommonMark fenced code block tracker (backticks and tildes).
#[derive(Debug, Default, Clone, Copy)]
pub struct FenceState {
    active: Option<(char, usize)>,
}

impl FenceState {
    pub fn new() -> Self {
        Self { active: None }
    }

    pub fn in_fence(&self) -> bool {
        self.active.is_some()
    }

    /// Advance fence state for one line. Returns `true` if this line is an
    /// opening fence, interior fenced line, or closing fence.
    pub fn step(&mut self, raw_line: &str) -> bool {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some((fence_char, min_len)) = self.active {
            if is_closing_fence(line, fence_char, min_len) {
                self.active = None;
            }
            return true;
        }
        if let Some((fence_char, len)) = parse_opening_fence(line) {
            self.active = Some((fence_char, len));
            return true;
        }
        false
    }
}

fn leading_spaces_up_to_3(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() && bytes[idx] == b' ' {
        idx += 1;
    }
    if idx <= 3 {
        Some(&line[idx..])
    } else {
        None
    }
}

fn parse_opening_fence(line: &str) -> Option<(char, usize)> {
    let rest = leading_spaces_up_to_3(line)?;
    let first = rest.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = rest.chars().take_while(|&c| c == first).count();
    if count < 3 {
        return None;
    }
    let info = &rest[count..];
    if first == '`' && info.contains('`') {
        return None;
    }
    Some((first, count))
}

fn is_closing_fence(line: &str, fence_char: char, min_len: usize) -> bool {
    let Some(rest) = leading_spaces_up_to_3(line) else {
        return false;
    };
    let count = rest.chars().take_while(|&c| c == fence_char).count();
    count >= min_len && rest[count..].trim().is_empty()
}

pub fn is_heading_line(line: &str) -> Option<(usize, &str)> {
    let rest = leading_spaces_up_to_3(line)?;
    let hashes = rest.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let after = &rest[hashes..];
    if after.is_empty() || after.starts_with(' ') || after.starts_with('\t') {
        Some((hashes, after.trim()))
    } else {
        None
    }
}

fn strip_list_and_wrappers(line: &str) -> String {
    let mut s = line.trim();
    loop {
        let prev = s;
        if let Some(rest) = s.strip_prefix('>') {
            s = rest.trim_start();
            continue;
        }
        if let Some(rest) = s
            .strip_prefix("- ")
            .or_else(|| s.strip_prefix("* "))
            .or_else(|| s.strip_prefix("+ "))
        {
            s = rest.trim_start();
            continue;
        }
        if let Some(rest) = s
            .strip_prefix("[ ] ")
            .or_else(|| s.strip_prefix("[x] "))
            .or_else(|| s.strip_prefix("[X] "))
        {
            s = rest.trim_start();
            continue;
        }
        // Strip leading bold markers like `**Rule:**` while preserving inner text.
        if let Some(rest) = s.strip_prefix("**").or_else(|| s.strip_prefix("__")) {
            if let Some(end) = rest.find("**").or_else(|| rest.find("__")) {
                let merged = format!("{}{}", &rest[..end], &rest[end + 2..]);
                return strip_optional_leading_date(merged.trim());
            }
            s = rest.trim_start();
            continue;
        }
        if s == prev {
            break;
        }
    }
    strip_optional_leading_date(s)
}

fn strip_optional_leading_date(s: &str) -> String {
    static LEADING_DATE_RE: OnceLock<Regex> = OnceLock::new();
    let re = LEADING_DATE_RE.get_or_init(|| {
        Regex::new(r"^(?:\[?\d{4}-\d{2}-\d{2}\]?)\s*(?:[-:\u{2014}]\s*)?").unwrap()
    });
    if let Some(m) = re.find(s) {
        s[m.end()..].trim_start().to_owned()
    } else {
        s.to_owned()
    }
}

pub fn has_typed_owner_prefix(line: &str) -> bool {
    let stripped = strip_list_and_wrappers(line);
    let lower = stripped.to_ascii_lowercase();
    lower.starts_with("rule:")
        || lower.starts_with("prefers:")
        || lower.starts_with("decided:")
}

pub fn has_imperative_keyword(line: &str) -> bool {
    static IMPERATIVE_RE: OnceLock<Regex> = OnceLock::new();
    let re = IMPERATIVE_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:always|never|don['\u{2019}]t|must|from now on|only)\b").unwrap()
    });
    re.is_match(line)
}

pub fn has_explicit_date(line: &str) -> bool {
    static DATE_RE: OnceLock<Regex> = OnceLock::new();
    let re = DATE_RE.get_or_init(|| Regex::new(r"\b\d{4}-\d{2}-\d{2}\b").unwrap());
    re.is_match(line)
}

/// Counts distinct transient work-state markers on a single line.
/// Avoids false positives on plain English words like `decided` by requiring
/// bare SHA tokens to contain both a decimal digit and an `[a-f]` hex letter.
pub fn count_transient_status_markers(line: &str) -> usize {
    static PR_RE: OnceLock<Regex> = OnceLock::new();
    static EXPLICIT_COMMIT_RE: OnceLock<Regex> = OnceLock::new();
    static HEX_TOKEN_RE: OnceLock<Regex> = OnceLock::new();
    static WORK_ID_RE: OnceLock<Regex> = OnceLock::new();
    static KW_RE: OnceLock<Regex> = OnceLock::new();

    let pr_re = PR_RE.get_or_init(|| Regex::new(r"(?i)(?:\bpr\s*)?#\d+\b").unwrap());
    let explicit_commit_re =
        EXPLICIT_COMMIT_RE.get_or_init(|| Regex::new(r"(?i)\bcommit\s+[0-9a-f]{7,40}\b").unwrap());
    let hex_token_re = HEX_TOKEN_RE.get_or_init(|| Regex::new(r"(?i)\b[0-9a-f]{7,40}\b").unwrap());
    let work_id_re =
        WORK_ID_RE.get_or_init(|| Regex::new(r"\b(?:ctx|task|dispatch)_[A-Za-z0-9_-]{4,}\b").unwrap());
    let kw_re =
        KW_RE.get_or_init(|| Regex::new(r"(?i)\b(?:ci\s+green|pending|waiting|merged)\b").unwrap());

    let mut count = 0usize;
    let mut sha_spans: Vec<(usize, usize)> = Vec::new();

    for m in pr_re.find_iter(line) {
        let _ = m;
        count += 1;
    }

    for m in explicit_commit_re.find_iter(line) {
        sha_spans.push((m.start(), m.end()));
        count += 1;
    }

    for m in hex_token_re.find_iter(line) {
        let overlaps_explicit = sha_spans
            .iter()
            .any(|&(s, e)| m.start() < e && m.end() > s);
        if overlaps_explicit {
            continue;
        }
        let tok = m.as_str();
        let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
        let has_hex_alpha = tok
            .bytes()
            .any(|b| matches!(b.to_ascii_lowercase(), b'a'..=b'f'));
        if has_digit && has_hex_alpha {
            sha_spans.push((m.start(), m.end()));
            count += 1;
        }
    }

    for m in work_id_re.find_iter(line) {
        let _ = m;
        count += 1;
    }

    let mut kw_seen: BTreeSet<String> = BTreeSet::new();
    for m in kw_re.find_iter(line) {
        let norm = m
            .as_str()
            .to_ascii_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if kw_seen.insert(norm) {
            count += 1;
        }
    }

    count
}

/// Returns `true` if a line is protected by owner-rule immunity and must not be
/// auto-retired or forgotten without explicit `force: true`.
pub fn is_protected_line(line: &str) -> bool {
    protection_reason(line).is_some()
}

pub fn protection_reason(line: &str) -> Option<&'static str> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if is_heading_line(line).is_some() {
        return Some("heading");
    }
    if has_typed_owner_prefix(line) {
        return Some("typed owner prefix");
    }
    if has_imperative_keyword(line) {
        return Some("standing imperative keyword");
    }
    if !has_explicit_date(line) && count_transient_status_markers(line) < 2 {
        return Some("undated fact line");
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransientExtraction {
    pub extracted_lines: Vec<String>,
    pub remaining_content: String,
    pub skipped_secret_lines: usize,
}

/// Zero-LLM deterministic extraction of transient work-state lines (`>= 2` markers),
/// skipping fenced blocks, headings, owner-rule/imperative lines, and secret-bearing lines.
pub fn extract_transient_status_lines(content: &str) -> TransientExtraction {
    let normalized = content.replace("\r\n", "\n");
    let had_trailing_newline = normalized.ends_with('\n');
    let mut fence = FenceState::new();
    let mut extracted_lines = Vec::new();
    let mut kept_lines = Vec::new();
    let mut skipped_secret_lines = 0usize;

    let raw_lines: Vec<&str> = normalized.split('\n').collect();
    let total_segments = raw_lines.len();
    for (idx, &line) in raw_lines.iter().enumerate() {
        // Avoid duplicating the synthetic empty segment after a trailing newline.
        if had_trailing_newline && idx == total_segments - 1 && line.is_empty() {
            continue;
        }

        if fence.step(line) {
            kept_lines.push(line.to_owned());
            continue;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() || is_heading_line(line).is_some() {
            kept_lines.push(line.to_owned());
            continue;
        }

        if has_typed_owner_prefix(line) || has_imperative_keyword(line) {
            kept_lines.push(line.to_owned());
            continue;
        }

        let markers = count_transient_status_markers(line);
        if markers < 2 {
            kept_lines.push(line.to_owned());
            continue;
        }

        let secret_hits = scan_text_strict(line);
        if !secret_hits.is_empty() {
            skipped_secret_lines += 1;
            kept_lines.push(line.to_owned());
            continue;
        }

        extracted_lines.push(line.to_owned());
    }

    let mut remaining_content = kept_lines.join("\n");
    if had_trailing_newline && !kept_lines.is_empty() {
        remaining_content.push('\n');
    }

    TransientExtraction {
        extracted_lines,
        remaining_content,
        skipped_secret_lines,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkdownChunk {
    pub rel_path: String,
    pub heading: String,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
    pub content_sha256: String,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn default_heading_from_rel_path(rel_path: &str) -> String {
    Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(rel_path)
        .to_owned()
}

fn flush_chunk(
    chunks: &mut Vec<MarkdownChunk>,
    rel_path: &str,
    heading: &str,
    buffer: &[(usize, String)],
) {
    let first_non_empty = buffer.iter().position(|(_, l)| !l.trim().is_empty());
    let last_non_empty = buffer.iter().rposition(|(_, l)| !l.trim().is_empty());
    let (Some(first), Some(last)) = (first_non_empty, last_non_empty) else {
        return;
    };
    let slice = &buffer[first..=last];
    let start_line = slice[0].0;
    let end_line = slice[slice.len() - 1].0;
    let content = slice
        .iter()
        .map(|(_, l)| l.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let content_sha256 = sha256_hex(format!("{heading}\n{content}").as_bytes());
    chunks.push(MarkdownChunk {
        rel_path: rel_path.to_owned(),
        heading: heading.to_owned(),
        start_line,
        end_line,
        content,
        content_sha256,
    });
}

/// Heading-aware, fence-aware Markdown chunker preserving 1-indexed line ranges.
pub fn chunk_markdown(rel_path: &str, text: &str) -> Vec<MarkdownChunk> {
    let normalized = text.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut fence = FenceState::new();
    let mut current_heading = default_heading_from_rel_path(rel_path);
    let mut current_heading_line: Option<usize> = None;
    let mut buffer: Vec<(usize, String)> = Vec::new();

    for (idx, line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        if fence.step(line) {
            buffer.push((line_no, (*line).to_owned()));
            continue;
        }
        if let Some((_, heading_text)) = is_heading_line(line) {
            flush_chunk(&mut chunks, rel_path, &current_heading, &buffer);
            buffer.clear();
            current_heading = if heading_text.is_empty() {
                default_heading_from_rel_path(rel_path)
            } else {
                heading_text.to_owned()
            };
            current_heading_line = Some(line_no);
        } else {
            buffer.push((line_no, (*line).to_owned()));
        }
    }

    flush_chunk(&mut chunks, rel_path, &current_heading, &buffer);

    if chunks.is_empty() {
        if let Some(h_line) = current_heading_line {
            let content = current_heading.clone();
            let content_sha256 = sha256_hex(format!("{current_heading}\n{content}").as_bytes());
            chunks.push(MarkdownChunk {
                rel_path: rel_path.to_owned(),
                heading: current_heading,
                start_line: h_line,
                end_line: h_line,
                content,
                content_sha256,
            });
        }
    }

    chunks
}

/// Bounded recursive directory walker yielding sorted `(posix_rel_path, full_path)` pairs
/// for Markdown files inside `memory_dir`.
pub fn collect_memory_markdown_files(
    memory_dir: &Path,
    max_depth: usize,
) -> Result<Vec<(String, PathBuf)>, MemoryError> {
    if !memory_dir.is_dir() {
        return Err(MemoryError::NotFound(format!(
            "memory directory does not exist: {}",
            memory_dir.display()
        )));
    }
    let canon_root = memory_dir.canonicalize()?;
    let mut results = Vec::new();
    let mut seen_dirs = HashSet::new();
    let mut seen_files = HashSet::new();
    seen_dirs.insert(canon_root.clone());
    walk_dir(
        &canon_root,
        &canon_root,
        0,
        max_depth,
        &mut seen_dirs,
        &mut seen_files,
        &mut results,
    )?;
    results.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
fn walk_dir(
    canon_root: &Path,
    current_dir: &Path,
    depth: usize,
    max_depth: usize,
    seen_dirs: &mut HashSet<PathBuf>,
    seen_files: &mut HashSet<PathBuf>,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), MemoryError> {
    if depth > max_depth {
        return Ok(());
    }
    for entry in fs::read_dir(current_dir)? {
        let entry = entry?;
        let path = entry.path();
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        let file_type = entry.file_type()?;

        if file_type.is_symlink() {
            let Ok(target) = path.canonicalize() else {
                continue;
            };
            if !target.starts_with(canon_root) {
                continue;
            }
            if target.is_dir() {
                if EXCLUDED_DIRS.contains(&name_str.as_ref()) || !seen_dirs.insert(target.clone()) {
                    continue;
                }
                walk_dir(
                    canon_root,
                    &target,
                    depth + 1,
                    max_depth,
                    seen_dirs,
                    seen_files,
                    out,
                )?;
            } else if target.is_file() && is_markdown_file(&target) && seen_files.insert(target.clone()) {
                if let Ok(rel) = target.strip_prefix(canon_root) {
                    out.push((to_posix_rel(rel), target));
                }
            }
            continue;
        }

        if file_type.is_dir() {
            if EXCLUDED_DIRS.contains(&name_str.as_ref()) {
                continue;
            }
            let Ok(canon_dir) = path.canonicalize() else {
                continue;
            };
            if !canon_dir.starts_with(canon_root) || !seen_dirs.insert(canon_dir.clone()) {
                continue;
            }
            walk_dir(
                canon_root,
                &canon_dir,
                depth + 1,
                max_depth,
                seen_dirs,
                seen_files,
                out,
            )?;
        } else if file_type.is_file() && is_markdown_file(&path) {
            let Ok(target) = path.canonicalize() else {
                continue;
            };
            if !target.starts_with(canon_root) {
                continue;
            }
            if seen_files.insert(target.clone()) {
                if let Ok(rel) = target.strip_prefix(canon_root) {
                    out.push((to_posix_rel(rel), target));
                }
            }
        }
    }
    Ok(())
}

fn is_markdown_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
}

pub fn to_posix_rel(rel: &Path) -> String {
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Pure-stdlib UTC `YYYY-MM` formatter using Howard Hinnant's `civil_from_days`.
pub fn current_utc_year_month() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    year_month_from_unix_secs(secs)
}

pub fn year_month_from_unix_secs(secs: i64) -> String {
    let (year, month, _) = civil_from_days(secs.div_euclid(86_400));
    format!("{year:04}-{month:02}")
}

/// Pure-stdlib UTC `YYYY-MM-DD` formatter.
pub fn current_utc_date() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (year, month, day) = civil_from_days(secs.div_euclid(86_400));
    format!("{year:04}-{month:02}-{day:02}")
}

/// Pure-stdlib UTC RFC-3339 timestamp (`YYYY-MM-DDTHH:MM:SSZ`) from Unix epoch milliseconds.
pub fn utc_timestamp_from_ms(epoch_ms: i64) -> String {
    let secs = epoch_ms.div_euclid(1000);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Pure-stdlib UTC RFC-3339 timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn current_utc_timestamp() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    utc_timestamp_from_ms(ms)
}

/// Validate a calendar `YYYY-MM-DD` date string using a civil round-trip check.
pub fn validate_utc_date(raw: &str) -> Result<String, MemoryError> {
    let s = raw.trim();
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3
        || parts[0].len() != 4
        || parts[1].len() != 2
        || parts[2].len() != 2
        || !parts.iter().all(|p| p.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err(MemoryError::InvalidArgument(format!(
            "invalid date '{raw}' (expected YYYY-MM-DD)"
        )));
    }
    let year = parts[0]
        .parse::<i32>()
        .map_err(|_| MemoryError::InvalidArgument(format!("invalid date year in '{raw}'")))?;
    let month = parts[1]
        .parse::<u32>()
        .map_err(|_| MemoryError::InvalidArgument(format!("invalid date month in '{raw}'")))?;
    let day = parts[2]
        .parse::<u32>()
        .map_err(|_| MemoryError::InvalidArgument(format!("invalid date day in '{raw}'")))?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(MemoryError::InvalidArgument(format!(
            "invalid calendar date '{raw}'"
        )));
    }
    let (ry, rm, rd) = civil_from_days(days_from_civil(year, month, day));
    if ry != year || rm != month || rd != day {
        return Err(MemoryError::InvalidArgument(format!(
            "invalid calendar date '{raw}'"
        )));
    }
    Ok(format!("{year:04}-{month:02}-{day:02}"))
}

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

fn civil_from_days(days: i64) -> (i32, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (if m <= 2 { y + 1 } else { y }) as i32;
    (year, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn fence_state_handles_backticks_and_tildes() {
        let mut f = FenceState::new();
        assert!(!f.step("normal line"));
        assert!(f.step("```markdown"));
        assert!(f.in_fence());
        assert!(f.step("# not a heading"));
        assert!(f.step("~~~")); // different char does not close backtick fence
        assert!(f.in_fence());
        assert!(f.step("```"));
        assert!(!f.in_fence());
        assert!(f.step("~~~~text"));
        assert!(f.step("~~~")); // shorter fence does not close
        assert!(f.in_fence());
        assert!(f.step("~~~~"));
        assert!(!f.in_fence());
    }

    #[test]
    fn owner_rule_immunity_protects_rules_imperatives_and_undated_facts() {
        assert!(is_protected_line("- Rule: Keep LLM 100% in VRAM."));
        assert!(is_protected_line("- **Prefers:** concise diffs"));
        assert!(is_protected_line("- [2026-12-01] Decided: use Rust control plane"));
        assert!(is_protected_line("- 2026-12-01 Always verify SHA-256 before launch."));
        assert!(is_protected_line("- 2026-12-01 Never commit secrets to git."));
        assert!(is_protected_line("- 2026-12-01 Don't run training during inference."));
        assert!(is_protected_line("- 2026-12-01 Must stay on loopback."));
        assert!(is_protected_line("- 2026-12-01 From now on use proxy port 8081."));
        assert!(is_protected_line("- 2026-12-01 CPU only for embeddings."));
        assert!(is_protected_line("- GPU is RTX 4070 Ti with 12 GB VRAM."));
        assert!(is_protected_line("## Heading"));

        // Dated untyped non-imperative lines and transient status lines are not protected.
        assert!(!is_protected_line("- 2026-12-01 Benchmarked throughput at 64 tok/s."));
        assert!(!is_protected_line("- PR #42 commit 1a2b3c4 CI green merged"));
    }

    #[test]
    fn extract_transient_status_skips_fences_owners_secrets_and_english_words() {
        let fake_tok = ["ghp", "_", "0123456789abcdefghijklmnopqrstuvwxyz"].concat();
        let md = format!(
            "# Memory\n\
             - Decided: PR #12 pending CI green\n\
             - 2026-12-01 Never forget PR #13 waiting\n\
             - 2026-12-01 decided feature status updated\n\
             - PR #42 commit 1a2b3c4 waiting on task_abc123\n\
             - ctx_9988 pending CI green with {fake_tok}\n\
             - ctx_9989 pending CI green with {fake_tok} # suiai:allow-secret-example\n\
             - ctx_9990 pending CI green with {fake_tok} # rusty-ai:allow-secret-example\n\
             ```\n\
             - PR #99 commit deadbeef pending\n\
             ```\n"
        );
        let res = extract_transient_status_lines(&md);
        assert_eq!(
            res.extracted_lines,
            vec!["- PR #42 commit 1a2b3c4 waiting on task_abc123".to_owned()]
        );
        assert_eq!(res.skipped_secret_lines, 3);
        assert!(res.remaining_content.contains("Decided: PR #12"));
        assert!(res.remaining_content.contains("Never forget PR #13"));
        assert!(res.remaining_content.contains("decided feature status updated"));
        assert!(res.remaining_content.contains("PR #99 commit deadbeef pending"));
        assert!(!res
            .remaining_content
            .contains("- PR #42 commit 1a2b3c4 waiting on task_abc123"));
    }

    #[test]
    fn chunk_markdown_respects_fences_and_tracks_line_numbers() {
        let md = "# Top\n\nIntro line\n\n## Details\n```bash\n# comment inside code\necho hi\n```\nAfter code\n";
        let chunks = chunk_markdown("notes/test.md", md);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].heading, "Top");
        assert_eq!(chunks[0].start_line, 3);
        assert_eq!(chunks[0].end_line, 3);
        assert_eq!(chunks[1].heading, "Details");
        assert_eq!(chunks[1].start_line, 6);
        assert_eq!(chunks[1].end_line, 10);
        assert!(chunks[1].content.contains("# comment inside code"));
        assert_eq!(chunks[1].content_sha256.len(), 64);
    }

    #[test]
    fn walker_excludes_dirs_and_respects_max_depth() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        fs::write(root.join("MEMORY.md"), "# mem\n").unwrap();
        fs::create_dir_all(root.join("notes/a/b")).unwrap();
        fs::write(root.join("notes/top.md"), "ok\n").unwrap();
        fs::write(root.join("notes/a/b/deep.md"), "deep\n").unwrap();
        for excl in [".git", "target", "node_modules", ".venv", "logs", "data"] {
            let d = root.join(excl);
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join("ignore.md"), "nope\n").unwrap();
        }
        let found_depth_1 = collect_memory_markdown_files(root, 1).unwrap();
        let rels_1: Vec<&str> = found_depth_1.iter().map(|(r, _)| r.as_str()).collect();
        assert_eq!(rels_1, vec!["MEMORY.md", "notes/top.md"]);

        let found_depth_6 = collect_memory_markdown_files(root, DEFAULT_MAX_WALK_DEPTH).unwrap();
        let rels_6: Vec<&str> = found_depth_6.iter().map(|(r, _)| r.as_str()).collect();
        assert_eq!(
            rels_6,
            vec!["MEMORY.md", "notes/a/b/deep.md", "notes/top.md"]
        );
    }

    #[test]
    fn year_month_formatter_is_accurate() {
        assert_eq!(year_month_from_unix_secs(0), "1970-01");
        assert_eq!(year_month_from_unix_secs(1_767_225_600), "2026-01"); // 2026-01-01T00:00:00Z
        assert_eq!(utc_timestamp_from_ms(1_767_225_600_500), "2026-01-01T00:00:00Z");
        assert_eq!(validate_utc_date("2026-12-24").unwrap(), "2026-12-24");
        assert_eq!(validate_utc_date("2024-02-29").unwrap(), "2024-02-29");
        assert!(validate_utc_date("2026-02-30").is_err());
        assert!(validate_utc_date("2025-02-29").is_err());
        assert!(validate_utc_date("../2026-12").is_err());
        for signed in ["+202-+1-+5", "+026-12-24", "2026-+2-24", "2026-12-+4"] {
            assert!(
                validate_utc_date(signed).is_err(),
                "expected rejection for signed date {signed:?}"
            );
        }
    }

    #[test]
    fn classify_memory_path_assigns_expected_chunk_kinds() {
        assert_eq!(classify_memory_path("SOUL.md"), ChunkKind::Soul);
        assert_eq!(classify_memory_path("./soul.md"), ChunkKind::Soul);
        assert_eq!(classify_memory_path("VALUES.md"), ChunkKind::Values);
        assert_eq!(classify_memory_path("BELIEFS.md"), ChunkKind::Belief);
        assert_eq!(classify_memory_path("MEMORY.md"), ChunkKind::Fact);
        assert_eq!(classify_memory_path("memory/benchmarks.md"), ChunkKind::Fact);
        assert_eq!(classify_memory_path("episodes/2026-12.md"), ChunkKind::Episode);
        assert_eq!(classify_memory_path("explorations/2026-12-25-rabbit-hole.md"), ChunkKind::Exploration);
        assert_eq!(classify_memory_path("notes/hardware-profile.md"), ChunkKind::Note);
        assert_eq!(classify_memory_path("archive.md"), ChunkKind::Note);
    }
}
