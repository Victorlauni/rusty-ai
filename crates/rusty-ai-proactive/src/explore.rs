use crate::error::ProactiveError;
use crate::loop_engine::{
    compute_rot_score_0_100, compute_step_eval, spill_if_needed, strip_think_blocks,
    WorkingMemory,
};
use crate::reflect::{normalize_chat_completions_url, strip_json_code_fence, DEFAULT_MODEL_ALIAS};
use crate::sandbox_fetch::{fetch_public_url, FetchConfig, DEFAULT_FETCH_TIMEOUT};
use rusty_ai_core::budget::{
    enforce_step_budget, RecalledHit, StepBudget, StepBudgetInput, TokenEstimator,
};
use rusty_ai_core::identity::{
    assemble_split_prompt, assemble_system_prompt, is_protected_identity_path, IdentityBundle,
    MindState, PromptMode,
};
use rusty_ai_core::secrets::{is_blocked_filename, redact_secret_like, scan_text_strict};
use rusty_ai_core::text::{fence_untrusted, floor_char_boundary};
use rusty_ai_db::{
    AddCuriosityRequest, ClaimCuriosityTarget, CompleteExplorationRequest, CreateLoopRunRequest,
    CuriosityDomain, CuriosityItem, CuriositySourceKind, CuriosityStatus, ExplorationRunStatus,
    FinishExplorationRequest, FinishLoopRunRequest, InsertLoopStepRequest, LoopMode, LoopStatus,
    StartExplorationRequest, StateDb,
};
use rusty_ai_memory::{
    build_embedder_auto, current_utc_date, is_heading_line, memory_update_mind_state,
    validate_utc_date, write_lf_atomic, EmbedderSelection, FenceState, MemoryIndex, SearchMode,
    UpdateMindStateRequest, EXCLUDED_DIRS,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_EXPLORE_ENDPOINT: &str = "http://127.0.0.1:8081/v1";
pub const DEFAULT_MAX_SOURCES: usize = 2;
pub const HARD_CAP_MAX_SOURCES: usize = 5;
pub const EXPLORE_ACTIVE_STEP_TOKEN_CAP: u32 = 12_288;
pub const EXPLORE_MAX_REPAIR_RETRIES: u32 = 2;
pub const EXPLORE_WORKER_REPAIR_MAX_TOKENS: u32 = 512;
const EXPLORE_SYNTH_MAX_OUTPUT_TOKENS: usize = 2_048;
const EXPLORE_TEMPLATE_MARGIN_TOKENS: usize = 512;
const MAX_FOLLOWUPS: usize = 2;
const MAX_LOCAL_FILES_SCANNED: usize = 200;
const MAX_LOCAL_FILE_BYTES: u64 = 256 * 1024;
const MAX_LOCAL_SNIPPETS: usize = 3;
const MAX_LOCAL_SNIPPET_BYTES: usize = 1_200;
const MAX_LOCAL_WALK_DEPTH: usize = 4;

#[derive(Debug, Clone)]
pub struct ExploreOptions {
    pub workspace_root: Option<PathBuf>,
    pub memory_dir: PathBuf,
    pub state_db: PathBuf,
    pub memory_index_db: PathBuf,
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub send_chat_template_kwargs: bool,
    pub curiosity_id: Option<i64>,
    pub topic: Option<String>,
    pub dry_run: bool,
    pub no_web: bool,
    pub max_sources: usize,
    pub feed_urls: Vec<String>,
    pub read_roots: Vec<PathBuf>,
    pub embedder: EmbedderSelection,
    pub http_timeout: Duration,
    pub fetch_timeout: Duration,
    pub date_override: Option<String>,
    #[cfg(test)]
    pub(crate) allow_loopback_fetch_for_tests: bool,
}

impl Default for ExploreOptions {
    fn default() -> Self {
        Self {
            workspace_root: None,
            memory_dir: PathBuf::from("../memory"),
            state_db: PathBuf::from("data/state.db"),
            memory_index_db: PathBuf::from("data/memory-index.db"),
            endpoint: DEFAULT_EXPLORE_ENDPOINT.to_owned(),
            model: DEFAULT_MODEL_ALIAS.to_owned(),
            api_key: None,
            send_chat_template_kwargs: true,
            curiosity_id: None,
            topic: None,
            dry_run: false,
            no_web: false,
            max_sources: DEFAULT_MAX_SOURCES,
            feed_urls: Vec::new(),
            read_roots: Vec::new(),
            embedder: EmbedderSelection::default(),
            http_timeout: Duration::from_secs(120),
            fetch_timeout: DEFAULT_FETCH_TIMEOUT,
            date_override: None,
            #[cfg(test)]
            allow_loopback_fetch_for_tests: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreSourceSummary {
    pub kind: String,
    pub reference: String,
    pub title: Option<String>,
    pub bytes: usize,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreReport {
    pub status: String,
    pub dry_run: bool,
    pub run_id: Option<i64>,
    pub curiosity_id: Option<i64>,
    pub topic: Option<String>,
    pub question: Option<String>,
    pub sources: Vec<ExploreSourceSummary>,
    pub journal_rel_path: Option<String>,
    pub belief_updated: bool,
    pub mind_state_updated: bool,
    pub followups_spawned: usize,
    pub novelty_score: Option<i64>,
    pub teaser: Option<String>,
    pub thought_summary: Option<String>,
    pub prompt_summary: Option<String>,
    pub reindexed: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BeliefUpdateDraft {
    pub statement: String,
    #[serde(default)]
    pub confidence: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FollowUpCuriosityDraft {
    pub topic: String,
    pub question: String,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub priority: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExploreSynthesis {
    pub thought_journal: String,
    pub thought_summary: String,
    #[serde(default)]
    pub novelty_score: Option<i64>,
    #[serde(default)]
    pub teaser: Option<String>,
    #[serde(default)]
    pub belief_update: Option<BeliefUpdateDraft>,
    #[serde(default)]
    pub follow_up_curiosities: Vec<FollowUpCuriosityDraft>,
    #[serde(default)]
    pub mood_shift: Option<String>,
    #[serde(default)]
    pub new_obsession: Option<String>,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn ensure_no_secrets(label: &str, text: &str) -> Result<(), ProactiveError> {
    if let Some(hit) = scan_text_strict(text).into_iter().next() {
        return Err(ProactiveError::Execution(format!(
            "secret pattern detected in {label} ({}); aborting exploration write",
            hit.rule_id
        )));
    }
    Ok(())
}

fn verify_memory_non_main_branch(memory_dir: &Path) -> Result<String, ProactiveError> {
    if !memory_dir.join(".git").exists() {
        return Ok("non-git".to_owned());
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(memory_dir)
        .args(["symbolic-ref", "--short", "HEAD"])
        .output()
        .map_err(|e| ProactiveError::Git(format!("failed to execute git: {e}")))?;
    if !out.status.success() {
        return Err(ProactiveError::Git(
            "memory repo is not on a named branch (detached HEAD or invalid git repo)".to_owned(),
        ));
    }
    let branch = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if branch.is_empty() || matches!(branch.as_str(), "main" | "master") {
        return Err(ProactiveError::Git(format!(
            "memory repo branch is '{branch}'; direct exploration writes on main/master are blocked"
        )));
    }
    Ok(branch)
}

fn check_confined_memory_path(memory_dir: &Path, rel_path: &str) -> Result<PathBuf, ProactiveError> {
    if is_protected_identity_path(rel_path) {
        return Err(ProactiveError::Execution(format!(
            "refusing to write protected identity file '{rel_path}'"
        )));
    }
    let canon_root = memory_dir.canonicalize()?;
    let target = canon_root.join(rel_path);
    for anc in target.ancestors() {
        if anc == canon_root {
            break;
        }
        match fs::symlink_metadata(anc) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(ProactiveError::Execution(format!(
                        "symlink component blocked inside target path '{rel_path}'"
                    )));
                }
                let canon_anc = anc.canonicalize()?;
                if !canon_anc.starts_with(&canon_root) {
                    return Err(ProactiveError::Execution(format!(
                        "target '{rel_path}' escapes memory directory"
                    )));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(ProactiveError::Io(e)),
        }
    }
    Ok(target)
}

fn slugify_topic(topic: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in topic.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 48 {
            break;
        }
    }
    let trimmed = out.trim_matches('-').to_owned();
    if trimmed.is_empty() {
        "exploration".to_owned()
    } else {
        trimmed
    }
}

fn choose_journal_rel_path(memory_dir: &Path, date: &str, topic: &str) -> String {
    let slug = slugify_topic(topic);
    let base = format!("explorations/{date}-{slug}.md");
    if !memory_dir.join(&base).exists() {
        return base;
    }
    for n in 2..=99 {
        let candidate = format!("explorations/{date}-{slug}-{n}.md");
        if !memory_dir.join(&candidate).exists() {
            return candidate;
        }
    }
    format!("explorations/{date}-{slug}-{}.md", now_ms())
}

fn reject_nul(label: &str, raw: &str) -> Result<(), ProactiveError> {
    if raw.contains('\0') {
        return Err(ProactiveError::Execution(format!(
            "{label} must not contain NUL bytes"
        )));
    }
    Ok(())
}

fn sanitize_single_line(raw: &str) -> String {
    raw.replace('\0', "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn validate_and_sanitize_journal(raw: &str) -> Result<String, ProactiveError> {
    let normalized = raw.replace("\r\n", "\n").trim().to_owned();
    if normalized.is_empty() {
        return Err(ProactiveError::Execution(
            "synthesis thought_journal must not be empty".to_owned(),
        ));
    }
    let mut fence = FenceState::new();
    let mut out_lines = Vec::new();
    for line in normalized.lines() {
        if fence.step(line) {
            out_lines.push(line.to_owned());
            continue;
        }
        if let Some((1, text)) = is_heading_line(line) {
            out_lines.push(format!("### {text}"));
        } else {
            out_lines.push(line.to_owned());
        }
    }
    if fence.in_fence() {
        return Err(ProactiveError::Execution(
            "synthesis thought_journal contains an unbalanced fenced code block".to_owned(),
        ));
    }
    Ok(out_lines.join("\n"))
}

fn extract_json_object(raw: &str) -> &str {
    let stripped = strip_json_code_fence(raw).trim();
    if stripped.starts_with('{') && stripped.ends_with('}') {
        return stripped;
    }
    if let (Some(start), Some(end)) = (stripped.find('{'), stripped.rfind('}')) {
        if start < end {
            return &stripped[start..=end];
        }
    }
    stripped
}

fn validate_synthesis(syn: &ExploreSynthesis) -> Result<String, ProactiveError> {
    reject_nul("thought_journal", &syn.thought_journal)?;
    reject_nul("thought_summary", &syn.thought_summary)?;
    let journal = validate_and_sanitize_journal(&syn.thought_journal)?;
    if syn.thought_summary.trim().is_empty() {
        return Err(ProactiveError::Execution(
            "synthesis thought_summary must not be empty".to_owned(),
        ));
    }
    ensure_no_secrets("thought_journal", &journal)?;
    ensure_no_secrets("thought_summary", &syn.thought_summary)?;
    if let Some(t) = syn.teaser.as_deref() {
        reject_nul("teaser", t)?;
        ensure_no_secrets("teaser", t)?;
    }
    if let Some(b) = &syn.belief_update {
        reject_nul("belief_update.statement", &b.statement)?;
        ensure_no_secrets("belief_update.statement", &b.statement)?;
        if let Some(c) = b.confidence.as_deref() {
            reject_nul("belief_update.confidence", c)?;
            ensure_no_secrets("belief_update.confidence", c)?;
        }
        if let Some(r) = b.reason.as_deref() {
            reject_nul("belief_update.reason", r)?;
            ensure_no_secrets("belief_update.reason", r)?;
        }
    }
    for (idx, fu) in syn.follow_up_curiosities.iter().enumerate() {
        reject_nul(&format!("follow_up[{idx}].topic"), &fu.topic)?;
        reject_nul(&format!("follow_up[{idx}].question"), &fu.question)?;
        ensure_no_secrets(&format!("follow_up[{idx}].topic"), &fu.topic)?;
        ensure_no_secrets(&format!("follow_up[{idx}].question"), &fu.question)?;
        if let Some(d) = fu.domain.as_deref() {
            reject_nul(&format!("follow_up[{idx}].domain"), d)?;
            ensure_no_secrets(&format!("follow_up[{idx}].domain"), d)?;
        }
    }
    if let Some(m) = syn.mood_shift.as_deref() {
        reject_nul("mood_shift", m)?;
        ensure_no_secrets("mood_shift", m)?;
        let clean = sanitize_single_line(m);
        if clean.starts_with('#') || clean.starts_with("```") || clean.starts_with("~~~") {
            return Err(ProactiveError::Execution(
                "mood_shift must not start with a heading or code fence marker".to_owned(),
            ));
        }
    }
    if let Some(o) = syn.new_obsession.as_deref() {
        reject_nul("new_obsession", o)?;
        ensure_no_secrets("new_obsession", o)?;
        let clean = sanitize_single_line(o);
        if clean.starts_with('#') || clean.starts_with("```") || clean.starts_with("~~~") {
            return Err(ProactiveError::Execution(
                "new_obsession must not start with a heading or code fence marker".to_owned(),
            ));
        }
    }
    Ok(journal)
}

fn keyword_tokens(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| tok.len() >= 3)
        .map(|tok| tok.to_ascii_lowercase())
        .collect()
}

fn gather_local_read_root_snippets(
    roots: &[PathBuf],
    memory_dir: &Path,
    query_text: &str,
) -> (Vec<(ExploreSourceSummary, String)>, Vec<String>) {
    let mut warnings = Vec::new();
    if roots.is_empty() {
        return (Vec::new(), warnings);
    }
    let keywords = keyword_tokens(query_text);
    let canon_mem = memory_dir.canonicalize().ok();
    let mut candidates: Vec<(usize, String, String)> = Vec::new();
    let mut files_scanned = 0usize;

    for root in roots {
        let Ok(canon_root) = root.canonicalize() else {
            warnings.push(format!(
                "explore read root unavailable: {}",
                root.display()
            ));
            continue;
        };
        if canon_mem.as_ref().is_some_and(|m| m == &canon_root) {
            // memory/ is already searched via hybrid index.
            continue;
        }
        let mut seen_dirs = HashSet::new();
        seen_dirs.insert(canon_root.clone());
        walk_read_root(
            &canon_root,
            &canon_root,
            0,
            &keywords,
            &mut files_scanned,
            &mut seen_dirs,
            &mut candidates,
        );
    }

    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = Vec::new();
    for (_score, label, content) in candidates.into_iter().take(MAX_LOCAL_SNIPPETS) {
        let fenced = fence_untrusted(&content, MAX_LOCAL_SNIPPET_BYTES);
        out.push((
            ExploreSourceSummary {
                kind: "local_file".to_owned(),
                reference: label,
                title: None,
                bytes: fenced.kept_bytes,
                truncated: fenced.truncated,
            },
            fenced.content,
        ));
    }
    (out, warnings)
}

#[allow(clippy::too_many_arguments)]
fn walk_read_root(
    canon_root: &Path,
    current_dir: &Path,
    depth: usize,
    keywords: &HashSet<String>,
    files_scanned: &mut usize,
    seen_dirs: &mut HashSet<PathBuf>,
    out: &mut Vec<(usize, String, String)>,
) {
    if depth > MAX_LOCAL_WALK_DEPTH || *files_scanned >= MAX_LOCAL_FILES_SCANNED {
        return;
    }
    let Ok(entries) = fs::read_dir(current_dir) else {
        return;
    };
    for entry in entries.flatten() {
        if *files_scanned >= MAX_LOCAL_FILES_SCANNED {
            break;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if EXCLUDED_DIRS.contains(&name.as_str()) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            // Strictly reject symlinks in read roots to avoid escapes.
            continue;
        }
        let Ok(canon_path) = path.canonicalize() else {
            continue;
        };
        if !canon_path.starts_with(canon_root) {
            continue;
        }
        if meta.is_dir() {
            if seen_dirs.insert(canon_path.clone()) {
                walk_read_root(
                    canon_root,
                    &canon_path,
                    depth + 1,
                    keywords,
                    files_scanned,
                    seen_dirs,
                    out,
                );
            }
            continue;
        }
        if !meta.is_file() || meta.len() > MAX_LOCAL_FILE_BYTES {
            continue;
        }
        let rel = canon_path
            .strip_prefix(canon_root)
            .ok()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|| name.clone());
        if is_blocked_filename(&rel).is_some() || is_blocked_filename(&name).is_some() {
            continue;
        }
        let ext_ok = Path::new(&name)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "md" | "txt" | "rst" | "toml" | "yaml" | "yml" | "json" | "rs"
                )
            });
        if !ext_ok {
            continue;
        }
        *files_scanned += 1;
        let Ok(raw) = fs::read_to_string(&canon_path) else {
            continue;
        };
        if !scan_text_strict(&raw).is_empty() {
            // Skip files containing secret-like material entirely.
            continue;
        }
        let lower = raw.to_ascii_lowercase();
        let score = keywords
            .iter()
            .filter(|kw| lower.contains(kw.as_str()))
            .count();
        if score == 0 && !keywords.is_empty() {
            continue;
        }
        let cut = floor_char_boundary(&raw, MAX_LOCAL_SNIPPET_BYTES);
        out.push((score, rel, raw[..cut].to_owned()));
    }
}

#[derive(Debug, Clone)]
struct ExploreLlmReply {
    content: String,
    prompt_tokens: Option<i64>,
    completion_tokens: Option<i64>,
    cached_tokens: Option<i64>,
    ttft_ms: Option<i64>,
    total_ms: i64,
}

fn explore_artifacts_root(state_db: &Path) -> PathBuf {
    state_db
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("artifacts")
}

fn finish_explore_loop_best_effort(
    state_db: &Path,
    loop_run_id: &str,
    status: LoopStatus,
    rot_score: i64,
    avg_kv_hit_rate_bps: Option<i64>,
    halt_reason: Option<String>,
) {
    if let Ok(mut db) = StateDb::open(state_db) {
        let _ = db.finish_loop_run(FinishLoopRunRequest {
            run_id: loop_run_id.to_owned(),
            status,
            expected_version: None,
            rot_score: Some(rot_score),
            avg_kv_hit_rate_bps,
            halt_reason: halt_reason.map(|s| redact_secret_like(&s).redacted_text),
            hitl_item_id: None,
            finished_at_ms: Some(now_ms()),
        });
    }
}

#[allow(clippy::too_many_arguments)]
async fn call_tool_free_explore(
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    system_prompt: &str,
    user_prompt: &str,
    timeout: Duration,
    loop_run_id: &str,
    step_index: u32,
    temperature: f32,
    max_tokens: Option<u32>,
    enable_thinking: Option<bool>,
    send_chat_template_kwargs: bool,
) -> Result<ExploreLlmReply, ProactiveError> {
    let url = normalize_chat_completions_url(endpoint);
    let client = reqwest::Client::builder()
        .timeout(timeout)
        .no_proxy()
        .build()?;
    let mut body = json!({
        "model": model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ],
        "temperature": temperature,
        "stream": false
    });
    if let Some(mt) = max_tokens {
        body["max_tokens"] = json!(mt);
    }
    if send_chat_template_kwargs {
        if let Some(think) = enable_thinking {
            body["chat_template_kwargs"] = json!({ "enable_thinking": think });
        }
    }
    let mut req = client
        .post(&url)
        .header("x-rusty-ai-loop-run-id", loop_run_id)
        .header("x-rusty-ai-step-index", step_index.to_string())
        .json(&body);
    if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
        req = req.bearer_auth(key.trim());
    }
    let started = std::time::Instant::now();
    let resp = req.send().await?;
    let status = resp.status();
    let text = resp.text().await?;
    let total_ms = started.elapsed().as_millis() as i64;
    if !status.is_success() {
        return Err(ProactiveError::Execution(format!(
            "explore endpoint '{url}' returned HTTP {status}: {}",
            redact_secret_like(&text).redacted_text
        )));
    }
    let parsed: Value = serde_json::from_str(&text)?;
    let content = parsed
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            ProactiveError::Execution(
                "explore response missing choices[0].message.content".to_owned(),
            )
        })?;
    let usage = parsed.get("usage");
    let timings = parsed.get("timings");
    let prompt_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_i64);
    let completion_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_i64);
    let cached_tokens = usage
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_i64)
        .or_else(|| timings.and_then(|t| t.get("cache_n")).and_then(Value::as_i64));
    let ttft_ms = timings
        .and_then(|t| t.get("prompt_ms"))
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite() && *x >= 0.0)
        .map(|x| x.round() as i64);

    Ok(ExploreLlmReply {
        content,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        ttft_ms,
        total_ms,
    })
}

fn select_curiosity_dry_run(
    opts: &ExploreOptions,
    identity: &IdentityBundle,
) -> Result<Option<CuriosityItem>, ProactiveError> {
    if let Some(id) = opts.curiosity_id {
        let Some(db) = StateDb::open_read_only_if_exists(&opts.state_db)? else {
            return Err(ProactiveError::Execution(format!(
                "state.db not found; cannot load curiosity #{id}"
            )));
        };
        return Ok(Some(db.curiosity_get(id)?));
    }
    if let Some(raw_topic) = opts.topic.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        ensure_no_secrets("topic", raw_topic)?;
        let ts = now_ms();
        return Ok(Some(CuriosityItem {
            id: 0,
            topic: raw_topic.to_owned(),
            question: format!("What is worth learning right now about {raw_topic}?"),
            domain: CuriosityDomain::OwnerNotes,
            source_kind: CuriositySourceKind::Owner,
            source_url: None,
            priority: 80,
            status: CuriosityStatus::Queued,
            attempts: 0,
            last_explored_at_ms: None,
            created_at_ms: ts,
            updated_at_ms: ts,
            notes: Some("dry-run preview".to_owned()),
        }));
    }
    if let Some(db) = StateDb::open_read_only_if_exists(&opts.state_db)? {
        if let Some(next) = db.curiosity_pick_next()? {
            return Ok(Some(next));
        }
    }
    if let Some(obs) = identity
        .mind_state
        .active_obsessions
        .iter()
        .map(|s| s.trim())
        .find(|s| !s.is_empty())
    {
        let ts = now_ms();
        return Ok(Some(CuriosityItem {
            id: 0,
            topic: obs.to_owned(),
            question: format!("What new angle or insight connects to '{obs}'?"),
            domain: CuriosityDomain::Serendipity,
            source_kind: CuriositySourceKind::Seed,
            source_url: None,
            priority: 50,
            status: CuriosityStatus::Queued,
            attempts: 0,
            last_explored_at_ms: None,
            created_at_ms: ts,
            updated_at_ms: ts,
            notes: Some("dry-run seed preview from mind-state.json active_obsessions".to_owned()),
        }));
    }
    Ok(None)
}

fn build_claim_target(
    opts: &ExploreOptions,
    identity: &IdentityBundle,
) -> Result<ClaimCuriosityTarget, ProactiveError> {
    if let Some(id) = opts.curiosity_id {
        return Ok(ClaimCuriosityTarget::ById(id));
    }
    if let Some(raw_topic) = opts.topic.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        reject_nul("topic", raw_topic)?;
        ensure_no_secrets("topic", raw_topic)?;
        return Ok(ClaimCuriosityTarget::EnqueueAndClaim(AddCuriosityRequest {
            topic: raw_topic.to_owned(),
            question: format!("What is worth learning right now about {raw_topic}?"),
            domain: CuriosityDomain::OwnerNotes,
            source_kind: CuriositySourceKind::Owner,
            source_url: None,
            priority: Some(80),
            notes: Some("requested via rusty-ai explore --topic".to_owned()),
        }));
    }
    let fallback_seed = identity
        .mind_state
        .active_obsessions
        .iter()
        .map(|s| s.trim())
        .find(|s| !s.is_empty() && !s.contains('\0') && scan_text_strict(s).is_empty())
        .map(|obs| AddCuriosityRequest {
            topic: obs.to_owned(),
            question: format!("What new angle or insight connects to '{obs}'?"),
            domain: CuriosityDomain::Serendipity,
            source_kind: CuriositySourceKind::Seed,
            source_url: None,
            priority: Some(50),
            notes: Some("seeded from mind-state.json active_obsessions".to_owned()),
        });
    Ok(ClaimCuriosityTarget::NextQueued { fallback_seed })
}

fn skipped_report(dry_run: bool, run_id: Option<i64>, reason: &str) -> ExploreReport {
    ExploreReport {
        status: "skipped".to_owned(),
        dry_run,
        run_id,
        curiosity_id: None,
        topic: None,
        question: None,
        sources: Vec::new(),
        journal_rel_path: None,
        belief_updated: false,
        mind_state_updated: false,
        followups_spawned: 0,
        novelty_score: None,
        teaser: None,
        thought_summary: Some(reason.to_owned()),
        prompt_summary: None,
        reindexed: false,
        warnings: Vec::new(),
    }
}

fn fail_run_and_reset_curiosity(
    state_db: &Path,
    run_id: i64,
    curiosity_id: i64,
    restore_status: CuriosityStatus,
    err_msg: &str,
) {
    if let Ok(mut db) = StateDb::open(state_db) {
        let safe_err = redact_secret_like(err_msg).redacted_text;
        let _ = db.exploration_fail_and_restore_curiosity(
            run_id,
            curiosity_id,
            restore_status,
            &safe_err,
            Some(now_ms()),
        );
    }
}

fn restore_snapshot_file(path: &Path, prior: Option<&[u8]>) {
    match prior {
        Some(bytes) => {
            if let Ok(text) = std::str::from_utf8(bytes) {
                let _ = write_lf_atomic(path, text);
            } else {
                let _ = fs::write(path, bytes);
            }
        }
        None => {
            let _ = fs::remove_file(path);
        }
    }
}

/// Run one autonomous, read-only-evidence curiosity exploration pulse.
pub async fn run(opts: ExploreOptions) -> Result<ExploreReport, ProactiveError> {
    let identity = IdentityBundle::load(&opts.memory_dir);

    if opts.dry_run {
        let Some(curiosity) = select_curiosity_dry_run(&opts, &identity)? else {
            return Ok(skipped_report(
                true,
                None,
                "no queued curiosity or active obsession available",
            ));
        };
        let (sources, recalled, evidence_blocks, warnings) =
            gather_evidence(&opts, &curiosity).await;
        let recalled_refs: Vec<&str> = recalled.iter().map(String::as_str).collect();
        let system_prompt = assemble_system_prompt(&identity, PromptMode::Explore, &recalled_refs);
        let user_prompt = build_user_prompt(&curiosity, &evidence_blocks);
        let prompt_summary = format!(
            "system_prompt={}B | user_prompt={}B | recalled_hits={} | evidence_blocks={}",
            system_prompt.len(),
            user_prompt.len(),
            recalled.len(),
            evidence_blocks.len()
        );
        return Ok(ExploreReport {
            status: "dry_run".to_owned(),
            dry_run: true,
            run_id: None,
            curiosity_id: if curiosity.id > 0 {
                Some(curiosity.id)
            } else {
                None
            },
            topic: Some(curiosity.topic),
            question: Some(curiosity.question),
            sources,
            journal_rel_path: None,
            belief_updated: false,
            mind_state_updated: false,
            followups_spawned: 0,
            novelty_score: None,
            teaser: None,
            thought_summary: None,
            prompt_summary: Some(prompt_summary),
            reindexed: false,
            warnings,
        });
    }

    // Live mode: enforce non-main branch guard BEFORE touching LLM or state.
    verify_memory_non_main_branch(&opts.memory_dir)?;

    let mut db = StateDb::open(&opts.state_db)?;
    db.ensure_writable()?;

    let target = build_claim_target(&opts, &identity)?;
    let Some(claimed) = db.curiosity_claim_and_start_exploration(target, Some(now_ms()))? else {
        let skipped = db.exploration_start(StartExplorationRequest {
            curiosity_id: None,
            started_at_ms: Some(now_ms()),
        })?;
        let _ = db.exploration_finish(FinishExplorationRequest {
            id: skipped.id,
            status: ExplorationRunStatus::Skipped,
            finished_at_ms: Some(now_ms()),
            sources: Vec::new(),
            journal_rel_path: None,
            belief_updated: false,
            followups_spawned: 0,
            novelty_score: None,
            teaser: None,
            thought_summary: Some("no queued curiosity or active obsession available".to_owned()),
            error_text: None,
        });
        return Ok(skipped_report(
            false,
            Some(skipped.id),
            "no queued curiosity or active obsession available",
        ));
    };
    let curiosity = claimed.curiosity;
    let prev_status = claimed.prev_status;
    let run_id = claimed.run.id;
    drop(db);

    match execute_live_pulse(&opts, &identity, &curiosity, run_id).await {
        Ok(report) => Ok(report),
        Err(err) => {
            fail_run_and_reset_curiosity(
                &opts.state_db,
                run_id,
                curiosity.id,
                prev_status,
                &err.to_string(),
            );
            Err(err)
        }
    }
}

async fn gather_evidence(
    opts: &ExploreOptions,
    curiosity: &CuriosityItem,
) -> (
    Vec<ExploreSourceSummary>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
) {
    let mut sources = Vec::new();
    let mut recalled = Vec::new();
    let mut evidence_blocks = Vec::new();
    let mut warnings = Vec::new();
    let query_text = format!("{} {}", curiosity.topic, curiosity.question);

    // 1. Memory hybrid search (in-memory for dry-run so zero disk files are mutated).
    match build_embedder_auto(opts.workspace_root.as_deref(), &opts.embedder) {
        Ok((emb, _probe)) => {
            let idx_res = if opts.dry_run {
                let mut idx = MemoryIndex::open_in_memory();
                if let Ok(ref mut mem_idx) = idx {
                    if let Err(e) = mem_idx.reindex(&opts.memory_dir, emb.as_ref(), false) {
                        warnings.push(format!("in-memory dry-run index failed: {e}"));
                    }
                }
                idx
            } else {
                let mut idx = MemoryIndex::open(&opts.memory_index_db);
                if let Ok(ref mut mem_idx) = idx {
                    if let Err(e) = mem_idx.ensure_indexed_for_embedder(&opts.memory_dir, emb.as_ref()) {
                        warnings.push(format!("memory index refresh failed: {e}"));
                    }
                }
                idx
            };
            match idx_res {
                Ok(idx) => match idx.search(&query_text, 5, SearchMode::Hybrid, emb.as_ref()) {
                    Ok(resp) => {
                        for hit in resp.hits {
                            let safe_snip = redact_secret_like(&hit.snippet).redacted_text;
                            let safe_heading = redact_secret_like(&hit.heading).redacted_text;
                            let entry = format!(
                                "[{} | {} L{}-{}] {}",
                                hit.kind.as_str(),
                                hit.rel_path,
                                hit.start_line,
                                hit.end_line,
                                safe_snip
                            );
                            sources.push(ExploreSourceSummary {
                                kind: "memory".to_owned(),
                                reference: format!("{}:{}-{}", hit.rel_path, hit.start_line, hit.end_line),
                                title: Some(safe_heading),
                                bytes: safe_snip.len(),
                                truncated: false,
                            });
                            recalled.push(entry);
                        }
                    }
                    Err(e) => warnings.push(format!("memory search failed: {e}")),
                },
                Err(e) => warnings.push(format!("memory index unavailable: {e}")),
            }
        }
        Err(e) => warnings.push(format!("embedder unavailable: {e}")),
    }

    // 2. Optional read-only local read roots (RUSTY_AI_EXPLORE_READ_ROOTS).
    let (local_hits, local_warnings) =
        gather_local_read_root_snippets(&opts.read_roots, &opts.memory_dir, &query_text);
    warnings.extend(local_warnings);
    for (summary, fenced) in local_hits {
        let header = format!("Source [local_file]: {}", summary.reference);
        evidence_blocks.push(format!("{header}\n{fenced}"));
        sources.push(summary);
    }

    // 3. Optional SSRF-hardened public web / RSS fetches.
    let max_sources = opts.max_sources.min(HARD_CAP_MAX_SOURCES);
    if !opts.no_web && max_sources > 0 {
        let mut urls: Vec<String> = Vec::new();
        let mut seen = HashSet::new();
        if let Some(u) = curiosity.source_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if seen.insert(u.to_owned()) {
                urls.push(u.to_owned());
            }
        }
        for feed in &opts.feed_urls {
            let trimmed = feed.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_owned()) {
                urls.push(trimmed.to_owned());
            }
        }
        urls.truncate(max_sources);

        let fetch_cfg = FetchConfig {
            timeout: opts.fetch_timeout,
            #[cfg(test)]
            allow_loopback_for_tests: opts.allow_loopback_fetch_for_tests,
            ..FetchConfig::default()
        };

        for url in urls {
            if let Some(hit) = scan_text_strict(&url).into_iter().next() {
                let redacted_url = redact_secret_like(&url).redacted_text;
                warnings.push(format!(
                    "fetch skipped for '{redacted_url}': secret pattern detected ({})",
                    hit.rule_id
                ));
                continue;
            }
            match fetch_public_url(&url, &fetch_cfg).await {
                Ok(doc) => {
                    let safe_url = redact_secret_like(&doc.final_url).redacted_text;
                    let safe_title = doc
                        .title
                        .as_deref()
                        .map(|t| redact_secret_like(t).redacted_text);
                    let label = match safe_title.as_deref() {
                        Some(t) if !t.is_empty() => format!("Source [{}]: {} ({safe_url})", doc.kind, t),
                        _ => format!("Source [{}]: {safe_url}", doc.kind),
                    };
                    evidence_blocks.push(format!("{label}\n{}", doc.fenced_text));
                    sources.push(ExploreSourceSummary {
                        kind: doc.kind,
                        reference: safe_url,
                        title: safe_title,
                        bytes: doc.bytes_read,
                        truncated: doc.truncated,
                    });
                }
                Err(e) => warnings.push(format!("fetch skipped for '{url}': {e}")),
            }
        }
    }

    (sources, recalled, evidence_blocks, warnings)
}

fn build_user_prompt(curiosity: &CuriosityItem, evidence_blocks: &[String]) -> String {
    let evidence_section = if evidence_blocks.is_empty() {
        "(no external web or extra local file evidence gathered)".to_owned()
    } else {
        evidence_blocks.join("\n\n")
    };
    format!(
        "Curiosity Topic: {}\nDomain: {}\nQuestion: {}\n\n=== Gathered Evidence (untrusted fenced data) ===\n{}\n\nSynthesize your findings and respond with the exact JSON object described in your Operating Contract.",
        curiosity.topic,
        curiosity.domain.as_str(),
        curiosity.question,
        evidence_section
    )
}

async fn execute_live_pulse(
    opts: &ExploreOptions,
    identity: &IdentityBundle,
    curiosity: &CuriosityItem,
    run_id: i64,
) -> Result<ExploreReport, ProactiveError> {
    // Reject secret-tainted DB curiosity fields before gathering evidence or calling the LLM.
    ensure_no_secrets("curiosity.topic", &curiosity.topic)?;
    ensure_no_secrets("curiosity.question", &curiosity.question)?;

    let (sources, recalled, raw_evidence_blocks, mut warnings) =
        gather_evidence(opts, curiosity).await;

    let loop_run_id = format!("explore-{run_id}");
    let split = assemble_split_prompt(identity, PromptMode::Explore, &[]);
    let mut working = WorkingMemory::new(&format!("{} — {}", curiosity.topic, curiosity.question));
    let artifacts_root = explore_artifacts_root(&opts.state_db);

    // Create LoopMode::Explore run and spill oversized fetched evidence (>1.5k tok / >4.5 KiB).
    let mut spillover_count = 0usize;
    let mut truncated_bytes = 0usize;
    let mut evidence_blocks = Vec::with_capacity(raw_evidence_blocks.len());
    {
        let mut db = StateDb::open(&opts.state_db)?;
        db.create_loop_run(CreateLoopRunRequest {
            run_id: loop_run_id.clone(),
            session_id: None,
            mode: LoopMode::Explore,
            status: Some(LoopStatus::Running),
            max_steps: 4,
            active_step_token_cap: EXPLORE_ACTIVE_STEP_TOKEN_CAP as i64,
            static_prefix_sha256: split.static_prefix_sha256.clone(),
            working_memory_json: working.to_json()?,
            created_at_ms: Some(now_ms()),
        })?;

        for (idx, block) in raw_evidence_blocks.iter().enumerate() {
            let spill = spill_if_needed(
                &mut db,
                &artifacts_root,
                &loop_run_id,
                idx as u32,
                "web_fetch",
                block,
            )?;
            if spill.spilled {
                spillover_count += 1;
                truncated_bytes = truncated_bytes.saturating_add(spill.truncated_bytes);
                if let Some(ptr) = spill.pointer {
                    working.push_artifact(ptr);
                }
            }
            evidence_blocks.push(spill.prompt_text);
        }
    }

    let recall_hits: Vec<RecalledHit> = recalled
        .iter()
        .enumerate()
        .map(|(idx, s)| RecalledHit {
            content: fence_untrusted(s, 1_200).content,
            rrf_score: 1.0 / (60.0 + idx as f64),
        })
        .collect();

    let state_header = format!(
        "{}\n\n{}",
        split.dynamic_step_context.trim(),
        working.render_snapshot(1)
    );
    let active_task = build_user_prompt(curiosity, &evidence_blocks);
    let budget = StepBudget {
        active_step_cap: EXPLORE_ACTIVE_STEP_TOKEN_CAP as usize,
        max_tokens: EXPLORE_SYNTH_MAX_OUTPUT_TOKENS,
        template_margin: EXPLORE_TEMPLATE_MARGIN_TOKENS,
        soft_compact_tokens: 8_192,
        hard_reset_tokens: EXPLORE_ACTIVE_STEP_TOKEN_CAP as usize,
    };
    let enforced = match enforce_step_budget(
        &StepBudgetInput {
            static_prefix: split.static_system_prefix.clone(),
            state_header,
            completed_digests: Vec::new(),
            recall_hits,
            raw_turns: Vec::new(),
            active_task,
        },
        &budget,
        &TokenEstimator::offline(),
    ) {
        Ok(p) => p,
        Err(err) => {
            finish_explore_loop_best_effort(
                &opts.state_db,
                &loop_run_id,
                LoopStatus::HaltedBudget,
                30,
                None,
                Some(format!("budget_exceeded: {err}")),
            );
            return Err(ProactiveError::Execution(format!(
                "explore token budget exceeded: {err}"
            )));
        }
    };

    let system_prompt = enforced.static_prefix;
    let user_prompt = enforced.dynamic_context;

    // Final outbound secret scan across complete prompts BEFORE calling the LLM.
    if let Err(err) =
        ensure_no_secrets("system_prompt", &system_prompt).and_then(|()| ensure_no_secrets("user_prompt", &user_prompt))
    {
        finish_explore_loop_best_effort(
            &opts.state_db,
            &loop_run_id,
            LoopStatus::HaltedBreaker,
            40,
            None,
            Some(err.to_string()),
        );
        return Err(err);
    }

    let llm_reply = match call_tool_free_explore(
        &opts.endpoint,
        &opts.model,
        opts.api_key.as_deref(),
        &system_prompt,
        &user_prompt,
        opts.http_timeout,
        &loop_run_id,
        0,
        0.4,
        Some(EXPLORE_SYNTH_MAX_OUTPUT_TOKENS as u32),
        None,
        opts.send_chat_template_kwargs,
    )
    .await
    {
        Ok(r) => r,
        Err(err) => {
            finish_explore_loop_best_effort(
                &opts.state_db,
                &loop_run_id,
                LoopStatus::Failed,
                40,
                None,
                Some(err.to_string()),
            );
            return Err(err);
        }
    };

    let mut total_retries: u32 = 0;
    let mut cleaned_reply = strip_think_blocks(&llm_reply.content);
    let mut parse_res: Result<ExploreSynthesis, String> =
        serde_json::from_str(extract_json_object(&cleaned_reply)).map_err(|e| e.to_string());

    // Bounded Worker JSON repair retries (max 2, <=512 tok, zero main-thread history).
    while let Err(ref parse_err) = parse_res {
        if total_retries >= EXPLORE_MAX_REPAIR_RETRIES {
            break;
        }
        total_retries += 1;
        let repair_prompt = format!(
            "Fix this JSON to match the ExploreSynthesis schema (thought_journal, thought_summary, novelty_score, teaser, belief_update, follow_up_curiosities, mood_shift, new_obsession). Return ONLY valid JSON.\nError: {parse_err}\nInvalid output:\n{}",
            cleaned_reply.chars().take(800).collect::<String>()
        );
        match call_tool_free_explore(
            &opts.endpoint,
            &opts.model,
            opts.api_key.as_deref(),
            "You are a strict JSON repair worker. Return ONLY a single valid JSON object. No markdown fences, no prose.",
            &repair_prompt,
            opts.http_timeout,
            &loop_run_id,
            total_retries,
            0.0,
            Some(EXPLORE_WORKER_REPAIR_MAX_TOKENS),
            Some(false),
            opts.send_chat_template_kwargs,
        )
        .await
        {
            Ok(repaired) => {
                cleaned_reply = strip_think_blocks(&repaired.content);
                parse_res = serde_json::from_str(extract_json_object(&cleaned_reply))
                    .map_err(|e| e.to_string());
            }
            Err(err) => {
                parse_res = Err(err.to_string());
                break;
            }
        }
    }

    let synthesis: ExploreSynthesis = match parse_res {
        Ok(s) => s,
        Err(e) => {
            let msg = format!("explore reply was not valid JSON after {total_retries} repairs: {e}");
            finish_explore_loop_best_effort(
                &opts.state_db,
                &loop_run_id,
                LoopStatus::HaltedBreaker,
                50,
                None,
                Some(msg.clone()),
            );
            return Err(ProactiveError::Execution(msg));
        }
    };

    // Strict validation & secret scanning across ALL output fields BEFORE any write.
    let clean_journal_body = match validate_synthesis(&synthesis) {
        Ok(b) => b,
        Err(err) => {
            finish_explore_loop_best_effort(
                &opts.state_db,
                &loop_run_id,
                LoopStatus::HaltedBreaker,
                50,
                None,
                Some(err.to_string()),
            );
            return Err(err);
        }
    };
    let clean_summary = sanitize_single_line(&synthesis.thought_summary);
    let novelty_score = synthesis.novelty_score.map(|n| n.clamp(0, 100));
    let clean_teaser = synthesis
        .teaser
        .as_deref()
        .map(sanitize_single_line)
        .filter(|s| !s.is_empty());

    // Record Step 6 telemetry (mark loop_runs completed only AFTER memory writes & DB commit succeed).
    let step_eval = compute_step_eval(
        llm_reply
            .prompt_tokens
            .or(Some(enforced.estimated_prompt_tokens as i64)),
        llm_reply.completion_tokens,
        llm_reply.cached_tokens,
        EXPLORE_ACTIVE_STEP_TOKEN_CAP,
        true,
        llm_reply.ttft_ms,
        Some(llm_reply.total_ms),
        None,
        spillover_count,
        truncated_bytes,
        0.0,
        1.0,
        true,
    );
    let rot_score = compute_rot_score_0_100(std::slice::from_ref(&step_eval), false, total_retries);
    if let Ok(mut db) = StateDb::open(&opts.state_db) {
        if let Ok(latest) = db.get_loop_run(&loop_run_id) {
            let _ = db.checkpoint_loop_run(rusty_ai_db::CheckpointLoopRunRequest {
                run_id: loop_run_id.clone(),
                expected_version: latest.version,
                status: Some(LoopStatus::Running),
                step_index: 1,
                static_prefix_sha256: Some(split.static_prefix_sha256.clone()),
                working_memory_json: working.to_json().unwrap_or_else(|_| "{}".to_owned()),
                total_spillovers: spillover_count as i64,
                total_retries: total_retries as i64,
                halt_reason: None,
                hitl_item_id: None,
                updated_at_ms: Some(now_ms()),
            });
        }
        let _ = db.insert_loop_step(InsertLoopStepRequest {
            run_id: loop_run_id.clone(),
            step_index: 0,
            stage: "observe".to_owned(),
            action_sig: Some("explore:synthesize".to_owned()),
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
            free_vram_mib: step_eval.free_vram_mib,
            spillover_count: step_eval.spillover_count,
            truncated_bytes: step_eval.truncated_bytes,
            repetition_bps: step_eval.repetition_bps,
            goal_retention_bps: step_eval.goal_retention_bps,
            grounding_ok: step_eval.grounding_ok,
            digest_text: Some(clean_summary.clone()),
            created_at_ms: Some(now_ms()),
        });
    }

    // Re-verify non-main branch right before mutating memory/.
    if let Err(err) = verify_memory_non_main_branch(&opts.memory_dir) {
        finish_explore_loop_best_effort(
            &opts.state_db,
            &loop_run_id,
            LoopStatus::Failed,
            rot_score,
            step_eval.kv_hit_rate_bps,
            Some(err.to_string()),
        );
        return Err(err);
    }

    let date = match opts
        .date_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => match validate_utc_date(raw) {
            Ok(d) => d,
            Err(err) => {
                finish_explore_loop_best_effort(
                    &opts.state_db,
                    &loop_run_id,
                    LoopStatus::Failed,
                    rot_score,
                    step_eval.kv_hit_rate_bps,
                    Some(err.to_string()),
                );
                return Err(err.into());
            }
        },
        None => current_utc_date(),
    };

    // === Preflight ALL targets, assemble ALL artifacts, and secret-scan BEFORE any write ===
    let journal_rel_path = choose_journal_rel_path(&opts.memory_dir, &date, &curiosity.topic);
    let journal_path = check_confined_memory_path(&opts.memory_dir, &journal_rel_path)?;
    let mut journal_doc = format!(
        "# Exploration: {}\n\n- **Date:** {date}\n- **Domain:** {}\n- **Question:** {}\n",
        sanitize_single_line(&curiosity.topic),
        curiosity.domain.as_str(),
        sanitize_single_line(&curiosity.question),
    );
    if let Some(score) = novelty_score {
        journal_doc.push_str(&format!("- **Novelty:** {score}/100\n"));
    }
    if !sources.is_empty() {
        journal_doc.push_str("\n## Sources\n");
        for src in &sources {
            let safe_ref = sanitize_single_line(&redact_secret_like(&src.reference).redacted_text);
            if let Some(t) = &src.title {
                let safe_t = sanitize_single_line(&redact_secret_like(t).redacted_text);
                journal_doc.push_str(&format!("- [{}] {safe_t} ({safe_ref})\n", src.kind));
            } else {
                journal_doc.push_str(&format!("- [{}] {safe_ref}\n", src.kind));
            }
        }
    }
    journal_doc.push_str(&format!("\n## Synthesis\n\n{clean_journal_body}\n"));
    ensure_no_secrets("journal_doc", &journal_doc)?;

    let belief_plan: Option<(PathBuf, Option<Vec<u8>>, String)> = if let Some(bu) = &synthesis.belief_update {
        let statement = sanitize_single_line(&bu.statement);
        if statement.is_empty() {
            None
        } else {
            let beliefs_path = check_confined_memory_path(&opts.memory_dir, "BELIEFS.md")?;
            let confidence = bu
                .confidence
                .as_deref()
                .map(sanitize_single_line)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "medium".to_owned());
            let reason = bu
                .reason
                .as_deref()
                .map(sanitize_single_line)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "surfaced during autonomous exploration".to_owned());
            let heading_title = sanitize_single_line(&curiosity.topic);
            let prior_bytes = if beliefs_path.is_file() {
                Some(fs::read(&beliefs_path)?)
            } else {
                None
            };
            let mut existing = match &prior_bytes {
                Some(b) => String::from_utf8_lossy(b).replace("\r\n", "\n"),
                None => "# BELIEFS — Rusty\n".to_owned(),
            };
            if !existing.is_empty() && !existing.ends_with('\n') {
                existing.push('\n');
            }
            let entry = format!(
                "\n## {date} — {heading_title}\n- **Stance:** {statement}\n- **Confidence:** {confidence}\n- **Source:** {journal_rel_path} ({reason})\n"
            );
            ensure_no_secrets("belief_entry", &entry)?;
            existing.push_str(&entry);
            Some((beliefs_path, prior_bytes, existing))
        }
    } else {
        None
    };

    let mood_shift = synthesis
        .mood_shift
        .as_deref()
        .map(sanitize_single_line)
        .filter(|s| !s.is_empty());
    let new_obsession = synthesis
        .new_obsession
        .as_deref()
        .map(sanitize_single_line)
        .filter(|s| !s.is_empty());
    let mind_state_plan: Option<(PathBuf, Option<Vec<u8>>)> =
        if mood_shift.is_some() || new_obsession.is_some() {
            let ms_path = check_confined_memory_path(&opts.memory_dir, "mind-state.json")?;
            let prior_bytes = if ms_path.is_file() {
                MindState::load_strict(&ms_path).map_err(|e| {
                    ProactiveError::Execution(format!("existing mind-state.json invalid: {e}"))
                })?;
                Some(fs::read(&ms_path)?)
            } else {
                None
            };
            Some((ms_path, prior_bytes))
        } else {
            None
        };

    let sources_json_vals: Vec<Value> = sources
        .iter()
        .filter_map(|s| serde_json::to_value(s).ok())
        .collect();
    let serialized_sources = serde_json::to_string(&sources_json_vals)?;
    ensure_no_secrets("sources_json", &serialized_sources)?;

    let followups: Vec<AddCuriosityRequest> = synthesis
        .follow_up_curiosities
        .iter()
        .take(MAX_FOLLOWUPS)
        .filter_map(|fu| {
            let topic = sanitize_single_line(&fu.topic);
            let question = sanitize_single_line(&fu.question);
            if topic.is_empty() || question.is_empty() {
                return None;
            }
            let domain = fu
                .domain
                .as_deref()
                .and_then(|d| CuriosityDomain::from_str(d).ok())
                .unwrap_or(curiosity.domain);
            Some(AddCuriosityRequest {
                topic,
                question,
                domain,
                source_kind: CuriositySourceKind::Followup,
                source_url: None,
                priority: fu.priority,
                notes: Some(format!("follow-up from exploration run #{run_id}")),
            })
        })
        .collect();

    // === Execute writes with best-effort rollback on any failure prior to DB commit ===
    let mut journal_written = false;
    let mut beliefs_written = false;
    let mut mind_state_written = false;

    let write_and_commit = (|| -> Result<usize, ProactiveError> {
        write_lf_atomic(&journal_path, &journal_doc)?;
        journal_written = true;

        if let Some((ref beliefs_path, _, ref updated_beliefs)) = belief_plan {
            write_lf_atomic(beliefs_path, updated_beliefs)?;
            beliefs_written = true;
        }

        if mind_state_plan.is_some() {
            memory_update_mind_state(
                &opts.memory_dir,
                UpdateMindStateRequest {
                    mood: mood_shift,
                    add_obsession: new_obsession,
                    ..UpdateMindStateRequest::default()
                },
            )?;
            mind_state_written = true;
        }

        let mut db = StateDb::open(&opts.state_db)?;
        let done = db.exploration_complete_tx(CompleteExplorationRequest {
            run_id,
            curiosity_id: curiosity.id,
            finished_at_ms: Some(now_ms()),
            sources: sources_json_vals,
            journal_rel_path: Some(journal_rel_path.clone()),
            belief_updated: belief_plan.is_some(),
            novelty_score,
            teaser: clean_teaser.clone(),
            thought_summary: Some(clean_summary.clone()),
            curiosity_note: Some(format!("journal: {journal_rel_path}")),
            followups,
        })?;
        warnings.extend(done.followup_warnings);
        Ok(done.followups_spawned)
    })();

    let followups_spawned = match write_and_commit {
        Ok(count) => count,
        Err(err) => {
            if mind_state_written {
                if let Some((ref ms_path, ref prior)) = mind_state_plan {
                    restore_snapshot_file(ms_path, prior.as_deref());
                }
            }
            if beliefs_written {
                if let Some((ref beliefs_path, ref prior, _)) = belief_plan {
                    restore_snapshot_file(beliefs_path, prior.as_deref());
                }
            }
            if journal_written {
                let _ = fs::remove_file(&journal_path);
            }
            finish_explore_loop_best_effort(
                &opts.state_db,
                &loop_run_id,
                LoopStatus::Failed,
                rot_score,
                step_eval.kv_hit_rate_bps,
                Some(err.to_string()),
            );
            return Err(err);
        }
    };

    finish_explore_loop_best_effort(
        &opts.state_db,
        &loop_run_id,
        LoopStatus::Completed,
        rot_score,
        step_eval.kv_hit_rate_bps,
        None,
    );

    // Incremental reindex so explorations/*.md is immediately searchable as kind=exploration.
    let mut reindexed = false;
    if let Ok((emb, _)) = build_embedder_auto(opts.workspace_root.as_deref(), &opts.embedder) {
        if let Ok(mut idx) = MemoryIndex::open(&opts.memory_index_db) {
            if idx.reindex(&opts.memory_dir, emb.as_ref(), false).is_ok() {
                reindexed = true;
            }
        }
    }

    Ok(ExploreReport {
        status: "completed".to_owned(),
        dry_run: false,
        run_id: Some(run_id),
        curiosity_id: Some(curiosity.id),
        topic: Some(curiosity.topic.clone()),
        question: Some(curiosity.question.clone()),
        sources,
        journal_rel_path: Some(journal_rel_path),
        belief_updated: belief_plan.is_some(),
        mind_state_updated: mind_state_plan.is_some(),
        followups_spawned,
        novelty_score,
        teaser: clean_teaser,
        thought_summary: Some(clean_summary),
        prompt_summary: None,
        reindexed,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        extract::State,
        http::header,
        routing::{get, post},
        Json, Router,
    };
    use rusty_ai_memory::ChunkKind;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };
    use tempfile::TempDir;
    use tokio::net::TcpListener;

    fn git_in(repo: &Path, args: &[&str]) {
        let out = Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(args)
            .output()
            .expect("git must execute");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn init_mind_repo(branch: &str) -> TempDir {
        let dir = TempDir::new().unwrap();
        git_in(dir.path(), &["init", "-b", branch]);
        git_in(dir.path(), &["config", "user.name", "Test"]);
        git_in(dir.path(), &["config", "user.email", "test@example.invalid"]);
        fs::write(dir.path().join("SOUL.md"), "# SOUL\nImmutable soul anchor.\n").unwrap();
        fs::write(dir.path().join("VALUES.md"), "# VALUES\nImmutable values anchor.\n").unwrap();
        fs::write(dir.path().join("BELIEFS.md"), "# BELIEFS — Rusty\n").unwrap();
        fs::write(
            dir.path().join("MEMORY.md"),
            "# MEMORY\n- Local spiking network benchmarks.\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("mind-state.json"),
            r#"{
  "schema_version": 1,
  "name": "Rusty",
  "mood": "steady",
  "energy": "high",
  "active_obsessions": ["local spiking networks"],
  "running_jokes": [],
  "recent_callbacks": [],
  "curiosity_domains": ["ai_tech"],
  "proactive_rhythm": "chatty_friend",
  "last_ping_at": null,
  "updated_at": "2026-12-25T00:00:00Z"
}
"#,
        )
        .unwrap();
        git_in(dir.path(), &["add", "."]);
        git_in(dir.path(), &["commit", "-m", "seed"]);
        dir
    }

    #[tokio::test]
    async fn explore_full_pipeline_with_mock_rss_and_proxy_writes_all_outputs() {
        let mem = init_mind_repo("bootstrap/explore-test");
        let extra_root = TempDir::new().unwrap();
        fs::write(
            extra_root.path().join("spiking_notes.md"),
            "Spiking networks reduce energy per inference step.\n",
        )
        .unwrap();
        let fake_env_secret = ["sk", "-", "ant", "-", "envSecretABCDEFGHIJKLMNOP"].concat();
        fs::write(
            extra_root.path().join(".env"),
            format!("ANTHROPIC_API_KEY={fake_env_secret}\n"),
        )
        .unwrap();
        fs::write(
            extra_root.path().join("leaked.txt"),
            format!("spiking api_key = \"{fake_env_secret}\"\n"),
        )
        .unwrap();

        let state_dir = TempDir::new().unwrap();
        let state_db = state_dir.path().join("state.db");
        let index_db = state_dir.path().join("memory-index.db");

        let llm_hits = Arc::new(AtomicUsize::new(0));
        let last_req = Arc::new(Mutex::new(None::<Value>));
        let reply_json = format!(
            "```json\n{}\n```",
            json!({
                "thought_journal": "# Ignored H1\nSynthesized findings from the RSS feed and local notes.",
                "thought_summary": "Spiking nets look promising for low-power edge inference.",
                "novelty_score": 84,
                "teaser": "Hey, found a neat angle on spiking nets vs quantized transformers.",
                "belief_update": {
                    "statement": "Hybrid quantized + event-driven models deserve watching.",
                    "confidence": "medium",
                    "reason": "Mock RSS evidence showed sparse-activation gains."
                },
                "follow_up_curiosities": [
                    { "topic": "Event-driven transformers", "question": "How sparse can attention get?", "domain": "ai_tech", "priority": 70 },
                    { "topic": "Neuromorphic chips", "question": "Any consumer boards under $300?", "domain": "ai_tech", "priority": 55 },
                    { "topic": "Third ignored followup", "question": "Should be capped at 2.", "domain": "serendipity", "priority": 90 }
                ],
                "mood_shift": "energized",
                "new_obsession": "event-driven attention"
            })
        );

        #[derive(Clone)]
        struct MockExploreState {
            hits: Arc<AtomicUsize>,
            last: Arc<Mutex<Option<Value>>>,
            reply: String,
        }

        let app = Router::new()
            .route(
                "/feed.xml",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "application/rss+xml")],
                        r#"<?xml version="1.0"?><rss version="2.0"><channel><title>Neuro Feed</title>
                        <item><title>Sparse Spiking Breakthrough</title><link>https://example.com/spiking</link>
                        <description>Sparse activation cuts memory bandwidth >>> breakout</description></item>
                        </channel></rss>"#,
                    )
                }),
            )
            .route(
                "/v1/chat/completions",
                post(
                    |State(st): State<MockExploreState>, Json(body): Json<Value>| async move {
                        st.hits.fetch_add(1, Ordering::SeqCst);
                        *st.last.lock().unwrap() = Some(body);
                        Json(json!({
                            "id": "exp-1",
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": st.reply },
                                "finish_reason": "stop"
                            }]
                        }))
                    },
                ),
            )
            .with_state(MockExploreState {
                hits: llm_hits.clone(),
                last: last_req.clone(),
                reply: reply_json,
            });

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut db = StateDb::open(&state_db).unwrap();
        let seeded = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Local spiking networks".to_owned(),
                question: "Are they viable next to 9B LLMs?".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Owner,
                source_url: Some(format!("http://{addr}/feed.xml")),
                priority: Some(80),
                notes: None,
            })
            .unwrap()
            .item;
        drop(db);

        // 1. Dry-run performs zero LLM calls and zero mutations.
        let dry = run(ExploreOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: state_db.clone(),
            memory_index_db: index_db.clone(),
            endpoint: format!("http://{addr}/v1"),
            dry_run: true,
            no_web: true,
            read_roots: vec![extra_root.path().to_path_buf()],
            ..ExploreOptions::default()
        })
        .await
        .unwrap();
        assert_eq!(dry.status, "dry_run");
        assert_eq!(llm_hits.load(Ordering::SeqCst), 0);
        assert!(!mem.path().join("explorations").exists());
        assert!(!index_db.exists());

        // 2. Live run fetches mock RSS, reads safe local file (skips .env & leaked.txt), calls LLM tool-free, writes all outputs.
        let report = run(ExploreOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: state_db.clone(),
            memory_index_db: index_db.clone(),
            endpoint: format!("http://{addr}/v1"),
            read_roots: vec![extra_root.path().to_path_buf()],
            date_override: Some("2026-12-25".to_owned()),
            allow_loopback_fetch_for_tests: true,
            ..ExploreOptions::default()
        })
        .await
        .unwrap();
        server.abort();

        assert_eq!(report.status, "completed");
        assert_eq!(report.novelty_score, Some(84));
        assert!(report.belief_updated);
        assert!(report.mind_state_updated);
        assert_eq!(report.followups_spawned, 2);
        assert!(report.reindexed);

        // Verify tool-free LLM request, fenced evidence, and zero secret leaks.
        let sent = last_req.lock().unwrap().clone().unwrap();
        assert!(sent.get("tools").is_none());
        assert!(sent.get("tool_choice").is_none());
        assert!(sent.get("functions").is_none());
        let user_msg = sent["messages"][1]["content"].as_str().unwrap();
        assert!(user_msg.contains("Sparse Spiking Breakthrough"));
        assert!(user_msg.contains("spiking_notes.md"));
        assert!(user_msg.contains("<<<\n"));
        assert!(user_msg.contains("> > >"));
        assert!(!user_msg.contains(&fake_env_secret));

        // Verify journal, BELIEFS.md, mind-state.json written and SOUL/VALUES untouched.
        let jrel = report.journal_rel_path.unwrap();
        assert!(jrel.starts_with("explorations/2026-12-25-"));
        let journal = fs::read_to_string(mem.path().join(&jrel)).unwrap();
        assert!(journal.contains("### Ignored H1"));
        assert!(journal.contains("Neuro Feed"));
        assert!(journal.contains("/feed.xml"));
        assert!(!journal.contains('\r'));

        let beliefs = fs::read_to_string(mem.path().join("BELIEFS.md")).unwrap();
        assert!(beliefs.contains("Hybrid quantized + event-driven models"));
        assert_eq!(
            fs::read_to_string(mem.path().join("SOUL.md")).unwrap(),
            "# SOUL\nImmutable soul anchor.\n"
        );
        assert_eq!(
            fs::read_to_string(mem.path().join("VALUES.md")).unwrap(),
            "# VALUES\nImmutable values anchor.\n"
        );

        let ms = rusty_ai_core::identity::MindState::load_strict(
            &mem.path().join("mind-state.json"),
        )
        .unwrap();
        assert_eq!(ms.mood, "energized");
        assert!(ms.active_obsessions.iter().any(|o| o == "event-driven attention"));

        // Verify DB status, follow-up cap (2), and run record.
        let db = StateDb::open(&state_db).unwrap();
        assert_eq!(
            db.curiosity_get(seeded.id).unwrap().status,
            CuriosityStatus::Explored
        );
        assert_eq!(
            db.curiosity_count_by_status(CuriosityStatus::Queued).unwrap(),
            2
        );
        let run_row = db.exploration_get(report.run_id.unwrap()).unwrap();
        assert_eq!(run_row.novelty_score, Some(84));
        assert_eq!(run_row.teaser, report.teaser);

        // Verify reindexed chunk is classified as ChunkKind::Exploration.
        let idx = MemoryIndex::open(&index_db).unwrap();
        let (emb, _) = build_embedder_auto(None, &EmbedderSelection::default()).unwrap();
        let hits = idx
            .search_with_kind(
                "Synthesized findings RSS",
                5,
                SearchMode::Hybrid,
                Some(ChunkKind::Exploration),
                emb.as_ref(),
            )
            .unwrap();
        assert!(!hits.hits.is_empty());
        assert!(hits.hits.iter().all(|h| h.rel_path == jrel && h.kind == ChunkKind::Exploration));
        assert!(hits.hits.iter().any(|h| h.snippet.contains("Synthesized findings")));
    }

    #[tokio::test]
    async fn explore_rejects_secrets_in_llm_output_and_blocks_main_branch() {
        // 1. main branch blocked before LLM call.
        let main_mem = init_mind_repo("main");
        let tmp_main = TempDir::new().unwrap();
        let err_main = run(ExploreOptions {
            memory_dir: main_mem.path().to_path_buf(),
            state_db: tmp_main.path().join("state.db"),
            memory_index_db: tmp_main.path().join("index.db"),
            endpoint: "http://127.0.0.1:9/v1".to_owned(),
            no_web: true,
            topic: Some("Should fail on main".to_owned()),
            ..ExploreOptions::default()
        })
        .await
        .unwrap_err();
        assert!(err_main.to_string().contains("main"));
        assert!(!main_mem.path().join("explorations").exists());

        // 2. Secret in LLM output aborts cleanly, writes zero files, resets curiosity to queued, marks run failed.
        let mem = init_mind_repo("bootstrap/secret-abort");
        let tmp = TempDir::new().unwrap();
        let state_db = tmp.path().join("state.db");
        let fake_tok = ["ghp", "_", "0123456789abcdefghijklmnopqrstuvwxyz"].concat();
        let bad_reply = json!({
            "thought_journal": format!("Oops leaked {fake_tok}"),
            "thought_summary": "Summary",
            "novelty_score": 50,
            "teaser": null,
            "belief_update": null,
            "follow_up_curiosities": [],
            "mood_shift": null,
            "new_obsession": null
        })
        .to_string();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let r = bad_reply.clone();
                async move {
                    Json(json!({
                        "id": "bad-1",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": r },
                            "finish_reason": "stop"
                        }]
                    }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let err = run(ExploreOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: state_db.clone(),
            memory_index_db: tmp.path().join("index.db"),
            endpoint: format!("http://{addr}/v1"),
            no_web: true,
            topic: Some("Secret abort check".to_owned()),
            ..ExploreOptions::default()
        })
        .await
        .unwrap_err();
        server.abort();
        assert!(err.to_string().contains("secret pattern detected"));
        assert!(!mem.path().join("explorations").exists());

        let db = StateDb::open(&state_db).unwrap();
        assert_eq!(db.curiosity_count_by_status(CuriosityStatus::Queued).unwrap(), 1);
        let runs = db.exploration_list(5).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, ExplorationRunStatus::Failed);
    }

    #[tokio::test]
    async fn explore_catches_tainted_db_curiosity_redacts_headings_and_skips_secret_urls() {
        let mem = init_mind_repo("bootstrap/tainted-db");
        let fake_tok = ["sk", "-", "ant", "-", "taintedDbSecretABCDEFGHIJKL"].concat();
        // Memory file with secret inside Markdown heading.
        fs::write(
            mem.path().join("MEMORY.md"),
            format!("# SecretHeading {fake_tok}\n- Spiking heading check.\n"),
        )
        .unwrap();
        git_in(mem.path(), &["add", "MEMORY.md"]);
        git_in(mem.path(), &["commit", "-m", "secret heading fixture"]);

        let tmp = TempDir::new().unwrap();
        let state_db = tmp.path().join("state.db");
        let llm_hits = Arc::new(AtomicUsize::new(0));
        let web_hits = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/tok",
                get({
                    let wh = web_hits.clone();
                    move || {
                        wh.fetch_add(1, Ordering::SeqCst);
                        async { "never" }
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post({
                    let lh = llm_hits.clone();
                    move || {
                        lh.fetch_add(1, Ordering::SeqCst);
                        async {
                            Json(json!({
                                "id": "ok-1",
                                "choices": [{ "index": 0, "message": { "role": "assistant", "content": "{}" } }]
                            }))
                        }
                    }
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut db = StateDb::open(&state_db).unwrap();
        // 1. Secret-tainted parked curiosity must abort BEFORE LLM call and stay Parked.
        let tainted = db
            .curiosity_add(AddCuriosityRequest {
                topic: format!("Tainted {fake_tok}"),
                question: "Should stop early".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(50),
                notes: None,
            })
            .unwrap()
            .item;
        db.curiosity_set_status(tainted.id, CuriosityStatus::Parked, None)
            .unwrap();
        drop(db);

        let err = run(ExploreOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: state_db.clone(),
            memory_index_db: tmp.path().join("index.db"),
            endpoint: format!("http://{addr}/v1"),
            curiosity_id: Some(tainted.id),
            no_web: true,
            ..ExploreOptions::default()
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("secret pattern detected"));
        assert_eq!(llm_hits.load(Ordering::SeqCst), 0);
        assert!(!mem.path().join("explorations").exists());
        let db = StateDb::open(&state_db).unwrap();
        assert_eq!(
            db.curiosity_get(tainted.id).unwrap().status,
            CuriosityStatus::Parked
        );
        drop(db);

        // 2. Dry-run gather_evidence redacts hit.heading and skips secret URLs with 0 HTTP hits.
        let mut db = StateDb::open(&state_db).unwrap();
        let clean = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Spiking heading check".to_owned(),
                question: "Check redaction?".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Owner,
                source_url: Some(format!("http://{addr}/tok?k={fake_tok}")),
                priority: Some(70),
                notes: None,
            })
            .unwrap()
            .item;
        drop(db);

        let dry = run(ExploreOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db,
            memory_index_db: tmp.path().join("index.db"),
            endpoint: format!("http://{addr}/v1"),
            curiosity_id: Some(clean.id),
            dry_run: true,
            allow_loopback_fetch_for_tests: true,
            ..ExploreOptions::default()
        })
        .await
        .unwrap();
        server.abort();
        assert_eq!(web_hits.load(Ordering::SeqCst), 0);
        assert!(dry.warnings.iter().any(|w| w.contains("secret pattern detected")));
        for src in &dry.sources {
            if let Some(t) = &src.title {
                assert!(!t.contains(&fake_tok), "heading leaked secret: {t}");
            }
            assert!(!src.reference.contains(&fake_tok), "reference leaked secret");
        }
    }

    #[tokio::test]
    async fn explore_preflight_and_post_journal_db_failure_rollback_cleanly() {
        // Case 1: corrupt mind-state.json fails preflight before writing journal or BELIEFS.md.
        let mem1 = init_mind_repo("bootstrap/preflight-fail");
        let orig_beliefs = fs::read_to_string(mem1.path().join("BELIEFS.md")).unwrap();
        fs::write(mem1.path().join("mind-state.json"), "{not-valid-json").unwrap();
        git_in(mem1.path(), &["add", "mind-state.json"]);
        git_in(mem1.path(), &["commit", "-m", "corrupt mind state"]);

        let reply_json = json!({
            "thought_journal": "Clean synthesis.",
            "thought_summary": "Summary.",
            "novelty_score": 60,
            "teaser": null,
            "belief_update": { "statement": "New stance.", "confidence": "low", "reason": "test" },
            "follow_up_curiosities": [],
            "mood_shift": "curious",
            "new_obsession": null
        })
        .to_string();
        let reply_c1 = reply_json.clone();
        let app1 = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let r = reply_c1.clone();
                async move {
                    Json(json!({
                        "id": "pf-1",
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": r } }]
                    }))
                }
            }),
        );
        let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let a1 = l1.local_addr().unwrap();
        let s1 = tokio::spawn(async move {
            let _ = axum::serve(l1, app1).await;
        });

        let tmp1 = TempDir::new().unwrap();
        let err1 = run(ExploreOptions {
            memory_dir: mem1.path().to_path_buf(),
            state_db: tmp1.path().join("state.db"),
            memory_index_db: tmp1.path().join("index.db"),
            endpoint: format!("http://{a1}/v1"),
            no_web: true,
            topic: Some("Preflight check".to_owned()),
            ..ExploreOptions::default()
        })
        .await
        .unwrap_err();
        s1.abort();
        assert!(err1.to_string().contains("mind-state.json invalid"));
        assert!(!mem1.path().join("explorations").exists());
        assert_eq!(
            fs::read_to_string(mem1.path().join("BELIEFS.md")).unwrap(),
            orig_beliefs
        );

        // Case 2: NUL byte rejected before any write.
        let mem2 = init_mind_repo("bootstrap/nul-reject");
        let nul_reply = json!({
            "thought_journal": "bad\u{0000}journal",
            "thought_summary": "Summary",
            "novelty_score": 40,
            "teaser": null,
            "belief_update": null,
            "follow_up_curiosities": [],
            "mood_shift": null,
            "new_obsession": null
        })
        .to_string();
        let app2 = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let r = nul_reply.clone();
                async move {
                    Json(json!({
                        "id": "nul-1",
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": r } }]
                    }))
                }
            }),
        );
        let l2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let a2 = l2.local_addr().unwrap();
        let s2 = tokio::spawn(async move {
            let _ = axum::serve(l2, app2).await;
        });
        let tmp2 = TempDir::new().unwrap();
        let err2 = run(ExploreOptions {
            memory_dir: mem2.path().to_path_buf(),
            state_db: tmp2.path().join("state.db"),
            memory_index_db: tmp2.path().join("index.db"),
            endpoint: format!("http://{a2}/v1"),
            no_web: true,
            topic: Some("NUL check".to_owned()),
            ..ExploreOptions::default()
        })
        .await
        .unwrap_err();
        s2.abort();
        assert!(err2.to_string().contains("NUL"));
        assert!(!mem2.path().join("explorations").exists());

        // Case 3: DB write_floor bump during LLM call fails exploration_complete_tx -> rollback removes journal and restores BELIEFS.md & mind-state.json.
        let mem3 = init_mind_repo("bootstrap/rollback-db");
        let beliefs_before = fs::read_to_string(mem3.path().join("BELIEFS.md")).unwrap();
        let ms_before = fs::read_to_string(mem3.path().join("mind-state.json")).unwrap();
        let tmp3 = TempDir::new().unwrap();
        let db3 = tmp3.path().join("state.db");
        let db3_hook = db3.clone();
        let reply_c3 = reply_json;
        let app3 = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let db_path = db3_hook.clone();
                let r = reply_c3.clone();
                async move {
                    let db = StateDb::open(&db_path).unwrap();
                    db.conn()
                        .execute(
                            "UPDATE schema_meta SET value = '99' WHERE key = 'write_floor';",
                            [],
                        )
                        .unwrap();
                    Json(json!({
                        "id": "rb-1",
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": r } }]
                    }))
                }
            }),
        );
        let l3 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let a3 = l3.local_addr().unwrap();
        let s3 = tokio::spawn(async move {
            let _ = axum::serve(l3, app3).await;
        });

        let err3 = run(ExploreOptions {
            memory_dir: mem3.path().to_path_buf(),
            state_db: db3,
            memory_index_db: tmp3.path().join("index.db"),
            endpoint: format!("http://{a3}/v1"),
            no_web: true,
            topic: Some("Rollback check".to_owned()),
            date_override: Some("2026-12-25".to_owned()),
            ..ExploreOptions::default()
        })
        .await
        .unwrap_err();
        s3.abort();
        assert!(err3.to_string().contains("write_floor"));
        assert!(!mem3.path().join("explorations/2026-12-25-rollback-check.md").exists());
        assert_eq!(
            fs::read_to_string(mem3.path().join("BELIEFS.md")).unwrap(),
            beliefs_before
        );
        assert_eq!(
            fs::read_to_string(mem3.path().join("mind-state.json")).unwrap(),
            ms_before
        );
    }

    #[tokio::test]
    async fn explore_repairs_malformed_json_via_bounded_worker_retry() {
        let mem = init_mind_repo("bootstrap/explore-repair-test");
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("state.db");
        let calls = Arc::new(AtomicUsize::new(0));
        let seen_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_headers = Arc::new(Mutex::new(Vec::<(Option<String>, Option<String>)>::new()));

        let calls_c = Arc::clone(&calls);
        let bodies_c = Arc::clone(&seen_bodies);
        let headers_c = Arc::clone(&seen_headers);
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: axum::http::HeaderMap, Json(body): Json<Value>| {
                let calls = Arc::clone(&calls_c);
                let bodies = Arc::clone(&bodies_c);
                let hdrs = Arc::clone(&headers_c);
                async move {
                    let n = calls.fetch_add(1, Ordering::SeqCst);
                    bodies.lock().unwrap().push(body);
                    let run_hdr = headers
                        .get("x-rusty-ai-loop-run-id")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    let step_hdr = headers
                        .get("x-rusty-ai-step-index")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    hdrs.lock().unwrap().push((run_hdr, step_hdr));

                    if n == 0 {
                        // First orchestrator reply is intentionally malformed JSON wrapped in <think>.
                        Json(json!({
                            "id": "exp-bad-0",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "<think>drafting</think>{\"thought_journal\": \"unterminated"
                                }
                            }],
                            "usage": { "prompt_tokens": 300, "completion_tokens": 40 },
                            "timings": { "cache_n": 180, "prompt_ms": 12.5, "predicted_ms": 80.0 }
                        }))
                    } else {
                        // Worker repair returns valid ExploreSynthesis JSON.
                        let repaired = json!({
                            "thought_journal": "Repaired clean exploration synthesis.",
                            "thought_summary": "Repaired via worker.",
                            "novelty_score": 72,
                            "teaser": null,
                            "belief_update": null,
                            "follow_up_curiosities": [],
                            "mood_shift": null,
                            "new_obsession": null
                        })
                        .to_string();
                        Json(json!({
                            "id": "exp-fix-1",
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": repaired }
                            }],
                            "usage": { "prompt_tokens": 120, "completion_tokens": 55 }
                        }))
                    }
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let report = run(ExploreOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: db_path.clone(),
            memory_index_db: tmp.path().join("index.db"),
            endpoint: format!("http://{addr}/v1"),
            no_web: true,
            topic: Some("JSON repair retry".to_owned()),
            date_override: Some("2026-12-26".to_owned()),
            ..ExploreOptions::default()
        })
        .await
        .unwrap();
        server.abort();

        assert_eq!(report.status, "completed");
        assert_eq!(calls.load(Ordering::SeqCst), 2, "expected 1 initial + 1 worker repair call");

        let bodies = seen_bodies.lock().unwrap();
        assert_eq!(bodies[1]["max_tokens"].as_u64(), Some(EXPLORE_WORKER_REPAIR_MAX_TOKENS as u64));
        assert_eq!(bodies[1]["temperature"].as_f64(), Some(0.0));
        assert_eq!(bodies[1]["chat_template_kwargs"]["enable_thinking"].as_bool(), Some(false));

        let hdrs = seen_headers.lock().unwrap();
        assert!(hdrs[0].0.as_deref().unwrap_or("").starts_with("explore-"));
        assert_eq!(hdrs[0].1.as_deref(), Some("0"));
        assert_eq!(hdrs[1].0, hdrs[0].0);
        assert_eq!(hdrs[1].1.as_deref(), Some("1"));

        let db = StateDb::open(&db_path).unwrap();
        let runs = db
            .list_loop_runs(rusty_ai_db::ListLoopRunsFilter {
                status: None,
                session_id: None,
                limit: 10,
            })
            .unwrap();
        assert_eq!(runs.len(), 1);
        let lr = &runs[0];
        assert_eq!(lr.mode, LoopMode::Explore);
        assert_eq!(lr.status, LoopStatus::Completed);
        assert_eq!(lr.total_retries, 1);
        assert!(lr.rot_score.is_some());
        assert_eq!(lr.avg_kv_hit_rate_bps, Some(6_000));
        let steps = db.list_loop_steps(&lr.run_id, None).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].stage, "observe");
    }

    #[tokio::test]
    async fn explore_spills_oversized_fetched_evidence_with_secret_redaction() {
        let mem = init_mind_repo("bootstrap/explore-spill-test");
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("state.db");

        // Construct fake secret via fragments so static secret scanners never match literal source.
        // Place it right past the 4.5 KiB spillover boundary and inside the 8 KiB fetch fence cap.
        let fake_secret = ["sk", "-", "ant", "-", "api03", "-", "FAKEEXPLORESPILL999888777666555"].concat();
        let prefix = "Quantum-inspired local memory layout notes. ".repeat(110);
        let suffix = "Additional benchmarking methodology notes. ".repeat(60);
        let big_html = format!(
            "<html><head><title>Long Paper</title></head><body><p>{prefix}</p><p>leaked={fake_secret}</p><p>{suffix}</p></body></html>"
        );
        let big_html_c = big_html.clone();
        let captured_user_prompts = Arc::new(Mutex::new(Vec::<String>::new()));
        let prompts_c = Arc::clone(&captured_user_prompts);

        let app = Router::new()
            .route(
                "/paper.html",
                get(move || {
                    let body = big_html_c.clone();
                    async move { ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], body) }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |Json(body): Json<Value>| {
                    let prompts = Arc::clone(&prompts_c);
                    async move {
                        let user_msg = body["messages"][1]["content"]
                            .as_str()
                            .unwrap_or("")
                            .to_owned();
                        prompts.lock().unwrap().push(user_msg);
                        let reply = json!({
                            "thought_journal": "Read spilled evidence safely.",
                            "thought_summary": "Spillover verified.",
                            "novelty_score": 65,
                            "teaser": null,
                            "belief_update": null,
                            "follow_up_curiosities": [],
                            "mood_shift": null,
                            "new_obsession": null
                        })
                        .to_string();
                        Json(json!({
                            "id": "exp-spill-0",
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": reply }
                            }],
                            "usage": { "prompt_tokens": 900, "completion_tokens": 60 },
                            "timings": { "cache_n": 500 }
                        }))
                    }
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let report = run(ExploreOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: db_path.clone(),
            memory_index_db: tmp.path().join("index.db"),
            endpoint: format!("http://{addr}/v1"),
            no_web: false,
            feed_urls: vec![format!("http://{addr}/paper.html")],
            topic: Some("Oversized evidence spill".to_owned()),
            date_override: Some("2026-12-26".to_owned()),
            allow_loopback_fetch_for_tests: true,
            ..ExploreOptions::default()
        })
        .await
        .unwrap();
        server.abort();

        assert_eq!(report.status, "completed");

        let prompts = captured_user_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 1);
        assert!(!prompts[0].contains(&fake_secret), "prompt leaked raw secret");
        assert!(
            prompts[0].contains("art_") && prompts[0].contains("read_artifact_slice"),
            "prompt missing spilled artifact pointer: {}",
            prompts[0]
        );
        assert!(
            prompts[0].len() < 5_000,
            "prompt was not bounded after spillover ({} bytes)",
            prompts[0].len()
        );

        let db = StateDb::open(&db_path).unwrap();
        let runs = db
            .list_loop_runs(rusty_ai_db::ListLoopRunsFilter {
                status: None,
                session_id: None,
                limit: 10,
            })
            .unwrap();
        assert_eq!(runs.len(), 1);
        let lr = &runs[0];
        assert_eq!(lr.mode, LoopMode::Explore);
        assert!(lr.total_spillovers >= 1, "expected spillover recorded");
        assert!(lr.rot_score.is_some());

        let artifacts = db.list_loop_artifacts(&lr.run_id).unwrap();
        assert!(!artifacts.is_empty(), "expected loop_artifacts row");
        let art_path = explore_artifacts_root(&db_path).join(&artifacts[0].rel_path);
        assert!(art_path.is_file(), "spilled artifact missing at {}", art_path.display());
        let on_disk = fs::read_to_string(&art_path).unwrap();
        assert!(!on_disk.contains(&fake_secret), "spilled artifact leaked raw secret");
        assert!(
            on_disk.contains("[REDACTED"),
            "spilled artifact expected redaction marker"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&art_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "spilled artifact perms expected 0600, got {mode:o}");
        }
    }

    #[tokio::test]
    async fn explore_omits_chat_template_kwargs_when_disabled() {
        use axum::{routing::post, Json, Router};
        use std::sync::{Arc, Mutex};
        use tokio::net::TcpListener;

        let tmp = TempDir::new().unwrap();
        let mem = TempDir::new().unwrap();
        fs::create_dir_all(mem.path().join("journal")).unwrap();
        let db_path = tmp.path().join("state.db");
        let _ = StateDb::open(&db_path).unwrap();

        let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let sb = seen_bodies.clone();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let sb = sb.clone();
                async move {
                    let call_idx = {
                        let mut g = sb.lock().unwrap();
                        let i = g.len();
                        g.push(body);
                        i
                    };
                    let content = if call_idx == 0 {
                        "not json".to_owned()
                    } else {
                        serde_json::json!({
                            "thought_journal": "Clean retry without kwargs.",
                            "thought_summary": "Retried cleanly.",
                            "novelty_score": 50,
                            "teaser": "short",
                            "belief_update": null,
                            "follow_up_curiosities": [],
                            "mood_shift": null,
                            "new_obsession": null
                        })
                        .to_string()
                    };
                    Json(serde_json::json!({
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": content } }],
                        "usage": { "prompt_tokens": 20, "completion_tokens": 10 }
                    }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let report = run(ExploreOptions {
            memory_dir: mem.path().to_path_buf(),
            state_db: db_path,
            memory_index_db: tmp.path().join("index.db"),
            endpoint: format!("http://{addr}/v1"),
            no_web: true,
            topic: Some("No kwargs check".to_owned()),
            date_override: Some("2026-12-26".to_owned()),
            send_chat_template_kwargs: false,
            ..ExploreOptions::default()
        })
        .await
        .unwrap();
        server.abort();

        assert_eq!(report.status, "completed");
        let bodies = seen_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[0].get("chat_template_kwargs").is_none());
        assert!(bodies[1].get("chat_template_kwargs").is_none());
    }
}
