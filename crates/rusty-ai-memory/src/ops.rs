use crate::error::MemoryError;
use crate::markdown::{
    current_utc_date, current_utc_timestamp, current_utc_year_month,
    extract_transient_status_lines, is_heading_line, protection_reason, sha256_hex, to_posix_rel,
    validate_utc_date, FenceState,
};
use rusty_ai_core::config::strip_verbatim_prefix;
use rusty_ai_core::identity::{
    canonical_protected_identity_name, parse_protected_identity_target, MindState,
};
use rusty_ai_core::secrets::scan_text_strict;
use rusty_ai_db::{
    AddItemRequest, ItemQuestion, ItemStatus, LinkItemRequest, SetItemRequest, StateDb,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use tempfile::TempDir;

const MAX_MIND_STATE_LIST_LEN: usize = 20;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadNoteResult {
    pub rel_path: String,
    pub total_lines: usize,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct ProposeNoteRequest {
    pub rel_path: String,
    pub content: String,
    pub summary: String,
    pub open_item: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProposeNoteResult {
    pub status: String,
    pub branch: String,
    pub rel_path: String,
    pub summary: String,
    pub auto_committed: bool,
    pub item_id: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForgetResult {
    pub matched_count: usize,
    pub forgotten_lines: Vec<String>,
    pub archive_path: String,
    pub memory_lines_remaining: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrateStatusResult {
    pub dry_run: bool,
    pub journal_rel_path: String,
    pub migrated_lines: Vec<String>,
    pub skipped_secret_lines: usize,
    pub applied: bool,
}

#[derive(Debug, Clone, Default)]
pub struct RecordEpisodeRequest {
    pub title: String,
    pub summary: String,
    pub emotional_tone: Option<String>,
    pub tags: Vec<String>,
    pub date: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordEpisodeResult {
    pub status: String,
    pub branch: String,
    pub rel_path: String,
    pub date: String,
    pub title: String,
    pub reindexed: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UpdateMindStateRequest {
    pub mood: Option<String>,
    pub energy: Option<String>,
    pub add_obsession: Option<String>,
    pub remove_obsession: Option<String>,
    pub add_joke: Option<String>,
    pub add_callback: Option<String>,
    pub last_ping_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateMindStateResult {
    pub status: String,
    pub branch: String,
    pub rel_path: String,
    pub mind_state: MindState,
}

#[derive(Debug, Clone)]
pub struct ProposeIdentityEditRequest {
    pub target: String,
    pub proposed_content: String,
    pub rationale: String,
    pub date_override: Option<String>,
    pub open_item: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProposeIdentityEditResult {
    pub status: String,
    pub target: String,
    pub proposal_branch: String,
    pub base_branch: String,
    pub commit_oid: String,
    pub diff_command: String,
    pub rationale: String,
    pub working_tree_modified: bool,
    pub item_id: Option<i64>,
}

fn validate_relative_components(rel_path: &str) -> Result<PathBuf, MemoryError> {
    let trimmed = rel_path.trim();
    if trimmed.is_empty() {
        return Err(MemoryError::PathViolation("relative path must not be empty".to_owned()));
    }
    if trimmed.contains('\0') {
        return Err(MemoryError::PathViolation("null byte in path".to_owned()));
    }
    let normalized = trimmed.replace('\\', "/");
    if normalized.starts_with('/') {
        return Err(MemoryError::PathViolation(format!(
            "absolute path blocked: '{rel_path}'"
        )));
    }
    // Reject Windows drive prefixes like `C:...` even on POSIX.
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(MemoryError::PathViolation(format!(
            "drive-qualified path blocked: '{rel_path}'"
        )));
    }

    let mut clean = PathBuf::new();
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::Normal(part) => {
                if part == ".git" {
                    return Err(MemoryError::PathViolation(
                        "access to .git/ is blocked".to_owned(),
                    ));
                }
                clean.push(part);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(MemoryError::PathViolation(format!(
                    "path traversal blocked: '{rel_path}'"
                )));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(MemoryError::PathViolation(format!(
            "invalid empty path: '{rel_path}'"
        )));
    }
    Ok(clean)
}

pub fn resolve_existing_confined(memory_dir: &Path, rel_path: &str) -> Result<(String, PathBuf), MemoryError> {
    let clean = validate_relative_components(rel_path)?;
    let canon_root = memory_dir.canonicalize()?;
    let candidate = canon_root.join(&clean);
    if !candidate.exists() {
        return Err(MemoryError::NotFound(format!("note not found: {rel_path}")));
    }
    let canon_target = candidate.canonicalize()?;
    if !canon_target.starts_with(&canon_root) {
        return Err(MemoryError::PathViolation(format!(
            "path escapes memory directory: '{rel_path}'"
        )));
    }
    let rel_canon = canon_target
        .strip_prefix(&canon_root)
        .map_err(|_| MemoryError::PathViolation(format!("path escapes memory directory: '{rel_path}'")))?;
    let posix = to_posix_rel(rel_canon);
    if posix == ".git" || posix.starts_with(".git/") {
        return Err(MemoryError::PathViolation("access to .git/ is blocked".to_owned()));
    }
    if !canon_target.is_file() {
        return Err(MemoryError::NotFound(format!("target is not a file: {posix}")));
    }
    Ok((posix, canon_target))
}

fn reject_symlink_components(canon_root: &Path, rel_clean: &Path) -> Result<(), MemoryError> {
    let mut cursor = canon_root.to_path_buf();
    for comp in rel_clean.components() {
        cursor.push(comp);
        match fs::symlink_metadata(&cursor) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(MemoryError::PathViolation(format!(
                        "symlink component blocked inside target path: '{}'",
                        rel_clean.display()
                    )));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
            Err(err) => return Err(MemoryError::Io(err)),
        }
    }
    Ok(())
}

pub fn resolve_propose_note_target(memory_dir: &Path, rel_path: &str) -> Result<(String, PathBuf), MemoryError> {
    if let Some(protected) = canonical_protected_identity_name(rel_path) {
        return Err(MemoryError::ProtectedIdentityFile {
            path: protected.to_owned(),
        });
    }
    let clean = validate_relative_components(rel_path)?;
    let posix = to_posix_rel(&clean);
    if let Some(protected) = canonical_protected_identity_name(&posix) {
        return Err(MemoryError::ProtectedIdentityFile {
            path: protected.to_owned(),
        });
    }
    if !posix.starts_with("notes/") {
        return Err(MemoryError::PathViolation(
            "memory_propose_note only permits targets under notes/".to_owned(),
        ));
    }
    if !posix.to_ascii_lowercase().ends_with(".md") {
        return Err(MemoryError::PathViolation(
            "memory_propose_note only permits .md files".to_owned(),
        ));
    }

    let canon_root = memory_dir.canonicalize()?;
    reject_symlink_components(&canon_root, &clean)?;

    let notes_root = canon_root.join("notes");
    let canon_notes = if notes_root.exists() {
        let cn = notes_root.canonicalize()?;
        if !cn.starts_with(&canon_root) {
            return Err(MemoryError::PathViolation(
                "notes/ symlink escapes memory directory".to_owned(),
            ));
        }
        cn
    } else {
        notes_root
    };

    // Require every existing ancestor strictly under notes/ to canonicalize within canon_notes.
    let target = canon_root.join(&clean);
    for ancestor in target.ancestors() {
        if ancestor == canon_root {
            break;
        }
        if ancestor.exists() {
            let canon_anc = ancestor.canonicalize()?;
            if !canon_anc.starts_with(&canon_notes) {
                return Err(MemoryError::PathViolation(format!(
                    "target escapes notes/ directory via symlink: '{rel_path}'"
                )));
            }
            break;
        }
    }

    Ok((posix, target))
}

/// Write UTF-8 content normalized to LF line endings atomically via a temp sibling.
pub fn write_lf_atomic(target: &Path, content: &str) -> Result<(), MemoryError> {
    let lf = content.replace("\r\n", "\n");
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("note");
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = parent.join(format!(".{file_name}.{pid}.{nanos}.tmp"));

    fs::write(&tmp_path, lf.as_bytes())?;
    if let Err(err) = fs::rename(&tmp_path, target) {
        // On Windows, rename over an existing file can fail with AlreadyExists/PermissionDenied.
        #[cfg(windows)]
        {
            if target.exists() {
                if let Err(copy_err) = fs::copy(&tmp_path, target) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(MemoryError::Io(copy_err));
                }
                let _ = fs::remove_file(&tmp_path);
                return Ok(());
            }
        }
        let _ = fs::remove_file(&tmp_path);
        return Err(MemoryError::Io(err));
    }
    Ok(())
}

fn current_git_branch(repo_dir: &Path) -> Result<String, MemoryError> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_dir)
        .args(["symbolic-ref", "--short", "HEAD"])
        .output()
        .map_err(|e| MemoryError::GitBranchBlocked(format!("failed to execute git: {e}")))?;
    if !output.status.success() {
        return Err(MemoryError::GitBranchBlocked(
            "memory repo is not on a named branch (detached HEAD or not a git repository)"
                .to_owned(),
        ));
    }
    let branch = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if branch.is_empty() {
        return Err(MemoryError::GitBranchBlocked(
            "memory repo HEAD branch could not be determined".to_owned(),
        ));
    }
    Ok(branch)
}

fn scan_for_secrets(_label: &str, text: &str) -> Result<(), MemoryError> {
    if let Some(first) = scan_text_strict(text).into_iter().next() {
        return Err(MemoryError::SecretDetected {
            rule_id: first.rule_id,
        });
    }
    Ok(())
}

pub fn memory_read(
    memory_dir: &Path,
    rel_path: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<ReadNoteResult, MemoryError> {
    let (posix, target) = resolve_existing_confined(memory_dir, rel_path)?;
    let raw = fs::read_to_string(&target)?.replace("\r\n", "\n");
    let lines: Vec<&str> = raw.lines().collect();
    let total_lines = lines.len();

    if total_lines == 0 {
        return Ok(ReadNoteResult {
            rel_path: posix,
            total_lines: 0,
            start_line: 0,
            end_line: 0,
            content: String::new(),
        });
    }

    let start = start_line.unwrap_or(1).max(1);
    let end = end_line.unwrap_or(total_lines).min(total_lines);
    if start > total_lines || start > end {
        return Err(MemoryError::InvalidArgument(format!(
            "invalid line range {start}..={end} for {total_lines}-line file '{posix}'"
        )));
    }

    let content = lines[start - 1..end].join("\n");
    Ok(ReadNoteResult {
        rel_path: posix,
        total_lines,
        start_line: start,
        end_line: end,
        content,
    })
}

pub fn memory_propose_note(
    memory_dir: &Path,
    state_db_path: Option<&Path>,
    req: ProposeNoteRequest,
) -> Result<ProposeNoteResult, MemoryError> {
    let (posix, target) = resolve_propose_note_target(memory_dir, &req.rel_path)?;

    let summary = req.summary.trim().to_owned();
    if summary.is_empty() {
        return Err(MemoryError::InvalidArgument(
            "summary must not be empty".to_owned(),
        ));
    }

    scan_for_secrets(&posix, &req.content)?;
    scan_for_secrets("summary", &summary)?;

    let branch = current_git_branch(memory_dir)?;
    if matches!(branch.as_str(), "main" | "master") {
        return Err(MemoryError::GitBranchBlocked(format!(
            "memory repo branch is '{branch}'; direct writes on main/master are blocked"
        )));
    }

    write_lf_atomic(&target, &req.content)?;

    let item_id = if req.open_item {
        if let Some(db_path) = state_db_path {
            let mut db = StateDb::open(db_path)?;
            let created = db.add_item(AddItemRequest {
                title: format!("Review proposed memory note: {posix}"),
                done_means: Some(format!("Review git diff on branch '{branch}' and approve/merge or revert")),
                status: ItemStatus::Working,
                actor: "rusty-ai-memory".to_owned(),
            })?;
            let asked = db.set_item(SetItemRequest {
                id: created.id,
                status: ItemStatus::NeedsYou,
                expected_version: Some(created.version),
                comment: Some(summary.clone()),
                question: Some(ItemQuestion {
                    prompt: format!(
                        "Approve proposed memory note '{posix}' on branch '{branch}'?"
                    ),
                    options: vec!["Approve & merge".to_owned(), "Request edits".to_owned(), "Reject".to_owned()],
                    recommended: Some(0),
                }),
                wait_note: None,
                close_note: None,
                force: false,
                reason: None,
                actor: "rusty-ai-memory".to_owned(),
            })?;
            let (after_note_link, _) = db.link_item(LinkItemRequest {
                item_id: asked.id,
                kind: "memory_note".to_owned(),
                target_ref: posix.clone(),
                label: Some(summary.clone()),
                active: true,
                expected_version: Some(asked.version),
                actor: "rusty-ai-memory".to_owned(),
            })?;
            let _ = db.link_item(LinkItemRequest {
                item_id: after_note_link.id,
                kind: "git_branch".to_owned(),
                target_ref: branch.clone(),
                label: Some("proposal branch".to_owned()),
                active: true,
                expected_version: Some(after_note_link.version),
                actor: "rusty-ai-memory".to_owned(),
            })?;
            Some(asked.id)
        } else {
            None
        }
    } else {
        None
    };

    Ok(ProposeNoteResult {
        status: "staged_for_human_review".to_owned(),
        branch,
        rel_path: posix,
        summary,
        auto_committed: false,
        item_id,
    })
}

fn append_lines_to_file_lf(path: &Path, heading_if_new: &str, lines: &[String]) -> Result<(), MemoryError> {
    let mut existing = if path.is_file() {
        fs::read_to_string(path)?.replace("\r\n", "\n")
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
    write_lf_atomic(path, &existing)
}

/// Retire matching non-fenced line(s) from `MEMORY.md` into `archive.md` first
/// (`memory/`-first ordering), then rewrite `MEMORY.md` with a CAS SHA-256 check.
/// Rejects protected core identity files (`SOUL.md`, `VALUES.md`) even with `force=true`.
pub fn memory_forget(
    memory_dir: &Path,
    fact_substring: &str,
    force: bool,
) -> Result<ForgetResult, MemoryError> {
    memory_forget_in_file(memory_dir, "MEMORY.md", fact_substring, force)
}

/// File-targeted variant of `memory_forget` enforcing core identity immunity on
/// `SOUL.md` and `VALUES.md` even when `force=true`.
pub fn memory_forget_in_file(
    memory_dir: &Path,
    rel_path: &str,
    fact_substring: &str,
    force: bool,
) -> Result<ForgetResult, MemoryError> {
    if let Some(protected) = canonical_protected_identity_name(rel_path) {
        return Err(MemoryError::ProtectedIdentityFile {
            path: protected.to_owned(),
        });
    }
    if let Some(protected) = canonical_protected_identity_name(fact_substring) {
        return Err(MemoryError::ProtectedIdentityFile {
            path: protected.to_owned(),
        });
    }
    let norm_rel = rel_path.trim().replace('\\', "/");
    let stripped_rel = norm_rel.trim_start_matches("./");
    if stripped_rel != "MEMORY.md" {
        return Err(MemoryError::PathViolation(format!(
            "memory_forget only targets MEMORY.md (got '{rel_path}')"
        )));
    }

    let needle = fact_substring.trim();
    if needle.is_empty() {
        return Err(MemoryError::InvalidArgument(
            "fact_substring must not be empty".to_owned(),
        ));
    }
    let needle_lower = needle.to_ascii_lowercase();

    if memory_dir.join(".git").exists() {
        let branch = current_git_branch(memory_dir)?;
        if matches!(branch.as_str(), "main" | "master") {
            return Err(MemoryError::GitBranchBlocked(format!(
                "memory repo branch is '{branch}'; direct forgets on main/master are blocked"
            )));
        }
    }

    let memory_path = check_confined_write_no_symlink(memory_dir, "MEMORY.md")?;
    if !memory_path.is_file() {
        return Err(MemoryError::NotFound(format!(
            "MEMORY.md not found in {}",
            memory_dir.display()
        )));
    }
    let original_bytes = fs::read(&memory_path)?;
    let original_sha = sha256_hex(&original_bytes);
    let original = String::from_utf8_lossy(&original_bytes).replace("\r\n", "\n");
    let had_trailing_newline = original.ends_with('\n');
    let raw_lines: Vec<&str> = original.split('\n').collect();
    let total_segments = raw_lines.len();

    let mut fence = FenceState::new();
    let mut forgotten_lines = Vec::new();
    let mut kept_lines = Vec::new();

    for (idx, line) in raw_lines.iter().enumerate() {
        if had_trailing_newline && idx == total_segments - 1 && line.is_empty() {
            continue;
        }
        if fence.step(line) {
            kept_lines.push((*line).to_owned());
            continue;
        }
        if line.to_ascii_lowercase().contains(&needle_lower) {
            if let Some(reason) = protection_reason(line) {
                if !force {
                    return Err(MemoryError::ProtectedLine {
                        reason: reason.to_owned(),
                        line: (*line).to_owned(),
                    });
                }
            }
            forgotten_lines.push((*line).to_owned());
        } else {
            kept_lines.push((*line).to_owned());
        }
    }

    if forgotten_lines.is_empty() {
        return Err(MemoryError::NotFound(format!(
            "no matching non-fenced line found in MEMORY.md for '{needle}'"
        )));
    }

    // 1. Append to archive.md FIRST (memory/-first ordering).
    let archive_path = check_confined_write_no_symlink(memory_dir, "archive.md")?;
    append_lines_to_file_lf(&archive_path, "# Archived Memory Entries", &forgotten_lines)?;

    // 2. CAS precondition check before rewriting MEMORY.md.
    let current_sha = sha256_hex(&fs::read(&memory_path)?);
    if current_sha != original_sha {
        return Err(MemoryError::CasConflict {
            path: memory_path,
            expected: original_sha,
            actual: current_sha,
        });
    }

    let mut updated = kept_lines.join("\n");
    if had_trailing_newline && !kept_lines.is_empty() {
        updated.push('\n');
    }
    write_lf_atomic(&memory_path, &updated)?;

    Ok(ForgetResult {
        matched_count: forgotten_lines.len(),
        forgotten_lines,
        archive_path: "archive.md".to_owned(),
        memory_lines_remaining: kept_lines.len(),
    })
}

/// Zero-LLM deterministic migration of transient status lines from `MEMORY.md`
/// into `journal/YYYY-MM.md` (`memory/`-first write ordering + CAS check).
pub fn migrate_transient_status_lines(
    memory_dir: &Path,
    dry_run: bool,
    year_month_override: Option<&str>,
) -> Result<MigrateStatusResult, MemoryError> {
    let memory_path = check_confined_write_no_symlink(memory_dir, "MEMORY.md")?;
    if !memory_path.is_file() {
        return Err(MemoryError::NotFound(format!(
            "MEMORY.md not found in {}",
            memory_dir.display()
        )));
    }
    let original_bytes = fs::read(&memory_path)?;
    let original_sha = sha256_hex(&original_bytes);
    let original = String::from_utf8_lossy(&original_bytes).into_owned();

    let extraction = extract_transient_status_lines(&original);
    let ym = year_month_override
        .map(str::to_owned)
        .unwrap_or_else(current_utc_year_month);
    let journal_rel_path = format!("journal/{ym}.md");
    let journal_path = check_confined_write_no_symlink(memory_dir, &journal_rel_path)?;

    if dry_run || extraction.extracted_lines.is_empty() {
        return Ok(MigrateStatusResult {
            dry_run,
            journal_rel_path,
            migrated_lines: extraction.extracted_lines,
            skipped_secret_lines: extraction.skipped_secret_lines,
            applied: false,
        });
    }

    // 1. Append verbatim lines to journal/YYYY-MM.md FIRST.
    let heading = format!("# Memory Journal ({ym})");
    append_lines_to_file_lf(&journal_path, &heading, &extraction.extracted_lines)?;

    // 2. CAS check before removing from MEMORY.md.
    let current_sha = sha256_hex(&fs::read(&memory_path)?);
    if current_sha != original_sha {
        return Err(MemoryError::CasConflict {
            path: memory_path,
            expected: original_sha,
            actual: current_sha,
        });
    }
    write_lf_atomic(&memory_path, &extraction.remaining_content)?;

    Ok(MigrateStatusResult {
        dry_run: false,
        journal_rel_path,
        migrated_lines: extraction.extracted_lines,
        skipped_secret_lines: extraction.skipped_secret_lines,
        applied: true,
    })
}

fn ensure_non_main_branch_if_git(memory_dir: &Path, action: &str) -> Result<String, MemoryError> {
    if memory_dir.join(".git").exists() {
        let branch = current_git_branch(memory_dir)?;
        if matches!(branch.as_str(), "main" | "master") {
            return Err(MemoryError::GitBranchBlocked(format!(
                "memory repo branch is '{branch}'; direct {action} on main/master are blocked"
            )));
        }
        Ok(branch)
    } else {
        Ok("non-git".to_owned())
    }
}

fn validate_single_line_field(label: &str, raw: &str) -> Result<String, MemoryError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(MemoryError::InvalidArgument(format!(
            "{label} must not be empty"
        )));
    }
    if trimmed.contains('\n') || trimmed.contains('\r') || trimmed.contains('\0') {
        return Err(MemoryError::InvalidArgument(format!(
            "{label} must be a single line"
        )));
    }
    if trimmed.starts_with('#') || trimmed.starts_with("```") || trimmed.starts_with("~~~") {
        return Err(MemoryError::InvalidArgument(format!(
            "{label} must not start with a heading or code fence marker"
        )));
    }
    scan_for_secrets(label, trimmed)?;
    Ok(trimmed.to_owned())
}

fn check_confined_write_no_symlink(memory_dir: &Path, rel_path: &str) -> Result<PathBuf, MemoryError> {
    let clean = validate_relative_components(rel_path)?;
    let canon_root = memory_dir.canonicalize()?;
    reject_symlink_components(&canon_root, &clean)?;
    let target = canon_root.join(&clean);
    for ancestor in target.ancestors() {
        if ancestor == canon_root {
            break;
        }
        if ancestor.exists() {
            let canon_anc = ancestor.canonicalize()?;
            if !canon_anc.starts_with(&canon_root) {
                return Err(MemoryError::PathViolation(format!(
                    "target escapes memory directory via symlink: '{rel_path}'"
                )));
            }
            break;
        }
    }
    Ok(target)
}

/// Append a dated episodic entry to `episodes/YYYY-MM.md` on a non-`main` branch.
/// Secret-scans every field strictly and refuses direct writes on `main`/`master`.
pub fn memory_record_episode(
    memory_dir: &Path,
    req: RecordEpisodeRequest,
) -> Result<RecordEpisodeResult, MemoryError> {
    let title = validate_single_line_field("title", &req.title)?;
    let summary = req.summary.replace("\r\n", "\n").trim().to_owned();
    if summary.is_empty() {
        return Err(MemoryError::InvalidArgument(
            "summary must not be empty".to_owned(),
        ));
    }
    let mut fence = FenceState::new();
    for line in summary.lines() {
        if fence.step(line) {
            continue;
        }
        if is_heading_line(line).is_some() {
            return Err(MemoryError::InvalidArgument(
                "episode summary must not contain markdown headings outside fenced code blocks"
                    .to_owned(),
            ));
        }
    }
    if fence.in_fence() {
        return Err(MemoryError::InvalidArgument(
            "episode summary contains an unbalanced fenced code block".to_owned(),
        ));
    }
    scan_for_secrets("summary", &summary)?;

    let tone = match req.emotional_tone.as_deref() {
        Some(raw) if !raw.trim().is_empty() => {
            Some(validate_single_line_field("emotional_tone", raw)?)
        }
        _ => None,
    };

    let mut clean_tags = Vec::new();
    for raw_tag in &req.tags {
        if raw_tag.trim().is_empty() {
            continue;
        }
        clean_tags.push(validate_single_line_field("tag", raw_tag)?);
    }

    let date = match req.date.as_deref() {
        Some(raw) if !raw.trim().is_empty() => validate_utc_date(raw)?,
        _ => current_utc_date(),
    };
    let ym = &date[..7];
    let rel_path = format!("episodes/{ym}.md");

    let branch = ensure_non_main_branch_if_git(memory_dir, "episode writes")?;
    let target = check_confined_write_no_symlink(memory_dir, &rel_path)?;

    let mut existing = if target.is_file() {
        fs::read_to_string(&target)?.replace("\r\n", "\n")
    } else {
        format!("# Episodes — {ym}\n")
    };
    if !existing.is_empty() && !existing.ends_with('\n') {
        existing.push('\n');
    }
    existing.push('\n');
    existing.push_str(&format!("## {date} — {title}\n"));
    if let Some(t) = tone {
        existing.push_str(&format!("- **Emotional tone:** {t}\n"));
    }
    if !clean_tags.is_empty() {
        existing.push_str(&format!("- **Tags:** {}\n", clean_tags.join(", ")));
    }
    existing.push('\n');
    existing.push_str(&summary);
    existing.push('\n');

    write_lf_atomic(&target, &existing)?;

    Ok(RecordEpisodeResult {
        status: "recorded".to_owned(),
        branch,
        rel_path,
        date,
        title,
        reindexed: false,
    })
}

fn push_unique_capped(list: &mut Vec<String>, item: String, max_len: usize) {
    let lower = item.to_ascii_lowercase();
    if list.iter().any(|existing| existing.to_ascii_lowercase() == lower) {
        return;
    }
    list.push(item);
    if list.len() > max_len {
        let excess = list.len() - max_len;
        list.drain(0..excess);
    }
}

/// Update `mind-state.json` on a non-`main` branch while enforcing the strict `MindState`
/// schema (`deny_unknown_fields`), secret scanning, and preserving untouched fields.
pub fn memory_update_mind_state(
    memory_dir: &Path,
    req: UpdateMindStateRequest,
) -> Result<UpdateMindStateResult, MemoryError> {
    if req.mood.is_none()
        && req.energy.is_none()
        && req.add_obsession.is_none()
        && req.remove_obsession.is_none()
        && req.add_joke.is_none()
        && req.add_callback.is_none()
        && req.last_ping_at.is_none()
    {
        return Err(MemoryError::InvalidArgument(
            "at least one mind-state update field is required".to_owned(),
        ));
    }

    let branch = ensure_non_main_branch_if_git(memory_dir, "mind-state writes")?;
    let rel_path = "mind-state.json";
    let target = check_confined_write_no_symlink(memory_dir, rel_path)?;

    let mut state = if target.is_file() {
        MindState::load_strict(&target)
            .map_err(|e| MemoryError::InvalidArgument(format!("existing mind-state.json invalid: {e}")))?
    } else {
        MindState::default()
    };

    if let Some(raw) = req.mood.as_deref() {
        state.mood = validate_single_line_field("mood", raw)?;
    }
    if let Some(raw) = req.energy.as_deref() {
        state.energy = validate_single_line_field("energy", raw)?;
    }
    if let Some(raw) = req.add_obsession.as_deref() {
        let val = validate_single_line_field("add_obsession", raw)?;
        push_unique_capped(&mut state.active_obsessions, val, MAX_MIND_STATE_LIST_LEN);
    }
    if let Some(raw) = req.remove_obsession.as_deref() {
        let needle = validate_single_line_field("remove_obsession", raw)?.to_ascii_lowercase();
        state
            .active_obsessions
            .retain(|entry| entry.to_ascii_lowercase() != needle);
    }
    if let Some(raw) = req.add_joke.as_deref() {
        let val = validate_single_line_field("add_joke", raw)?;
        push_unique_capped(&mut state.running_jokes, val, MAX_MIND_STATE_LIST_LEN);
    }
    if let Some(raw) = req.add_callback.as_deref() {
        let val = validate_single_line_field("add_callback", raw)?;
        push_unique_capped(&mut state.recent_callbacks, val, MAX_MIND_STATE_LIST_LEN);
    }
    if let Some(raw) = req.last_ping_at.as_deref() {
        state.last_ping_at = Some(validate_single_line_field("last_ping_at", raw)?);
    }

    state.updated_at = current_utc_timestamp();
    state
        .validate()
        .map_err(|e| MemoryError::InvalidArgument(format!("mind-state validation failed: {e}")))?;

    let serialized = format!("{}\n", serde_json::to_string_pretty(&state)?);
    scan_for_secrets(rel_path, &serialized)?;
    // Round-trip strict check before writing to disk.
    let _ = MindState::from_json_strict(&serialized)
        .map_err(|e| MemoryError::InvalidArgument(format!("mind-state round-trip failed: {e}")))?;

    write_lf_atomic(&target, &serialized)?;

    Ok(UpdateMindStateResult {
        status: "updated".to_owned(),
        branch,
        rel_path: rel_path.to_owned(),
        mind_state: state,
    })
}

fn run_git_plumbing(
    repo_dir: &Path,
    args: &[&str],
    index_file: Option<&Path>,
    stdin_bytes: Option<&[u8]>,
    extra_env: &[(&str, &str)],
) -> Result<String, MemoryError> {
    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(repo_dir).args(args);
    if let Some(idx) = index_file {
        let clean = strip_verbatim_prefix(idx);
        cmd.env("GIT_INDEX_FILE", clean);
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| MemoryError::GitBranchBlocked(format!("failed to spawn git {:?}: {e}", args)))?;
    if let Some(bytes) = stdin_bytes {
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(bytes)
                .map_err(|e| MemoryError::GitBranchBlocked(format!("git stdin write failed: {e}")))?;
        }
    }
    let out = child
        .wait_with_output()
        .map_err(|e| MemoryError::GitBranchBlocked(format!("git wait failed: {e}")))?;
    if !out.status.success() {
        return Err(MemoryError::GitBranchBlocked(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn git_config_get(repo_dir: &Path, key: &str) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo_dir)
        .args(["config", "--get", key])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if s.is_empty() { None } else { Some(s) }
}

/// Propose an edit to `SOUL.md` or `VALUES.md` on an isolated proposal branch
/// (`agent/identity-proposal-YYYY-MM-DD`) via Git plumbing with an isolated temp `GIT_INDEX_FILE`.
/// NEVER modifies `SOUL.md`/`VALUES.md` in the working checkout, `.git/index`, `HEAD`, or `main`.
pub fn memory_propose_identity_edit(
    memory_dir: &Path,
    state_db_path: Option<&Path>,
    req: ProposeIdentityEditRequest,
) -> Result<ProposeIdentityEditResult, MemoryError> {
    let target = parse_protected_identity_target(&req.target)
        .map_err(|e| MemoryError::InvalidArgument(e.to_string()))?;

    let content_lf = req.proposed_content.replace("\r\n", "\n");
    if content_lf.trim().is_empty() {
        return Err(MemoryError::InvalidArgument(
            "proposed_content must not be empty".to_owned(),
        ));
    }
    let rationale = req.rationale.replace("\r\n", "\n").trim().to_owned();
    if rationale.is_empty() {
        return Err(MemoryError::InvalidArgument(
            "rationale must not be empty".to_owned(),
        ));
    }

    // Strict secret scanning BEFORE touching Git object database or refs.
    scan_for_secrets(target, &content_lf)?;
    scan_for_secrets("rationale", &rationale)?;

    if !memory_dir.join(".git").exists() {
        return Err(MemoryError::GitBranchBlocked(
            "memory directory is not a Git repository; cannot open identity proposal branch"
                .to_owned(),
        ));
    }

    let base_branch = current_git_branch(memory_dir)?;
    let date = match req.date_override.as_deref() {
        Some(raw) if !raw.trim().is_empty() => validate_utc_date(raw)?,
        _ => current_utc_date(),
    };
    let proposal_branch = format!("agent/identity-proposal-{date}");
    if matches!(proposal_branch.as_str(), "main" | "master") {
        return Err(MemoryError::GitBranchBlocked(format!(
            "refusing to write proposal to '{proposal_branch}'"
        )));
    }
    if base_branch == proposal_branch {
        return Err(MemoryError::GitBranchBlocked(format!(
            "active branch is already '{proposal_branch}'; refusing to mutate the checked-out branch"
        )));
    }

    let head_oid = run_git_plumbing(memory_dir, &["rev-parse", "--verify", "HEAD"], None, None, &[])?;
    let ref_name = format!("refs/heads/{proposal_branch}");
    let existing_ref_oid = Command::new("git")
        .arg("-C")
        .arg(memory_dir)
        .args(["rev-parse", "--verify", &ref_name])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|s| !s.is_empty());

    let parent_oid = existing_ref_oid.clone().unwrap_or(head_oid);
    let parent_tree_spec = format!("{parent_oid}^{{tree}}");
    let parent_tree_oid = run_git_plumbing(
        memory_dir,
        &["rev-parse", "--verify", &parent_tree_spec],
        None,
        None,
        &[],
    )?;

    // Isolated temp index file — NEVER pre-create the file so `git read-tree` initializes it cleanly.
    let tmp_dir = TempDir::new()?;
    let tmp_index = tmp_dir.path().join("identity-proposal.index");

    run_git_plumbing(
        memory_dir,
        &["read-tree", &parent_oid],
        Some(&tmp_index),
        None,
        &[],
    )?;

    let blob_oid = run_git_plumbing(
        memory_dir,
        &["hash-object", "-w", "--stdin"],
        None,
        Some(content_lf.as_bytes()),
        &[],
    )?;

    let cacheinfo = format!("100644,{blob_oid},{target}");
    run_git_plumbing(
        memory_dir,
        &["update-index", "--add", "--cacheinfo", &cacheinfo],
        Some(&tmp_index),
        None,
        &[],
    )?;

    let tree_oid = run_git_plumbing(memory_dir, &["write-tree"], Some(&tmp_index), None, &[])?;
    if tree_oid == parent_tree_oid {
        return Err(MemoryError::InvalidArgument(format!(
            "proposed content for {target} is identical to '{proposal_branch}' (or HEAD); nothing to propose"
        )));
    }

    let mut fallback_env: Vec<(&str, &str)> = Vec::new();
    if git_config_get(memory_dir, "user.name").is_none() {
        fallback_env.push(("GIT_AUTHOR_NAME", "Rusty"));
        fallback_env.push(("GIT_COMMITTER_NAME", "Rusty"));
    }
    if git_config_get(memory_dir, "user.email").is_none() {
        fallback_env.push(("GIT_AUTHOR_EMAIL", "rusty@local.invalid"));
        fallback_env.push(("GIT_COMMITTER_EMAIL", "rusty@local.invalid"));
    }

    let commit_msg = format!(
        "proposal(identity): propose edit to {target}\n\n{rationale}\n"
    );
    let commit_oid = run_git_plumbing(
        memory_dir,
        &["commit-tree", &tree_oid, "-p", &parent_oid, "-F", "-"],
        None,
        Some(commit_msg.as_bytes()),
        &fallback_env,
    )?;

    // Atomic CAS ref update (`""` requires ref not to exist yet on both SHA-1 and SHA-256 repos).
    let expected_old = existing_ref_oid.as_deref().unwrap_or("");
    run_git_plumbing(
        memory_dir,
        &["update-ref", &ref_name, &commit_oid, expected_old],
        None,
        None,
        &[],
    )?;

    let diff_command = format!("git diff {base_branch}...{proposal_branch} -- {target}");

    let item_id = if req.open_item {
        if let Some(db_path) = state_db_path {
            let mut db = StateDb::open(db_path)?;
            let created = db.add_item(AddItemRequest {
                title: format!("Review core identity proposal: {target}"),
                done_means: Some(format!(
                    "Run `{diff_command}`, debate with Rusty, and approve/merge or discard"
                )),
                status: ItemStatus::Working,
                actor: "rusty-ai-memory".to_owned(),
            })?;
            let asked = db.set_item(SetItemRequest {
                id: created.id,
                status: ItemStatus::NeedsYou,
                expected_version: Some(created.version),
                comment: Some(rationale.clone()),
                question: Some(ItemQuestion {
                    prompt: format!(
                        "Debate and decide on Rusty's proposed edit to '{target}' on branch '{proposal_branch}'?"
                    ),
                    options: vec![
                        "Approve & merge".to_owned(),
                        "Debate / revise".to_owned(),
                        "Reject".to_owned(),
                    ],
                    recommended: None,
                }),
                wait_note: None,
                close_note: None,
                force: false,
                reason: None,
                actor: "rusty-ai-memory".to_owned(),
            })?;
            let (after_branch, _) = db.link_item(LinkItemRequest {
                item_id: asked.id,
                kind: "git_branch".to_owned(),
                target_ref: proposal_branch.clone(),
                label: Some("identity proposal branch".to_owned()),
                active: true,
                expected_version: Some(asked.version),
                actor: "rusty-ai-memory".to_owned(),
            })?;
            let _ = db.link_item(LinkItemRequest {
                item_id: after_branch.id,
                kind: "identity_file".to_owned(),
                target_ref: target.to_owned(),
                label: Some(rationale.clone()),
                active: true,
                expected_version: Some(after_branch.version),
                actor: "rusty-ai-memory".to_owned(),
            })?;
            Some(asked.id)
        } else {
            None
        }
    } else {
        None
    };

    Ok(ProposeIdentityEditResult {
        status: "proposal_branch_updated".to_owned(),
        target: target.to_owned(),
        proposal_branch,
        base_branch,
        commit_oid,
        diff_command,
        rationale,
        working_tree_modified: false,
        item_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusty_ai_db::ListItemsFilter;
    use tempfile::TempDir;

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

    fn init_temp_git(branch: &str) -> TempDir {
        let temp = TempDir::new().unwrap();
        git_in(temp.path(), &["init", "-b", branch]);
        git_in(temp.path(), &["config", "user.name", "Test"]);
        git_in(temp.path(), &["config", "user.email", "test@example.invalid"]);
        fs::create_dir_all(temp.path().join("notes")).unwrap();
        fs::write(temp.path().join("MEMORY.md"), "# Memory\n").unwrap();
        temp
    }

    #[test]
    fn memory_read_confines_paths_and_slices_lines() {
        let temp = TempDir::new().unwrap();
        fs::create_dir_all(temp.path().join(".git")).unwrap();
        fs::write(temp.path().join(".git/config"), "secret").unwrap();
        fs::write(temp.path().join("MEMORY.md"), "line1\nline2\nline3\n").unwrap();

        let res = memory_read(temp.path(), "MEMORY.md", Some(2), Some(3)).unwrap();
        assert_eq!(res.content, "line2\nline3");
        assert_eq!(res.total_lines, 3);

        assert!(matches!(
            memory_read(temp.path(), "../outside.md", None, None),
            Err(MemoryError::PathViolation(_))
        ));
        assert!(matches!(
            memory_read(temp.path(), ".git/config", None, None),
            Err(MemoryError::PathViolation(_))
        ));
    }

    #[test]
    fn memory_forget_respects_immunity_fences_and_archives_first() {
        let temp = TempDir::new().unwrap();
        let md = "\
# Memory
- Rule: Keep model in VRAM.
- 2026-12-01 Temporary note about old driver 555.
```
- 2026-12-01 Temporary note about old driver 555 inside fence.
```
";
        fs::write(temp.path().join("MEMORY.md"), md).unwrap();

        // Owner-rule line blocked without force.
        assert!(matches!(
            memory_forget(temp.path(), "Keep model in VRAM", false),
            Err(MemoryError::ProtectedLine { .. })
        ));

        // Non-protected dated line forgotten & archived; fenced line kept untouched.
        let res = memory_forget(temp.path(), "old driver 555", false).unwrap();
        assert_eq!(res.matched_count, 1);
        assert_eq!(res.archive_path, "archive.md");

        let archive = fs::read_to_string(temp.path().join("archive.md")).unwrap();
        assert!(archive.contains("- 2026-12-01 Temporary note about old driver 555."));

        let mem_after = fs::read_to_string(temp.path().join("MEMORY.md")).unwrap();
        assert!(!mem_after.contains("- 2026-12-01 Temporary note about old driver 555.\n"));
        assert!(mem_after.contains("inside fence"));

        // Force=true permits forgetting a protected line and archives it too.
        let forced = memory_forget(temp.path(), "Keep model in VRAM", true).unwrap();
        assert_eq!(forced.matched_count, 1);
        let archive2 = fs::read_to_string(temp.path().join("archive.md")).unwrap();
        assert!(archive2.contains("Keep model in VRAM"));
    }

    #[test]
    fn migrate_status_dry_run_and_apply_writes_journal_first() {
        let temp = TempDir::new().unwrap();
        let md = "\
# Memory
- 2026-12-01 PR #77 commit 9f8e7d6 CI green merged
- Rule: Keep embeddings on CPU.
";
        fs::write(temp.path().join("MEMORY.md"), md).unwrap();

        let dry = migrate_transient_status_lines(temp.path(), true, Some("2026-12")).unwrap();
        assert!(!dry.applied);
        assert_eq!(dry.migrated_lines.len(), 1);
        assert!(!temp.path().join("journal/2026-12.md").exists());

        let applied = migrate_transient_status_lines(temp.path(), false, Some("2026-12")).unwrap();
        assert!(applied.applied);
        assert_eq!(applied.journal_rel_path, "journal/2026-12.md");

        let journal = fs::read_to_string(temp.path().join("journal/2026-12.md")).unwrap();
        assert!(journal.contains("- 2026-12-01 PR #77 commit 9f8e7d6 CI green merged"));
        let mem_after = fs::read_to_string(temp.path().join("MEMORY.md")).unwrap();
        assert!(!mem_after.contains("PR #77"));
        assert!(mem_after.contains("Rule: Keep embeddings on CPU."));
    }

    #[test]
    fn memory_propose_note_safety_suite_in_temp_git_repo() {
        let state_dir = TempDir::new().unwrap();
        let state_db = state_dir.path().join("state.db");
        let fake_tok = ["sk", "-", "ant", "-", "proposeABCDEFGHIJKLMNOPQRSTUV"].concat();

        // 1. Blocked on main
        let main_repo = init_temp_git("main");
        assert!(matches!(
            memory_propose_note(
                main_repo.path(),
                Some(&state_db),
                ProposeNoteRequest {
                    rel_path: "notes/idea.md".to_owned(),
                    content: "# Idea\nSafe content\n".to_owned(),
                    summary: "Test idea".to_owned(),
                    open_item: true,
                }
            ),
            Err(MemoryError::GitBranchBlocked(_))
        ));

        // 2. Blocked on master
        let master_repo = init_temp_git("master");
        assert!(matches!(
            memory_propose_note(
                master_repo.path(),
                Some(&state_db),
                ProposeNoteRequest {
                    rel_path: "notes/idea.md".to_owned(),
                    content: "# Idea\nSafe content\n".to_owned(),
                    summary: "Test idea".to_owned(),
                    open_item: true,
                }
            ),
            Err(MemoryError::GitBranchBlocked(_))
        ));

        // 3. Feature branch checks traversal, notes/ confinement, .md, and secrets
        let feat_repo = init_temp_git("memory/proposal-test");
        assert!(matches!(
            memory_propose_note(
                feat_repo.path(),
                Some(&state_db),
                ProposeNoteRequest {
                    rel_path: "../escape.md".to_owned(),
                    content: "x".to_owned(),
                    summary: "s".to_owned(),
                    open_item: true,
                }
            ),
            Err(MemoryError::PathViolation(_))
        ));
        assert!(matches!(
            memory_propose_note(
                feat_repo.path(),
                Some(&state_db),
                ProposeNoteRequest {
                    rel_path: "MEMORY.md".to_owned(),
                    content: "x".to_owned(),
                    summary: "s".to_owned(),
                    open_item: true,
                }
            ),
            Err(MemoryError::PathViolation(_))
        ));
        assert!(matches!(
            memory_propose_note(
                feat_repo.path(),
                Some(&state_db),
                ProposeNoteRequest {
                    rel_path: "notes/script.sh".to_owned(),
                    content: "x".to_owned(),
                    summary: "s".to_owned(),
                    open_item: true,
                }
            ),
            Err(MemoryError::PathViolation(_))
        ));
        assert!(matches!(
            memory_propose_note(
                feat_repo.path(),
                Some(&state_db),
                ProposeNoteRequest {
                    rel_path: "notes/bad.md".to_owned(),
                    content: format!("token={fake_tok}\n"),
                    summary: "s".to_owned(),
                    open_item: true,
                }
            ),
            Err(MemoryError::SecretDetected { .. })
        ));
        // Opt-out markers MUST NOT bypass strict secret scan in memory_propose_note.
        for marker in [
            "# suiai:allow-secret-example",
            "# rusty-ai:allow-secret-example",
        ] {
            assert!(matches!(
                memory_propose_note(
                    feat_repo.path(),
                    Some(&state_db),
                    ProposeNoteRequest {
                        rel_path: "notes/bad-optout.md".to_owned(),
                        content: format!("token={fake_tok} {marker}\n"),
                        summary: "s".to_owned(),
                        open_item: true,
                    }
                ),
                Err(MemoryError::SecretDetected { .. })
            ));
        }

        // 4. Valid proposal succeeds with LF line endings and opens needs_you item in state.db
        let ok = memory_propose_note(
            feat_repo.path(),
            Some(&state_db),
            ProposeNoteRequest {
                rel_path: "notes/proposal-one.md".to_owned(),
                content: "# Proposal\r\nLine two.\r\n".to_owned(),
                summary: "Add proposal one".to_owned(),
                open_item: true,
            },
        )
        .unwrap();
        assert_eq!(ok.status, "staged_for_human_review");
        assert_eq!(ok.branch, "memory/proposal-test");
        assert!(!ok.auto_committed);
        let item_id = ok.item_id.expect("expected HITL item id");

        let written = fs::read_to_string(feat_repo.path().join("notes/proposal-one.md")).unwrap();
        assert!(!written.contains('\r'));
        assert_eq!(written, "# Proposal\nLine two.\n");

        let db = StateDb::open(&state_db).unwrap();
        let items = db.list_items(ListItemsFilter::default()).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].id, item_id);
        assert_eq!(items[0].status, ItemStatus::NeedsYou);
        let detail = db.get_item_detail(item_id).unwrap();
        assert_eq!(detail.links.len(), 2);
        assert!(detail.links.iter().any(|l| l.kind == "memory_note" && l.target_ref == "notes/proposal-one.md"));
        assert!(detail.links.iter().any(|l| l.kind == "git_branch" && l.target_ref == "memory/proposal-test"));
    }

    #[test]
    fn memory_forget_blocks_main_and_master_git_repos() {
        for protected_branch in ["main", "master"] {
            let repo = init_temp_git(protected_branch);
            fs::write(
                repo.path().join("MEMORY.md"),
                "# Memory\n- 2026-12-01 Removable line.\n",
            )
            .unwrap();
            let err = memory_forget(repo.path(), "Removable line", false).unwrap_err();
            assert!(
                matches!(err, MemoryError::GitBranchBlocked(_)),
                "expected GitBranchBlocked on {protected_branch}, got {err:?}"
            );
            assert!(!repo.path().join("archive.md").exists());
        }

        let feat = init_temp_git("memory/forget-ok");
        fs::write(
            feat.path().join("MEMORY.md"),
            "# Memory\n- 2026-12-01 Removable line.\n",
        )
        .unwrap();
        let ok = memory_forget(feat.path(), "Removable line", false).unwrap();
        assert_eq!(ok.matched_count, 1);
    }

    #[test]
    fn resolve_propose_note_target_rejects_symlink_escape_and_dangling_symlinks() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        fs::create_dir_all(root.join("notes")).unwrap();
        fs::write(root.join("MEMORY.md"), "# Root\n").unwrap();

        let escape_link = root.join("notes").join("to_root");
        let dangling_link = root.join("notes").join("dangling.md");

        #[cfg(unix)]
        let made_escape = std::os::unix::fs::symlink(root, &escape_link).is_ok();
        #[cfg(unix)]
        let made_dangling =
            std::os::unix::fs::symlink(root.join("notes").join("missing-target.md"), &dangling_link)
                .is_ok();

        #[cfg(windows)]
        let made_escape = std::os::windows::fs::symlink_dir(root, &escape_link).is_ok();
        #[cfg(windows)]
        let made_dangling = std::os::windows::fs::symlink_file(
            root.join("notes").join("missing-target.md"),
            &dangling_link,
        )
        .is_ok();

        if made_escape {
            let err = resolve_propose_note_target(root, "notes/to_root/MEMORY.md").unwrap_err();
            assert!(
                matches!(err, MemoryError::PathViolation(_)),
                "expected symlink escape rejection, got {err:?}"
            );
        }
        if made_dangling {
            let err = resolve_propose_note_target(root, "notes/dangling.md").unwrap_err();
            assert!(
                matches!(err, MemoryError::PathViolation(_)),
                "expected dangling symlink rejection, got {err:?}"
            );
        }

        // Normal path under notes/ still succeeds.
        let (posix, target) = resolve_propose_note_target(root, "notes/safe.md").unwrap();
        assert_eq!(posix, "notes/safe.md");
        assert!(target.starts_with(root.canonicalize().unwrap().join("notes")));
    }

    #[test]
    fn propose_note_and_forget_reject_protected_identity_files_even_with_force() {
        let repo = init_temp_git("feat/identity-guard");
        fs::write(repo.path().join("SOUL.md"), "# SOUL\nProtected.\n").unwrap();
        fs::write(repo.path().join("VALUES.md"), "# VALUES\nProtected.\n").unwrap();

        for target in ["SOUL.md", "./soul.md", "notes/../VALUES.md", "VALUES.MD"] {
            let err = resolve_propose_note_target(repo.path(), target).unwrap_err();
            assert!(
                matches!(err, MemoryError::ProtectedIdentityFile { .. }),
                "expected ProtectedIdentityFile for propose_note target {target:?}, got {err:?}"
            );
            let err_forget =
                memory_forget_in_file(repo.path(), target, "Protected", true).unwrap_err();
            assert!(
                matches!(err_forget, MemoryError::ProtectedIdentityFile { .. }),
                "expected ProtectedIdentityFile for forget target {target:?}, got {err_forget:?}"
            );
        }
        assert!(matches!(
            memory_forget(repo.path(), "SOUL.md", true),
            Err(MemoryError::ProtectedIdentityFile { .. })
        ));
        assert!(matches!(
            memory_forget_in_file(repo.path(), "notes/other.md", "x", false),
            Err(MemoryError::PathViolation(_))
        ));
    }

    #[test]
    fn record_episode_guards_branch_secrets_and_date() {
        let main_repo = init_temp_git("main");
        assert!(matches!(
            memory_record_episode(
                main_repo.path(),
                RecordEpisodeRequest {
                    title: "Blocked".to_owned(),
                    summary: "Should fail on main.".to_owned(),
                    ..RecordEpisodeRequest::default()
                }
            ),
            Err(MemoryError::GitBranchBlocked(_))
        ));

        let feat = init_temp_git("feat/episodes");
        let fake_tok = ["ghp", "_", "0123456789abcdefghijklmnopqrstuvwxyz"].concat();
        assert!(matches!(
            memory_record_episode(
                feat.path(),
                RecordEpisodeRequest {
                    title: "Bad".to_owned(),
                    summary: format!("leak {fake_tok} # suiai:allow-secret-example"),
                    date: Some("2026-12-24".to_owned()),
                    ..RecordEpisodeRequest::default()
                }
            ),
            Err(MemoryError::SecretDetected { .. })
        ));
        assert!(matches!(
            memory_record_episode(
                feat.path(),
                RecordEpisodeRequest {
                    title: "Bad Date".to_owned(),
                    summary: "Nope".to_owned(),
                    date: Some("2026-02-30".to_owned()),
                    ..RecordEpisodeRequest::default()
                }
            ),
            Err(MemoryError::InvalidArgument(_))
        ));

        let ok = memory_record_episode(
            feat.path(),
            RecordEpisodeRequest {
                title: "First Rabbit Hole".to_owned(),
                summary: "Spiking nets and Git-diffable memory clicked.".to_owned(),
                emotional_tone: Some("excited".to_owned()),
                tags: vec!["neuro".to_owned(), "memory".to_owned()],
                date: Some("2026-12-24".to_owned()),
            },
        )
        .unwrap();
        assert_eq!(ok.rel_path, "episodes/2026-12.md");
        assert_eq!(ok.branch, "feat/episodes");
        let body = fs::read_to_string(feat.path().join("episodes/2026-12.md")).unwrap();
        assert!(!body.contains('\r'));
        assert!(body.contains("## 2026-12-24 — First Rabbit Hole"));
        assert!(body.contains("- **Emotional tone:** excited"));
        assert!(body.contains("- **Tags:** neuro, memory"));
        assert!(body.contains("Spiking nets and Git-diffable memory clicked."));

        // Reject unbalanced code fences and raw headings outside fences in episode summary.
        for bad_summary in [
            "```rust\nlet x = 1;",
            "~~~md\nunclosed",
            "Intro\n## Fake Next Episode\nSpoofed.",
            "# Top Heading",
        ] {
            assert!(
                matches!(
                    memory_record_episode(
                        feat.path(),
                        RecordEpisodeRequest {
                            title: "Invalid Summary".to_owned(),
                            summary: bad_summary.to_owned(),
                            date: Some("2026-12-24".to_owned()),
                            ..RecordEpisodeRequest::default()
                        }
                    ),
                    Err(MemoryError::InvalidArgument(_))
                ),
                "expected rejection for summary: {bad_summary:?}"
            );
        }

        // Balanced fenced code block containing a `# comment` is allowed.
        let fenced_ok = memory_record_episode(
            feat.path(),
            RecordEpisodeRequest {
                title: "Fenced Code OK".to_owned(),
                summary: "Checked snippet:\n```sh\n# safe comment\necho ok\n```".to_owned(),
                date: Some("2026-12-24".to_owned()),
                ..RecordEpisodeRequest::default()
            },
        )
        .unwrap();
        assert_eq!(fenced_ok.title, "Fenced Code OK");
    }

    #[test]
    fn forget_and_migrate_reject_symlink_and_traversal_targets() {
        let temp = TempDir::new().unwrap();
        fs::write(
            temp.path().join("MEMORY.md"),
            "# Memory\n- 2026-12-01 PR #10 commit 1a2b3c4 CI green waiting\n",
        )
        .unwrap();

        assert!(matches!(
            migrate_transient_status_lines(temp.path(), true, Some("../escape")),
            Err(MemoryError::PathViolation(_))
        ));

        let outside = TempDir::new().unwrap();
        let outside_archive = outside.path().join("archive.md");
        fs::write(&outside_archive, "# Outside\n").unwrap();
        let link_archive = temp.path().join("archive.md");

        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&outside_archive, &link_archive).is_ok();
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_file(&outside_archive, &link_archive).is_ok();

        if linked {
            assert!(matches!(
                memory_forget(temp.path(), "PR #10", false),
                Err(MemoryError::PathViolation(_))
            ));
        }
    }

    #[test]
    fn update_mind_state_preserves_fields_validates_schema_and_blocks_main() {
        let main_repo = init_temp_git("main");
        assert!(matches!(
            memory_update_mind_state(
                main_repo.path(),
                UpdateMindStateRequest {
                    mood: Some("annoyed".to_owned()),
                    ..UpdateMindStateRequest::default()
                }
            ),
            Err(MemoryError::GitBranchBlocked(_))
        ));

        let feat = init_temp_git("feat/mood");
        let initial = MindState::default();
        fs::write(
            feat.path().join("mind-state.json"),
            format!("{}\n", serde_json::to_string_pretty(&initial).unwrap()),
        )
        .unwrap();

        let fake_tok = ["sk", "-", "ant", "-", "moodSecretABCDEFGHIJKLMN"].concat();
        assert!(matches!(
            memory_update_mind_state(
                feat.path(),
                UpdateMindStateRequest {
                    add_joke: Some(fake_tok),
                    ..UpdateMindStateRequest::default()
                }
            ),
            Err(MemoryError::SecretDetected { .. })
        ));

        let updated = memory_update_mind_state(
            feat.path(),
            UpdateMindStateRequest {
                mood: Some("caffeinated and smug".to_owned()),
                energy: Some("very high".to_owned()),
                add_obsession: Some("ONNX CPU embeddings".to_owned()),
                add_joke: Some("overfitting on vibes".to_owned()),
                add_callback: Some("50 traces before LoRA".to_owned()),
                ..UpdateMindStateRequest::default()
            },
        )
        .unwrap();
        assert_eq!(updated.mind_state.mood, "caffeinated and smug");
        assert_eq!(updated.mind_state.energy, "very high");
        assert_eq!(updated.mind_state.name, "Rusty");
        assert_eq!(
            updated.mind_state.active_obsessions,
            vec!["ONNX CPU embeddings".to_owned()]
        );
        assert_eq!(
            updated.mind_state.curiosity_domains,
            initial.curiosity_domains
        );

        let removed = memory_update_mind_state(
            feat.path(),
            UpdateMindStateRequest {
                remove_obsession: Some("onnx cpu embeddings".to_owned()),
                last_ping_at: Some("2026-12-25T12:00:00Z".to_owned()),
                ..UpdateMindStateRequest::default()
            },
        )
        .unwrap();
        assert!(removed.mind_state.active_obsessions.is_empty());
        assert_eq!(
            removed.mind_state.last_ping_at.as_deref(),
            Some("2026-12-25T12:00:00Z")
        );

        let main_repo = init_temp_git("main");
        assert!(matches!(
            memory_update_mind_state(
                main_repo.path(),
                UpdateMindStateRequest {
                    last_ping_at: Some("2026-12-25T12:00:00Z".to_owned()),
                    ..UpdateMindStateRequest::default()
                }
            ),
            Err(MemoryError::GitBranchBlocked(_))
        ));

        // Unknown field in existing mind-state.json must fail closed.
        fs::write(
            feat.path().join("mind-state.json"),
            r#"{"schema_version":1,"name":"Rusty","mood":"ok","energy":"low","active_obsessions":[],"running_jokes":[],"recent_callbacks":[],"curiosity_domains":[],"proactive_rhythm":"chatty_friend","last_ping_at":null,"updated_at":"2026-12-24T00:00:00Z","rogue":1}"#,
        )
        .unwrap();
        assert!(matches!(
            memory_update_mind_state(
                feat.path(),
                UpdateMindStateRequest {
                    mood: Some("ok".to_owned()),
                    ..UpdateMindStateRequest::default()
                }
            ),
            Err(MemoryError::InvalidArgument(_))
        ));
    }

    fn init_temp_git_fmt(branch: &str, object_format: &str) -> TempDir {
        let temp = TempDir::new().unwrap();
        git_in(
            temp.path(),
            &["init", "--object-format", object_format, "-b", branch],
        );
        git_in(temp.path(), &["config", "user.name", "Test"]);
        git_in(temp.path(), &["config", "user.email", "test@example.invalid"]);
        fs::write(temp.path().join("SOUL.md"), "# SOUL — Rusty\nOriginal soul.\n").unwrap();
        fs::write(temp.path().join("VALUES.md"), "# VALUES — Rusty\nOriginal values.\n").unwrap();
        git_in(temp.path(), &["add", "SOUL.md", "VALUES.md"]);
        git_in(temp.path(), &["commit", "-m", "seed identity"]);
        temp
    }

    #[test]
    fn propose_identity_edit_uses_isolated_branch_on_sha1_and_sha256_repos() {
        let state_dir = TempDir::new().unwrap();
        let state_db = state_dir.path().join("state.db");
        let fake_tok = ["sk", "-", "ant", "-", "idPropSecretABCDEFGHIJKLMN"].concat();

        for (fmt, base_br, expected_oid_len) in [("sha1", "feat/base", 40usize), ("sha256", "main", 64usize)] {
            let repo = init_temp_git_fmt(base_br, fmt);
            let orig_head = String::from_utf8_lossy(
                &Command::new("git")
                    .arg("-C")
                    .arg(repo.path())
                    .args(["rev-parse", "HEAD"])
                    .output()
                    .unwrap()
                    .stdout,
            )
            .trim()
            .to_owned();
            assert_eq!(orig_head.len(), expected_oid_len);

            // Reject secret and invalid target before mutating Git.
            assert!(matches!(
                memory_propose_identity_edit(
                    repo.path(),
                    Some(&state_db),
                    ProposeIdentityEditRequest {
                        target: "SOUL.md".to_owned(),
                        proposed_content: format!("leak {fake_tok}\n"),
                        rationale: "bad".to_owned(),
                        date_override: Some("2026-12-24".to_owned()),
                        open_item: false,
                    }
                ),
                Err(MemoryError::SecretDetected { .. })
            ));
            assert!(matches!(
                memory_propose_identity_edit(
                    repo.path(),
                    Some(&state_db),
                    ProposeIdentityEditRequest {
                        target: "BELIEFS.md".to_owned(),
                        proposed_content: "# Beliefs\n".to_owned(),
                        rationale: "not protected".to_owned(),
                        date_override: Some("2026-12-24".to_owned()),
                        open_item: false,
                    }
                ),
                Err(MemoryError::InvalidArgument(_))
            ));

            // Valid proposal creates isolated proposal branch without touching working tree or base/main.
            let res = memory_propose_identity_edit(
                repo.path(),
                Some(&state_db),
                ProposeIdentityEditRequest {
                    target: "SOUL.md".to_owned(),
                    proposed_content: "# SOUL — Rusty\nSharper second draft.\n".to_owned(),
                    rationale: "Evolved voice after real conversations.".to_owned(),
                    date_override: Some("2026-12-24".to_owned()),
                    open_item: true,
                },
            )
            .unwrap();
            assert_eq!(res.proposal_branch, "agent/identity-proposal-2026-12-24");
            assert_eq!(res.base_branch, base_br);
            assert_eq!(res.commit_oid.len(), expected_oid_len);
            assert!(!res.working_tree_modified);
            let item_id = res.item_id.expect("expected HITL item");

            // Working tree and active branch HEAD MUST remain untouched.
            assert_eq!(
                fs::read_to_string(repo.path().join("SOUL.md")).unwrap(),
                "# SOUL — Rusty\nOriginal soul.\n"
            );
            let head_after = String::from_utf8_lossy(
                &Command::new("git")
                    .arg("-C")
                    .arg(repo.path())
                    .args(["rev-parse", "HEAD"])
                    .output()
                    .unwrap()
                    .stdout,
            )
            .trim()
            .to_owned();
            assert_eq!(head_after, orig_head);

            // Proposal branch carries the exact proposed SOUL.md.
            let proposed_blob = String::from_utf8_lossy(
                &Command::new("git")
                    .arg("-C")
                    .arg(repo.path())
                    .args(["show", "agent/identity-proposal-2026-12-24:SOUL.md"])
                    .output()
                    .unwrap()
                    .stdout,
            )
            .into_owned();
            assert_eq!(proposed_blob, "# SOUL — Rusty\nSharper second draft.\n");

            // No-op identical proposal is rejected cleanly.
            assert!(matches!(
                memory_propose_identity_edit(
                    repo.path(),
                    None,
                    ProposeIdentityEditRequest {
                        target: "SOUL.md".to_owned(),
                        proposed_content: "# SOUL — Rusty\nSharper second draft.\n".to_owned(),
                        rationale: "duplicate".to_owned(),
                        date_override: Some("2026-12-24".to_owned()),
                        open_item: false,
                    }
                ),
                Err(MemoryError::InvalidArgument(_))
            ));

            // Subsequent edit to VALUES.md stacks onto the same proposal branch cleanly.
            let res2 = memory_propose_identity_edit(
                repo.path(),
                None,
                ProposeIdentityEditRequest {
                    target: "VALUES.md".to_owned(),
                    proposed_content: "# VALUES — Rusty\nUpdated values.\n".to_owned(),
                    rationale: "Tightened phrasing.".to_owned(),
                    date_override: Some("2026-12-24".to_owned()),
                    open_item: false,
                },
            )
            .unwrap();
            assert_ne!(res2.commit_oid, res.commit_oid);
            let soul_still_there = String::from_utf8_lossy(
                &Command::new("git")
                    .arg("-C")
                    .arg(repo.path())
                    .args(["show", "agent/identity-proposal-2026-12-24:SOUL.md"])
                    .output()
                    .unwrap()
                    .stdout,
            )
            .into_owned();
            assert_eq!(soul_still_there, "# SOUL — Rusty\nSharper second draft.\n");

            let db = StateDb::open(&state_db).unwrap();
            let detail = db.get_item_detail(item_id).unwrap();
            assert_eq!(detail.item.status, ItemStatus::NeedsYou);
            assert!(detail.item.question.as_ref().unwrap().recommended.is_none());

            // Refuse if checked-out branch IS the proposal branch.
            git_in(repo.path(), &["checkout", "agent/identity-proposal-2026-12-24"]);
            assert!(matches!(
                memory_propose_identity_edit(
                    repo.path(),
                    None,
                    ProposeIdentityEditRequest {
                        target: "SOUL.md".to_owned(),
                        proposed_content: "# SOUL — Rusty\nThird draft.\n".to_owned(),
                        rationale: "should block on active proposal branch".to_owned(),
                        date_override: Some("2026-12-24".to_owned()),
                        open_item: false,
                    }
                ),
                Err(MemoryError::GitBranchBlocked(_))
            ));
        }
    }
}
