use crate::error::MemoryError;
use crate::markdown::{
    current_utc_year_month, extract_transient_status_lines, protection_reason, sha256_hex,
    to_posix_rel, FenceState,
};
use rusty_ai_core::secrets::scan_text_strict;
use rusty_ai_db::{
    AddItemRequest, ItemQuestion, ItemStatus, LinkItemRequest, SetItemRequest, StateDb,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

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
    let clean = validate_relative_components(rel_path)?;
    let posix = to_posix_rel(&clean);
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
pub fn memory_forget(
    memory_dir: &Path,
    fact_substring: &str,
    force: bool,
) -> Result<ForgetResult, MemoryError> {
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

    let memory_path = memory_dir.join("MEMORY.md");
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
    let archive_path = memory_dir.join("archive.md");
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
    let memory_path = memory_dir.join("MEMORY.md");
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
    let journal_path = memory_dir.join("journal").join(format!("{ym}.md"));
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
}
