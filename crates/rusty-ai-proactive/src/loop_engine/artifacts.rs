use crate::error::ProactiveError;
use crate::loop_engine::state::ArtifactPointer;
use rusty_ai_core::budget::estimate_tokens_fallback;
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_core::text::floor_char_boundary;
use rusty_ai_db::{InsertLoopArtifactRequest, StateDb};
use rusty_ai_memory::sha256_hex;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use uuid::Uuid;

pub const SPILLOVER_TOKEN_THRESHOLD: usize = 1_500;
pub const SPILLOVER_BYTE_THRESHOLD: usize = 4_500;
pub const MAX_PREVIEW_TOKENS: usize = 350;
pub const MAX_PREVIEW_BYTES: usize = MAX_PREVIEW_TOKENS * 3;
pub const MAX_SLICE_LINES: usize = 100;
pub const MAX_SLICE_TOKENS: usize = 1_200;
pub const MAX_SLICE_BYTES: usize = MAX_SLICE_TOKENS * 3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpilloverResult {
    /// Text safe to place in a prompt (bounded `<= 350` tokens when spilled).
    pub prompt_text: String,
    pub spilled: bool,
    pub pointer: Option<ArtifactPointer>,
    pub redacted_secret_count: usize,
    pub original_bytes: usize,
    pub truncated_bytes: usize,
}

fn validate_run_id_segment(run_id: &str) -> Result<&str, ProactiveError> {
    let trimmed = run_id.trim();
    if trimmed.is_empty()
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(ProactiveError::Execution(format!(
            "invalid run_id for artifact storage: '{run_id}'"
        )));
    }
    Ok(trimmed)
}

fn validate_relative_artifact_path(rel_path: &str) -> Result<PathBuf, ProactiveError> {
    let trimmed = rel_path.trim();
    if trimmed.is_empty() || trimmed.contains('\0') || trimmed.contains('\\') {
        return Err(ProactiveError::Execution(format!(
            "invalid artifact relative path: '{rel_path}'"
        )));
    }
    let path = Path::new(trimmed);
    if path.is_absolute() {
        return Err(ProactiveError::Execution(format!(
            "artifact path must be relative: '{rel_path}'"
        )));
    }
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            _ => {
                return Err(ProactiveError::Execution(format!(
                    "artifact path contains forbidden traversal or prefix: '{rel_path}'"
                )));
            }
        }
    }
    Ok(clean)
}

fn write_file_atomic_0600(target: &Path, content: &[u8]) -> Result<(), ProactiveError> {
    let parent = target.parent().ok_or_else(|| {
        ProactiveError::Execution(format!(
            "artifact target has no parent: {}",
            target.display()
        ))
    })?;
    fs::create_dir_all(parent)?;
    let tmp_path = parent.join(format!(".tmp-{}", Uuid::new_v4()));
    {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)?;
        file.write_all(content)?;
        file.sync_all()?;
        set_private_mode(&file)?;
    }
    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(ProactiveError::Io(err));
    }
    Ok(())
}

#[cfg(unix)]
fn set_private_mode(file: &std::fs::File) -> Result<(), ProactiveError> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = file.metadata()?.permissions();
    perms.set_mode(0o600);
    file.set_permissions(perms)?;
    Ok(())
}

#[cfg(not(unix))]
fn set_private_mode(_file: &std::fs::File) -> Result<(), ProactiveError> {
    Ok(())
}

fn build_bounded_preview(
    artifact_id: &str,
    total_bytes: usize,
    total_lines: usize,
    redacted_secret_count: usize,
    redacted_text: &str,
) -> String {
    let header = format!(
        "[artifact {artifact_id} | {total_lines} lines | {total_bytes} bytes | redacted={redacted_secret_count}]\n"
    );
    let footer = "\n[...spilled; call read_artifact_slice to inspect specific lines]";
    let overhead = header.len() + footer.len();
    let body_cap = MAX_PREVIEW_BYTES.saturating_sub(overhead);
    let head_cap = body_cap / 2;
    let tail_cap = body_cap.saturating_sub(head_cap).saturating_sub(6);

    let head_end = floor_char_boundary(redacted_text, head_cap);
    let head = &redacted_text[..head_end];

    let tail_start_raw = redacted_text.len().saturating_sub(tail_cap);
    let mut tail_start = tail_start_raw;
    while tail_start < redacted_text.len() && !redacted_text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let tail = if tail_start > head_end {
        &redacted_text[tail_start..]
    } else {
        ""
    };

    let mut preview = if tail.is_empty() {
        format!("{header}{head}{footer}")
    } else {
        format!("{header}{head}\n...\n{tail}{footer}")
    };

    // Final hard safety cap guaranteeing `estimate_tokens_fallback(&preview) <= 350`.
    if preview.len() > MAX_PREVIEW_BYTES {
        let cut = floor_char_boundary(&preview, MAX_PREVIEW_BYTES);
        preview.truncate(cut);
    }
    preview
}

fn make_summary_1line(kind: &str, total_lines: usize, total_bytes: usize, text: &str) -> String {
    let first_line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("(empty)");
    let raw = format!("{kind} ({total_lines}L, {total_bytes}B): {first_line}");
    let cut = floor_char_boundary(&raw, 196);
    raw[..cut].to_owned()
}

/// Always redacts secrets on the FULL raw output BEFORE any truncation or spillover.
/// If redacted output exceeds `1,500` tokens (or `4,500` bytes), writes it atomically
/// to `<artifacts_root>/<run_id>/step-<k>-<sha8>.txt` (`0600` on Unix), records it in
/// `loop_artifacts`, and returns a bounded `<=350`-token preview + `ArtifactPointer`.
pub fn spill_if_needed(
    db: &mut StateDb,
    artifacts_root: &Path,
    run_id: &str,
    step_index: u32,
    kind: &str,
    raw_output: &str,
) -> Result<SpilloverResult, ProactiveError> {
    let safe_run_id = validate_run_id_segment(run_id)?;
    let original_bytes = raw_output.len();
    let redaction = redact_secret_like(raw_output);
    let redacted_text = redaction.redacted_text;
    let redacted_secret_count = redaction.redaction_count;

    let est_tokens = estimate_tokens_fallback(&redacted_text);
    if est_tokens <= SPILLOVER_TOKEN_THRESHOLD && redacted_text.len() <= SPILLOVER_BYTE_THRESHOLD {
        return Ok(SpilloverResult {
            prompt_text: redacted_text,
            spilled: false,
            pointer: None,
            redacted_secret_count,
            original_bytes,
            truncated_bytes: 0,
        });
    }

    let sha256 = sha256_hex(redacted_text.as_bytes());
    let sha8 = &sha256[..8];
    let total_bytes = redacted_text.len();
    let total_lines = redacted_text.lines().count();
    let artifact_id = format!("art_{step_index:02}_{sha8}");
    let rel_path = format!("{safe_run_id}/step-{step_index:02}-{sha8}.txt");

    fs::create_dir_all(artifacts_root)?;
    let canon_root = artifacts_root.canonicalize()?;
    let target_dir = canon_root.join(safe_run_id);
    fs::create_dir_all(&target_dir)?;
    let canon_target_dir = target_dir.canonicalize()?;
    if !canon_target_dir.starts_with(&canon_root) {
        return Err(ProactiveError::Execution(format!(
            "artifact directory escapes root: {}",
            target_dir.display()
        )));
    }
    let full_path = canon_target_dir.join(format!("step-{step_index:02}-{sha8}.txt"));
    write_file_atomic_0600(&full_path, redacted_text.as_bytes())?;

    let summary_1line = make_summary_1line(kind, total_lines, total_bytes, &redacted_text);
    db.insert_loop_artifact(InsertLoopArtifactRequest {
        artifact_id: artifact_id.clone(),
        run_id: safe_run_id.to_owned(),
        step_index: step_index as i64,
        kind: kind.to_owned(),
        rel_path: rel_path.clone(),
        sha256: sha256.clone(),
        total_bytes: total_bytes as i64,
        total_lines: total_lines as i64,
        summary_1line: summary_1line.clone(),
        created_at_ms: None,
    })?;

    let preview = build_bounded_preview(
        &artifact_id,
        total_bytes,
        total_lines,
        redacted_secret_count,
        &redacted_text,
    );
    let truncated_bytes = total_bytes.saturating_sub(preview.len());

    Ok(SpilloverResult {
        prompt_text: preview,
        spilled: true,
        pointer: Some(ArtifactPointer {
            artifact_id,
            step_index,
            kind: kind.to_owned(),
            rel_path,
            sha256_8: sha8.to_owned(),
            total_bytes,
            total_lines,
            summary_1line,
        }),
        redacted_secret_count,
        original_bytes,
        truncated_bytes,
    })
}

/// Strictly confined line-slice reader over DB-registered artifacts.
///
/// Rejects unknown `artifact_id`, cross-run access, `..` traversal, absolute paths,
/// and symlink escapes outside `artifacts_root`. Caps output at 100 lines / 1,200 tokens.
pub fn read_artifact_slice(
    db: &StateDb,
    artifacts_root: &Path,
    run_id: &str,
    artifact_id: &str,
    start_line: usize,
    end_line: usize,
) -> Result<String, ProactiveError> {
    if artifact_id.contains("..") || artifact_id.contains('/') || artifact_id.contains('\\') {
        return Err(ProactiveError::Execution(format!(
            "invalid artifact_id '{artifact_id}'"
        )));
    }
    let record = db.get_loop_artifact(artifact_id)?;
    if record.run_id != run_id {
        return Err(ProactiveError::Execution(format!(
            "artifact '{artifact_id}' does not belong to run '{run_id}'"
        )));
    }

    let safe_rel = validate_relative_artifact_path(&record.rel_path)?;
    let canon_root = artifacts_root.canonicalize()?;
    let candidate = canon_root.join(&safe_rel);
    let canon_file = candidate.canonicalize().map_err(|_| {
        ProactiveError::Execution(format!("artifact file unavailable for '{artifact_id}'"))
    })?;
    if !canon_file.starts_with(&canon_root) {
        return Err(ProactiveError::Execution(format!(
            "artifact '{artifact_id}' escapes artifacts_root"
        )));
    }
    if !canon_file.is_file() {
        return Err(ProactiveError::Execution(format!(
            "artifact '{artifact_id}' is not a regular file"
        )));
    }

    let content = fs::read_to_string(&canon_file)?;
    let start = start_line.max(1);
    let max_end = start.saturating_add(MAX_SLICE_LINES.saturating_sub(1));
    let end = end_line.max(start).min(max_end);

    let mut slice_lines = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let line_no = idx + 1;
        if line_no < start {
            continue;
        }
        if line_no > end {
            break;
        }
        slice_lines.push(format!("L{line_no}: {line}"));
    }
    let mut joined = slice_lines.join("\n");
    if joined.len() > MAX_SLICE_BYTES {
        let cut = floor_char_boundary(&joined, MAX_SLICE_BYTES);
        joined.truncate(cut);
    }
    Ok(joined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusty_ai_db::loops::{CreateLoopRunRequest, LoopMode};
    use tempfile::TempDir;

    fn create_test_run(db: &mut StateDb, run_id: &str) {
        db.create_loop_run(CreateLoopRunRequest {
            run_id: run_id.to_owned(),
            session_id: None,
            mode: LoopMode::Task,
            status: None,
            max_steps: 4,
            active_step_token_cap: 16_384,
            static_prefix_sha256: "a".repeat(64),
            working_memory_json: "{}".to_owned(),
            created_at_ms: Some(1_000),
        })
        .unwrap();
    }

    #[test]
    fn spillover_redacts_secret_straddling_boundary_and_caps_preview_at_350_tokens() {
        let temp = TempDir::new().unwrap();
        let artifacts_root = temp.path().join("artifacts");
        let mut db = StateDb::open_in_memory().unwrap();
        create_test_run(&mut db, "run-spill-1");

        // Build 128 KiB output with a fake Anthropic key straddling the 4,500-byte boundary.
        let fake_secret = ["sk", "-", "ant", "-", "boundarySECRET0123456789ABCDEF"].concat();
        let mut raw = "A".repeat(4_490);
        raw.push_str(&fake_secret);
        raw.push('\n');
        for i in 1..2_500 {
            raw.push_str(&format!(
                "evidence line {i} payload padding text for spillover test\n"
            ));
        }
        assert!(raw.len() >= 128 * 1024);

        let res = spill_if_needed(
            &mut db,
            &artifacts_root,
            "run-spill-1",
            1,
            "web_fetch",
            &raw,
        )
        .unwrap();
        assert!(res.spilled);
        assert!(res.redacted_secret_count >= 1);
        assert!(
            estimate_tokens_fallback(&res.prompt_text) <= MAX_PREVIEW_TOKENS,
            "preview exceeded 350 tokens: {}",
            estimate_tokens_fallback(&res.prompt_text)
        );
        assert!(!res.prompt_text.contains(&fake_secret));
        assert!(!res.prompt_text.contains("boundarySECRET"));
        assert!(res.prompt_text.contains("art_01_"));

        let ptr = res.pointer.expect("pointer must exist");
        let db_row = db.get_loop_artifact(&ptr.artifact_id).unwrap();
        assert_eq!(db_row.run_id, "run-spill-1");

        let disk_path = artifacts_root.join(&ptr.rel_path);
        let disk_text = fs::read_to_string(&disk_path).unwrap();
        assert!(!disk_text.contains(&fake_secret));
        assert!(!disk_text.contains("boundarySECRET"));
        assert!(disk_text.contains("[REDACTED:anthropic_api_key]"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&disk_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "spilled artifact must be 0600, got {mode:o}");
        }

        // Valid slice works and stays bounded.
        let slice = read_artifact_slice(
            &db,
            &artifacts_root,
            "run-spill-1",
            &ptr.artifact_id,
            1,
            250, // capped to 100 lines
        )
        .unwrap();
        assert!(slice.lines().count() <= MAX_SLICE_LINES);
        assert!(estimate_tokens_fallback(&slice) <= MAX_SLICE_TOKENS);
        assert!(!slice.contains(&fake_secret));
    }

    #[test]
    fn read_artifact_slice_rejects_missing_traversal_and_symlink_escape() {
        let temp = TempDir::new().unwrap();
        let artifacts_root = temp.path().join("artifacts");
        fs::create_dir_all(&artifacts_root).unwrap();
        let secret_outside = temp.path().join("host-secret.txt");
        fs::write(&secret_outside, "HOST_SECRET_DATA").unwrap();

        let mut db = StateDb::open_in_memory().unwrap();
        create_test_run(&mut db, "run-sec");

        // 1. Nonexistent artifact ID.
        assert!(
            read_artifact_slice(&db, &artifacts_root, "run-sec", "art_missing", 1, 10).is_err()
        );

        // 2. Path traversal in artifact_id.
        assert!(
            read_artifact_slice(&db, &artifacts_root, "run-sec", "../host-secret.txt", 1, 10)
                .is_err()
        );

        // 3. DB row with traversal rel_path.
        db.insert_loop_artifact(InsertLoopArtifactRequest {
            artifact_id: "art_trav".to_owned(),
            run_id: "run-sec".to_owned(),
            step_index: 1,
            kind: "bad".to_owned(),
            rel_path: "../host-secret.txt".to_owned(),
            sha256: "0".repeat(64),
            total_bytes: 16,
            total_lines: 1,
            summary_1line: "bad".to_owned(),
            created_at_ms: Some(1_000),
        })
        .unwrap();
        assert!(read_artifact_slice(&db, &artifacts_root, "run-sec", "art_trav", 1, 10).is_err());

        // 4. Symlink escape outside artifacts_root.
        #[cfg(unix)]
        {
            let run_dir = artifacts_root.join("run-sec");
            fs::create_dir_all(&run_dir).unwrap();
            let link_path = run_dir.join("escape.txt");
            if std::os::unix::fs::symlink(&secret_outside, &link_path).is_ok() {
                db.insert_loop_artifact(InsertLoopArtifactRequest {
                    artifact_id: "art_sym".to_owned(),
                    run_id: "run-sec".to_owned(),
                    step_index: 2,
                    kind: "bad".to_owned(),
                    rel_path: "run-sec/escape.txt".to_owned(),
                    sha256: "0".repeat(64),
                    total_bytes: 16,
                    total_lines: 1,
                    summary_1line: "sym".to_owned(),
                    created_at_ms: Some(1_000),
                })
                .unwrap();
                let err = read_artifact_slice(&db, &artifacts_root, "run-sec", "art_sym", 1, 10);
                assert!(err.is_err(), "symlink escape must be rejected");
            }
        }
    }
}
