use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_core::text::floor_char_boundary;
use serde::Serialize;
use std::path::Path;
use std::process::Command;

pub const MAX_TOTAL_DIFF_BYTES: usize = 64 * 1024;
const MAX_DIRTY_FILES: usize = 50;
const RECORD_SEP: char = '\x1e';
const FIELD_SEP: char = '\x1f';

#[derive(Debug, Clone, Serialize)]
pub struct GitCommitDiff {
    pub sha: String,
    pub short_sha: String,
    pub author: String,
    pub date: String,
    pub subject: String,
    pub patch: String,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GitDiffsReport {
    pub memory_dir_present: bool,
    pub is_git_repo: bool,
    pub branch: Option<String>,
    pub dirty: bool,
    pub changed_files: Vec<String>,
    pub commits: Vec<GitCommitDiff>,
    pub total_patch_bytes: usize,
    pub truncated: bool,
    pub warnings: Vec<String>,
}

fn run_git_readonly(memory_dir: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .arg("--no-pager")
        .arg("-C")
        .arg(memory_dir)
        .args(args)
        .output()
        .map_err(|err| format!("failed to invoke git: {err}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let redacted = redact_secret_like(stderr.trim()).redacted_text;
        return Err(redacted);
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn is_valid_commit_sha(sha: &str) -> bool {
    let len = sha.len();
    // Support both SHA-1 (40 hex) and SHA-256 (64 hex) Git repositories.
    (len == 40 || len == 64) && sha.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Strictly read-only, fixed-argument query for `agent/identity-proposal-*` branches.
pub fn list_identity_proposal_branches(memory_dir: &Path) -> Vec<String> {
    if !memory_dir.is_dir() {
        return Vec::new();
    }
    let Ok(out) = run_git_readonly(
        memory_dir,
        &[
            "branch",
            "--list",
            "--format=%(refname:short)",
            "agent/identity-proposal-*",
        ],
    ) else {
        return Vec::new();
    };
    let mut branches: Vec<String> = out
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.starts_with("agent/identity-proposal-"))
        .map(str::to_owned)
        .collect();
    branches.sort();
    branches.dedup();
    branches
}

/// Collect bounded read-only Git branch, dirty state, recent commits, and diffs from `memory/`.
pub fn read_memory_diffs(memory_dir: &Path, limit: usize) -> GitDiffsReport {
    let clamped = limit.clamp(1, 50);
    let mut report = GitDiffsReport {
        memory_dir_present: memory_dir.is_dir(),
        is_git_repo: false,
        branch: None,
        dirty: false,
        changed_files: Vec::new(),
        commits: Vec::new(),
        total_patch_bytes: 0,
        truncated: false,
        warnings: Vec::new(),
    };

    if !report.memory_dir_present {
        report
            .warnings
            .push("memory directory does not exist".to_owned());
        return report;
    }

    let ok_repo = run_git_readonly(memory_dir, &["rev-parse", "--is-inside-work-tree"]);
    if !matches!(ok_repo, Ok(ref s) if s.trim() == "true") {
        report
            .warnings
            .push("memory directory is not a git repository".to_owned());
        return report;
    }
    report.is_git_repo = true;

    if let Ok(branch_out) = run_git_readonly(memory_dir, &["rev-parse", "--abbrev-ref", "HEAD"]) {
        let b = branch_out.trim();
        if !b.is_empty() {
            report.branch = Some(b.to_owned());
        }
    }

    match run_git_readonly(memory_dir, &["status", "--porcelain=v1"]) {
        Ok(status_out) => {
            let lines: Vec<&str> = status_out
                .lines()
                .filter(|l| !l.trim().is_empty())
                .collect();
            report.dirty = !lines.is_empty();
            for line in lines.into_iter().take(MAX_DIRTY_FILES) {
                report
                    .changed_files
                    .push(redact_secret_like(line).redacted_text);
            }
        }
        Err(err) => {
            report.warnings.push(format!("git status failed: {err}"));
        }
    }

    let limit_arg = clamped.to_string();
    let log_out = match run_git_readonly(
        memory_dir,
        &[
            "log",
            "-n",
            &limit_arg,
            "--no-color",
            "--format=%H%x1f%h%x1f%an%x1f%aI%x1f%s%x1e",
        ],
    ) {
        Ok(s) => s,
        Err(err) => {
            // Fresh repo with zero commits is harmless; record warning otherwise.
            if !err.to_ascii_lowercase().contains("does not have any commits") {
                report.warnings.push(format!("git log failed: {err}"));
            }
            return report;
        }
    };

    let mut remaining_bytes = MAX_TOTAL_DIFF_BYTES;
    for raw_rec in log_out.split(RECORD_SEP) {
        let rec = raw_rec.trim();
        if rec.is_empty() {
            continue;
        }
        let mut parts = rec.splitn(5, FIELD_SEP);
        let Some(sha) = parts.next().map(str::trim) else {
            continue;
        };
        let short_sha = parts.next().map(str::trim).unwrap_or("");
        let author = parts.next().map(str::trim).unwrap_or("");
        let date = parts.next().map(str::trim).unwrap_or("");
        let subject = parts.next().map(str::trim).unwrap_or("");

        if !is_valid_commit_sha(sha) {
            continue;
        }

        let (patch, patch_truncated) = if remaining_bytes == 0 {
            report.truncated = true;
            (String::new(), true)
        } else {
            match run_git_readonly(
                memory_dir,
                &[
                    "show",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--stat",
                    "--patch",
                    sha,
                ],
            ) {
                Ok(raw_show) => {
                    let redacted = redact_secret_like(&raw_show).redacted_text;
                    if redacted.len() > remaining_bytes {
                        let marker = "\n...[diff truncated at 64 KiB cap]";
                        let slice = if remaining_bytes > marker.len() {
                            let cut = floor_char_boundary(&redacted, remaining_bytes - marker.len());
                            format!("{}{marker}", &redacted[..cut])
                        } else {
                            let cut = floor_char_boundary(&redacted, remaining_bytes);
                            redacted[..cut].to_owned()
                        };
                        remaining_bytes = 0;
                        report.truncated = true;
                        (slice, true)
                    } else {
                        remaining_bytes = remaining_bytes.saturating_sub(redacted.len());
                        (redacted, false)
                    }
                }
                Err(err) => {
                    report
                        .warnings
                        .push(format!("git show failed for {short_sha}: {err}"));
                    (String::new(), false)
                }
            }
        };

        report.total_patch_bytes += patch.len();
        report.commits.push(GitCommitDiff {
            sha: sha.to_owned(),
            short_sha: short_sha.to_owned(),
            author: redact_secret_like(author).redacted_text,
            date: date.to_owned(),
            subject: redact_secret_like(subject).redacted_text,
            patch,
            truncated: patch_truncated,
        });
    }

    report
}
