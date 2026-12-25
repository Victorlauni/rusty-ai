use anyhow::Context;
use clap::{Args, Subcommand};
use rusty_ai_core::secrets::{is_blocked_filename, scan_added_lines, AddedLine};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Args)]
pub struct HookArgs {
    #[command(subcommand)]
    pub command: HookCommands,
}

#[derive(Debug, Subcommand)]
pub enum HookCommands {
    /// Enforce branch protection, blocked secret filenames, and secret scanning on staged changes.
    PreCommit(PreCommitArgs),
}

#[derive(Debug, Args)]
pub struct PreCommitArgs {
    /// Repository path to inspect (defaults to current Git repo).
    #[arg(long)]
    pub repo: Option<PathBuf>,
}

pub fn run(args: HookArgs) -> anyhow::Result<bool> {
    match args.command {
        HookCommands::PreCommit(pc) => run_pre_commit(pc),
    }
}

fn resolve_repo_root(explicit: Option<&Path>) -> anyhow::Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    let output = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .context("failed to run git rev-parse --show-toplevel")?;
    if output.status.success() {
        let s = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if !s.is_empty() {
            return Ok(PathBuf::from(s));
        }
    }
    Ok(std::env::current_dir()?)
}

fn current_branch(repo: &Path) -> Option<String> {
    let sym = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["symbolic-ref", "--short", "HEAD"])
        .output()
        .ok()?;
    if sym.status.success() {
        return Some(String::from_utf8_lossy(&sym.stdout).trim().to_owned());
    }
    let abbrev = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .output()
        .ok()?;
    if abbrev.status.success() {
        return Some(String::from_utf8_lossy(&abbrev.stdout).trim().to_owned());
    }
    None
}

fn main_override_enabled() -> bool {
    std::env::var("RUSTY_AI_HUMAN_MAIN_OVERRIDE").as_deref() == Ok("1")
        || std::env::var("SUIAI_HUMAN_MAIN_OVERRIDE").as_deref() == Ok("1")
}

fn parse_unified_zero_added_lines(diff: &str) -> Vec<AddedLine> {
    let mut lines = Vec::new();
    let mut current_file: Option<String> = None;
    let mut next_line_num: usize = 0;
    let mut in_header = false;

    for raw in diff.lines() {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line.starts_with("diff --git ") {
            in_header = true;
            current_file = None;
            continue;
        }
        if in_header {
            if let Some(rest) = line.strip_prefix("+++ ") {
                if rest == "/dev/null" {
                    current_file = None;
                } else {
                    current_file = Some(
                        rest.strip_prefix("b/")
                            .unwrap_or(rest)
                            .to_owned(),
                    );
                }
                continue;
            }
        }
        if let Some(hunk) = line.strip_prefix("@@ ") {
            in_header = false;
            if let Some(plus_part) = hunk.split_whitespace().find(|p| p.starts_with('+')) {
                let start_str = plus_part
                    .trim_start_matches('+')
                    .split(',')
                    .next()
                    .unwrap_or("0");
                next_line_num = start_str.parse::<usize>().unwrap_or(0);
            }
            continue;
        }
        if !in_header && line.starts_with('+') {
            let content = line[1..].to_owned();
            lines.push(AddedLine {
                file: current_file.clone(),
                line_number: next_line_num,
                content,
            });
            next_line_num += 1;
        }
    }

    lines
}

fn run_pre_commit(args: PreCommitArgs) -> anyhow::Result<bool> {
    let repo = resolve_repo_root(args.repo.as_deref())?;

    // 1. Branch protection (blocks both main and master)
    if let Some(branch) = current_branch(&repo) {
        if matches!(branch.as_str(), "main" | "master") && !main_override_enabled() {
            eprintln!("ERROR: Direct commits to '{branch}' are blocked by rusty-ai safety policy.");
            eprintln!("       Create a feature/proposal branch and merge via human review.");
            eprintln!(
                "       (Human override only: RUSTY_AI_HUMAN_MAIN_OVERRIDE=1 or SUIAI_HUMAN_MAIN_OVERRIDE=1)"
            );
            return Ok(false);
        }
    }

    // 2. Blocked filenames (including renamed files via ACMR)
    let staged_out = Command::new("git")
        .arg("-C")
        .arg(&repo)
        .args(["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"])
        .output()
        .context("failed to list staged files")?;
    if !staged_out.status.success() {
        anyhow::bail!(
            "git diff --cached --name-only failed: {}",
            String::from_utf8_lossy(&staged_out.stderr).trim()
        );
    }
    for entry in staged_out.stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let path_str = String::from_utf8_lossy(entry);
        if let Some(reason) = is_blocked_filename(&path_str) {
            eprintln!("ERROR: Refusing to commit {reason} '{path_str}'.");
            return Ok(false);
        }
    }

    // 3. Scan staged added lines for secrets
    let diff_out = Command::new("git")
        .arg("-C")
        .arg(&repo)
        .args([
            "diff",
            "--cached",
            "--unified=0",
            "--no-color",
            "--",
            ".",
            ":!.githooks/pre-commit",
        ])
        .output()
        .context("failed to compute staged diff")?;
    if !diff_out.status.success() {
        anyhow::bail!(
            "git diff --cached --unified=0 failed: {}",
            String::from_utf8_lossy(&diff_out.stderr).trim()
        );
    }

    let diff_text = String::from_utf8_lossy(&diff_out.stdout);
    let added = parse_unified_zero_added_lines(&diff_text);
    let findings = scan_added_lines(&added);
    if !findings.is_empty() {
        eprintln!("ERROR: Potential secret detected in staged changes! Commit blocked.");
        eprintln!("       Remove the secret and store credentials in .env or a secret manager.");
        eprintln!(
            "       For non-secret test fixtures, add '# rusty-ai:allow-secret-example' or '# suiai:allow-secret-example'."
        );
        for f in findings.iter().take(5) {
            let file_disp = f.file.as_deref().unwrap_or("<unknown>");
            eprintln!(
                "  > {file_disp}:{} [{}] {}",
                f.line_number, f.rule_id, f.masked_preview
            );
        }
        return Ok(false);
    }

    Ok(true)
}
