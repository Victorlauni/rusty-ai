use crate::error::ProactiveError;
use rusty_ai_core::policy::validate_readonly_command;
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_supervisor::{spawn_managed_child, SpawnConfig, PROCESS_EXIT_GRACE_MS};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tempfile::TempDir;

pub const DEFAULT_PRECHECK_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_OUTPUT_SNIPPET_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrecheckOutcome {
    pub command: String,
    pub program: String,
    pub args: Vec<String>,
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub elapsed_ms: u64,
    pub stdout_snippet: String,
    pub stderr_snippet: String,
}

/// Split a command string into `(program, args)` WITHOUT invoking a shell.
/// Rejects empty strings, unmatched quotes, and raw shell chaining/redirection metacharacters.
pub fn split_command_line(cmd: &str) -> Result<(String, Vec<String>), ProactiveError> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return Err(ProactiveError::PrecheckPolicy(
            rusty_ai_core::policy::PolicyError::EmptyCommand,
        ));
    }

    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = trimmed.chars().peekable();

    while let Some(ch) = chars.next() {
        if !in_single && !in_double {
            match ch {
                ';' | '|' | '>' | '<' | '`' | '\n' | '\r' | '\0' => {
                    return Err(ProactiveError::PrecheckPolicy(
                        rusty_ai_core::policy::PolicyError::ShellMetacharacter(trimmed.to_owned()),
                    ));
                }
                '&' if chars.peek() == Some(&'&') => {
                    return Err(ProactiveError::PrecheckPolicy(
                        rusty_ai_core::policy::PolicyError::ShellMetacharacter(trimmed.to_owned()),
                    ));
                }
                '$' if chars.peek() == Some(&'(') => {
                    return Err(ProactiveError::PrecheckPolicy(
                        rusty_ai_core::policy::PolicyError::ShellMetacharacter(trimmed.to_owned()),
                    ));
                }
                _ => {}
            }
        }

        match ch {
            '\'' if !in_double => {
                in_single = !in_single;
            }
            '"' if !in_single => {
                in_double = !in_double;
            }
            '\\' if in_double => {
                if let Some(&next) = chars.peek() {
                    if matches!(next, '"' | '\\') {
                        current.push(next);
                        chars.next();
                    } else {
                        current.push('\\');
                    }
                } else {
                    current.push('\\');
                }
            }
            c if c.is_whitespace() && !in_single && !in_double => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            c => current.push(c),
        }
    }

    if in_single || in_double {
        return Err(ProactiveError::Execution(format!(
            "unmatched quote in precheck command: '{cmd}'"
        )));
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    if tokens.is_empty() {
        return Err(ProactiveError::PrecheckPolicy(
            rusty_ai_core::policy::PolicyError::EmptyCommand,
        ));
    }

    let program = tokens.remove(0);
    Ok((program, tokens))
}

fn resolve_executable(raw_program: &str, normalized_program: &str) -> Result<PathBuf, ProactiveError> {
    let raw_path = Path::new(raw_program);
    if raw_path.is_file() {
        return Ok(raw_path.to_path_buf());
    }
    if let Ok(found) = which::which(raw_program) {
        return Ok(found);
    }
    if let Ok(found) = which::which(normalized_program) {
        return Ok(found);
    }
    if normalized_program == "rusty-ai" {
        if let Ok(exe) = std::env::current_exe() {
            if exe.is_file() {
                return Ok(exe);
            }
        }
    }
    Err(ProactiveError::Execution(format!(
        "precheck executable '{raw_program}' not found on PATH"
    )))
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn read_bounded_redacted(path: &Path) -> String {
    let Ok(bytes) = fs::read(path) else {
        return String::new();
    };
    let lossy = String::from_utf8_lossy(&bytes);
    let end = floor_char_boundary(&lossy, MAX_OUTPUT_SNIPPET_BYTES);
    let snippet = if end < lossy.len() {
        format!("{}...[truncated]", &lossy[..end])
    } else {
        lossy.into_owned()
    };
    redact_secret_like(snippet.trim()).redacted_text
}

/// Validate and run a read-only `--precheck` command with a hard timeout and
/// full process-tree termination on timeout (Win32 Job Object / Unix process group).
pub fn run_precheck(
    cmd: &str,
    cwd: &Path,
    timeout: Duration,
) -> Result<PrecheckOutcome, ProactiveError> {
    let (raw_program, raw_args) = split_command_line(cmd)?;
    let arg_refs: Vec<&str> = raw_args.iter().map(String::as_str).collect();
    let validated = validate_readonly_command(&raw_program, &arg_refs)?;
    let exe_path = resolve_executable(&raw_program, &validated.program)?;

    run_spawned_with_timeout(
        cmd,
        &validated.program,
        &validated.args,
        &exe_path,
        cwd,
        timeout,
    )
}

pub(crate) fn run_spawned_with_timeout(
    display_cmd: &str,
    program_label: &str,
    args: &[String],
    exe_path: &Path,
    cwd: &Path,
    timeout: Duration,
) -> Result<PrecheckOutcome, ProactiveError> {
    let temp = TempDir::new()?;
    let stdout_log = temp.path().join("stdout.log");
    let stderr_log = temp.path().join("stderr.log");

    let cfg = SpawnConfig {
        program: exe_path.to_path_buf(),
        args: args.to_vec(),
        cwd: Some(cwd.to_path_buf()),
        env: vec![
            ("DSH_CUA_CONSENT".to_owned(), "elicit".to_owned()),
            ("CUDA_VISIBLE_DEVICES".to_owned(), String::new()),
        ],
        stdout_log: Some(stdout_log.clone()),
        stderr_log: Some(stderr_log.clone()),
    };

    let started = Instant::now();
    let mut child = spawn_managed_child(&cfg)?;
    let deadline = started + timeout;

    let mut exit_code: Option<i32> = None;
    let mut timed_out = false;

    loop {
        if let Some(code) = child.try_wait()? {
            exit_code = Some(code);
            break;
        }
        if Instant::now() >= deadline {
            timed_out = true;
            child.stop(PROCESS_EXIT_GRACE_MS)?;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    let elapsed_ms = started.elapsed().as_millis() as u64;
    let stdout_snippet = read_bounded_redacted(&stdout_log);
    let stderr_snippet = read_bounded_redacted(&stderr_log);
    let passed = !timed_out && exit_code == Some(0);

    Ok(PrecheckOutcome {
        command: display_cmd.to_owned(),
        program: program_label.to_owned(),
        args: args.to_vec(),
        passed,
        exit_code,
        timed_out,
        elapsed_ms,
        stdout_snippet,
        stderr_snippet,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusty_ai_core::policy::PolicyError;

    #[test]
    fn split_command_line_handles_quotes_and_rejects_metachars() {
        let (prog, args) = split_command_line(r#"git -C "D:\My Repo" status --short"#).unwrap();
        assert_eq!(prog, "git");
        assert_eq!(args, vec!["-C", r"D:\My Repo", "status", "--short"]);

        for bad in [
            "",
            "git status && echo hi",
            "git status; id",
            "git status | cat",
            "git status > out.txt",
            "echo $(whoami)",
            "git status \"unclosed",
        ] {
            assert!(split_command_line(bad).is_err(), "expected rejection for: {bad}");
        }
    }

    #[test]
    fn run_precheck_enforces_readonly_allowlist() {
        let tmp = TempDir::new().unwrap();
        for bad in [
            "sh -c true",
            "git -c core.pager=sh status",
            "git commit -m nope",
            "git diff --output=escape.txt",
            "powershell -Command Write-Host hi",
        ] {
            let err = run_precheck(bad, tmp.path(), Duration::from_secs(5)).unwrap_err();
            assert!(
                matches!(err, ProactiveError::PrecheckPolicy(_)),
                "expected policy error for '{bad}', got {err:?}"
            );
        }
        assert!(matches!(
            split_command_line("git status && git log"),
            Err(ProactiveError::PrecheckPolicy(PolicyError::ShellMetacharacter(_)))
        ));
    }

    #[test]
    fn run_precheck_executes_allowed_git_and_captures_nonzero() {
        let tmp = TempDir::new().unwrap();
        // Initialize repo so behavior does not depend on parent directories (e.g., ~/.git).
        let init = std::process::Command::new("git")
            .arg("-C")
            .arg(tmp.path())
            .args(["init", "-b", "feat/precheck"])
            .output()
            .unwrap();
        assert!(init.status.success());

        // Missing ref deterministically exits non-zero.
        let fail_out = run_precheck(
            "git rev-parse --verify definitely-missing-ref",
            tmp.path(),
            Duration::from_secs(10),
        )
        .unwrap();
        assert!(!fail_out.passed);
        assert!(!fail_out.timed_out);
        assert!(fail_out.exit_code.is_some_and(|c| c != 0));

        let ok_out =
            run_precheck("git status --short", tmp.path(), Duration::from_secs(10)).unwrap();
        assert!(ok_out.passed);
        assert!(!ok_out.timed_out);
        assert_eq!(ok_out.exit_code, Some(0));
    }

    #[test]
    fn spawned_timeout_kills_process_tree() {
        let tmp = TempDir::new().unwrap();
        #[cfg(windows)]
        let (exe, args) = (
            PathBuf::from("cmd.exe"),
            vec!["/C".to_owned(), "ping -n 30 127.0.0.1 >nul".to_owned()],
        );
        #[cfg(unix)]
        let (exe, args) = (
            PathBuf::from("/bin/sh"),
            vec!["-c".to_owned(), "sleep 30".to_owned()],
        );

        let started = Instant::now();
        let outcome = run_spawned_with_timeout(
            "sleep-test",
            "sleep-test",
            &args,
            &exe,
            tmp.path(),
            Duration::from_millis(250),
        )
        .unwrap();
        assert!(outcome.timed_out);
        assert!(!outcome.passed);
        assert!(outcome.exit_code.is_none());
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "timeout kill took too long: {:?}",
            started.elapsed()
        );
    }
}
