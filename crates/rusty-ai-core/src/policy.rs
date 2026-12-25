use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PolicyError {
    #[error("empty command is not allowed")]
    EmptyCommand,
    #[error("command '{0}' is not in the read-only allowlist")]
    CommandNotAllowed(String),
    #[error("subcommand '{subcommand}' is not allowed for '{program}'")]
    SubcommandNotAllowed { program: String, subcommand: String },
    #[error("flag '{flag}' is denied by read-only policy for '{program}'")]
    DeniedFlag { program: String, flag: String },
    #[error("shell chaining or redirection token detected in '{0}'")]
    ShellMetacharacter(String),
    #[error("magic pathspec '{0}' is denied by read-only policy")]
    DeniedPathspec(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedCommand {
    pub program: String,
    pub args: Vec<String>,
}

const ALLOWED_GIT_SUBCOMMANDS: [&str; 6] = [
    "status",
    "log",
    "diff",
    "show",
    "rev-parse",
    "branch",
];

fn normalize_program(raw: &str) -> String {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let lower = base.to_ascii_lowercase();
    lower.strip_suffix(".exe").unwrap_or(&lower).to_owned()
}

fn contains_shell_metachar(token: &str) -> bool {
    if token.contains("&&")
        || token.contains("||")
        || token.contains("$(")
        || token.contains('\n')
        || token.contains('\r')
        || token.contains('\0')
    {
        return true;
    }
    token.chars().any(|c| matches!(c, ';' | '|' | '>' | '<' | '`'))
}

fn is_denied_git_flag(arg: &str) -> bool {
    if matches!(
        arg,
        "-c" | "--config"
            | "--config-env"
            | "--exec"
            | "-x"
            | "--exec-path"
            | "--ext-diff"
            | "--textconv"
            | "--no-index"
            | "-o"
            | "--output"
    ) {
        return true;
    }
    if arg.starts_with("-c=")
        || arg.starts_with("--config=")
        || arg.starts_with("--config-env=")
        || arg.starts_with("--exec=")
        || arg.starts_with("--exec-path=")
        || arg.starts_with("--output=")
    {
        return true;
    }
    // Reject attached forms like `-cfoo=bar` or `-o/tmp/out`.
    if (arg.starts_with("-c") && arg.len() > 2) || (arg.starts_with("-o") && arg.len() > 2) {
        return true;
    }
    false
}

fn is_allowed_git_branch_flag(arg: &str) -> bool {
    matches!(
        arg,
        "--list"
            | "-a"
            | "--all"
            | "-r"
            | "--remotes"
            | "-v"
            | "-vv"
            | "--verbose"
            | "--show-current"
            | "--contains"
            | "--no-contains"
            | "--merged"
            | "--no-merged"
            | "--color"
            | "--no-color"
    ) || arg.starts_with("--format=")
        || arg.starts_with("--sort=")
        || arg.starts_with("--color=")
}

fn validate_git(args: &[&str]) -> Result<(), PolicyError> {
    let mut i = 0;
    let mut subcommand: Option<&str> = None;

    while i < args.len() {
        let arg = args[i];
        if arg == "-C" {
            let next = args.get(i + 1).ok_or_else(|| PolicyError::DeniedFlag {
                program: "git".to_owned(),
                flag: "-C (missing path)".to_owned(),
            })?;
            if next.is_empty() || next.starts_with('-') {
                return Err(PolicyError::DeniedFlag {
                    program: "git".to_owned(),
                    flag: (*next).to_owned(),
                });
            }
            if next.starts_with(':') {
                return Err(PolicyError::DeniedPathspec((*next).to_owned()));
            }
            i += 2;
            continue;
        }
        if arg == "--no-pager" {
            i += 1;
            continue;
        }
        if arg.starts_with('-') {
            return Err(PolicyError::DeniedFlag {
                program: "git".to_owned(),
                flag: arg.to_owned(),
            });
        }
        subcommand = Some(arg);
        i += 1;
        break;
    }

    let Some(sub) = subcommand else {
        return Err(PolicyError::SubcommandNotAllowed {
            program: "git".to_owned(),
            subcommand: String::new(),
        });
    };
    if !ALLOWED_GIT_SUBCOMMANDS.contains(&sub) {
        return Err(PolicyError::SubcommandNotAllowed {
            program: "git".to_owned(),
            subcommand: sub.to_owned(),
        });
    }

    let rest = &args[i..];
    for arg in rest {
        if is_denied_git_flag(arg) {
            return Err(PolicyError::DeniedFlag {
                program: "git".to_owned(),
                flag: (*arg).to_owned(),
            });
        }
        if arg.starts_with(':') {
            return Err(PolicyError::DeniedPathspec((*arg).to_owned()));
        }
    }

    if sub == "branch" {
        let mut expect_ref_arg = false;
        for arg in rest {
            if expect_ref_arg {
                if arg.starts_with('-') {
                    return Err(PolicyError::DeniedFlag {
                        program: "git branch".to_owned(),
                        flag: (*arg).to_owned(),
                    });
                }
                expect_ref_arg = false;
                continue;
            }
            if matches!(
                *arg,
                "--contains" | "--no-contains" | "--merged" | "--no-merged"
            ) {
                expect_ref_arg = true;
                continue;
            }
            if !is_allowed_git_branch_flag(arg) {
                return Err(PolicyError::DeniedFlag {
                    program: "git branch".to_owned(),
                    flag: (*arg).to_owned(),
                });
            }
        }
    }

    Ok(())
}

fn validate_nvidia_smi(args: &[&str]) -> Result<(), PolicyError> {
    for arg in args {
        let ok = matches!(*arg, "-L" | "--list-gpus" | "--version")
            || arg.starts_with("--query-gpu=")
            || arg.starts_with("--format=")
            || arg.starts_with("--id=");
        if !ok {
            return Err(PolicyError::DeniedFlag {
                program: "nvidia-smi".to_owned(),
                flag: (*arg).to_owned(),
            });
        }
    }
    Ok(())
}

fn validate_rusty_ai(args: &[&str]) -> Result<(), PolicyError> {
    match args {
        ["--version"] | ["--help"] => Ok(()),
        ["status"] | ["status", "--json"] => Ok(()),
        ["mind", "status"] | ["mind", "status", "--json"] => Ok(()),
        ["doctor", rest @ ..] => {
            for arg in rest {
                if !matches!(*arg, "--json" | "--skip-hash") {
                    return Err(PolicyError::DeniedFlag {
                        program: "rusty-ai doctor".to_owned(),
                        flag: (*arg).to_owned(),
                    });
                }
            }
            Ok(())
        }
        ["release", "check", rest @ ..] => {
            for arg in rest {
                if *arg != "--json" {
                    return Err(PolicyError::DeniedFlag {
                        program: "rusty-ai release check".to_owned(),
                        flag: (*arg).to_owned(),
                    });
                }
            }
            Ok(())
        }
        ["items", "list", rest @ ..] => {
            let mut i = 0;
            while i < rest.len() {
                let arg = rest[i];
                if matches!(arg, "--all" | "--json") {
                    i += 1;
                } else if arg == "--status" {
                    let Some(val) = rest.get(i + 1) else {
                        return Err(PolicyError::DeniedFlag {
                            program: "rusty-ai items list".to_owned(),
                            flag: "--status (missing value)".to_owned(),
                        });
                    };
                    if val.is_empty() || val.starts_with('-') {
                        return Err(PolicyError::DeniedFlag {
                            program: "rusty-ai items list".to_owned(),
                            flag: (*val).to_owned(),
                        });
                    }
                    i += 2;
                } else if let Some(val) = arg.strip_prefix("--status=") {
                    if val.is_empty() || val.starts_with('-') {
                        return Err(PolicyError::DeniedFlag {
                            program: "rusty-ai items list".to_owned(),
                            flag: arg.to_owned(),
                        });
                    }
                    i += 1;
                } else {
                    return Err(PolicyError::DeniedFlag {
                        program: "rusty-ai items list".to_owned(),
                        flag: arg.to_owned(),
                    });
                }
            }
            Ok(())
        }
        ["items", "show", rest @ ..] => {
            let ok = match rest {
                [id] => id.parse::<i64>().is_ok(),
                [id, "--json"] | ["--json", id] => id.parse::<i64>().is_ok(),
                _ => false,
            };
            if ok {
                Ok(())
            } else {
                Err(PolicyError::DeniedFlag {
                    program: "rusty-ai items show".to_owned(),
                    flag: rest.join(" "),
                })
            }
        }
        [first, ..] => Err(PolicyError::SubcommandNotAllowed {
            program: "rusty-ai".to_owned(),
            subcommand: (*first).to_owned(),
        }),
        [] => Err(PolicyError::SubcommandNotAllowed {
            program: "rusty-ai".to_owned(),
            subcommand: String::new(),
        }),
    }
}

/// Validates that a host command and its arguments satisfy the read-only allowlist.
pub fn validate_readonly_command(program: &str, args: &[&str]) -> Result<ValidatedCommand, PolicyError> {
    let trimmed = program.trim();
    if trimmed.is_empty() {
        return Err(PolicyError::EmptyCommand);
    }
    if contains_shell_metachar(trimmed) {
        return Err(PolicyError::ShellMetacharacter(trimmed.to_owned()));
    }
    for arg in args {
        if contains_shell_metachar(arg) {
            return Err(PolicyError::ShellMetacharacter((*arg).to_owned()));
        }
    }

    let norm = normalize_program(trimmed);
    match norm.as_str() {
        "git" => validate_git(args)?,
        "nvidia-smi" => validate_nvidia_smi(args)?,
        "rusty-ai" => validate_rusty_ai(args)?,
        _ => return Err(PolicyError::CommandNotAllowed(trimmed.to_owned())),
    }

    Ok(ValidatedCommand {
        program: norm,
        args: args.iter().map(|s| (*s).to_owned()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_safe_readonly_commands() {
        assert!(validate_readonly_command("git", &["status", "--short"]).is_ok());
        assert!(validate_readonly_command(
            r"C:\Program Files\Git\bin\git.exe",
            &["-C", "D:/repo", "--no-pager", "log", "-n", "5", "--oneline"]
        )
        .is_ok());
        assert!(validate_readonly_command("git", &["diff", "--stat"]).is_ok());
        assert!(validate_readonly_command("git", &["show", "HEAD:README.md"]).is_ok());
        assert!(validate_readonly_command("git", &["rev-parse", "HEAD"]).is_ok());
        assert!(validate_readonly_command("git", &["branch", "-vv", "--all"]).is_ok());
        assert!(validate_readonly_command("git", &["branch", "--show-current"]).is_ok());
        assert!(validate_readonly_command(
            "nvidia-smi",
            &["--query-gpu=name,memory.free", "--format=csv,noheader,nounits"]
        )
        .is_ok());
        assert!(validate_readonly_command("rusty-ai", &["doctor", "--json"]).is_ok());
        assert!(validate_readonly_command("rusty-ai", &["status"]).is_ok());
        assert!(validate_readonly_command("rusty-ai", &["status", "--json"]).is_ok());
        assert!(validate_readonly_command("rusty-ai", &["mind", "status"]).is_ok());
        assert!(validate_readonly_command("rusty-ai", &["mind", "status", "--json"]).is_ok());
        assert!(matches!(
            validate_readonly_command("rusty-ai", &["mind", "status", "--root", "/tmp"]),
            Err(PolicyError::SubcommandNotAllowed { .. })
        ));
        assert!(validate_readonly_command("rusty-ai", &["release", "check"]).is_ok());
        assert!(validate_readonly_command("rusty-ai", &["items", "list", "--all"]).is_ok());
        assert!(validate_readonly_command(
            "rusty-ai",
            &["items", "list", "--all", "--json", "--status", "needs_you"]
        )
        .is_ok());
        assert!(validate_readonly_command("rusty-ai", &["items", "show", "42", "--json"]).is_ok());
        assert!(validate_readonly_command("rusty-ai", &["items", "show", "--json", "42"]).is_ok());
        assert!(matches!(
            validate_readonly_command("rusty-ai", &["items", "list", "--db", "/tmp/evil.db"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("rusty-ai", &["items", "show", "1", "--db", "/tmp/evil.db"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("git", &["diff", "--no-index", "a", "b"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("rusty-ai", &["status", "--force"]),
            Err(PolicyError::SubcommandNotAllowed { .. })
        ));
    }

    #[test]
    fn rejects_write_escaping_git_flags_and_pathspecs() {
        assert!(matches!(
            validate_readonly_command("git", &["-c", "core.pager=sh", "status"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("git", &["-ccore.fsmonitor=true", "status"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("git", &["diff", "--ext-diff"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("git", &["log", "--exec=id"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("git", &["diff", "-o", "out.patch"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("git", &["diff", "--output=out.patch"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("git", &["diff", ":!secret"]),
            Err(PolicyError::DeniedPathspec(_))
        ));
        assert!(matches!(
            validate_readonly_command("git", &["status", ":"]),
            Err(PolicyError::DeniedPathspec(_))
        ));
        assert!(matches!(
            validate_readonly_command("git", &["branch", "-D", "feature"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("git", &["branch", "new-branch"]),
            Err(PolicyError::DeniedFlag { .. })
        ));
        assert!(matches!(
            validate_readonly_command("git", &["commit", "-m", "nope"]),
            Err(PolicyError::SubcommandNotAllowed { .. })
        ));
    }

    #[test]
    fn rejects_shell_metachars_and_disallowed_programs() {
        for bad in ["sh", "bash", "cmd.exe", "powershell", "pwsh", "rm", "python"] {
            assert!(matches!(
                validate_readonly_command(bad, &["-c", "echo hi"]),
                Err(PolicyError::CommandNotAllowed(_))
            ));
        }
        for tok in ["a && b", "a || b", "a;b", "a|b", "a>b", "a<b", "`id`", "$(id)", "a\nb"] {
            assert!(matches!(
                validate_readonly_command("git", &["status", tok]),
                Err(PolicyError::ShellMetacharacter(_))
            ));
        }
    }
}
