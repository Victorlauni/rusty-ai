use clap::Args;
use rusty_ai_core::config::{display_path, strip_verbatim_prefix, EnvStore, WorkspacePaths};
use rusty_ai_core::release::{
    ReleaseManifest, VramTier, DEFAULT_MIN_FREE_VRAM_MIB, DEFAULT_WARN_FREE_VRAM_MIB,
};
use rusty_ai_db::StateDb;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Args)]
pub struct DoctorArgs {
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
    /// Skip streaming SHA-256 verification of large GGUF artifacts.
    #[arg(long)]
    pub skip_hash: bool,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum CheckStatus {
    Ok,
    Warn,
    Info,
    Fail,
}

impl CheckStatus {
    fn label(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::Warn => "WARN",
            Self::Info => "INFO",
            Self::Fail => "FAIL",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct CheckRow {
    area: String,
    item: String,
    status: CheckStatus,
    detail: String,
}

#[derive(Debug, Serialize)]
struct DoctorReport {
    ok: bool,
    workspace_root: PathBuf,
    agent_dir: PathBuf,
    checks: Vec<CheckRow>,
}

struct GpuInfo {
    name: String,
    total_mib: u64,
    free_mib: u64,
    driver: String,
}

fn query_nvidia_smi() -> Option<GpuInfo> {
    let smi = which::which("nvidia-smi").ok()?;
    let output = Command::new(smi)
        .args([
            "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first = stdout.lines().next()?.trim();
    let parts: Vec<&str> = first.split(',').map(str::trim).collect();
    if parts.len() < 5 {
        return None;
    }
    let parse_u64 = |s: &str| -> u64 {
        s.chars()
            .filter(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse()
            .unwrap_or(0)
    };
    Some(GpuInfo {
        name: parts[0].to_owned(),
        total_mib: parse_u64(parts[1]),
        free_mib: parse_u64(parts[3]),
        driver: parts[4].to_owned(),
    })
}

fn run_git_capture(repo: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn check_git_repo(label: &str, repo: &Path) -> CheckRow {
    if !repo.join(".git").exists() {
        return CheckRow {
            area: "Repos".to_owned(),
            item: label.to_owned(),
            status: CheckStatus::Fail,
            detail: format!("not a git repository: {}", display_path(repo)),
        };
    }
    let objfmt = run_git_capture(repo, &["rev-parse", "--show-object-format"])
        .unwrap_or_else(|| "unknown".to_owned());
    let branch = run_git_capture(repo, &["symbolic-ref", "--short", "HEAD"])
        .or_else(|| run_git_capture(repo, &["rev-parse", "--abbrev-ref", "HEAD"]))
        .unwrap_or_else(|| "DETACHED".to_owned());
    let hooks_path =
        run_git_capture(repo, &["config", "--get", "core.hooksPath"]).unwrap_or_default();

    let status = if objfmt == "sha256" && branch != "main" && hooks_path == ".githooks" {
        CheckStatus::Ok
    } else if objfmt != "sha256" {
        CheckStatus::Fail
    } else {
        CheckStatus::Warn
    };

    CheckRow {
        area: "Repos".to_owned(),
        item: label.to_owned(),
        status,
        detail: format!(
            "objfmt={objfmt} branch={branch} hooksPath={hooks_path} path={}",
            display_path(repo)
        ),
    }
}

pub fn run(args: DoctorArgs) -> anyhow::Result<bool> {
    let base_paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&base_paths.env_file)?;
    let paths = base_paths.with_env(&env);

    let mut checks = Vec::new();
    checks.push(CheckRow {
        area: "System".to_owned(),
        item: "OS".to_owned(),
        status: CheckStatus::Ok,
        detail: format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH),
    });

    // Load & validate release manifest first so VRAM thresholds come from it.
    let manifest = match ReleaseManifest::load(&paths.release_manifest) {
        Ok(m) => match m.validate() {
            Ok(()) => {
                checks.push(CheckRow {
                    area: "Release".to_owned(),
                    item: "agent-release.yaml".to_owned(),
                    status: CheckStatus::Ok,
                    detail: format!(
                        "schema_v{} release_id={} alias={}",
                        m.schema_version, m.release_id, m.inference.model_alias
                    ),
                });
                Some(m)
            }
            Err(err) => {
                checks.push(CheckRow {
                    area: "Release".to_owned(),
                    item: "agent-release.yaml".to_owned(),
                    status: CheckStatus::Fail,
                    detail: err.to_string(),
                });
                None
            }
        },
        Err(err) => {
            checks.push(CheckRow {
                area: "Release".to_owned(),
                item: "agent-release.yaml".to_owned(),
                status: CheckStatus::Fail,
                detail: err.to_string(),
            });
            None
        }
    };

    // GPU / VRAM check with two-tier warn/min thresholds.
    let (warn_mib, min_mib) = match &manifest {
        Some(m) => (
            m.inference.effective_warn_vram_mib(),
            m.inference.min_free_vram_mib,
        ),
        None => (DEFAULT_WARN_FREE_VRAM_MIB, DEFAULT_MIN_FREE_VRAM_MIB),
    };
    if let Some(gpu) = query_nvidia_smi() {
        let tier = match &manifest {
            Some(m) => m.inference.evaluate_vram(gpu.free_mib),
            None => {
                if gpu.free_mib >= warn_mib {
                    VramTier::Ok
                } else if gpu.free_mib >= min_mib {
                    VramTier::Warn
                } else {
                    VramTier::BelowMin
                }
            }
        };
        let status = match tier {
            VramTier::Ok => CheckStatus::Ok,
            VramTier::Warn => CheckStatus::Warn,
            VramTier::BelowMin => CheckStatus::Fail,
        };
        checks.push(CheckRow {
            area: "Hardware".to_owned(),
            item: "NVIDIA GPU".to_owned(),
            status,
            detail: format!(
                "{}, {} MiB total, {} MiB free (warn>={}, min>={}), driver {}",
                gpu.name, gpu.total_mib, gpu.free_mib, warn_mib, min_mib, gpu.driver
            ),
        });
    } else {
        checks.push(CheckRow {
            area: "Hardware".to_owned(),
            item: "NVIDIA GPU".to_owned(),
            status: CheckStatus::Warn,
            detail: "nvidia-smi not found or unavailable".to_owned(),
        });
    }

    // llama-server check
    match paths.find_llama_server(&env) {
        Some(bin) => checks.push(CheckRow {
            area: "Stack".to_owned(),
            item: "llama-server".to_owned(),
            status: CheckStatus::Ok,
            detail: display_path(&bin),
        }),
        None => checks.push(CheckRow {
            area: "Stack".to_owned(),
            item: "llama-server".to_owned(),
            status: CheckStatus::Fail,
            detail: format!(
                "not found in LLAMA_SERVER_BIN, {}, or PATH",
                display_path(&paths.tools_llama_dir)
            ),
        }),
    }

    // dsh check
    match which::which("dsh") {
        Ok(bin) => checks.push(CheckRow {
            area: "Stack".to_owned(),
            item: "dsh".to_owned(),
            status: CheckStatus::Ok,
            detail: display_path(&bin),
        }),
        Err(_) => checks.push(CheckRow {
            area: "Stack".to_owned(),
            item: "dsh".to_owned(),
            status: CheckStatus::Warn,
            detail: "dsh not found on PATH".to_owned(),
        }),
    }

    // Git repo checks (SHA-256 object format, branch != main, hooksPath == .githooks)
    checks.push(check_git_repo("agent repo", &paths.agent_dir));
    checks.push(check_git_repo("memory repo", &paths.memory_dir));

    // Pre-commit hook file check (verify LF-only thin shim delegating to rusty-ai hook pre-commit)
    let agent_hooks_cfg =
        run_git_capture(&paths.agent_dir, &["config", "--get", "core.hooksPath"]).unwrap_or_default();
    if paths.pre_commit_hook.is_file() && agent_hooks_cfg == ".githooks" {
        let hook_bytes = std::fs::read(&paths.pre_commit_hook).unwrap_or_default();
        let has_crlf = hook_bytes.contains(&b'\r');
        let hook_text = String::from_utf8_lossy(&hook_bytes);
        let delegates_to_rust = hook_text.contains("hook pre-commit");
        let status = if has_crlf || !delegates_to_rust {
            CheckStatus::Warn
        } else {
            CheckStatus::Ok
        };
        checks.push(CheckRow {
            area: "Safety".to_owned(),
            item: "pre-commit hook".to_owned(),
            status,
            detail: format!(
                "{} (core.hooksPath={agent_hooks_cfg}, lf_only={}, rust_shim={delegates_to_rust})",
                display_path(&paths.pre_commit_hook),
                !has_crlf
            ),
        });
    } else {
        checks.push(CheckRow {
            area: "Safety".to_owned(),
            item: "pre-commit hook".to_owned(),
            status: CheckStatus::Fail,
            detail: format!(
                "exists={} core.hooksPath='{agent_hooks_cfg}' path={}",
                paths.pre_commit_hook.is_file(),
                display_path(&paths.pre_commit_hook)
            ),
        });
    }

    // Embedding backend check (CPU-only, 0 GB VRAM)
    let configured_embedder = env
        .get_prefixed("EMBEDDER")
        .unwrap_or_else(|| "hash".to_owned());
    let onnx_compiled = rusty_ai_memory::is_onnx_embed_compiled();
    let emb_status = if configured_embedder.eq_ignore_ascii_case("onnx") && !onnx_compiled {
        CheckStatus::Warn
    } else {
        CheckStatus::Ok
    };
    checks.push(CheckRow {
        area: "Memory".to_owned(),
        item: "Embedder".to_owned(),
        status: emb_status,
        detail: format!(
            "configured={configured_embedder} onnx_embed_feature={onnx_compiled} device=cpu"
        ),
    });

    // Base GGUF (and optional adapter) existence / SHA-256 check
    if let Some(m) = &manifest {
        let art = m.verify_artifacts(&paths.agent_dir, args.skip_hash);
        for ac in art.checks {
            let status = match ac.status.as_str() {
                "ok" => CheckStatus::Ok,
                "warn" => CheckStatus::Warn,
                _ => CheckStatus::Fail,
            };
            checks.push(CheckRow {
                area: "Weights".to_owned(),
                item: ac.name,
                status,
                detail: format!("{} ({})", ac.detail, display_path(&ac.path)),
            });
        }
    }

    // Read-only state.db write_floor check (NEVER creates state.db or data/).
    match StateDb::inspect_read_only(&paths.state_db) {
        Ok(None) => checks.push(CheckRow {
            area: "Database".to_owned(),
            item: "state.db".to_owned(),
            status: CheckStatus::Info,
            detail: format!(
                "not created yet (read-only check; path={})",
                display_path(&paths.state_db)
            ),
        }),
        Ok(Some(info)) => {
            let floor_str = info
                .write_floor
                .map(|v| v.to_string())
                .unwrap_or_else(|| "unset".to_owned());
            let status = if info.writable {
                CheckStatus::Ok
            } else {
                CheckStatus::Warn
            };
            checks.push(CheckRow {
                area: "Database".to_owned(),
                item: "state.db".to_owned(),
                status,
                detail: format!(
                    "user_version={} write_floor={} supported={} writable={}",
                    info.user_version, floor_str, info.supported_version, info.writable
                ),
            });
        }
        Err(err) => checks.push(CheckRow {
            area: "Database".to_owned(),
            item: "state.db".to_owned(),
            status: CheckStatus::Fail,
            detail: err.to_string(),
        }),
    }

    // .env presence check (NEVER prints values).
    checks.push(CheckRow {
        area: "Config".to_owned(),
        item: ".env".to_owned(),
        status: if env.env_file_exists() {
            CheckStatus::Ok
        } else {
            CheckStatus::Info
        },
        detail: if env.env_file_exists() {
            format!("present ({} keys, values redacted)", env.keys().len())
        } else {
            "absent (copy from .env.example if needed)".to_owned()
        },
    });

    let ok = !checks.iter().any(|c| c.status == CheckStatus::Fail);
    let report = DoctorReport {
        ok,
        workspace_root: strip_verbatim_prefix(&paths.workspace_root),
        agent_dir: strip_verbatim_prefix(&paths.agent_dir),
        checks,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== rusty-ai Doctor ===");
        let w_area = report.checks.iter().map(|r| r.area.len()).max().unwrap_or(4);
        let w_item = report.checks.iter().map(|r| r.item.len()).max().unwrap_or(4);
        let w_stat = 6;
        println!(
            "{:<w_area$}  {:<w_item$}  {:<w_stat$}  Detail",
            "Area", "Item", "Status"
        );
        println!(
            "{:-<w_area$}  {:-<w_item$}  {:-<w_stat$}  ------",
            "", "", ""
        );
        for row in &report.checks {
            println!(
                "{:<w_area$}  {:<w_item$}  {:<w_stat$}  {}",
                row.area,
                row.item,
                row.status.label(),
                row.detail
            );
        }
    }

    Ok(ok)
}
