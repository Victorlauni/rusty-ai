use clap::Args;
use rusty_ai_core::config::{display_path, strip_verbatim_prefix, EnvStore, WorkspacePaths};
use rusty_ai_core::identity::IdentityBundle;
use rusty_ai_core::release::{
    InferenceBackend, ReleaseManifest, DEFAULT_MIN_FREE_VRAM_MIB, DEFAULT_WARN_FREE_VRAM_MIB,
};
use rusty_ai_db::StateDb;
use rusty_ai_memory::{probe_embedder, resolve_embedder_selection};
use rusty_ai_supervisor::{
    build_health_url, classify_vram_status, is_identity_alive, probe_http_health, query_gpu_vram,
    read_runtime_metadata, ProcessIdentity, VramStatus,
};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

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

fn gpu_check_status(vram_status: VramStatus) -> CheckStatus {
    match vram_status {
        VramStatus::Loaded | VramStatus::Ok => CheckStatus::Ok,
        VramStatus::Warn => CheckStatus::Warn,
        VramStatus::BelowMin => CheckStatus::Fail,
    }
}

fn is_supervised_inference_active(runtime_json: &Path) -> bool {
    let Ok(Some(meta)) = read_runtime_metadata(runtime_json) else {
        return false;
    };
    let Some(inf) = meta.inference else {
        return false;
    };
    if inf.is_managed_process() {
        let id = ProcessIdentity {
            pid: inf.pid,
            start_time_ticks: inf.start_time_ticks,
        };
        if !is_identity_alive(&id) {
            return false;
        }
    } else if inf.effective_backend() != "strata" {
        return false;
    }
    let host = if inf.host.trim().is_empty() {
        "127.0.0.1"
    } else {
        inf.host.trim()
    };
    let url = build_health_url(
        &format!("http://{host}:{}", inf.port),
        inf.effective_health_path(),
    );
    tokio::runtime::Runtime::new()
        .ok()
        .map(|rt| {
            rt.block_on(probe_http_health(&url, Duration::from_secs(1)))
                .status_code
                .is_some_and(|c| (200..300).contains(&c))
        })
        .unwrap_or(false)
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

    // Load & validate release manifest first so VRAM thresholds & backend come from it.
    let manifest = match ReleaseManifest::load(&paths.release_manifest) {
        Ok(m) => match m.validate() {
            Ok(()) => {
                let backend_str = m
                    .inference
                    .backend()
                    .map(|b| b.as_str())
                    .unwrap_or(m.inference.runtime.as_str());
                checks.push(CheckRow {
                    area: "Release".to_owned(),
                    item: "agent-release.yaml".to_owned(),
                    status: CheckStatus::Ok,
                    detail: format!(
                        "schema_v{} release_id={} backend={backend_str} alias={}",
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

    // GPU / VRAM check reusing supervisor runtime metadata + classify_vram_status
    // so an active loaded llama-server reports OK (loaded) instead of FAIL.
    let (warn_mib, min_mib) = match &manifest {
        Some(m) => (
            m.inference.effective_warn_vram_mib(),
            m.inference.min_free_vram_mib,
        ),
        None => (DEFAULT_WARN_FREE_VRAM_MIB, DEFAULT_MIN_FREE_VRAM_MIB),
    };
    let backend = manifest
        .as_ref()
        .and_then(|m| m.inference.backend().ok())
        .unwrap_or(InferenceBackend::LlamaServer);
    let inference_active = is_supervised_inference_active(&paths.runtime_json);
    if let Some(gpu) = query_gpu_vram() {
        let (status, detail) = if let Some(m) = &manifest {
            if backend != InferenceBackend::LlamaServer {
                (
                    CheckStatus::Ok,
                    format!(
                        "{}, {} MiB total, {} MiB free [backend={backend} manages own tiering], driver {}",
                        gpu.name, gpu.total_mib, gpu.free_mib, gpu.driver_version
                    ),
                )
            } else {
                let summary = classify_vram_status(&gpu, &m.inference, inference_active);
                (
                    gpu_check_status(summary.status),
                    format!(
                        "{}, {} MiB total, {} MiB free [{}] (warn>={}, min>={}), driver {}",
                        gpu.name,
                        gpu.total_mib,
                        gpu.free_mib,
                        summary.label,
                        warn_mib,
                        min_mib,
                        gpu.driver_version
                    ),
                )
            }
        } else {
            let st = if inference_active || gpu.free_mib >= warn_mib {
                CheckStatus::Ok
            } else if gpu.free_mib >= min_mib {
                CheckStatus::Warn
            } else {
                CheckStatus::Fail
            };
            (
                st,
                format!(
                    "{}, {} MiB total, {} MiB free (warn>={}, min>={}), driver {}",
                    gpu.name, gpu.total_mib, gpu.free_mib, warn_mib, min_mib, gpu.driver_version
                ),
            )
        };
        checks.push(CheckRow {
            area: "Hardware".to_owned(),
            item: "NVIDIA GPU".to_owned(),
            status,
            detail,
        });
    } else {
        checks.push(CheckRow {
            area: "Hardware".to_owned(),
            item: "NVIDIA GPU".to_owned(),
            status: CheckStatus::Warn,
            detail: "nvidia-smi not found or unavailable".to_owned(),
        });
    }

    // Configured inference backend check
    match backend {
        InferenceBackend::LlamaServer => match paths.find_llama_server(&env) {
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
        },
        InferenceBackend::Strata => {
            match paths.find_strata(&env) {
                Some(bin) => checks.push(CheckRow {
                    area: "Stack".to_owned(),
                    item: "strata".to_owned(),
                    status: CheckStatus::Ok,
                    detail: display_path(&bin),
                }),
                None => checks.push(CheckRow {
                    area: "Stack".to_owned(),
                    item: "strata".to_owned(),
                    status: CheckStatus::Fail,
                    detail: "not found in RUSTY_AI_STRATA_BIN/STRATA_BIN, PATH, or common Windows user paths"
                        .to_owned(),
                }),
            }
            if let Some(m) = &manifest {
                match m.inference.strata.as_ref() {
                    Some(strata) => {
                        checks.push(CheckRow {
                            area: "Stack".to_owned(),
                            item: "strata config".to_owned(),
                            status: CheckStatus::Ok,
                            detail: format!(
                                "{} (port={}, health={}, timeout={}s)",
                                strata.selection_fingerprint(),
                                m.inference.port,
                                m.inference.effective_health_path(),
                                m.inference.effective_startup_timeout_secs()
                            ),
                        });
                    }
                    None => checks.push(CheckRow {
                        area: "Stack".to_owned(),
                        item: "strata config".to_owned(),
                        status: CheckStatus::Fail,
                        detail: "inference.strata missing in release manifest".to_owned(),
                    }),
                }
            }
        }
        InferenceBackend::External => {
            if let Some(m) = &manifest {
                let upstream_url = m.inference.effective_upstream_url(None);
                let health_url =
                    build_health_url(&upstream_url, m.inference.effective_health_path());
                let probe = tokio::runtime::Runtime::new()
                    .ok()
                    .map(|rt| rt.block_on(probe_http_health(&health_url, Duration::from_secs(2))));
                match probe {
                    Some(p) if p.status_code.is_some_and(|c| (200..300).contains(&c)) => {
                        checks.push(CheckRow {
                            area: "Stack".to_owned(),
                            item: "external".to_owned(),
                            status: CheckStatus::Ok,
                            detail: format!(
                                "reachable HTTP {} at {health_url}",
                                p.status_code.unwrap_or_default()
                            ),
                        });
                    }
                    Some(p) => checks.push(CheckRow {
                        area: "Stack".to_owned(),
                        item: "external".to_owned(),
                        status: CheckStatus::Warn,
                        detail: format!(
                            "upstream not healthy at {health_url} (status={:?}, err={:?})",
                            p.status_code, p.error
                        ),
                    }),
                    None => checks.push(CheckRow {
                        area: "Stack".to_owned(),
                        item: "external".to_owned(),
                        status: CheckStatus::Warn,
                        detail: format!("could not initialize HTTP probe for {health_url}"),
                    }),
                }
            }
        }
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

    // Embedding backend & ONNX auto-discovery check (CPU-only, 0 GB VRAM)
    match resolve_embedder_selection(None, false, None, None, &env) {
        Ok(sel) => {
            let probe = probe_embedder(Some(&paths.workspace_root), &sel);
            let emb_status = if sel.kind == rusty_ai_memory::EmbedderKind::Onnx
                && (!probe.onnx_feature_compiled || !probe.onnx_assets_ready)
            {
                CheckStatus::Warn
            } else {
                CheckStatus::Ok
            };
            checks.push(CheckRow {
                area: "Memory".to_owned(),
                item: "Embedder".to_owned(),
                status: emb_status,
                detail: format!(
                    "requested={} active={} dim={} onnx_feature={} assets_ready={} fallback={} ({})",
                    probe.requested_backend,
                    probe.active_name,
                    probe.active_dim,
                    probe.onnx_feature_compiled,
                    probe.onnx_assets_ready,
                    probe.fallback_to_hash,
                    probe.diagnostic
                ),
            });
        }
        Err(err) => {
            checks.push(CheckRow {
                area: "Memory".to_owned(),
                item: "Embedder".to_owned(),
                status: CheckStatus::Warn,
                detail: format!("invalid embedder configuration: {err}"),
            });
        }
    }

    // Sovereign identity mind files (read-only check; validates mind-state.json strictly).
    let bundle = IdentityBundle::load(&paths.memory_dir);
    for (file, present, ok_detail) in [
        (
            "SOUL.md",
            bundle.soul_present,
            "present (protected core identity)".to_owned(),
        ),
        (
            "VALUES.md",
            bundle.values_present,
            "present (protected trust pact)".to_owned(),
        ),
        (
            "BELIEFS.md",
            bundle.beliefs_present,
            format!("present ({} living belief(s))", bundle.belief_count),
        ),
    ] {
        checks.push(CheckRow {
            area: "Identity".to_owned(),
            item: file.to_owned(),
            status: if present {
                CheckStatus::Ok
            } else {
                CheckStatus::Warn
            },
            detail: if present {
                format!("{ok_detail} ({})", display_path(&paths.memory_dir.join(file)))
            } else {
                format!("missing ({})", display_path(&paths.memory_dir.join(file)))
            },
        });
    }
    let ms_path = paths.memory_dir.join("mind-state.json");
    if let Some(err) = &bundle.mind_state_error {
        checks.push(CheckRow {
            area: "Identity".to_owned(),
            item: "mind-state.json".to_owned(),
            status: CheckStatus::Fail,
            detail: format!("invalid mind-state.json: {err} ({})", display_path(&ms_path)),
        });
    } else if !bundle.mind_state_present {
        checks.push(CheckRow {
            area: "Identity".to_owned(),
            item: "mind-state.json".to_owned(),
            status: CheckStatus::Warn,
            detail: format!("missing ({})", display_path(&ms_path)),
        });
    } else {
        let ms = &bundle.mind_state;
        checks.push(CheckRow {
            area: "Identity".to_owned(),
            item: "mind-state.json".to_owned(),
            status: CheckStatus::Ok,
            detail: format!(
                "schema_v{} name={} mood='{}' energy='{}' rhythm={} ({})",
                ms.schema_version,
                ms.name,
                ms.mood,
                ms.energy,
                ms.proactive_rhythm,
                display_path(&ms_path)
            ),
        });
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_check_status_treats_loaded_model_as_ok() {
        assert_eq!(gpu_check_status(VramStatus::Loaded), CheckStatus::Ok);
        assert_eq!(gpu_check_status(VramStatus::Ok), CheckStatus::Ok);
        assert_eq!(gpu_check_status(VramStatus::Warn), CheckStatus::Warn);
        assert_eq!(gpu_check_status(VramStatus::BelowMin), CheckStatus::Fail);
    }
}
