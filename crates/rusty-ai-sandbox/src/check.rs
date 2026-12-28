use crate::bwrap::run_sandboxed;
use crate::policy::{
    validate_proxy_helper_bin, validate_wsl_distro, SandboxConfig, SandboxProfile,
};
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckReport {
    pub backend: String,
    pub wsl_distro: Option<String>,
    pub bwrap_version: Option<String>,
    pub socat_version: Option<String>,
    pub max_user_namespaces: Option<u64>,
    pub mnt_c_absent: bool,
    pub wsl_run_absent: bool,
    pub work_writable: bool,
    pub usr_readonly: bool,
    pub network_unreachable: bool,
    pub offline_ready: bool,
    pub egress_ready: bool,
    pub egress_note: String,
    pub errors: Vec<String>,
}

const SMOKE_PY: &str = r#"import json, os, socket, errno
res = {
    "mnt_c_absent": not os.path.exists("/mnt/c"),
    "wsl_run_absent": not os.path.exists("/run/WSL"),
}
try:
    with open("/work/.rusty_check", "w") as f:
        f.write("ok")
    os.remove("/work/.rusty_check")
    res["work_writable"] = True
except OSError:
    res["work_writable"] = False
try:
    with open("/usr/.rusty_ro_check", "w") as f:
        f.write("bad")
    res["usr_readonly"] = False
except OSError as e:
    res["usr_readonly"] = (e.errno == errno.EROFS)
def net_blocked(ip):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.0)
    try:
        err = s.connect_ex((ip, 443))
        return err in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EPERM, errno.EACCES)
    finally:
        s.close()
res["network_unreachable"] = net_blocked("1.1.1.1") and net_blocked("100.99.88.48")
print(json.dumps(res))
"#;

async fn run_host_cmd(distro: &str, prog: &str, args: &[&str]) -> Option<String> {
    #[cfg(windows)]
    let out = Command::new("wsl.exe")
        .args(["-d", distro, "--exec", prog])
        .args(args)
        .output()
        .await
        .ok()?;
    #[cfg(not(windows))]
    let out = {
        let _ = distro;
        Command::new(prog).args(args).output().await.ok()?
    };
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Runs a live self-check probe against the host `bwrap` runtime (WSL2 on
/// Windows, native on Linux) and reports offline & egress readiness.
pub async fn run_check(cfg: &SandboxConfig) -> CheckReport {
    let mut errors = Vec::new();
    let backend = if cfg!(windows) {
        format!("wsl2:{}", cfg.wsl_distro)
    } else if cfg!(target_os = "linux") {
        "linux:bwrap".to_owned()
    } else {
        "unsupported".to_owned()
    };

    if let Err(e) = validate_wsl_distro(&cfg.wsl_distro) {
        errors.push(e.to_string());
        return CheckReport {
            backend,
            wsl_distro: if cfg!(windows) {
                Some(cfg.wsl_distro.clone())
            } else {
                None
            },
            bwrap_version: None,
            socat_version: None,
            max_user_namespaces: None,
            mnt_c_absent: false,
            wsl_run_absent: false,
            work_writable: false,
            usr_readonly: false,
            network_unreachable: false,
            offline_ready: false,
            egress_ready: false,
            egress_note: "invalid wsl_distro".to_owned(),
            errors,
        };
    }
    if let Some(bin) = &cfg.proxy_helper_bin {
        if let Err(e) = validate_proxy_helper_bin(bin) {
            errors.push(e.to_string());
            return CheckReport {
                backend,
                wsl_distro: if cfg!(windows) {
                    Some(cfg.wsl_distro.clone())
                } else {
                    None
                },
                bwrap_version: None,
                socat_version: None,
                max_user_namespaces: None,
                mnt_c_absent: false,
                wsl_run_absent: false,
                work_writable: false,
                usr_readonly: false,
                network_unreachable: false,
                offline_ready: false,
                egress_ready: false,
                egress_note: "invalid proxy_helper_bin".to_owned(),
                errors,
            };
        }
    }

    let bwrap_version = run_host_cmd(&cfg.wsl_distro, "bwrap", &["--version"])
        .await
        .map(|s| s.lines().next().unwrap_or(&s).to_owned());
    if bwrap_version.is_none() {
        errors.push("bwrap not found or failed --version".to_owned());
    }

    let socat_version = run_host_cmd(&cfg.wsl_distro, "socat", &["-V"])
        .await
        .and_then(|s| {
            s.lines()
                .find(|l| l.contains("socat version"))
                .map(str::to_owned)
        });

    let max_user_namespaces = run_host_cmd(
        &cfg.wsl_distro,
        "cat",
        &["/proc/sys/user/max_user_namespaces"],
    )
    .await
    .and_then(|s| s.trim().parse::<u64>().ok());

    let mut mnt_c_absent = false;
    let mut wsl_run_absent = false;
    let mut work_writable = false;
    let mut usr_readonly = false;
    let mut network_unreachable = false;

    if bwrap_version.is_some() {
        let smoke_cfg = SandboxConfig {
            profile: SandboxProfile::OfflineScratch,
            workdir: None,
            workdir_writable: true,
            allow_hosts: Vec::new(),
            timeout: Duration::from_secs(15),
            max_output_bytes: 16 * 1024,
            env_allowlist: Default::default(),
            wsl_distro: cfg.wsl_distro.clone(),
            proxy_helper_bin: None,
        };
        let cmd = vec![
            "/usr/bin/python3".to_owned(),
            "-c".to_owned(),
            SMOKE_PY.to_owned(),
        ];
        match run_sandboxed(&smoke_cfg, &cmd).await {
            Ok(res) if res.exit_code == 0 && !res.timed_out => {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(res.stdout.trim()) {
                    mnt_c_absent = v["mnt_c_absent"].as_bool().unwrap_or(false);
                    wsl_run_absent = v["wsl_run_absent"].as_bool().unwrap_or(false);
                    work_writable = v["work_writable"].as_bool().unwrap_or(false);
                    usr_readonly = v["usr_readonly"].as_bool().unwrap_or(false);
                    network_unreachable = v["network_unreachable"].as_bool().unwrap_or(false);
                } else {
                    errors.push(format!("failed to parse smoke output: {}", res.stdout));
                }
            }
            Ok(res) => errors.push(format!(
                "smoke test exited {} (timed_out={}): {}",
                res.exit_code, res.timed_out, res.stderr
            )),
            Err(e) => errors.push(format!("smoke test failed: {e}")),
        }
    }

    let offline_ready = bwrap_version.is_some()
        && mnt_c_absent
        && wsl_run_absent
        && work_writable
        && usr_readonly
        && network_unreachable;

    let (egress_ready, egress_note) = if cfg!(windows) {
        match &cfg.proxy_helper_bin {
            Some(bin) => {
                let ok = run_host_cmd(&cfg.wsl_distro, "test", &["-x", bin])
                    .await
                    .is_some();
                if ok && socat_version.is_some() {
                    (true, format!("WSL2 proxy helper ready at {bin}"))
                } else {
                    (
                        false,
                        format!(
                            "WSL2 proxy helper '{bin}' missing/not executable or socat missing"
                        ),
                    )
                }
            }
            None => (
                false,
                "RUSTY_AI_WSL_PROXY_BIN not set (Linux rusty-ai helper not yet built in WSL2)"
                    .to_owned(),
            ),
        }
    } else if cfg!(target_os = "linux") {
        let ready = bwrap_version.is_some() && socat_version.is_some();
        let note = if ready {
            "native Linux bwrap + socat egress ready".to_owned()
        } else {
            "requires both bwrap and socat installed".to_owned()
        };
        (ready, note)
    } else {
        (false, "unsupported OS".to_owned())
    };

    CheckReport {
        backend,
        wsl_distro: if cfg!(windows) {
            Some(cfg.wsl_distro.clone())
        } else {
            None
        },
        bwrap_version,
        socat_version,
        max_user_namespaces,
        mnt_c_absent,
        wsl_run_absent,
        work_writable,
        usr_readonly,
        network_unreachable,
        offline_ready,
        egress_ready,
        egress_note,
        errors,
    }
}
