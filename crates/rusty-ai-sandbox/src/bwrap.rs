use crate::policy::{
    discover_danger_masks, DangerMask, DangerMaskKind, SandboxConfig, SandboxError, SandboxProfile,
};
use rusty_ai_core::text::{fence_untrusted, FencedContent};
use serde::{Deserialize, Serialize};
use std::process::Stdio;
use std::time::Instant;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

pub const SCRATCH_PLACEHOLDER: &str = "__RUSTY_AI_SBX_SCRATCH__";
pub const EGRESS_SOCK_GUEST_PATH: &str = "/run/rusty-egress.sock";

/// Fixed POSIX wrapper executed inside WSL2 for scratch/offline invocations.
/// Replaces `__RUSTY_AI_SBX_SCRATCH__` with a `mktemp -d` directory and cleans
/// it up on exit. All user arguments are passed strictly as discrete `"$@"`
/// positional parameters (zero shell interpolation).
#[cfg(windows)]
const WSL_SCRATCH_WRAPPER: &str = r#"SBX_DIR="$(mktemp -d /tmp/rusty-sbx-XXXXXX)"
trap 'rm -rf "$SBX_DIR"' EXIT
PLACEHOLDER="$1"
shift
i=0
n=$#
while [ "$i" -lt "$n" ]; do
    arg="$1"
    shift
    if [ "$arg" = "$PLACEHOLDER" ]; then
        set -- "$@" "$SBX_DIR"
    else
        set -- "$@" "$arg"
    fi
    i=$((i + 1))
done
bwrap "$@""#;

/// Fixed POSIX wrapper run *inside* the bwrap jail when `EgressProxy` is enabled.
/// Starts `socat` forwarding `127.0.0.1:3128` -> `/run/rusty-egress.sock`, waits
/// briefly for the local listener, then `exec`s the user command with discrete args.
const GUEST_SOCAT_BRIDGE: &str = r#"socat TCP-LISTEN:3128,bind=127.0.0.1,fork,reuseaddr UNIX-CONNECT:/run/rusty-egress.sock >/dev/null 2>&1 &
SOCAT_PID=$!
trap 'kill "$SOCAT_PID" 2>/dev/null || true' EXIT
i=0
while [ "$i" -lt 20 ]; do
    if (echo > /dev/tcp/127.0.0.1/3128) 2>/dev/null; then
        break
    fi
    sleep 0.05
    i=$((i + 1))
done
exec "$@""#;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxResult {
    pub exit_code: i32,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub duration_ms: u64,
    pub backend: String,
    pub profile: SandboxProfile,
}

impl SandboxResult {
    /// Wraps combined stdout/stderr in balanced `<<< ... >>>` untrusted fences.
    pub fn fenced_output(&self, max_bytes: usize) -> FencedContent {
        if self.stderr.is_empty() {
            fence_untrusted(&self.stdout, max_bytes)
        } else if self.stdout.is_empty() {
            fence_untrusted(&self.stderr, max_bytes)
        } else {
            let combined = format!("{}\n--- stderr ---\n{}", self.stdout, self.stderr);
            fence_untrusted(&combined, max_bytes)
        }
    }
}

/// Validates command and arguments for execution (non-empty command, no NUL bytes).
pub fn validate_command(cmd: &[String]) -> Result<(), SandboxError> {
    if cmd.is_empty() || cmd[0].is_empty() {
        return Err(SandboxError::InvalidCommand(
            "command must not be empty".to_owned(),
        ));
    }
    for arg in cmd {
        if arg.contains('\0') {
            return Err(SandboxError::InvalidCommand(
                "command arguments must not contain NUL bytes".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Builds the exact discrete `bwrap` argv vector (without the leading `bwrap`
/// binary name). Thoroughly unit-tested for anti-escape invariants.
pub fn build_bwrap_args(
    cfg: &SandboxConfig,
    workdir_guest: &str,
    danger_masks: &[DangerMask],
    egress_sock_host: Option<&str>,
    cmd_and_args: &[String],
) -> Result<Vec<String>, SandboxError> {
    let (_hosts, _canon) = cfg.validate()?;
    validate_command(cmd_and_args)?;
    if workdir_guest.is_empty() || workdir_guest.contains('\0') {
        return Err(SandboxError::InvalidConfig(
            "workdir_guest must be non-empty without NUL bytes".to_owned(),
        ));
    }

    let mut args: Vec<String> = Vec::with_capacity(64);
    args.push("--unshare-all".to_owned());
    args.push("--die-with-parent".to_owned());
    args.push("--new-session".to_owned());
    args.push("--clearenv".to_owned());

    // Minimal clean environment.
    args.extend(["--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin"].map(str::to_owned));
    args.extend(["--setenv", "HOME", "/work"].map(str::to_owned));
    args.extend(["--setenv", "TMPDIR", "/tmp"].map(str::to_owned));
    args.extend(["--setenv", "LC_CTYPE", "C.UTF-8"].map(str::to_owned));

    // User-allowlisted environment variables (already validated & secret-scanned).
    for (k, v) in &cfg.env_allowlist {
        args.push("--setenv".to_owned());
        args.push(k.clone());
        args.push(v.clone());
    }

    // Minimal read-only OS runtime + CA certs. NEVER mount /mnt, /run/WSL, /home, /root, /etc/resolv.conf.
    args.extend(["--ro-bind", "/usr", "/usr"].map(str::to_owned));
    args.extend(["--symlink", "usr/bin", "/bin"].map(str::to_owned));
    args.extend(["--symlink", "usr/sbin", "/sbin"].map(str::to_owned));
    args.extend(["--symlink", "usr/lib", "/lib"].map(str::to_owned));
    args.extend(["--symlink", "usr/lib64", "/lib64"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/pki", "/etc/pki"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/ssl", "/etc/ssl"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/ca-certificates", "/etc/ca-certificates"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/alternatives", "/etc/alternatives"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/nsswitch.conf", "/etc/nsswitch.conf"].map(str::to_owned));

    args.extend(["--proc", "/proc"].map(str::to_owned));
    args.extend(["--dev", "/dev"].map(str::to_owned));
    args.extend(["--tmpfs", "/tmp"].map(str::to_owned));

    // Workdir bind mount.
    let bind_flag = if cfg.workdir_writable {
        "--bind"
    } else {
        "--ro-bind"
    };
    args.push(bind_flag.to_owned());
    args.push(workdir_guest.to_owned());
    args.push("/work".to_owned());

    // Danger-path masks MUST follow the /work bind mount so they shadow sensitive entries.
    for mask in danger_masks {
        let rel = mask.rel_path.trim_start_matches('/');
        if rel.is_empty() || rel.contains('\0') {
            continue;
        }
        let guest_target = format!("/work/{rel}");
        match mask.kind {
            DangerMaskKind::File => {
                args.push("--ro-bind".to_owned());
                args.push("/dev/null".to_owned());
                args.push(guest_target);
            }
            DangerMaskKind::Dir => {
                args.push("--tmpfs".to_owned());
                args.push(guest_target.clone());
                args.push("--remount-ro".to_owned());
                args.push(guest_target);
            }
        }
    }

    // Optional egress proxy UDS mount.
    let use_egress = cfg.profile == SandboxProfile::EgressProxy && egress_sock_host.is_some();
    if let Some(sock) = egress_sock_host.filter(|_| cfg.profile == SandboxProfile::EgressProxy) {
        args.push("--dir".to_owned());
        args.push("/run".to_owned());
        args.push("--bind".to_owned());
        args.push(sock.to_owned());
        args.push(EGRESS_SOCK_GUEST_PATH.to_owned());
        args.extend(["--setenv", "HTTP_PROXY", "http://127.0.0.1:3128"].map(str::to_owned));
        args.extend(["--setenv", "HTTPS_PROXY", "http://127.0.0.1:3128"].map(str::to_owned));
        args.extend(["--setenv", "http_proxy", "http://127.0.0.1:3128"].map(str::to_owned));
        args.extend(["--setenv", "https_proxy", "http://127.0.0.1:3128"].map(str::to_owned));
    }

    args.extend(["--chdir", "/work"].map(str::to_owned));
    args.push("--".to_owned());

    if use_egress {
        args.push("/bin/sh".to_owned());
        args.push("-eu".to_owned());
        args.push("-c".to_owned());
        args.push(GUEST_SOCAT_BRIDGE.to_owned());
        args.push("_".to_owned());
    }
    args.extend(cmd_and_args.iter().cloned());

    Ok(args)
}

pub(crate) async fn read_bounded_stream<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> (String, bool) {
    let mut out = Vec::with_capacity(max_bytes.min(8192));
    let mut truncated = false;
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(out.len());
                if remaining == 0 {
                    truncated = true;
                    // Stop reading and drop the pipe so runaway writers get SIGPIPE/EPIPE.
                    break;
                }
                if n > remaining {
                    out.extend_from_slice(&buf[..remaining]);
                    truncated = true;
                    break;
                }
                out.extend_from_slice(&buf[..n]);
            }
        }
    }
    (String::from_utf8_lossy(&out).into_owned(), truncated)
}

#[cfg(windows)]
mod win_job {
    use std::ptr;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    pub struct JobGuard(HANDLE);

    unsafe impl Send for JobGuard {}
    unsafe impl Sync for JobGuard {}

    impl JobGuard {
        pub fn assign_process(raw_process_handle: HANDLE) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(ptr::null(), ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                if SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                ) == 0
                {
                    CloseHandle(job);
                    return None;
                }
                if AssignProcessToJobObject(job, raw_process_handle) == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }

        pub fn terminate(&self) {
            unsafe {
                let _ = TerminateJobObject(self.0, 1);
            }
        }
    }

    impl Drop for JobGuard {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

/// Convert a canonical Windows path to its WSL2 Linux path via `wslpath -a -u`.
#[cfg(windows)]
pub(crate) async fn wsl_path_to_unix(distro: &str, win_path: &str) -> Result<String, SandboxError> {
    let out = Command::new("wsl.exe")
        .args(["-d", distro, "--exec", "wslpath", "-a", "-u", "--", win_path])
        .output()
        .await
        .map_err(|e| SandboxError::WslPathFailed(e.to_string()))?;
    if !out.status.success() {
        return Err(SandboxError::WslPathFailed(
            String::from_utf8_lossy(&out.stderr).trim().to_owned(),
        ));
    }
    let converted = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if converted.is_empty() || !converted.starts_with('/') {
        return Err(SandboxError::WslPathFailed(format!(
            "unexpected wslpath output '{converted}'"
        )));
    }
    Ok(converted)
}

/// Executes a command inside the `bwrap` sandbox (WSL2 on Windows, native on Linux).
pub async fn run_sandboxed(
    cfg: &SandboxConfig,
    cmd_and_args: &[String],
) -> Result<SandboxResult, SandboxError> {
    let (normalized_hosts, canon_workdir) = cfg.validate()?;
    validate_command(cmd_and_args)?;
    let timeout_dur = cfg.clamped_timeout();
    let max_out = cfg.clamped_max_output_bytes();

    let danger_masks = canon_workdir
        .as_deref()
        .map(discover_danger_masks)
        .unwrap_or_default();

    #[cfg(windows)]
    {
        run_sandboxed_wsl(
            cfg,
            &normalized_hosts,
            canon_workdir.as_deref(),
            &danger_masks,
            cmd_and_args,
            timeout_dur,
            max_out,
        )
        .await
    }

    #[cfg(target_os = "linux")]
    {
        run_sandboxed_linux(
            cfg,
            &normalized_hosts,
            canon_workdir.as_deref(),
            &danger_masks,
            cmd_and_args,
            timeout_dur,
            max_out,
        )
        .await
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (normalized_hosts, canon_workdir, danger_masks, timeout_dur, max_out);
        Err(SandboxError::BwrapUnavailable(
            "bwrap sandbox is only supported on Linux and Windows (via WSL2)".to_owned(),
        ))
    }
}

#[cfg(windows)]
async fn run_sandboxed_wsl(
    cfg: &SandboxConfig,
    normalized_hosts: &[String],
    canon_workdir: Option<&std::path::Path>,
    danger_masks: &[DangerMask],
    cmd_and_args: &[String],
    timeout_dur: std::time::Duration,
    max_out: usize,
) -> Result<SandboxResult, SandboxError> {
    let backend = format!("wsl2:{}", cfg.wsl_distro);
    let started = Instant::now();

    let workdir_guest = match canon_workdir {
        Some(win_dir) => wsl_path_to_unix(&cfg.wsl_distro, &win_dir.to_string_lossy()).await?,
        None => SCRATCH_PLACEHOLDER.to_owned(),
    };

    if cfg.profile == SandboxProfile::EgressProxy {
        let Some(helper_bin) = cfg.proxy_helper_bin.as_deref() else {
            return Err(SandboxError::EgressHelperMissing(
                "RUSTY_AI_WSL_PROXY_BIN is not set".to_owned(),
            ));
        };
        let probe = Command::new("wsl.exe")
            .args(["-d", &cfg.wsl_distro, "--exec", "test", "-x", helper_bin])
            .status()
            .await;
        if !probe.is_ok_and(|s| s.success()) {
            return Err(SandboxError::EgressHelperMissing(format!(
                "'{helper_bin}' does not exist or is not executable in WSL2 distro '{}'",
                cfg.wsl_distro
            )));
        }

        let bwrap_args = build_bwrap_args(
            cfg,
            &workdir_guest,
            danger_masks,
            Some("__RUSTY_AI_EGRESS_SOCK__"),
            cmd_and_args,
        )?;

        let script = r#"SBX_DIR="$(mktemp -d /tmp/rusty-sbx-XXXXXX)"
SOCK_DIR="$(mktemp -d /tmp/rusty-egress-XXXXXX)"
SOCK="$SOCK_DIR/egress.sock"
HELPER="$1"; shift
N_HOSTS="$1"; shift
HOST_ARGS=""
i=0
while [ "$i" -lt "$N_HOSTS" ]; do
    HOST_ARGS="$HOST_ARGS --allow-host $1"
    shift
    i=$((i + 1))
done
# shellcheck disable=SC2086
"$HELPER" sandbox proxy-serve --socket "$SOCK" $HOST_ARGS >/dev/null 2>&1 &
PROXY_PID=$!
trap 'kill "$PROXY_PID" 2>/dev/null || true; rm -rf "$SBX_DIR" "$SOCK_DIR"' EXIT
i=0
while [ "$i" -lt 40 ] && [ ! -S "$SOCK" ]; do
    sleep 0.05
    i=$((i + 1))
done
if [ ! -S "$SOCK" ]; then
    echo "egress proxy socket failed to appear" >&2
    exit 125
fi
PLACEHOLDER="$1"; shift
SOCK_PLACEHOLDER="$1"; shift
i=0
n=$#
while [ "$i" -lt "$n" ]; do
    arg="$1"; shift
    if [ "$arg" = "$PLACEHOLDER" ]; then
        set -- "$@" "$SBX_DIR"
    elif [ "$arg" = "$SOCK_PLACEHOLDER" ]; then
        set -- "$@" "$SOCK"
    else
        set -- "$@" "$arg"
    fi
    i=$((i + 1))
done
bwrap "$@""#;

        let mut cmd = Command::new("wsl.exe");
        cmd.args(["-d", &cfg.wsl_distro, "--exec", "sh", "-eu", "-c", script, "_"]);
        cmd.arg(helper_bin);
        cmd.arg(normalized_hosts.len().to_string());
        for h in normalized_hosts {
            cmd.arg(h);
        }
        cmd.arg(SCRATCH_PLACEHOLDER);
        cmd.arg("__RUSTY_AI_EGRESS_SOCK__");
        cmd.args(&bwrap_args);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        return exec_command_with_timeout(cmd, timeout_dur, max_out, started, backend, cfg.profile)
            .await;
    }

    let bwrap_args = build_bwrap_args(cfg, &workdir_guest, danger_masks, None, cmd_and_args)?;
    let mut cmd = Command::new("wsl.exe");
    if canon_workdir.is_none() {
        cmd.args([
            "-d",
            &cfg.wsl_distro,
            "--exec",
            "sh",
            "-eu",
            "-c",
            WSL_SCRATCH_WRAPPER,
            "_",
            SCRATCH_PLACEHOLDER,
        ]);
        cmd.args(&bwrap_args);
    } else {
        cmd.args(["-d", &cfg.wsl_distro, "--exec", "bwrap"]);
        cmd.args(&bwrap_args);
    }
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    exec_command_with_timeout(cmd, timeout_dur, max_out, started, backend, cfg.profile).await
}

#[cfg(target_os = "linux")]
async fn run_sandboxed_linux(
    cfg: &SandboxConfig,
    normalized_hosts: &[String],
    canon_workdir: Option<&std::path::Path>,
    danger_masks: &[DangerMask],
    cmd_and_args: &[String],
    timeout_dur: std::time::Duration,
    max_out: usize,
) -> Result<SandboxResult, SandboxError> {
    let backend = "linux:bwrap".to_owned();
    let started = Instant::now();

    let scratch_dir = if canon_workdir.is_none() {
        Some(tempfile::TempDir::new()?)
    } else {
        None
    };
    let workdir_guest = match canon_workdir {
        Some(p) => p.to_string_lossy().into_owned(),
        None => scratch_dir
            .as_ref()
            .unwrap()
            .path()
            .to_string_lossy()
            .into_owned(),
    };

    let mut proxy_guard: Option<(tempfile::TempDir, tokio::task::JoinHandle<()>)> = None;
    let egress_sock_host = if cfg.profile == SandboxProfile::EgressProxy {
        let sock_dir = tempfile::TempDir::new()?;
        let sock_path = sock_dir.path().join("egress.sock");
        let sock_str = sock_path.to_string_lossy().into_owned();
        let policy = crate::egress::EgressPolicy::new(normalized_hosts.to_vec());
        let handle = tokio::spawn(async move {
            let _ = crate::egress::EgressProxy::serve_unix_socket(&sock_path, policy).await;
        });
        for _ in 0..40 {
            if std::path::Path::new(&sock_str).exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        proxy_guard = Some((sock_dir, handle));
        Some(sock_str)
    } else {
        None
    };

    let bwrap_args = build_bwrap_args(
        cfg,
        &workdir_guest,
        danger_masks,
        egress_sock_host.as_deref(),
        cmd_and_args,
    )?;

    let mut cmd = Command::new("bwrap");
    cmd.args(&bwrap_args);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let result =
        exec_command_with_timeout(cmd, timeout_dur, max_out, started, backend, cfg.profile).await;
    if let Some((_sock_dir, handle)) = proxy_guard {
        handle.abort();
    }
    drop(scratch_dir);
    result
}

async fn exec_command_with_timeout(
    mut cmd: Command,
    timeout_dur: std::time::Duration,
    max_out: usize,
    started: Instant,
    backend: String,
    profile: SandboxProfile,
) -> Result<SandboxResult, SandboxError> {
    let mut child = cmd.spawn().map_err(SandboxError::Io)?;

    #[cfg(windows)]
    let job = child
        .raw_handle()
        .and_then(|h| win_job::JobGuard::assign_process(h as _));

    #[cfg(unix)]
    let child_pid = child.id();

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let stdout_task = tokio::spawn(async move {
        match stdout_pipe {
            Some(p) => read_bounded_stream(p, max_out).await,
            None => (String::new(), false),
        }
    });
    let stderr_task = tokio::spawn(async move {
        match stderr_pipe {
            Some(p) => read_bounded_stream(p, max_out).await,
            None => (String::new(), false),
        }
    });

    let wait_res = tokio::time::timeout(timeout_dur, child.wait()).await;
    let (timed_out, exit_code) = match wait_res {
        Ok(Ok(status)) => (false, status.code().unwrap_or(-1)),
        Ok(Err(e)) => {
            stdout_task.abort();
            stderr_task.abort();
            return Err(SandboxError::Io(e));
        }
        Err(_) => {
            #[cfg(windows)]
            if let Some(j) = &job {
                j.terminate();
            }
            #[cfg(unix)]
            if let Some(pid) = child_pid {
                unsafe {
                    let _ = libc::killpg(pid as i32, libc::SIGKILL);
                }
            }
            let _ = child.kill().await;
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), child.wait()).await;
            (true, -1)
        }
    };

    let (stdout, stdout_truncated) = tokio::time::timeout(std::time::Duration::from_secs(2), stdout_task)
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default();
    let (stderr, stderr_truncated) = tokio::time::timeout(std::time::Duration::from_secs(2), stderr_task)
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default();

    Ok(SandboxResult {
        exit_code,
        timed_out,
        stdout,
        stderr,
        stdout_truncated,
        stderr_truncated,
        duration_ms: started.elapsed().as_millis() as u64,
        backend,
        profile,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn bwrap_argv_invariants_and_mask_ordering() {
        let cfg = SandboxConfig::default();
        let masks = vec![
            DangerMask {
                rel_path: ".env".to_owned(),
                kind: DangerMaskKind::File,
            },
            DangerMask {
                rel_path: ".git/hooks".to_owned(),
                kind: DangerMaskKind::Dir,
            },
        ];
        let cmd = vec!["/usr/bin/echo".to_owned(), "hello; rm -rf /".to_owned()];
        let args = build_bwrap_args(&cfg, "/tmp/work", &masks, None, &cmd).unwrap();

        assert!(args.contains(&"--unshare-all".to_owned()));
        assert!(args.contains(&"--die-with-parent".to_owned()));
        assert!(args.contains(&"--new-session".to_owned()));
        assert!(args.contains(&"--clearenv".to_owned()));

        // Never mount /mnt, /run/WSL, /home, /root, or /etc/resolv.conf.
        for forbidden in ["/mnt", "/mnt/c", "/run/WSL", "/home", "/root", "/etc/resolv.conf"] {
            assert!(
                !args.iter().any(|a| a == forbidden),
                "forbidden mount path '{forbidden}' found in {args:?}"
            );
        }

        // Danger masks MUST appear AFTER `--bind /tmp/work /work`.
        let work_idx = args.iter().position(|a| a == "/work").unwrap();
        let env_mask_idx = args.iter().position(|a| a == "/work/.env").unwrap();
        let hooks_mask_idx = args.iter().position(|a| a == "/work/.git/hooks").unwrap();
        assert!(env_mask_idx > work_idx);
        assert!(hooks_mask_idx > work_idx);

        // Discrete `-- <cmd> [args...]` with zero shell wrapping in offline mode.
        let sep = args.iter().position(|a| a == "--").unwrap();
        assert_eq!(&args[sep + 1..], cmd.as_slice());
    }

    #[test]
    fn bwrap_rejects_empty_and_nul_commands() {
        let cfg = SandboxConfig::default();
        assert!(build_bwrap_args(&cfg, "/tmp/work", &[], None, &[]).is_err());
        assert!(build_bwrap_args(&cfg, "/tmp/work", &[], None, &["".to_owned()]).is_err());
        assert!(build_bwrap_args(
            &cfg,
            "/tmp/work",
            &[],
            None,
            &["echo".to_owned(), "a\0b".to_owned()]
        )
        .is_err());
    }

    #[tokio::test]
    async fn bounded_stream_truncates_and_fences_safely() {
        let spam = "A".repeat(4096) + ">>> breakout <<<";
        let (out, truncated) = read_bounded_stream(Cursor::new(spam.as_bytes()), 1024).await;
        assert!(truncated);
        assert_eq!(out.len(), 1024);

        let res = SandboxResult {
            exit_code: 0,
            timed_out: false,
            stdout: "hello >>>>> <<< world".to_owned(),
            stderr: String::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            duration_ms: 1,
            backend: "test".to_owned(),
            profile: SandboxProfile::OfflineScratch,
        };
        let fenced = res.fenced_output(1024);
        assert!(fenced.content.starts_with("<<<\n"));
        assert!(fenced.content.ends_with("\n>>>"));
        let inner = fenced
            .content
            .strip_prefix("<<<\n")
            .unwrap()
            .strip_suffix("\n>>>")
            .unwrap();
        assert!(!inner.contains("<<<") && !inner.contains(">>>"));
    }
}
