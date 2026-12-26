use crate::policy::{DangerMask, DangerMaskKind, SandboxConfig, SandboxError, SandboxProfile};
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_core::text::{fence_untrusted, FencedContent};
use serde::{Deserialize, Serialize};
use std::process::Stdio;
use std::time::Instant;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

pub const SCRATCH_PLACEHOLDER: &str = "__RUSTY_AI_SBX_SCRATCH__";
pub const EGRESS_SOCK_GUEST_PATH: &str = "/run/rusty-egress.sock";
pub const TMP_SIZE_LIMIT_BYTES: &str = "67108864"; // 64 MiB

/// Fixed POSIX wrapper executed inside WSL2 for scratch/offline invocations.
/// Replaces `__RUSTY_AI_SBX_SCRATCH__` ONLY before `--`, runs `bwrap` under
/// Linux `timeout --kill-after=2s <secs>`, disables globbing (`set -f`), and
/// cleans up `$SBX_DIR` then exits with the proper status on `HUP INT TERM EXIT`.
#[cfg(windows)]
const WSL_SCRATCH_WRAPPER: &str = r#"set -f
TIMEOUT_SECS="$1"; shift
PLACEHOLDER="$1"; shift
SBX_DIR="$(mktemp -d /tmp/rusty-sbx-XXXXXX)"
cleanup() { rm -rf "$SBX_DIR"; }
on_exit() { status=$?; trap - EXIT; cleanup; exit "$status"; }
on_signal() { status="$1"; trap - HUP INT TERM EXIT; cleanup; exit "$status"; }
trap on_exit EXIT
trap 'on_signal 129' HUP
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
i=0
n=$#
seen_sep=0
while [ "$i" -lt "$n" ]; do
    arg="$1"; shift
    if [ "$seen_sep" -eq 0 ] && [ "$arg" = "--" ]; then
        seen_sep=1
        set -- "$@" "$arg"
    elif [ "$seen_sep" -eq 0 ] && [ "$arg" = "$PLACEHOLDER" ]; then
        set -- "$@" "$SBX_DIR"
    else
        set -- "$@" "$arg"
    fi
    i=$((i + 1))
done
timeout --kill-after=2s "$TIMEOUT_SECS" bwrap "$@""#;

/// Fixed POSIX wrapper run *inside* the bwrap jail when `EgressProxy` is enabled.
/// Starts `socat` forwarding `127.0.0.1:3128` -> `/run/rusty-egress.sock`, waits
/// briefly using a POSIX-portable `socat` probe (works on both `dash` and `bash`),
/// then replaces the shell with `exec -- "$@"` (safe even if cmd starts with `-`).
const GUEST_SOCAT_BRIDGE: &str = r#"socat TCP-LISTEN:3128,bind=127.0.0.1,fork,reuseaddr UNIX-CONNECT:/run/rusty-egress.sock >/dev/null 2>&1 &
i=0
while [ "$i" -lt 40 ]; do
    if socat -u /dev/null TCP:127.0.0.1:3128 >/dev/null 2>&1; then
        break
    fi
    sleep 0.05
    i=$((i + 1))
done
exec -- "$@""#;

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
    /// Secret-redacts and wraps combined stdout/stderr in balanced `<<< ... >>>`
    /// untrusted fences.
    pub fn fenced_output(&self, max_bytes: usize) -> FencedContent {
        let combined = if self.stderr.is_empty() {
            self.stdout.clone()
        } else if self.stdout.is_empty() {
            self.stderr.clone()
        } else {
            format!("{}\n--- stderr ---\n{}", self.stdout, self.stderr)
        };
        let redacted = redact_secret_like(&combined);
        fence_untrusted(&redacted.redacted_text, max_bytes)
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

    // User-allowlisted environment variables FIRST (already validated & secret-scanned).
    for (k, v) in &cfg.env_allowlist {
        args.push("--setenv".to_owned());
        args.push(k.clone());
        args.push(v.clone());
    }

    // Fixed minimal environment emitted AFTER env_allowlist so they can never be overridden.
    args.extend(["--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin"].map(str::to_owned));
    args.extend(["--setenv", "HOME", "/work"].map(str::to_owned));
    args.extend(["--setenv", "TMPDIR", "/tmp"].map(str::to_owned));
    args.extend(["--setenv", "LC_ALL", "C.UTF-8"].map(str::to_owned));
    args.extend(["--setenv", "LC_CTYPE", "C.UTF-8"].map(str::to_owned));

    // Minimal read-only OS runtime + CA certs. NEVER mount /mnt, /run/WSL, /home, /root, /etc/resolv.conf.
    args.extend(["--ro-bind", "/usr", "/usr"].map(str::to_owned));
    args.extend(["--symlink", "usr/bin", "/bin"].map(str::to_owned));
    args.extend(["--symlink", "usr/sbin", "/sbin"].map(str::to_owned));
    args.extend(["--symlink", "usr/lib", "/lib"].map(str::to_owned));
    args.extend(["--symlink", "usr/lib64", "/lib64"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/pki", "/etc/pki"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/ssl", "/etc/ssl"].map(str::to_owned));
    args.extend(
        [
            "--ro-bind-try",
            "/etc/ca-certificates",
            "/etc/ca-certificates",
        ]
        .map(str::to_owned),
    );
    args.extend(["--ro-bind-try", "/etc/alternatives", "/etc/alternatives"].map(str::to_owned));
    args.extend(["--ro-bind-try", "/etc/nsswitch.conf", "/etc/nsswitch.conf"].map(str::to_owned));

    args.extend(["--proc", "/proc"].map(str::to_owned));
    args.extend(["--dev", "/dev"].map(str::to_owned));
    args.extend(["--size", TMP_SIZE_LIMIT_BYTES, "--tmpfs", "/tmp"].map(str::to_owned));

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
    // On Linux, `.git` directories are masked on `/work/.git` itself with RO tmpfs so
    // `rename("/work/.git", ...)` returns EBUSY and nested paths remain sealed.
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
                args.push("--size".to_owned());
                args.push("1048576".to_owned());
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

#[cfg(windows)]
async fn wsl_create_stage_dir(distro: &str) -> Result<String, SandboxError> {
    let out = Command::new("wsl.exe")
        .args([
            "-d",
            distro,
            "--exec",
            "sh",
            "-eu",
            "-c",
            r#"d=$(mktemp -d /tmp/rusty-sbx-XXXXXX); mkdir -m 0700 "$d/work"; printf '%s' "$d""#,
        ])
        .output()
        .await
        .map_err(|e| SandboxError::StagingError(format!("mktemp failed: {e}")))?;
    if !out.status.success() {
        return Err(SandboxError::StagingError(
            String::from_utf8_lossy(&out.stderr).trim().to_owned(),
        ));
    }
    let dir = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if !dir.starts_with("/tmp/rusty-sbx-") || dir.contains('\0') || dir.contains('\n') {
        return Err(SandboxError::StagingError(format!(
            "unexpected stage dir '{dir}'"
        )));
    }
    Ok(dir)
}

#[cfg(windows)]
async fn wsl_remove_stage_dir(distro: &str, stage_dir: &str) {
    let _ = Command::new("wsl.exe")
        .args(["-d", distro, "--exec", "rm", "-rf", "--", stage_dir])
        .status()
        .await;
}

#[cfg(windows)]
async fn wsl_push_tar(
    distro: &str,
    stage_work: &str,
    tar_bytes: &[u8],
) -> Result<(), SandboxError> {
    use tokio::io::AsyncWriteExt;
    let mut child = Command::new("wsl.exe")
        .args(["-d", distro, "--exec", "tar", "-xf", "-", "-C", stage_work])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| SandboxError::StagingError(format!("failed to spawn tar -xf: {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(tar_bytes).await.map_err(|e| {
            SandboxError::StagingError(format!("failed to stream tar into WSL2: {e}"))
        })?;
        let _ = stdin.shutdown().await;
    }
    let out = child
        .wait_with_output()
        .await
        .map_err(|e| SandboxError::StagingError(format!("tar -xf wait failed: {e}")))?;
    if !out.status.success() {
        return Err(SandboxError::StagingError(format!(
            "tar -xf failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(())
}

#[cfg(windows)]
async fn wsl_pull_tar(distro: &str, stage_work: &str) -> Result<Vec<u8>, SandboxError> {
    let mut child = Command::new("wsl.exe")
        .args([
            "-d",
            distro,
            "--exec",
            "tar",
            "--format=ustar",
            "-cf",
            "-",
            "-C",
            stage_work,
            ".",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| SandboxError::StagingError(format!("tar -cf failed: {e}")))?;
    let mut stdout = child.stdout.take().ok_or_else(|| {
        SandboxError::StagingError("tar -cf did not expose stdout pipe".to_owned())
    })?;
    let stderr_pipe = child.stderr.take();
    let stderr_task = tokio::spawn(async move {
        match stderr_pipe {
            Some(p) => read_bounded_stream(p, 64 * 1024).await.0,
            None => String::new(),
        }
    });

    let mut out: Vec<u8> = Vec::new();
    let mut buf = [0u8; 16 * 1024];
    let mut exceeded = false;
    loop {
        match stdout.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                let fits = out
                    .len()
                    .checked_add(n)
                    .is_some_and(|len| len <= crate::tar_stage::MAX_TAR_BYTES);
                if !fits {
                    exceeded = true;
                    break;
                }
                out.extend_from_slice(&buf[..n]);
            }
            Err(e) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                let _ = stderr_task.await;
                return Err(SandboxError::StagingError(format!(
                    "failed reading tar from WSL2: {e}"
                )));
            }
        }
    }
    if exceeded {
        let _ = child.kill().await;
        let _ = child.wait().await;
        let _ = stderr_task.await;
        return Err(SandboxError::StagingError(format!(
            "sync-back tar exceeds maximum size ({} bytes)",
            crate::tar_stage::MAX_TAR_BYTES
        )));
    }
    let status = child
        .wait()
        .await
        .map_err(|e| SandboxError::StagingError(format!("tar -cf wait failed: {e}")))?;
    let stderr = stderr_task.await.unwrap_or_default();
    if !status.success() {
        return Err(SandboxError::StagingError(format!(
            "tar -cf failed: {}",
            stderr.trim()
        )));
    }
    Ok(out)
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

    // Both Windows (WSL2 ext4 staging) and Linux (private filtered staging copy)
    // exclude danger paths before entering bwrap and sync back with filters, so
    // no VFS danger masks over a host bind mount are passed at runtime.
    #[cfg(windows)]
    {
        run_sandboxed_wsl(
            cfg,
            &normalized_hosts,
            canon_workdir.as_deref(),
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
            cmd_and_args,
            timeout_dur,
            max_out,
        )
        .await
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (normalized_hosts, canon_workdir, timeout_dur, max_out);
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
    cmd_and_args: &[String],
    timeout_dur: std::time::Duration,
    max_out: usize,
) -> Result<SandboxResult, SandboxError> {
    let backend = format!("wsl2:{}", cfg.wsl_distro);
    let started = Instant::now();
    let linux_timeout_secs = timeout_dur.as_secs().max(1).to_string();

    // If a Windows workdir is provided, stage ONLY vetted regular files into a
    // clean Linux-native ext4 directory inside WSL2 (never bind-mounting DrvFs).
    let staged_dir = if let Some(win_dir) = canon_workdir {
        let tar_bytes = crate::tar_stage::pack_workdir_to_tar(win_dir)?;
        let stage_root = wsl_create_stage_dir(&cfg.wsl_distro).await?;
        let stage_work = format!("{stage_root}/work");
        if let Err(e) = wsl_push_tar(&cfg.wsl_distro, &stage_work, &tar_bytes).await {
            wsl_remove_stage_dir(&cfg.wsl_distro, &stage_root).await;
            return Err(e);
        }
        Some((stage_root, stage_work))
    } else {
        None
    };

    let workdir_guest = match &staged_dir {
        Some((_root, work)) => work.clone(),
        None => SCRATCH_PLACEHOLDER.to_owned(),
    };

    let exec_res = if cfg.profile == SandboxProfile::EgressProxy {
        run_wsl_egress(
            cfg,
            normalized_hosts,
            &workdir_guest,
            cmd_and_args,
            timeout_dur,
            &linux_timeout_secs,
            max_out,
            started,
            backend,
        )
        .await
    } else {
        let bwrap_args = build_bwrap_args(cfg, &workdir_guest, &[], None, cmd_and_args)?;
        let mut cmd = Command::new("wsl.exe");
        if staged_dir.is_none() {
            cmd.args([
                "-d",
                &cfg.wsl_distro,
                "--exec",
                "sh",
                "-eu",
                "-c",
                WSL_SCRATCH_WRAPPER,
                "_",
                &linux_timeout_secs,
                SCRATCH_PLACEHOLDER,
            ]);
            cmd.args(&bwrap_args);
        } else {
            cmd.args([
                "-d",
                &cfg.wsl_distro,
                "--exec",
                "timeout",
                "--kill-after=2s",
                &linux_timeout_secs,
                "bwrap",
            ]);
            cmd.args(&bwrap_args);
        }
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        exec_command_with_timeout(cmd, timeout_dur, max_out, started, backend, cfg.profile).await
    };

    // Sync back safe regular files ONLY if writable and execution did not time out.
    if let Some((stage_root, stage_work)) = staged_dir {
        if let (Ok(ref res), Some(win_dir)) = (&exec_res, canon_workdir) {
            if cfg.workdir_writable && !res.timed_out {
                let out_tar = match wsl_pull_tar(&cfg.wsl_distro, &stage_work).await {
                    Ok(tar) => tar,
                    Err(e) => {
                        wsl_remove_stage_dir(&cfg.wsl_distro, &stage_root).await;
                        return Err(e);
                    }
                };
                if let Err(e) = crate::tar_stage::unpack_safe_tar_to_workdir(&out_tar, win_dir) {
                    wsl_remove_stage_dir(&cfg.wsl_distro, &stage_root).await;
                    return Err(e);
                }
            }
        }
        wsl_remove_stage_dir(&cfg.wsl_distro, &stage_root).await;
    }

    exec_res
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
async fn run_wsl_egress(
    cfg: &SandboxConfig,
    normalized_hosts: &[String],
    workdir_guest: &str,
    cmd_and_args: &[String],
    timeout_dur: std::time::Duration,
    linux_timeout_secs: &str,
    max_out: usize,
    started: Instant,
    backend: String,
) -> Result<SandboxResult, SandboxError> {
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
        workdir_guest,
        &[],
        Some("__RUSTY_AI_EGRESS_SOCK__"),
        cmd_and_args,
    )?;

    // Fixed POSIX wrapper with `set -f` (no globbing of `*.example.com`),
    // discrete positional args (no unquoted `$HOST_ARGS`), `HUP INT TERM EXIT`
    // trap, sentinel substitution stopped at `--`, and Linux-side `timeout`.
    let script = r#"set -f
TIMEOUT_SECS="$1"; shift
SBX_DIR="$(mktemp -d /tmp/rusty-sbx-XXXXXX)"
SOCK_DIR="$(mktemp -d /tmp/rusty-egress-XXXXXX)"
chmod 0700 "$SOCK_DIR"
SOCK="$SOCK_DIR/egress.sock"
PROXY_PID=""
cleanup() {
    if [ -n "$PROXY_PID" ]; then
        kill "$PROXY_PID" 2>/dev/null || true
    fi
    rm -rf "$SBX_DIR" "$SOCK_DIR"
}
on_exit() { status=$?; trap - EXIT; cleanup; exit "$status"; }
on_signal() { status="$1"; trap - HUP INT TERM EXIT; cleanup; exit "$status"; }
trap on_exit EXIT
trap 'on_signal 129' HUP
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
HELPER="$1"; shift
N_HOSTS="$1"; shift
# Collect discrete --allow-host args in a separate subshell to avoid globbing/splitting.
(
    j=0
    while [ "$j" -lt "$N_HOSTS" ]; do
        h="$1"; shift
        set -- "$@" --allow-host "$h"
        j=$((j + 1))
    done
    # Drop remaining bwrap args after N_HOSTS inside this subshell.
    k=0
    total=$#
    keep=$((N_HOSTS * 2))
    drop=$((total - keep))
    while [ "$k" -lt "$drop" ]; do
        shift
        k=$((k + 1))
    done
    exec "$HELPER" sandbox proxy-serve --socket "$SOCK" "$@" >/dev/null 2>&1
) &
PROXY_PID=$!
# Advance past the N_HOSTS arguments in the parent shell.
j=0
while [ "$j" -lt "$N_HOSTS" ]; do
    shift
    j=$((j + 1))
done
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
seen_sep=0
while [ "$i" -lt "$n" ]; do
    arg="$1"; shift
    if [ "$seen_sep" -eq 0 ] && [ "$arg" = "--" ]; then
        seen_sep=1
        set -- "$@" "$arg"
    elif [ "$seen_sep" -eq 0 ] && [ "$arg" = "$PLACEHOLDER" ]; then
        set -- "$@" "$SBX_DIR"
    elif [ "$seen_sep" -eq 0 ] && [ "$arg" = "$SOCK_PLACEHOLDER" ]; then
        set -- "$@" "$SOCK"
    else
        set -- "$@" "$arg"
    fi
    i=$((i + 1))
done
timeout --kill-after=2s "$TIMEOUT_SECS" bwrap "$@""#;

    let mut cmd = Command::new("wsl.exe");
    cmd.args([
        "-d",
        &cfg.wsl_distro,
        "--exec",
        "sh",
        "-eu",
        "-c",
        script,
        "_",
    ]);
    cmd.arg(linux_timeout_secs);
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
    exec_command_with_timeout(cmd, timeout_dur, max_out, started, backend, cfg.profile).await
}

#[cfg(target_os = "linux")]
async fn run_sandboxed_linux(
    cfg: &SandboxConfig,
    normalized_hosts: &[String],
    canon_workdir: Option<&std::path::Path>,
    cmd_and_args: &[String],
    timeout_dur: std::time::Duration,
    max_out: usize,
) -> Result<SandboxResult, SandboxError> {
    use std::os::unix::fs::PermissionsExt;

    let backend = "linux:bwrap".to_owned();
    let started = Instant::now();

    // Never bind-mount the host workdir directly: per-path `.git` masks over a
    // writable host bind can be bypassed by renaming a parent directory. Stage
    // a filtered private copy (same tar filters as Windows) and sync back with
    // filters instead.
    let staged_workdir = match canon_workdir {
        Some(host_dir) => {
            let tar_bytes = crate::tar_stage::pack_workdir_to_tar(host_dir)?;
            let stage = tempfile::TempDir::new()?;
            std::fs::set_permissions(stage.path(), std::fs::Permissions::from_mode(0o700))?;
            crate::tar_stage::unpack_safe_tar_to_workdir(&tar_bytes, stage.path())?;
            Some(stage)
        }
        None => None,
    };
    let scratch_dir = if canon_workdir.is_none() {
        let scratch = tempfile::TempDir::new()?;
        std::fs::set_permissions(scratch.path(), std::fs::Permissions::from_mode(0o700))?;
        Some(scratch)
    } else {
        None
    };
    let workdir_guest = match (&staged_workdir, &scratch_dir) {
        (Some(stage), _) => stage.path().to_string_lossy().into_owned(),
        (None, Some(scratch)) => scratch.path().to_string_lossy().into_owned(),
        (None, None) => {
            return Err(SandboxError::BwrapUnavailable(
                "missing staged or scratch workdir".to_owned(),
            ))
        }
    };

    let mut proxy_guard: Option<(tempfile::TempDir, tokio::task::JoinHandle<()>)> = None;
    let egress_sock_host = if cfg.profile == SandboxProfile::EgressProxy {
        let sock_dir = tempfile::TempDir::new()?;
        std::fs::set_permissions(sock_dir.path(), std::fs::Permissions::from_mode(0o700))?;
        let sock_path = sock_dir.path().join("egress.sock");
        let sock_str = sock_path.to_string_lossy().into_owned();
        let policy = crate::egress::EgressPolicy::new(normalized_hosts.to_vec());
        let (tx, rx) = tokio::sync::oneshot::channel();
        let handle = tokio::spawn(async move {
            let _ = crate::egress::EgressProxy::serve_unix_socket_with_ready(
                &sock_path,
                policy,
                Some(tx),
            )
            .await;
        });
        match tokio::time::timeout(std::time::Duration::from_secs(3), rx).await {
            Ok(Ok(())) => {}
            _ => {
                handle.abort();
                return Err(SandboxError::BwrapUnavailable(
                    "egress proxy UDS failed to become ready".to_owned(),
                ));
            }
        }
        proxy_guard = Some((sock_dir, handle));
        Some(sock_str)
    } else {
        None
    };

    let bwrap_args = build_bwrap_args(
        cfg,
        &workdir_guest,
        &[],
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

    // Sync back filtered files ONLY if writable and execution did not time out.
    if let (Some(host_dir), Some(stage)) = (canon_workdir, staged_workdir.as_ref()) {
        if cfg.workdir_writable {
            if let Ok(ref res) = result {
                if !res.timed_out {
                    let out_tar = crate::tar_stage::pack_sync_back_tar(stage.path())?;
                    crate::tar_stage::unpack_safe_tar_to_workdir(&out_tar, host_dir)?;
                }
            }
        }
    }
    drop(scratch_dir);
    drop(staged_workdir);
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

    let mut stdout_task = tokio::spawn(async move {
        match stdout_pipe {
            Some(p) => read_bounded_stream(p, max_out).await,
            None => (String::new(), false),
        }
    });
    let mut stderr_task = tokio::spawn(async move {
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

    let (stdout, stdout_truncated) =
        match tokio::time::timeout(std::time::Duration::from_secs(2), &mut stdout_task).await {
            Ok(Ok(v)) => v,
            _ => {
                stdout_task.abort();
                (String::new(), false)
            }
        };
    let (stderr, stderr_truncated) =
        match tokio::time::timeout(std::time::Duration::from_secs(2), &mut stderr_task).await {
            Ok(Ok(v)) => v,
            _ => {
                stderr_task.abort();
                (String::new(), false)
            }
        };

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
        let mut cfg = SandboxConfig::default();
        cfg.env_allowlist
            .insert("MY_SAFE_VAR".to_owned(), "hello".to_owned());
        let masks = vec![
            DangerMask {
                rel_path: ".env".to_owned(),
                kind: DangerMaskKind::File,
            },
            DangerMask {
                rel_path: ".git".to_owned(),
                kind: DangerMaskKind::Dir,
            },
        ];
        let cmd = vec!["/usr/bin/echo".to_owned(), "hello; rm -rf /".to_owned()];
        let args = build_bwrap_args(&cfg, "/tmp/work", &masks, None, &cmd).unwrap();

        assert!(args.contains(&"--unshare-all".to_owned()));
        assert!(args.contains(&"--die-with-parent".to_owned()));
        assert!(args.contains(&"--new-session".to_owned()));
        assert!(args.contains(&"--clearenv".to_owned()));
        assert!(args.contains(&TMP_SIZE_LIMIT_BYTES.to_owned()));

        // Fixed env vars MUST follow user env_allowlist.
        let user_env_idx = args.iter().position(|a| a == "MY_SAFE_VAR").unwrap();
        let path_env_idx = args.iter().position(|a| a == "PATH").unwrap();
        assert!(path_env_idx > user_env_idx);

        // Never mount /mnt, /run/WSL, /home, /root, or /etc/resolv.conf.
        for forbidden in [
            "/mnt",
            "/mnt/c",
            "/run/WSL",
            "/home",
            "/root",
            "/etc/resolv.conf",
        ] {
            assert!(
                !args.iter().any(|a| a == forbidden),
                "forbidden mount path '{forbidden}' found in {args:?}"
            );
        }

        // Danger masks MUST appear AFTER `--bind /tmp/work /work`.
        let work_idx = args.iter().position(|a| a == "/work").unwrap();
        let env_mask_idx = args.iter().position(|a| a == "/work/.env").unwrap();
        let git_mask_idx = args.iter().position(|a| a == "/work/.git").unwrap();
        assert!(env_mask_idx > work_idx);
        assert!(git_mask_idx > work_idx);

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
    async fn bounded_stream_truncates_redacts_and_fences_safely() {
        let spam = "A".repeat(4096) + ">>> breakout <<<";
        let (out, truncated) = read_bounded_stream(Cursor::new(spam.as_bytes()), 1024).await;
        assert!(truncated);
        assert_eq!(out.len(), 1024);

        let fake_tok = ["sk", "-", "ant", "-", "sandboxOutputSecretABCDEFGHIJ"].concat();
        let res = SandboxResult {
            exit_code: 0,
            timed_out: false,
            stdout: format!("hello >>>>> <<< world {fake_tok}"),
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
        assert!(!fenced.content.contains(&fake_tok));
        let inner = fenced
            .content
            .strip_prefix("<<<\n")
            .unwrap()
            .strip_suffix("\n>>>")
            .unwrap();
        assert!(!inner.contains("<<<") && !inner.contains(">>>"));
    }
}
