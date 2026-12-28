use crate::policy::{DangerMask, DangerMaskKind, SandboxConfig, SandboxError, SandboxProfile};
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_core::text::{fence_untrusted, FencedContent};
use serde::{Deserialize, Serialize};
use std::process::Stdio;
use std::time::Instant;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

pub const EGRESS_SOCK_GUEST_PATH: &str = "/run/rusty-egress.sock";
pub const TMP_SIZE_LIMIT_BYTES: &str = "67108864"; // 64 MiB
/// Grace buffer added to the Linux-side `timeout` backstop in WSL2 so the
/// host's `tokio::time::timeout` is always authoritative for `timed_out = true`
/// and suppressing sync-back, while Linux `timeout` still kills orphans if
/// `wsl.exe` terminates unexpectedly.
pub const WSL_LINUX_TIMEOUT_GRACE_SECS: u64 = 5;

#[cfg(any(windows, test))]
pub(crate) fn compute_wsl_linux_timeout_secs(timeout_dur: std::time::Duration) -> u64 {
    let ceil_secs = timeout_dur
        .as_millis()
        .saturating_add(999)
        .checked_div(1000)
        .unwrap_or(1)
        .max(1) as u64;
    ceil_secs.saturating_add(WSL_LINUX_TIMEOUT_GRACE_SECS)
}

/// RAII guard that aborts a spawned Tokio task if dropped early (e.g., on
/// async cancellation or error return).
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[cfg(unix)]
struct ProcessGroupGuard(Option<i32>);

#[cfg(unix)]
impl ProcessGroupGuard {
    fn new(pid: Option<u32>) -> Self {
        Self(pid.map(|p| p as i32))
    }

    fn kill_now(&self) {
        if let Some(pgid) = self.0 {
            unsafe {
                let _ = libc::killpg(pgid, libc::SIGKILL);
            }
        }
    }

    fn disarm(&mut self) {
        self.0 = None;
    }
}

#[cfg(unix)]
impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Recursively restores `0o700` on directories without following symlinks so
/// host cleanup succeeds even if the guest ran `chmod 000` inside `/work`.
#[cfg(any(target_os = "linux", all(unix, test)))]
fn restore_dir_permissions_no_symlinks(dir: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    let Ok(meta) = std::fs::symlink_metadata(dir) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return;
    }
    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(m) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if m.file_type().is_symlink() {
            continue;
        }
        if m.is_dir() {
            restore_dir_permissions_no_symlinks(&path);
        }
    }
}

#[cfg(target_os = "linux")]
struct StagedDirGuard(Option<tempfile::TempDir>);

#[cfg(target_os = "linux")]
impl StagedDirGuard {
    fn path(&self) -> Option<&std::path::Path> {
        self.0.as_ref().map(|d| d.path())
    }
}

#[cfg(target_os = "linux")]
impl Drop for StagedDirGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.0.take() {
            restore_dir_permissions_no_symlinks(dir.path());
            drop(dir);
        }
    }
}

#[cfg(target_os = "linux")]
struct ProxyGuard {
    _sock_dir: tempfile::TempDir,
    _task: AbortOnDrop<()>,
}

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
/// binary name). When `workdir_guest` is `None`, mounts a size-capped 64 MiB
/// `tmpfs` at `/work` directly inside the sandbox namespace. Thoroughly
/// unit-tested for anti-escape invariants.
pub fn build_bwrap_args(
    cfg: &SandboxConfig,
    workdir_guest: Option<&str>,
    danger_masks: &[DangerMask],
    egress_sock_host: Option<&str>,
    cmd_and_args: &[String],
) -> Result<Vec<String>, SandboxError> {
    let (_hosts, _canon) = cfg.validate()?;
    validate_command(cmd_and_args)?;
    if let Some(dir) = workdir_guest {
        if dir.is_empty() || dir.contains('\0') {
            return Err(SandboxError::InvalidConfig(
                "workdir_guest must be non-empty without NUL bytes".to_owned(),
            ));
        }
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

    // Workdir mount: size-capped tmpfs scratch when `workdir_guest` is `None`,
    // otherwise bind-mount the staged workdir.
    match workdir_guest {
        Some(guest_dir) => {
            let bind_flag = if cfg.workdir_writable {
                "--bind"
            } else {
                "--ro-bind"
            };
            args.push(bind_flag.to_owned());
            args.push(guest_dir.to_owned());
            args.push("/work".to_owned());
        }
        None => {
            args.extend(["--size", TMP_SIZE_LIMIT_BYTES, "--tmpfs", "/work"].map(str::to_owned));
            if !cfg.workdir_writable {
                args.extend(["--remount-ro", "/work"].map(str::to_owned));
            }
        }
    }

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
        .args([
            "-d",
            distro,
            "--exec",
            "sh",
            "-c",
            r#"chmod -R u+rwx -- "$1" 2>/dev/null || true; rm -rf -- "$1""#,
            "_",
            stage_dir,
        ])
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
    // Strictly higher than Windows' `tokio::time::timeout` so Windows is always
    // authoritative for `timed_out = true` and suppressing sync-back.
    let linux_timeout_secs = compute_wsl_linux_timeout_secs(timeout_dur).to_string();

    // If a Windows workdir is provided, stage ONLY vetted regular files into a
    // clean Linux-native ext4 directory inside WSL2 (never bind-mounting DrvFs).
    // When no workdir is provided, bwrap mounts a 64 MiB tmpfs directly at /work.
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

    let workdir_guest = staged_dir.as_ref().map(|(_root, work)| work.as_str());

    let exec_res = if cfg.profile == SandboxProfile::EgressProxy {
        run_wsl_egress(
            cfg,
            normalized_hosts,
            workdir_guest,
            cmd_and_args,
            timeout_dur,
            &linux_timeout_secs,
            max_out,
            started,
            backend,
        )
        .await
    } else {
        let bwrap_args = build_bwrap_args(cfg, workdir_guest, &[], None, cmd_and_args)?;
        let mut cmd = Command::new("wsl.exe");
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
    workdir_guest: Option<&str>,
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
    // trap with chmod-before-rm, sentinel substitution stopped at `--`, and
    // Linux-side `timeout` backstop.
    let script = r#"set -f
TIMEOUT_SECS="$1"; shift
SOCK_DIR="$(mktemp -d /tmp/rusty-egress-XXXXXX)"
chmod 0700 "$SOCK_DIR"
SOCK="$SOCK_DIR/egress.sock"
PROXY_PID=""
cleanup() {
    if [ -n "$PROXY_PID" ]; then
        kill "$PROXY_PID" 2>/dev/null || true
    fi
    chmod -R u+rwx -- "$SOCK_DIR" 2>/dev/null || true
    rm -rf -- "$SOCK_DIR"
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
SOCK_PLACEHOLDER="$1"; shift
i=0
n=$#
seen_sep=0
while [ "$i" -lt "$n" ]; do
    arg="$1"; shift
    if [ "$seen_sep" -eq 0 ] && [ "$arg" = "--" ]; then
        seen_sep=1
        set -- "$@" "$arg"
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
    // filters instead. When no workdir is specified, mount a 64 MiB tmpfs at /work.
    let staged_workdir = match canon_workdir {
        Some(host_dir) => {
            let tar_bytes = crate::tar_stage::pack_workdir_to_tar(host_dir)?;
            let stage = tempfile::TempDir::new()?;
            std::fs::set_permissions(stage.path(), std::fs::Permissions::from_mode(0o700))?;
            crate::tar_stage::unpack_safe_tar_to_workdir(&tar_bytes, stage.path())?;
            StagedDirGuard(Some(stage))
        }
        None => StagedDirGuard(None),
    };
    let workdir_guest = staged_workdir
        .path()
        .map(|p| p.to_string_lossy().into_owned());

    let mut proxy_guard: Option<ProxyGuard> = None;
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
        let guard = ProxyGuard {
            _sock_dir: sock_dir,
            _task: AbortOnDrop(handle),
        };
        match tokio::time::timeout(std::time::Duration::from_secs(3), rx).await {
            Ok(Ok(())) => {}
            _ => {
                drop(guard);
                return Err(SandboxError::BwrapUnavailable(
                    "egress proxy UDS failed to become ready".to_owned(),
                ));
            }
        }
        proxy_guard = Some(guard);
        Some(sock_str)
    } else {
        None
    };

    let bwrap_args = build_bwrap_args(
        cfg,
        workdir_guest.as_deref(),
        &[],
        egress_sock_host.as_deref(),
        cmd_and_args,
    )?;

    let mut cmd = Command::new("bwrap");
    cmd.args(&bwrap_args);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.kill_on_drop(true);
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
    drop(proxy_guard);

    // Sync back filtered files ONLY if writable and execution did not time out.
    if let (Some(host_dir), Some(stage_path)) = (canon_workdir, staged_workdir.path()) {
        if cfg.workdir_writable {
            if let Ok(ref res) = result {
                if !res.timed_out {
                    let out_tar = crate::tar_stage::pack_sync_back_tar(stage_path)?;
                    crate::tar_stage::unpack_safe_tar_to_workdir(&out_tar, host_dir)?;
                }
            }
        }
    }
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
    cmd.kill_on_drop(true);
    let mut child = cmd.spawn().map_err(SandboxError::Io)?;

    #[cfg(windows)]
    let job = child
        .raw_handle()
        .and_then(|h| win_job::JobGuard::assign_process(h as _));

    #[cfg(unix)]
    let mut pg_guard = ProcessGroupGuard::new(child.id());

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let mut stdout_task = AbortOnDrop(tokio::spawn(async move {
        match stdout_pipe {
            Some(p) => read_bounded_stream(p, max_out).await,
            None => (String::new(), false),
        }
    }));
    let mut stderr_task = AbortOnDrop(tokio::spawn(async move {
        match stderr_pipe {
            Some(p) => read_bounded_stream(p, max_out).await,
            None => (String::new(), false),
        }
    }));

    let wait_res = tokio::time::timeout(timeout_dur, child.wait()).await;
    let (timed_out, exit_code) = match wait_res {
        Ok(Ok(status)) => {
            #[cfg(unix)]
            pg_guard.disarm();
            (false, status.code().unwrap_or(-1))
        }
        Ok(Err(e)) => {
            return Err(SandboxError::Io(e));
        }
        Err(_) => {
            #[cfg(windows)]
            if let Some(j) = &job {
                j.terminate();
            }
            #[cfg(unix)]
            pg_guard.kill_now();
            let _ = child.kill().await;
            let reaped =
                tokio::time::timeout(std::time::Duration::from_secs(2), child.wait()).await;
            #[cfg(unix)]
            if matches!(reaped, Ok(Ok(_))) {
                pg_guard.disarm();
            }
            #[cfg(not(unix))]
            let _ = reaped;
            (true, -1)
        }
    };

    let (stdout, stdout_truncated) =
        match tokio::time::timeout(std::time::Duration::from_secs(2), &mut stdout_task.0).await {
            Ok(Ok(v)) => v,
            _ => {
                stdout_task.0.abort();
                (String::new(), false)
            }
        };
    let (stderr, stderr_truncated) =
        match tokio::time::timeout(std::time::Duration::from_secs(2), &mut stderr_task.0).await {
            Ok(Ok(v)) => v,
            _ => {
                stderr_task.0.abort();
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
        let args = build_bwrap_args(&cfg, Some("/tmp/work"), &masks, None, &cmd).unwrap();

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
        assert!(build_bwrap_args(&cfg, Some("/tmp/work"), &[], None, &[]).is_err());
        assert!(build_bwrap_args(&cfg, Some("/tmp/work"), &[], None, &["".to_owned()]).is_err());
        assert!(build_bwrap_args(
            &cfg,
            Some("/tmp/work"),
            &[],
            None,
            &["echo".to_owned(), "a\0b".to_owned()]
        )
        .is_err());
    }

    #[test]
    fn bwrap_scratch_workdir_uses_size_capped_tmpfs() {
        let cfg = SandboxConfig::default();
        let cmd = vec!["/usr/bin/true".to_owned()];
        let args = build_bwrap_args(&cfg, None, &[], None, &cmd).unwrap();
        let has_work_tmpfs = args
            .windows(4)
            .any(|w| w == ["--size", TMP_SIZE_LIMIT_BYTES, "--tmpfs", "/work"]);
        assert!(
            has_work_tmpfs,
            "expected size-capped tmpfs for /work in {args:?}"
        );
        assert!(
            !args.iter().any(|a| a == "--bind"),
            "scratch mode must not bind-mount a host dir: {args:?}"
        );
    }

    #[test]
    fn wsl_linux_timeout_adds_grace_buffer_over_subsecond_durations() {
        use std::time::Duration;
        assert_eq!(
            compute_wsl_linux_timeout_secs(Duration::from_millis(0)),
            1 + WSL_LINUX_TIMEOUT_GRACE_SECS
        );
        assert_eq!(
            compute_wsl_linux_timeout_secs(Duration::from_millis(500)),
            1 + WSL_LINUX_TIMEOUT_GRACE_SECS
        );
        assert_eq!(
            compute_wsl_linux_timeout_secs(Duration::from_secs(1)),
            1 + WSL_LINUX_TIMEOUT_GRACE_SECS
        );
        assert_eq!(
            compute_wsl_linux_timeout_secs(Duration::from_millis(1001)),
            2 + WSL_LINUX_TIMEOUT_GRACE_SECS
        );
        assert_eq!(
            compute_wsl_linux_timeout_secs(Duration::from_millis(1500)),
            2 + WSL_LINUX_TIMEOUT_GRACE_SECS
        );
        assert_eq!(
            compute_wsl_linux_timeout_secs(Duration::from_secs(30)),
            30 + WSL_LINUX_TIMEOUT_GRACE_SECS
        );
        for ms in [1u64, 500, 1000, 1001, 1500, 2999, 30_000, 600_000] {
            let d = Duration::from_millis(ms);
            let secs = compute_wsl_linux_timeout_secs(d);
            assert!(
                Duration::from_secs(secs) >= d + Duration::from_secs(WSL_LINUX_TIMEOUT_GRACE_SECS),
                "linux timeout {secs}s does not provide full grace buffer over {d:?}"
            );
        }
    }

    #[tokio::test]
    async fn abort_on_drop_cancels_background_task() {
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let _hold = tx;
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        });
        let guard = AbortOnDrop(handle);
        drop(guard);
        // Once the task is aborted, `tx` is dropped and `rx` resolves with Err.
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(2), rx)
                .await
                .is_ok_and(|r| r.is_err()),
            "expected AbortOnDrop to abort background task promptly"
        );
    }

    #[cfg(unix)]
    #[test]
    fn restore_dir_permissions_recovers_chmod_000_dirs_without_following_symlinks() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::TempDir::new().unwrap();
        let outside = tempfile::TempDir::new().unwrap();
        let outside_sub = outside.path().join("keep_mode");
        std::fs::create_dir_all(&outside_sub).unwrap();
        std::fs::set_permissions(&outside_sub, std::fs::Permissions::from_mode(0o500)).unwrap();

        let sub = tmp.path().join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("file.txt"), "data").unwrap();
        std::os::unix::fs::symlink(&outside_sub, tmp.path().join("ext_link")).unwrap();
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o000)).unwrap();

        restore_dir_permissions_no_symlinks(tmp.path());
        assert!(std::fs::read_dir(&sub).is_ok());
        // Symlink target permissions must remain untouched.
        let outside_mode = std::fs::metadata(&outside_sub)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(outside_mode, 0o500);
        // Restore outside_sub so TempDir cleanup succeeds cleanly.
        std::fs::set_permissions(&outside_sub, std::fs::Permissions::from_mode(0o700)).unwrap();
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
