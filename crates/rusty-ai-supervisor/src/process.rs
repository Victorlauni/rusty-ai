use crate::error::SupervisorError;
use crate::identity::ProcessIdentity;
use rusty_ai_core::config::strip_verbatim_prefix;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::time::{Duration, Instant};

pub const PROCESS_EXIT_GRACE_MS: u64 = 2_000;

#[derive(Debug, Clone)]
pub struct SpawnConfig {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub env: Vec<(String, String)>,
    pub stdout_log: Option<PathBuf>,
    pub stderr_log: Option<PathBuf>,
}

fn open_append_log(path: &Path) -> Result<File, SupervisorError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(OpenOptions::new().create(true).append(true).open(path)?)
}

fn open_null_read() -> Result<File, SupervisorError> {
    let devnull = if cfg!(windows) { "NUL" } else { "/dev/null" };
    Ok(OpenOptions::new().read(true).open(devnull)?)
}

fn open_null_write() -> Result<File, SupervisorError> {
    let devnull = if cfg!(windows) { "NUL" } else { "/dev/null" };
    Ok(OpenOptions::new().write(true).open(devnull)?)
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::collections::BTreeMap;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::ptr;
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, SetHandleInformation, FILETIME, HANDLE, HANDLE_FLAG_INHERIT,
        INVALID_HANDLE_VALUE, STILL_ACTIVE, WAIT_OBJECT_0,
    };
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, GetExitCodeProcess, GetProcessTimes, OpenProcess, ResumeThread,
        TerminateProcess, WaitForSingleObject, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW,
        CREATE_SUSPENDED, PROCESS_INFORMATION, PROCESS_QUERY_LIMITED_INFORMATION,
        PROCESS_SYNCHRONIZE, PROCESS_TERMINATE, STARTF_USESTDHANDLES, STARTUPINFOW,
    };

    const CREATE_UNICODE_ENVIRONMENT_FLAG: u32 = 0x0000_0400;

    struct OwnedHandle(HANDLE);

    // Win32 process/job/thread handles are thread-safe kernel objects.
    unsafe impl Send for OwnedHandle {}

    impl OwnedHandle {
        fn raw(&self) -> HANDLE {
            self.0
        }
    }

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    fn to_wide_null(s: &OsStr) -> Vec<u16> {
        let mut wide: Vec<u16> = s.encode_wide().collect();
        wide.push(0);
        wide
    }

    fn quote_windows_arg(arg: &str) -> String {
        if !arg.is_empty() && !arg.chars().any(|c| matches!(c, ' ' | '\t' | '"')) {
            return arg.to_owned();
        }
        let mut out = String::with_capacity(arg.len() + 2);
        out.push('"');
        let mut backslashes = 0usize;
        for ch in arg.chars() {
            match ch {
                '\\' => {
                    backslashes += 1;
                }
                '"' => {
                    for _ in 0..(backslashes * 2 + 1) {
                        out.push('\\');
                    }
                    out.push('"');
                    backslashes = 0;
                }
                _ => {
                    for _ in 0..backslashes {
                        out.push('\\');
                    }
                    backslashes = 0;
                    out.push(ch);
                }
            }
        }
        for _ in 0..(backslashes * 2) {
            out.push('\\');
        }
        out.push('"');
        out
    }

    fn build_environment_block(overrides: &[(String, String)]) -> Option<Vec<u16>> {
        if overrides.is_empty() {
            return None;
        }
        // Key by uppercase name to preserve Windows case-insensitive env deduplication.
        let mut map: BTreeMap<String, (String, String)> = BTreeMap::new();
        for (k, v) in std::env::vars() {
            map.insert(k.to_ascii_uppercase(), (k, v));
        }
        for (k, v) in overrides {
            map.insert(k.to_ascii_uppercase(), (k.clone(), v.clone()));
        }
        let mut block: Vec<u16> = Vec::new();
        for (_, (k, v)) in map {
            let entry = format!("{k}={v}");
            block.extend(OsStr::new(&entry).encode_wide());
            block.push(0);
        }
        block.push(0);
        Some(block)
    }

    fn mark_inheritable(file: &File) -> Result<HANDLE, SupervisorError> {
        let handle = file.as_raw_handle() as HANDLE;
        let ok = unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) };
        if ok == 0 {
            let err = unsafe { GetLastError() };
            return Err(SupervisorError::ProcessSpawn(format!(
                "SetHandleInformation failed (Win32 error {err})"
            )));
        }
        Ok(handle)
    }

    fn query_handle_start_time(handle: HANDLE) -> Option<u64> {
        let mut creation = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut exit = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut kernel = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut user = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let ok = unsafe {
            GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) != 0
        };
        if ok {
            Some(((creation.dwHighDateTime as u64) << 32) | (creation.dwLowDateTime as u64))
        } else {
            None
        }
    }

    pub struct ManagedChild {
        job_handle: OwnedHandle,
        process_handle: OwnedHandle,
        identity: ProcessIdentity,
        assigned_before_run: bool,
        stopped: bool,
    }

    impl ManagedChild {
        pub fn identity(&self) -> &ProcessIdentity {
            &self.identity
        }

        pub fn assigned_before_run(&self) -> bool {
            self.assigned_before_run
        }

        pub fn try_wait(&mut self) -> Result<Option<i32>, SupervisorError> {
            let wait = unsafe { WaitForSingleObject(self.process_handle.raw(), 0) };
            if wait == WAIT_OBJECT_0 {
                let mut exit_code: u32 = 0;
                let ok = unsafe { GetExitCodeProcess(self.process_handle.raw(), &mut exit_code) };
                if ok == 0 {
                    let err = unsafe { GetLastError() };
                    return Err(SupervisorError::ProcessControl(format!(
                        "GetExitCodeProcess failed (Win32 error {err})"
                    )));
                }
                self.stopped = true;
                return Ok(Some(exit_code as i32));
            }
            Ok(None)
        }

        pub fn stop(&mut self, grace_ms: u64) -> Result<(), SupervisorError> {
            if self.stopped {
                return Ok(());
            }
            if self.try_wait()?.is_some() {
                return Ok(());
            }
            let term_ok = unsafe { TerminateJobObject(self.job_handle.raw(), 0) };
            if term_ok == 0 {
                let err = unsafe { GetLastError() };
                // Check if the process already exited concurrently.
                if self.try_wait()?.is_some() {
                    return Ok(());
                }
                return Err(SupervisorError::ProcessControl(format!(
                    "TerminateJobObject failed (Win32 error {err})"
                )));
            }
            let wait_ms = grace_ms.min(u32::MAX as u64) as u32;
            let wait = unsafe { WaitForSingleObject(self.process_handle.raw(), wait_ms) };
            if wait == WAIT_OBJECT_0 {
                self.stopped = true;
                Ok(())
            } else {
                Err(SupervisorError::ProcessControl(format!(
                    "child PID {} did not exit within {grace_ms}ms after TerminateJobObject",
                    self.identity.pid
                )))
            }
        }
    }

    pub fn spawn_managed_child(cfg: &SpawnConfig) -> Result<ManagedChild, SupervisorError> {
        let program_clean = strip_verbatim_prefix(&cfg.program);
        let program_str = program_clean.to_str().ok_or_else(|| {
            SupervisorError::ProcessSpawn(format!("non-UTF-8 program path: {:?}", program_clean))
        })?;

        let mut cmdline_parts = Vec::with_capacity(cfg.args.len() + 1);
        cmdline_parts.push(quote_windows_arg(program_str));
        for arg in &cfg.args {
            cmdline_parts.push(quote_windows_arg(arg));
        }
        let cmdline_str = cmdline_parts.join(" ");
        let mut cmdline_wide = to_wide_null(OsStr::new(&cmdline_str));

        let cwd_wide = cfg
            .cwd
            .as_ref()
            .map(|p| strip_verbatim_prefix(p))
            .map(|p| to_wide_null(p.as_os_str()));
        let env_block = build_environment_block(&cfg.env);

        // 1. Create Job Object with KILL_ON_JOB_CLOSE (explicitly omitting BREAKAWAY_OK).
        let raw_job = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
        if raw_job.is_null() {
            let err = unsafe { GetLastError() };
            return Err(SupervisorError::ProcessSpawn(format!(
                "CreateJobObjectW failed (Win32 error {err})"
            )));
        }
        let job = OwnedHandle(raw_job);

        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let info_ok = unsafe {
            SetInformationJobObject(
                job.raw(),
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if info_ok == 0 {
            let err = unsafe { GetLastError() };
            return Err(SupervisorError::ProcessSpawn(format!(
                "SetInformationJobObject failed (Win32 error {err})"
            )));
        }

        // 2. Open stdin/stdout/stderr handles and mark strictly those handles inheritable.
        let stdin_file = open_null_read()?;
        let stdout_file = match &cfg.stdout_log {
            Some(path) => open_append_log(path)?,
            None => open_null_write()?,
        };
        let stderr_file = match &cfg.stderr_log {
            Some(path) => open_append_log(path)?,
            None => open_null_write()?,
        };
        let h_stdin = mark_inheritable(&stdin_file)?;
        let h_stdout = mark_inheritable(&stdout_file)?;
        let h_stderr = mark_inheritable(&stderr_file)?;

        let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
        si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = h_stdin;
        si.hStdOutput = h_stdout;
        si.hStdError = h_stderr;

        let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
        let mut flags = CREATE_SUSPENDED | CREATE_NO_WINDOW;
        let env_ptr = match &env_block {
            Some(block) => {
                flags |= CREATE_UNICODE_ENVIRONMENT_FLAG;
                block.as_ptr().cast()
            }
            None => ptr::null(),
        };
        let cwd_ptr = match &cwd_wide {
            Some(w) => w.as_ptr(),
            None => ptr::null(),
        };

        // 3. Spawn child suspended before any user code executes.
        let created = unsafe {
            CreateProcessW(
                ptr::null(),
                cmdline_wide.as_mut_ptr(),
                ptr::null(),
                ptr::null(),
                1,
                flags,
                env_ptr,
                cwd_ptr,
                &si,
                &mut pi,
            )
        };
        // Drop parent copies of redirected handles immediately.
        drop(stdin_file);
        drop(stdout_file);
        drop(stderr_file);

        if created == 0 {
            let err = unsafe { GetLastError() };
            return Err(SupervisorError::ProcessSpawn(format!(
                "CreateProcessW failed for '{program_str}' (Win32 error {err})"
            )));
        }

        let process = OwnedHandle(pi.hProcess);
        let thread = OwnedHandle(pi.hThread);

        // 4. Assign suspended process to Job Object BEFORE resuming its primary thread.
        let assigned = unsafe { AssignProcessToJobObject(job.raw(), process.raw()) };
        if assigned == 0 {
            let err = unsafe { GetLastError() };
            unsafe {
                TerminateProcess(process.raw(), 1);
            }
            return Err(SupervisorError::ProcessSpawn(format!(
                "AssignProcessToJobObject failed (Win32 error {err})"
            )));
        }

        let start_time_ticks = query_handle_start_time(process.raw()).ok_or_else(|| {
            unsafe {
                TerminateJobObject(job.raw(), 1);
            }
            SupervisorError::ProcessSpawn(format!(
                "GetProcessTimes failed for child PID {}",
                pi.dwProcessId
            ))
        })?;

        // 5. Resume primary thread now that containment is enforced.
        let resume_rc = unsafe { ResumeThread(thread.raw()) };
        if resume_rc == u32::MAX {
            let err = unsafe { GetLastError() };
            unsafe {
                TerminateJobObject(job.raw(), 1);
            }
            return Err(SupervisorError::ProcessSpawn(format!(
                "ResumeThread failed (Win32 error {err})"
            )));
        }
        drop(thread);

        Ok(ManagedChild {
            job_handle: job,
            process_handle: process,
            identity: ProcessIdentity {
                pid: pi.dwProcessId,
                start_time_ticks,
            },
            assigned_before_run: true,
            stopped: false,
        })
    }

    pub fn spawn_detached_supervisor(
        exe: &Path,
        args: &[String],
        cwd: &Path,
        log_path: Option<&Path>,
    ) -> Result<ProcessIdentity, SupervisorError> {
        let mut cmd = std::process::Command::new(strip_verbatim_prefix(exe));
        cmd.args(args)
            .current_dir(strip_verbatim_prefix(cwd))
            .creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP)
            .stdin(std::process::Stdio::null());

        if let Some(path) = log_path {
            let out = open_append_log(path)?;
            let err = out.try_clone()?;
            cmd.stdout(std::process::Stdio::from(out))
                .stderr(std::process::Stdio::from(err));
        } else {
            cmd.stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
        }

        let child = cmd.spawn()?;
        let pid = child.id();
        let start_time_ticks = crate::identity::query_process_start_time(pid).unwrap_or(0);
        drop(child);
        Ok(ProcessIdentity {
            pid,
            start_time_ticks,
        })
    }

    pub fn terminate_verified_process(
        identity: &ProcessIdentity,
        grace_ms: u64,
    ) -> Result<bool, SupervisorError> {
        if identity.pid == 0 {
            return Ok(false);
        }
        unsafe {
            let raw = OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE | PROCESS_SYNCHRONIZE,
                0,
                identity.pid,
            );
            if raw.is_null() {
                return Ok(false);
            }
            let handle = OwnedHandle(raw);
            let mut exit_code: u32 = 0;
            if GetExitCodeProcess(handle.raw(), &mut exit_code) == 0
                || exit_code != STILL_ACTIVE as u32
            {
                return Ok(false);
            }
            // Verify start_time_ticks on the exact same open handle to prevent PID-reuse TOCTOU.
            if query_handle_start_time(handle.raw()) != Some(identity.start_time_ticks) {
                return Ok(false);
            }
            if TerminateProcess(handle.raw(), 0) == 0 {
                let err = GetLastError();
                let mut recheck: u32 = 0;
                if GetExitCodeProcess(handle.raw(), &mut recheck) != 0
                    && recheck != STILL_ACTIVE as u32
                {
                    return Ok(true);
                }
                return Err(SupervisorError::ProcessControl(format!(
                    "TerminateProcess failed for PID {} (Win32 error {err})",
                    identity.pid
                )));
            }
            let wait_ms = grace_ms.min(u32::MAX as u64) as u32;
            let wait = WaitForSingleObject(handle.raw(), wait_ms);
            if wait == WAIT_OBJECT_0 {
                Ok(true)
            } else {
                Err(SupervisorError::ProcessControl(format!(
                    "process PID {} did not terminate within {grace_ms}ms",
                    identity.pid
                )))
            }
        }
    }
}

#[cfg(unix)]
mod imp {
    use super::*;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command, Stdio};

    pub struct ManagedChild {
        child: Child,
        identity: ProcessIdentity,
        pgid: i32,
        stopped: bool,
    }

    impl ManagedChild {
        pub fn identity(&self) -> &ProcessIdentity {
            &self.identity
        }

        pub fn assigned_before_run(&self) -> bool {
            true
        }

        pub fn try_wait(&mut self) -> Result<Option<i32>, SupervisorError> {
            match self.child.try_wait()? {
                Some(status) => {
                    self.stopped = true;
                    Ok(Some(status.code().unwrap_or(-1)))
                }
                None => Ok(None),
            }
        }

        pub fn stop(&mut self, grace_ms: u64) -> Result<(), SupervisorError> {
            if self.stopped {
                return Ok(());
            }
            if self.try_wait()?.is_some() {
                return Ok(());
            }
            let target = -self.pgid;
            unsafe {
                let _ = libc::kill(target, libc::SIGTERM);
            }
            let deadline = Instant::now() + Duration::from_millis(grace_ms);
            while Instant::now() < deadline {
                if self.try_wait()?.is_some() {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            // Escalate to SIGKILL for the entire process group.
            unsafe {
                let _ = libc::kill(target, libc::SIGKILL);
            }
            let kill_deadline = Instant::now() + Duration::from_millis(2_000);
            while Instant::now() < kill_deadline {
                if self.try_wait()?.is_some() {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(SupervisorError::ProcessControl(format!(
                "process group {} did not terminate after SIGKILL",
                self.pgid
            )))
        }
    }

    impl Drop for ManagedChild {
        fn drop(&mut self) {
            if !self.stopped {
                let _ = self.stop(500);
            }
        }
    }

    pub fn spawn_managed_child(cfg: &SpawnConfig) -> Result<ManagedChild, SupervisorError> {
        let mut cmd = Command::new(strip_verbatim_prefix(&cfg.program));
        cmd.args(&cfg.args);
        if let Some(cwd) = &cfg.cwd {
            cmd.current_dir(strip_verbatim_prefix(cwd));
        }
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::from(open_null_read()?));
        if let Some(path) = &cfg.stdout_log {
            cmd.stdout(Stdio::from(open_append_log(path)?));
        } else {
            cmd.stdout(Stdio::from(open_null_write()?));
        }
        if let Some(path) = &cfg.stderr_log {
            cmd.stderr(Stdio::from(open_append_log(path)?));
        } else {
            cmd.stderr(Stdio::from(open_null_write()?));
        }
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = cmd.spawn()?;
        let pid = child.id();
        let start_time_ticks = crate::identity::query_process_start_time(pid).unwrap_or(0);
        Ok(ManagedChild {
            child,
            identity: ProcessIdentity {
                pid,
                start_time_ticks,
            },
            pgid: pid as i32,
            stopped: false,
        })
    }

    pub fn spawn_detached_supervisor(
        exe: &Path,
        args: &[String],
        cwd: &Path,
        log_path: Option<&Path>,
    ) -> Result<ProcessIdentity, SupervisorError> {
        let mut cmd = Command::new(strip_verbatim_prefix(exe));
        cmd.args(args)
            .current_dir(strip_verbatim_prefix(cwd))
            .stdin(Stdio::null());
        if let Some(path) = log_path {
            let out = open_append_log(path)?;
            let err = out.try_clone()?;
            cmd.stdout(Stdio::from(out)).stderr(Stdio::from(err));
        } else {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = cmd.spawn()?;
        let pid = child.id();
        let start_time_ticks = crate::identity::query_process_start_time(pid).unwrap_or(0);
        Ok(ProcessIdentity {
            pid,
            start_time_ticks,
        })
    }

    pub fn terminate_verified_process(
        identity: &ProcessIdentity,
        grace_ms: u64,
    ) -> Result<bool, SupervisorError> {
        if !crate::identity::is_identity_alive(identity) {
            return Ok(false);
        }
        let pid = identity.pid as libc::pid_t;
        unsafe {
            let _ = libc::kill(pid, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_millis(grace_ms);
        while Instant::now() < deadline {
            if !crate::identity::is_identity_alive(identity) {
                return Ok(true);
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        if crate::identity::is_identity_alive(identity) {
            unsafe {
                let _ = libc::kill(pid, libc::SIGKILL);
            }
            let kill_deadline = Instant::now() + Duration::from_millis(2_000);
            while Instant::now() < kill_deadline {
                if !crate::identity::is_identity_alive(identity) {
                    return Ok(true);
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            return Err(SupervisorError::ProcessControl(format!(
                "process PID {} did not exit after SIGKILL",
                identity.pid
            )));
        }
        Ok(true)
    }
}

pub use imp::{spawn_detached_supervisor, spawn_managed_child, terminate_verified_process, ManagedChild};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::is_identity_alive;

    #[test]
    fn spawns_contains_and_gracefully_terminates_real_child() {
        #[cfg(windows)]
        let cfg = SpawnConfig {
            program: PathBuf::from("cmd.exe"),
            args: vec![
                "/C".to_owned(),
                "ping -n 30 127.0.0.1 >nul".to_owned(),
            ],
            cwd: None,
            env: vec![("RUSTY_AI_TEST_ENV".to_owned(), "1".to_owned())],
            stdout_log: None,
            stderr_log: None,
        };
        #[cfg(unix)]
        let cfg = SpawnConfig {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".to_owned(), "sleep 30".to_owned()],
            cwd: None,
            env: vec![("RUSTY_AI_TEST_ENV".to_owned(), "1".to_owned())],
            stdout_log: None,
            stderr_log: None,
        };

        let mut child = spawn_managed_child(&cfg).expect("child spawn should succeed");
        assert!(child.assigned_before_run());
        let id = child.identity().clone();
        assert!(is_identity_alive(&id));
        assert_eq!(child.try_wait().unwrap(), None);

        child.stop(PROCESS_EXIT_GRACE_MS).expect("stop should succeed");
        assert!(!is_identity_alive(&id));
        assert!(child.try_wait().unwrap().is_some());
    }
}
