use crate::error::SupervisorError;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    pub start_time_ticks: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceRuntimeInfo {
    pub pid: u32,
    pub start_time_ticks: u64,
    pub port: u16,
    #[serde(default)]
    pub host: String,
    #[serde(default)]
    pub model_alias: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub health_path: String,
}

impl InferenceRuntimeInfo {
    pub fn identity(&self) -> ProcessIdentity {
        ProcessIdentity {
            pid: self.pid,
            start_time_ticks: self.start_time_ticks,
        }
    }

    pub fn is_managed_process(&self) -> bool {
        self.pid > 0 && self.start_time_ticks > 0
    }

    pub fn effective_backend(&self) -> &str {
        if self.backend.trim().is_empty() {
            "llama-server"
        } else {
            self.backend.trim()
        }
    }

    pub fn effective_health_path(&self) -> &str {
        if self.health_path.trim().is_empty() {
            "/health"
        } else {
            self.health_path.trim()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyRuntimeInfo {
    pub bind_addr: String,
    pub port: u16,
    pub shutdown_token: String,
    #[serde(default)]
    pub upstream_url: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlRuntimeInfo {
    pub bind_addr: String,
    pub shutdown_token: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeMetadata {
    pub runtime_id: String,
    pub supervisor: ProcessIdentity,
    pub inference: Option<InferenceRuntimeInfo>,
    pub proxy: Option<ProxyRuntimeInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<ControlRuntimeInfo>,
    pub started_at_ms: i64,
    pub release_id: String,
}

impl RuntimeMetadata {
    /// Return the active loopback control endpoint `(bind_addr, shutdown_token)` if present.
    pub fn control_endpoint(&self) -> Option<(&str, &str)> {
        if let Some(proxy) = &self.proxy {
            return Some((&proxy.bind_addr, &proxy.shutdown_token));
        }
        if let Some(ctrl) = &self.control {
            return Some((&ctrl.bind_addr, &ctrl.shutdown_token));
        }
        None
    }
}

/// Pure Linux `/proc/<pid>/stat` + `/proc/stat` parser (compiled on all targets for unit tests).
///
/// Rejects zombie (`Z`) and dead (`X`) processes and combines `btime` with field 22 (`starttime`)
/// so recycled PIDs cannot collide across reboots or process incarnations.
pub fn parse_linux_proc_stat_and_btime(pid_stat: &str, proc_stat: &str) -> Option<u64> {
    let close_paren = pid_stat.rfind(')')?;
    let after_comm = pid_stat.get(close_paren + 1..)?.trim_start();
    let fields: Vec<&str> = after_comm.split_whitespace().collect();
    let state = *fields.first()?;
    if state == "Z" || state == "X" {
        return None;
    }
    // Field 3 (`state`) is index 0, so field 22 (`starttime`) is index 19.
    let starttime = fields.get(19)?.parse::<u64>().ok()?;
    let btime = proc_stat.lines().find_map(|line| {
        let mut parts = line.split_whitespace();
        if parts.next()? == "btime" {
            parts.next()?.parse::<u64>().ok()
        } else {
            None
        }
    })?;
    Some(btime.saturating_mul(1_000_000_000).wrapping_add(starttime))
}

#[cfg(windows)]
pub fn query_process_start_time(pid: u32) -> Option<u64> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    if pid == 0 {
        return None;
    }
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return None;
        }
        let mut exit_code: u32 = 0;
        let active_ok = GetExitCodeProcess(handle, &mut exit_code) != 0
            && exit_code == STILL_ACTIVE as u32;
        let result = if active_ok {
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
            if GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) != 0 {
                Some(((creation.dwHighDateTime as u64) << 32) | (creation.dwLowDateTime as u64))
            } else {
                None
            }
        } else {
            None
        };
        CloseHandle(handle);
        result
    }
}

#[cfg(target_os = "linux")]
pub fn query_process_start_time(pid: u32) -> Option<u64> {
    if pid == 0 {
        return None;
    }
    let pid_stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let proc_stat = fs::read_to_string("/proc/stat").ok()?;
    parse_linux_proc_stat_and_btime(&pid_stat, &proc_stat)
}

#[cfg(all(unix, not(target_os = "linux")))]
pub fn query_process_start_time(pid: u32) -> Option<u64> {
    if pid == 0 {
        return None;
    }
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        Some(1)
    } else {
        None
    }
}

pub fn current_process_identity() -> Result<ProcessIdentity, SupervisorError> {
    let pid = std::process::id();
    let start_time_ticks = query_process_start_time(pid).ok_or_else(|| {
        SupervisorError::ProcessControl(format!(
            "failed to query start time ticks for current process PID {pid}"
        ))
    })?;
    Ok(ProcessIdentity {
        pid,
        start_time_ticks,
    })
}

pub fn is_identity_alive(identity: &ProcessIdentity) -> bool {
    query_process_start_time(identity.pid) == Some(identity.start_time_ticks)
}

#[cfg(unix)]
pub(crate) fn set_owner_only_permissions(path: &Path) -> Result<(), std::io::Error> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = fs::metadata(path)?.permissions();
    perms.set_mode(0o600);
    fs::set_permissions(path, perms)
}

#[cfg(not(unix))]
pub(crate) fn set_owner_only_permissions(_path: &Path) -> Result<(), std::io::Error> {
    Ok(())
}

pub(crate) fn atomic_write_private_json<T: Serialize>(
    path: &Path,
    value: &T,
) -> Result<(), SupervisorError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let payload = serde_json::to_vec_pretty(value)?;
    let tmp_name = format!(
        ".{}.tmp-{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("state"),
        Uuid::new_v4()
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut file = File::create(&tmp_path)?;
        file.write_all(&payload)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
    }
    set_owner_only_permissions(&tmp_path)?;
    if let Err(err) = fs::rename(&tmp_path, path) {
        #[cfg(windows)]
        {
            if path.exists() {
                let _ = fs::remove_file(path);
                if fs::rename(&tmp_path, path).is_ok() {
                    return Ok(());
                }
            }
        }
        let _ = fs::remove_file(&tmp_path);
        return Err(SupervisorError::Io(err));
    }
    let _ = set_owner_only_permissions(path);
    Ok(())
}

pub fn write_runtime_metadata(path: &Path, meta: &RuntimeMetadata) -> Result<(), SupervisorError> {
    atomic_write_private_json(path, meta)
}

pub fn read_runtime_metadata(path: &Path) -> Result<Option<RuntimeMetadata>, SupervisorError> {
    if !path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(path)?;
    if raw.trim().is_empty() {
        return Ok(None);
    }
    let meta: RuntimeMetadata = serde_json::from_str(&raw)?;
    Ok(Some(meta))
}

/// Remove `runtime.json` only if it still belongs to `(expected_pid, expected_runtime_id)`.
pub fn clear_runtime_metadata_if_owned(
    path: &Path,
    expected_pid: u32,
    expected_runtime_id: &str,
) -> Result<bool, SupervisorError> {
    let Some(existing) = read_runtime_metadata(path)? else {
        return Ok(false);
    };
    if existing.supervisor.pid == expected_pid && existing.runtime_id == expected_runtime_id {
        match fs::remove_file(path) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(SupervisorError::Io(err)),
        }
    } else {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn self_identity_is_alive_and_mismatched_or_missing_pid_are_dead() {
        let self_id = current_process_identity().unwrap();
        assert!(self_id.pid > 0);
        assert!(self_id.start_time_ticks > 0);
        assert!(is_identity_alive(&self_id));

        let wrong_start = ProcessIdentity {
            pid: self_id.pid,
            start_time_ticks: self_id.start_time_ticks.wrapping_add(1),
        };
        assert!(!is_identity_alive(&wrong_start));

        let missing = ProcessIdentity {
            pid: u32::MAX - 1,
            start_time_ticks: 12345,
        };
        assert!(!is_identity_alive(&missing));
    }

    #[test]
    fn linux_proc_stat_parser_handles_parens_and_rejects_zombies() {
        let proc_stat = "cpu 1 2 3 4\nbtime 1700000000\n";
        let alive = "4242 (llama (cuda) srv) S 1 4242 4242 0 -1 0 1 2 3 4 5 6 7 8 20 0 1 0 987654 100 10";
        assert_eq!(
            parse_linux_proc_stat_and_btime(alive, proc_stat),
            Some(1_700_000_000_000_987_654)
        );
        let zombie = "4242 (llama-server) Z 1 4242 4242 0 -1 0 1 2 3 4 5 6 7 8 20 0 1 0 987654 100 10";
        assert_eq!(parse_linux_proc_stat_and_btime(zombie, proc_stat), None);
        let dead = "4242 (llama-server) X 1 4242 4242 0 -1 0 1 2 3 4 5 6 7 8 20 0 1 0 987654 100 10";
        assert_eq!(parse_linux_proc_stat_and_btime(dead, proc_stat), None);
    }

    #[test]
    fn clear_runtime_metadata_checks_both_pid_and_runtime_id() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("runtime.json");
        let meta = RuntimeMetadata {
            runtime_id: "rt-new".to_owned(),
            supervisor: ProcessIdentity {
                pid: 42,
                start_time_ticks: 999,
            },
            inference: None,
            proxy: None,
            control: None,
            started_at_ms: 1000,
            release_id: "0.1.0".to_owned(),
        };
        write_runtime_metadata(&path, &meta).unwrap();

        assert!(!clear_runtime_metadata_if_owned(&path, 99, "rt-new").unwrap());
        assert!(path.is_file());
        assert!(!clear_runtime_metadata_if_owned(&path, 42, "rt-old").unwrap());
        assert!(path.is_file());
        assert!(clear_runtime_metadata_if_owned(&path, 42, "rt-new").unwrap());
        assert!(!path.exists());
        assert!(!clear_runtime_metadata_if_owned(&path, 42, "rt-new").unwrap());
    }
}
