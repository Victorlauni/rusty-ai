use rusty_ai_core::net_policy::is_blocked_host_suffix;
use rusty_ai_core::secrets::scan_text_strict;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;
use thiserror::Error;

pub const DEFAULT_WSL_DISTRO: &str = "FedoraLinux-43";
pub const ENV_WSL_DISTRO: &str = "RUSTY_AI_SANDBOX_WSL_DISTRO";
pub const ENV_WSL_PROXY_BIN: &str = "RUSTY_AI_WSL_PROXY_BIN";

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
pub const MIN_TIMEOUT: Duration = Duration::from_secs(1);
pub const MAX_TIMEOUT: Duration = Duration::from_secs(600);

pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;
pub const MIN_OUTPUT_BYTES: usize = 1024;
pub const MAX_OUTPUT_BYTES: usize = 1_048_576;

pub const MAX_DANGER_WALK_DEPTH: usize = 4;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxProfile {
    #[default]
    OfflineScratch,
    EgressProxy,
}

impl std::fmt::Display for SandboxProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OfflineScratch => write!(f, "offline_scratch"),
            Self::EgressProxy => write!(f, "egress_proxy"),
        }
    }
}

impl FromStr for SandboxProfile {
    type Err = SandboxError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "offline" | "offline_scratch" | "offline-scratch" => Ok(Self::OfflineScratch),
            "egress" | "egress_proxy" | "egress-proxy" => Ok(Self::EgressProxy),
            other => Err(SandboxError::InvalidConfig(format!(
                "unknown sandbox profile '{other}' (expected 'offline' or 'egress')"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxConfig {
    pub profile: SandboxProfile,
    pub workdir: Option<PathBuf>,
    pub workdir_writable: bool,
    pub allow_hosts: Vec<String>,
    pub timeout: Duration,
    pub max_output_bytes: usize,
    pub env_allowlist: BTreeMap<String, String>,
    pub wsl_distro: String,
    pub proxy_helper_bin: Option<String>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        let wsl_distro = std::env::var(ENV_WSL_DISTRO)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_WSL_DISTRO.to_owned());
        let proxy_helper_bin = std::env::var(ENV_WSL_PROXY_BIN)
            .ok()
            .filter(|v| !v.trim().is_empty());
        Self {
            profile: SandboxProfile::OfflineScratch,
            workdir: None,
            workdir_writable: true,
            allow_hosts: Vec::new(),
            timeout: DEFAULT_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            env_allowlist: BTreeMap::new(),
            wsl_distro,
            proxy_helper_bin,
        }
    }
}

impl SandboxConfig {
    /// Returns the timeout clamped to `1s..=600s`.
    pub fn clamped_timeout(&self) -> Duration {
        self.timeout.clamp(MIN_TIMEOUT, MAX_TIMEOUT)
    }

    /// Returns `max_output_bytes` clamped to `1024..=1_048_576`.
    pub fn clamped_max_output_bytes(&self) -> usize {
        self.max_output_bytes
            .clamp(MIN_OUTPUT_BYTES, MAX_OUTPUT_BYTES)
    }

    /// Validates all config fields and returns normalized allowlist hosts and
    /// an optional canonicalized workdir path.
    pub fn validate(&self) -> Result<(Vec<String>, Option<PathBuf>), SandboxError> {
        validate_wsl_distro(&self.wsl_distro)?;
        if let Some(bin) = &self.proxy_helper_bin {
            validate_proxy_helper_bin(bin)?;
        }
        let mut normalized_hosts = Vec::with_capacity(self.allow_hosts.len());
        for host in &self.allow_hosts {
            normalized_hosts.push(validate_allow_host(host)?);
        }
        validate_env_allowlist(&self.env_allowlist)?;
        let canon_workdir = match &self.workdir {
            Some(dir) => Some(validate_workdir(dir)?),
            None => None,
        };
        Ok((normalized_hosts, canon_workdir))
    }
}

#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("invalid sandbox configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid workdir '{path}': {reason}")]
    InvalidWorkdir { path: String, reason: String },
    #[error("invalid allowlist host '{host}': {reason}")]
    InvalidHost { host: String, reason: String },
    #[error("invalid environment variable '{key}': {reason}")]
    InvalidEnv { key: String, reason: String },
    #[error("secret detected in environment variable '{key}'")]
    SecretInEnv { key: String },
    #[error("invalid command: {0}")]
    InvalidCommand(String),
    #[error("egress proxy helper binary is not configured or missing inside WSL2 ({0}); failing closed")]
    EgressHelperMissing(String),
    #[error("bwrap runtime unavailable: {0}")]
    BwrapUnavailable(String),
    #[error("failed to convert path for WSL2: {0}")]
    WslPathFailed(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DangerMaskKind {
    File,
    Dir,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DangerMask {
    pub rel_path: String,
    pub kind: DangerMaskKind,
}

/// Validates a WSL2 distribution name against `[A-Za-z0-9._-]+`, non-empty,
/// and no leading `-`.
pub fn validate_wsl_distro(distro: &str) -> Result<(), SandboxError> {
    if distro.is_empty() {
        return Err(SandboxError::InvalidConfig(
            "wsl_distro must not be empty".to_owned(),
        ));
    }
    if distro.starts_with('-') {
        return Err(SandboxError::InvalidConfig(format!(
            "wsl_distro '{distro}' must not start with '-'"
        )));
    }
    if !distro
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
    {
        return Err(SandboxError::InvalidConfig(format!(
            "wsl_distro '{distro}' contains disallowed characters"
        )));
    }
    Ok(())
}

/// Validates an absolute Linux path for the WSL2 egress proxy helper binary.
pub fn validate_proxy_helper_bin(bin: &str) -> Result<(), SandboxError> {
    if bin.len() < 2 || !bin.starts_with('/') {
        return Err(SandboxError::InvalidConfig(format!(
            "proxy_helper_bin '{bin}' must be an absolute Linux path"
        )));
    }
    if bin.chars().any(|c| c == '\0' || c.is_control()) {
        return Err(SandboxError::InvalidConfig(
            "proxy_helper_bin must not contain NUL or control characters".to_owned(),
        ));
    }
    Ok(())
}

/// Validates a host allowlist entry: lowercase hostname or strict `*.example.com`
/// suffix. Rejects `*`, bare TLD wildcards, IP literals, ports, schemes, paths,
/// whitespace, control chars, and reserved suffixes (`.local`, `.internal`,
/// `.localhost`, `.ts.net`).
pub fn validate_allow_host(raw: &str) -> Result<String, SandboxError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "empty hostname".to_owned(),
        });
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "contains whitespace or control characters".to_owned(),
        });
    }
    let lower = trimmed.trim_end_matches('.').to_ascii_lowercase();
    if lower == "*" {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "bare '*' wildcard is forbidden".to_owned(),
        });
    }
    if lower.contains("://") || lower.contains('/') || lower.contains('?') || lower.contains('#') {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "must be a hostname, not a URL".to_owned(),
        });
    }
    if lower.contains(':') || lower.contains('[') || lower.contains(']') {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "ports and bracketed IPv6 literals are not allowed".to_owned(),
        });
    }

    let (is_wildcard, domain) = if let Some(rest) = lower.strip_prefix("*.") {
        (true, rest)
    } else if lower.contains('*') {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "wildcard '*' is only allowed as a leading '*.' prefix".to_owned(),
        });
    } else {
        (false, lower.as_str())
    };

    if domain.is_empty() {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "empty domain after wildcard".to_owned(),
        });
    }
    if domain.parse::<IpAddr>().is_ok() {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "IP literals are not allowed in host allowlist".to_owned(),
        });
    }
    if is_blocked_host_suffix(domain) {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "reserved local/internal/Tailscale suffix is forbidden".to_owned(),
        });
    }

    let labels: Vec<&str> = domain.split('.').collect();
    if is_wildcard && labels.len() < 2 {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: "wildcard suffix must include at least two labels (e.g. '*.example.com')"
                .to_owned(),
        });
    }
    for label in &labels {
        if label.is_empty() || label.len() > 63 {
            return Err(SandboxError::InvalidHost {
                host: raw.to_owned(),
                reason: "invalid DNS label length".to_owned(),
            });
        }
        if label.starts_with('-') || label.ends_with('-') {
            return Err(SandboxError::InvalidHost {
                host: raw.to_owned(),
                reason: "DNS label must not start or end with '-'".to_owned(),
            });
        }
        if !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err(SandboxError::InvalidHost {
                host: raw.to_owned(),
                reason: "DNS label contains invalid characters".to_owned(),
            });
        }
    }

    Ok(lower)
}

/// Validates env vars passed into the sandbox: rejects dangerous/reserved keys,
/// control/NUL characters, and values flagged by `scan_text_strict`.
pub fn validate_env_allowlist(env: &BTreeMap<String, String>) -> Result<(), SandboxError> {
    for (k, v) in env {
        if k.is_empty() || k.chars().any(|c| c == '\0' || c.is_control() || c == '=') {
            return Err(SandboxError::InvalidEnv {
                key: k.clone(),
                reason: "empty or contains disallowed characters".to_owned(),
            });
        }
        if !k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || k.as_bytes()[0].is_ascii_digit()
        {
            return Err(SandboxError::InvalidEnv {
                key: k.clone(),
                reason: "key must be a valid POSIX identifier".to_owned(),
            });
        }
        let upper = k.to_ascii_uppercase();
        let forbidden = matches!(
            upper.as_str(),
            "PATH" | "HOME" | "TMPDIR" | "HTTP_PROXY" | "HTTPS_PROXY" | "ALL_PROXY" | "NO_PROXY"
        ) || upper.starts_with("LD_")
            || upper.starts_with("DYLD_")
            || upper.starts_with("WSL_");
        if forbidden {
            return Err(SandboxError::InvalidEnv {
                key: k.clone(),
                reason: "reserved or dangerous environment variable key".to_owned(),
            });
        }
        if v.chars().any(|c| c == '\0' || c.is_control()) {
            return Err(SandboxError::InvalidEnv {
                key: k.clone(),
                reason: "value contains NUL or control characters".to_owned(),
            });
        }
        if !scan_text_strict(v).is_empty() {
            return Err(SandboxError::SecretInEnv { key: k.clone() });
        }
    }
    Ok(())
}

/// Strip Windows extended-length verbatim prefix `\\?\` when present.
pub fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        if let Some(unc) = rest.strip_prefix(r"UNC\") {
            return PathBuf::from(format!(r"\\{unc}"));
        }
        return PathBuf::from(rest);
    }
    path.to_path_buf()
}

fn is_filesystem_root(path: &Path) -> bool {
    let mut non_root = 0usize;
    for comp in path.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir | Component::CurDir => {}
            _ => non_root += 1,
        }
    }
    non_root == 0
}

fn normalize_cmp(path: &Path) -> String {
    let s = strip_verbatim_prefix(path)
        .to_string_lossy()
        .replace('\\', "/");
    let trimmed = s.trim_end_matches('/');
    if cfg!(windows) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_owned()
    }
}

/// Validates a host workdir to be bind-mounted into the sandbox.
/// Refuses nonexistent paths, non-directories, filesystem/drive roots, and
/// obvious sensitive host roots (`$HOME`, `C:\Users\<user>`, `.ssh`, `.orca`,
/// `Windows`, `Program Files`, `/etc`, `/usr`, `/var`).
pub fn validate_workdir(path: &Path) -> Result<PathBuf, SandboxError> {
    if !path.exists() {
        return Err(SandboxError::InvalidWorkdir {
            path: path.display().to_string(),
            reason: "path does not exist".to_owned(),
        });
    }
    if !path.is_dir() {
        return Err(SandboxError::InvalidWorkdir {
            path: path.display().to_string(),
            reason: "path is not a directory".to_owned(),
        });
    }
    let canon = std::fs::canonicalize(path).map_err(|e| SandboxError::InvalidWorkdir {
        path: path.display().to_string(),
        reason: format!("failed to canonicalize: {e}"),
    })?;
    let clean = strip_verbatim_prefix(&canon);

    if is_filesystem_root(&clean) {
        return Err(SandboxError::InvalidWorkdir {
            path: clean.display().to_string(),
            reason: "mounting a filesystem or drive root is forbidden".to_owned(),
        });
    }

    let cmp = normalize_cmp(&clean);

    // Check $HOME / $USERPROFILE exact match.
    for var in ["HOME", "USERPROFILE"] {
        if let Ok(home_raw) = std::env::var(var) {
            if !home_raw.trim().is_empty() {
                let home_cmp = normalize_cmp(Path::new(&home_raw));
                if !home_cmp.is_empty() && cmp == home_cmp {
                    return Err(SandboxError::InvalidWorkdir {
                        path: clean.display().to_string(),
                        reason: "mounting user home directory directly is forbidden".to_owned(),
                    });
                }
            }
        }
    }

    // Refuse Windows user profile root like C:/Users/<user>
    if cfg!(windows) {
        let parts: Vec<&str> = cmp.split('/').collect();
        if parts.len() == 3 && parts[1] == "users" {
            return Err(SandboxError::InvalidWorkdir {
                path: clean.display().to_string(),
                reason: "mounting Windows user profile root is forbidden".to_owned(),
            });
        }
        if parts.len() >= 2
            && (parts[1] == "windows"
                || parts[1] == "program files"
                || parts[1] == "program files (x86)"
                || parts[1] == "programdata")
        {
            return Err(SandboxError::InvalidWorkdir {
                path: clean.display().to_string(),
                reason: "mounting Windows system directory is forbidden".to_owned(),
            });
        }
    } else {
        for sys_root in ["/etc", "/usr", "/var", "/bin", "/sbin", "/lib", "/lib64", "/proc", "/sys", "/dev", "/root", "/boot"] {
            if cmp == sys_root || cmp.starts_with(&format!("{sys_root}/")) {
                return Err(SandboxError::InvalidWorkdir {
                    path: clean.display().to_string(),
                    reason: format!("mounting system directory '{sys_root}' is forbidden"),
                });
            }
        }
        if cmp == "/home" {
            return Err(SandboxError::InvalidWorkdir {
                path: clean.display().to_string(),
                reason: "mounting /home is forbidden".to_owned(),
            });
        }
    }

    // Refuse any path inside .ssh or .orca directories.
    for seg in cmp.split('/') {
        if seg == ".ssh" || seg == ".orca" {
            return Err(SandboxError::InvalidWorkdir {
                path: clean.display().to_string(),
                reason: format!("mounting sensitive directory '{seg}' is forbidden"),
            });
        }
    }

    Ok(clean)
}

/// Bounded walk (max depth 4, never following symlinks) discovering files and
/// directories inside `workdir` that must be masked read-only inside the jail:
/// - `.git` (if regular file → mask as `File`)
/// - `.git/hooks` (`Dir`) and `.git/config` (`File`) whenever `.git` directory exists
/// - `.env`, `.env.*` (`File`)
/// - `SOUL.md`, `VALUES.md` (`File`)
pub fn discover_danger_masks(workdir: &Path) -> Vec<DangerMask> {
    let mut masks = BTreeSet::new();
    walk_danger_masks(workdir, "", 0, &mut masks);
    masks.into_iter().collect()
}

fn is_env_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == ".env" || lower.starts_with(".env.")
}

fn is_identity_file(name: &str) -> bool {
    name.eq_ignore_ascii_case("SOUL.md") || name.eq_ignore_ascii_case("VALUES.md")
}

fn walk_danger_masks(root: &Path, rel_prefix: &str, depth: usize, out: &mut BTreeSet<DangerMask>) {
    if depth > MAX_DANGER_WALK_DEPTH {
        return;
    }
    let dir = if rel_prefix.is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel_prefix)
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();
        let rel = if rel_prefix.is_empty() {
            name.to_string()
        } else {
            format!("{rel_prefix}/{name}")
        };
        let Ok(meta) = std::fs::symlink_metadata(entry.path()) else {
            continue;
        };
        let ft = meta.file_type();
        // Never follow symlinks so we cannot escape `workdir`.
        if ft.is_symlink() {
            continue;
        }
        if name == ".git" {
            if ft.is_file() {
                out.insert(DangerMask {
                    rel_path: rel,
                    kind: DangerMaskKind::File,
                });
            } else if ft.is_dir() {
                out.insert(DangerMask {
                    rel_path: format!("{rel}/hooks"),
                    kind: DangerMaskKind::Dir,
                });
                out.insert(DangerMask {
                    rel_path: format!("{rel}/config"),
                    kind: DangerMaskKind::File,
                });
            }
            continue;
        }
        if ft.is_file() && (is_env_file(&name) || is_identity_file(&name)) {
            out.insert(DangerMask {
                rel_path: rel,
                kind: DangerMaskKind::File,
            });
            continue;
        }
        if ft.is_dir() && depth < MAX_DANGER_WALK_DEPTH {
            walk_danger_masks(root, &rel, depth + 1, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn validates_wsl_distro_names() {
        assert!(validate_wsl_distro("FedoraLinux-43").is_ok());
        assert!(validate_wsl_distro("Ubuntu_24.04").is_ok());
        assert!(validate_wsl_distro("").is_err());
        assert!(validate_wsl_distro("-bad").is_err());
        assert!(validate_wsl_distro("bad distro").is_err());
        assert!(validate_wsl_distro("bad;id").is_err());
    }

    #[test]
    fn validates_allow_hosts_strictly() {
        assert_eq!(validate_allow_host("Example.COM").unwrap(), "example.com");
        assert_eq!(
            validate_allow_host("*.github.com").unwrap(),
            "*.github.com"
        );
        for bad in [
            "",
            "*",
            "*.com",
            "127.0.0.1",
            "100.99.88.48",
            "::1",
            "[::1]",
            "example.com:443",
            "https://example.com",
            "example.com/path",
            "foo bar.com",
            "foo.local",
            "foo.internal",
            "localhost",
            "oracle-main.tailfedf90.ts.net",
            "*.ts.net",
            "a.*.example.com",
            "-bad.example.com",
            "bad-.example.com",
        ] {
            assert!(validate_allow_host(bad).is_err(), "expected '{bad}' rejected");
        }
    }

    #[test]
    fn validates_env_allowlist_and_blocks_secrets() {
        let mut ok = BTreeMap::new();
        ok.insert("MY_APP_MODE".to_owned(), "test".to_owned());
        assert!(validate_env_allowlist(&ok).is_ok());

        for bad_key in [
            "PATH",
            "HOME",
            "TMPDIR",
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
            "WSL_INTEROP",
            "HTTP_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "NO_PROXY",
        ] {
            let mut m = BTreeMap::new();
            m.insert(bad_key.to_owned(), "val".to_owned());
            assert!(
                validate_env_allowlist(&m).is_err(),
                "expected key '{bad_key}' rejected"
            );
        }

        let mut secret = BTreeMap::new();
        let fake_tok = ["sk", "-", "ant", "-", "sandboxTestSecretABCDEFGHIJ"].concat();
        secret.insert("API_NOTE".to_owned(), fake_tok);
        assert!(matches!(
            validate_env_allowlist(&secret),
            Err(SandboxError::SecretInEnv { .. })
        ));
    }

    #[test]
    fn rejects_invalid_workdir_roots() {
        if cfg!(windows) {
            assert!(validate_workdir(Path::new(r"C:\")).is_err());
            assert!(validate_workdir(Path::new(r"D:\")).is_err());
            if let Ok(up) = std::env::var("USERPROFILE") {
                assert!(validate_workdir(Path::new(&up)).is_err());
            }
        } else {
            assert!(validate_workdir(Path::new("/")).is_err());
            assert!(validate_workdir(Path::new("/etc")).is_err());
            assert!(validate_workdir(Path::new("/usr")).is_err());
        }
        let tmp = TempDir::new().unwrap();
        assert!(validate_workdir(tmp.path()).is_ok());
        let ssh = tmp.path().join(".ssh");
        fs::create_dir_all(&ssh).unwrap();
        assert!(validate_workdir(&ssh).is_err());
    }

    #[test]
    fn discovers_danger_masks_and_ignores_symlinks() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join(".git/hooks")).unwrap();
        fs::write(root.join(".git/config"), "[core]\n").unwrap();
        fs::write(root.join(".env"), "FOO=bar\n").unwrap();
        fs::write(root.join(".env.local"), "BAZ=qux\n").unwrap();
        fs::write(root.join("SOUL.md"), "identity\n").unwrap();
        fs::write(root.join("VALUES.md"), "values\n").unwrap();
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("sub/.git"), "gitdir: ../elsewhere\n").unwrap();
        fs::write(root.join("sub/.env.prod"), "PROD=1\n").unwrap();

        let outside = TempDir::new().unwrap();
        fs::write(outside.path().join(".env"), "OUTSIDE=1\n").unwrap();
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(outside.path().join(".env"), root.join(".env.link"));

        let masks = discover_danger_masks(root);
        let expect = |path: &str, kind: DangerMaskKind| {
            assert!(
                masks.iter().any(|m| m.rel_path == path && m.kind == kind),
                "missing mask {path} ({kind:?}) in {masks:?}"
            );
        };
        expect(".git/hooks", DangerMaskKind::Dir);
        expect(".git/config", DangerMaskKind::File);
        expect(".env", DangerMaskKind::File);
        expect(".env.local", DangerMaskKind::File);
        expect("SOUL.md", DangerMaskKind::File);
        expect("VALUES.md", DangerMaskKind::File);
        expect("sub/.git", DangerMaskKind::File);
        expect("sub/.env.prod", DangerMaskKind::File);
        assert!(!masks.iter().any(|m| m.rel_path == ".env.link"));
    }
}
