use rusty_ai_core::net_policy::is_blocked_host_suffix;
use rusty_ai_core::secrets::{is_blocked_filename, scan_text_strict};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;
use thiserror::Error;
use unicode_normalization::UnicodeNormalization;

pub const DEFAULT_WSL_DISTRO: &str = "FedoraLinux-43";
pub const ENV_WSL_DISTRO: &str = "RUSTY_AI_SANDBOX_WSL_DISTRO";
pub const ENV_WSL_PROXY_BIN: &str = "RUSTY_AI_WSL_PROXY_BIN";

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
pub const MIN_TIMEOUT: Duration = Duration::from_secs(1);
pub const MAX_TIMEOUT: Duration = Duration::from_secs(600);

pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;
pub const MIN_OUTPUT_BYTES: usize = 1024;
pub const MAX_OUTPUT_BYTES: usize = 1_048_576;

pub const MAX_DANGER_WALK_DEPTH: usize = 32;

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
    #[error(
        "egress proxy helper binary is not configured or missing inside WSL2 ({0}); failing closed"
    )]
    EgressHelperMissing(String),
    #[error("bwrap runtime unavailable: {0}")]
    BwrapUnavailable(String),
    #[error("failed to convert path for WSL2: {0}")]
    WslPathFailed(String),
    #[error("workdir staging failed: {0}")]
    StagingError(String),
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
    if labels.len() < 2 {
        return Err(SandboxError::InvalidHost {
            host: raw.to_owned(),
            reason: if is_wildcard {
                "wildcard suffix must include at least two labels (e.g. '*.example.com')".to_owned()
            } else {
                "hostname must include at least two labels (e.g. 'example.com')".to_owned()
            },
        });
    }
    if let Some(last) = labels.last() {
        let all_digits = last.bytes().all(|b| b.is_ascii_digit());
        let hex_prefix = last.starts_with("0x")
            && last.len() > 2
            && last[2..].bytes().all(|b| b.is_ascii_hexdigit());
        if all_digits || hex_prefix {
            return Err(SandboxError::InvalidHost {
                host: raw.to_owned(),
                reason: "numeric or hexadecimal top-level label is forbidden".to_owned(),
            });
        }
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

fn is_secret_like_env_key(upper: &str) -> bool {
    // Unambiguous markers matched anywhere in the key (catches concatenated
    // forms like PGPASSWORD, MYTOKEN, APISECRET, CLIENTSECRET, PRIVATEKEY).
    const SUBSTRING_MARKERS: [&str; 25] = [
        "SECRET",
        "TOKEN",
        "PASSWORD",
        "PASSWD",
        "PASSPHRASE",
        "PGPASS",
        "CREDENTIAL",
        "API_KEY",
        "APIKEY",
        "ACCESS_KEY",
        "ACCESSKEY",
        "PRIVATE_KEY",
        "PRIVATEKEY",
        "AUTH_KEY",
        "AUTHKEY",
        "SIGNING_KEY",
        "SIGNINGKEY",
        "ENCRYPTION_KEY",
        "ENCRYPTIONKEY",
        "MASTER_KEY",
        "MASTERKEY",
        "SESSION_KEY",
        "SESSIONKEY",
        "CONNECTION_STRING",
        "CONNSTRING",
    ];
    if SUBSTRING_MARKERS.iter().any(|m| upper.contains(m))
        || upper.contains("OAUTH")
        || upper.ends_with("PWD")
    {
        return true;
    }
    // Shorter/ambiguous markers matched on underscore boundaries so benign keys
    // such as AUTHOR_NAME, BYPASS_CACHE, or PASSIVE_MODE are not rejected.
    const BOUNDARY_MARKERS: [&str; 8] = [
        "AUTH", "PWD", "PASS", "COOKIE", "BEARER", "JWT", "CONN_STR", "DSN",
    ];
    BOUNDARY_MARKERS.iter().any(|m| {
        upper == *m
            || upper.ends_with(&format!("_{m}"))
            || upper.starts_with(&format!("{m}_"))
            || upper.contains(&format!("_{m}_"))
    })
}

/// Validates env vars passed into the sandbox: rejects dangerous/reserved keys,
/// control/NUL characters, secret-like key names, and values (or `KEY=VALUE`)
/// flagged by `scan_text_strict`.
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
            "PATH"
                | "HOME"
                | "TMPDIR"
                | "HTTP_PROXY"
                | "HTTPS_PROXY"
                | "ALL_PROXY"
                | "NO_PROXY"
                | "FTP_PROXY"
                | "GOPROXY"
                | "BASH_ENV"
                | "ENV"
                | "IFS"
                | "SHELLOPTS"
                | "PS4"
                | "CDPATH"
                | "PROMPT_COMMAND"
                | "PYTHONSTARTUP"
                | "PYTHONPATH"
                | "PYTHONHOME"
                | "NODE_OPTIONS"
                | "NODE_PATH"
                | "NODE_EXTRA_CA_CERTS"
                | "PERL5OPT"
                | "PERL5LIB"
                | "RUBYOPT"
                | "RUBYLIB"
                | "JAVA_TOOL_OPTIONS"
                | "_JAVA_OPTIONS"
                | "GCONV_PATH"
                | "HOSTALIASES"
                | "SSL_CERT_FILE"
                | "SSL_CERT_DIR"
                | "REQUESTS_CA_BUNDLE"
                | "CURL_CA_BUNDLE"
        ) || upper.starts_with("LD_")
            || upper.starts_with("DYLD_")
            || upper.starts_with("WSL_")
            || upper.starts_with("LC_")
            || upper.starts_with("PYTHON")
            || upper.starts_with("GIT_");
        if forbidden {
            return Err(SandboxError::InvalidEnv {
                key: k.clone(),
                reason: "reserved or dangerous environment variable key".to_owned(),
            });
        }
        if is_secret_like_env_key(&upper) {
            return Err(SandboxError::SecretInEnv { key: k.clone() });
        }
        if v.chars().any(|c| c == '\0' || c.is_control()) {
            return Err(SandboxError::InvalidEnv {
                key: k.clone(),
                reason: "value contains NUL or control characters".to_owned(),
            });
        }
        if !scan_text_strict(v).is_empty() || !scan_text_strict(&format!("{k}={v}")).is_empty() {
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

fn reject_unsafe_windows_path_prefix(path: &Path) -> Result<(), SandboxError> {
    #[cfg(windows)]
    {
        use std::path::Prefix;
        for comp in path.components() {
            if let Component::Prefix(prefix) = comp {
                match prefix.kind() {
                    Prefix::Disk(_) | Prefix::VerbatimDisk(_) => {}
                    Prefix::UNC(..) | Prefix::VerbatimUNC(..) => {
                        return Err(SandboxError::InvalidWorkdir {
                            path: path.display().to_string(),
                            reason: "UNC network paths are forbidden for workdir".to_owned(),
                        });
                    }
                    Prefix::DeviceNS(_) | Prefix::Verbatim(_) => {
                        return Err(SandboxError::InvalidWorkdir {
                            path: path.display().to_string(),
                            reason:
                                "Windows device/volume namespace paths are forbidden for workdir"
                                    .to_owned(),
                        });
                    }
                }
            }
        }
        // Catch incomplete or slash-normalized UNC/device prefixes before any filesystem I/O.
        let raw = path.to_string_lossy();
        let normalized = raw.replace('/', "\\");
        if normalized.starts_with(r"\\") {
            let is_verbatim_disk = normalized.strip_prefix(r"\\?\").is_some_and(|rest| {
                let b = rest.as_bytes();
                b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
            });
            if !is_verbatim_disk {
                return Err(SandboxError::InvalidWorkdir {
                    path: path.display().to_string(),
                    reason: "UNC or Windows device/volume paths are forbidden for workdir"
                        .to_owned(),
                });
            }
        }
    }
    #[cfg(not(windows))]
    let _ = path;
    Ok(())
}

#[cfg(windows)]
fn windows_drive_segments_lower(path: &Path) -> Vec<String> {
    path.components()
        .filter_map(|c| match c {
            Component::Normal(os) => Some(os.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect()
}

/// Validates a host workdir to be bind-mounted into the sandbox.
/// Refuses UNC/device/volume prefixes (before any filesystem access),
/// nonexistent paths, non-directories, filesystem/drive roots, and obvious
/// sensitive host roots (`$HOME`, `C:\Users\<user>`, `.ssh`, `.orca`,
/// `Windows`, `Program Files`, `/etc`, `/usr`, `/var`).
pub fn validate_workdir(path: &Path) -> Result<PathBuf, SandboxError> {
    // Reject Windows UNC / device / verbatim-volume prefixes BEFORE touching
    // the filesystem (`exists()`, `is_dir()`, `canonicalize()`) so SMB/NTLM
    // egress can never be triggered.
    reject_unsafe_windows_path_prefix(path)?;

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
    reject_unsafe_windows_path_prefix(&canon)?;
    let clean = strip_verbatim_prefix(&canon);

    if is_filesystem_root(&clean) {
        return Err(SandboxError::InvalidWorkdir {
            path: clean.display().to_string(),
            reason: "mounting a filesystem or drive root is forbidden".to_owned(),
        });
    }

    let cmp = normalize_cmp(&clean);

    // Check $HOME / $USERPROFILE exact match (canonicalized when possible).
    for var in ["HOME", "USERPROFILE"] {
        if let Ok(home_raw) = std::env::var(var) {
            if !home_raw.trim().is_empty() {
                let home_path = Path::new(&home_raw);
                let home_canon =
                    std::fs::canonicalize(home_path).unwrap_or_else(|_| home_path.to_path_buf());
                let home_cmp = normalize_cmp(&home_canon);
                if !home_cmp.is_empty() && cmp == home_cmp {
                    return Err(SandboxError::InvalidWorkdir {
                        path: clean.display().to_string(),
                        reason: "mounting user home directory directly is forbidden".to_owned(),
                    });
                }
            }
        }
    }

    // Refuse Windows user profile root (C:/Users or C:/Users/<user>), AppData, and system dirs.
    #[cfg(windows)]
    {
        let segs = windows_drive_segments_lower(&clean);
        if segs.first().map(String::as_str) == Some("users") && segs.len() <= 2 {
            return Err(SandboxError::InvalidWorkdir {
                path: clean.display().to_string(),
                reason: "mounting Windows Users or user profile root is forbidden".to_owned(),
            });
        }
        if matches!(
            segs.first().map(String::as_str),
            Some("windows" | "program files" | "program files (x86)" | "programdata")
        ) {
            return Err(SandboxError::InvalidWorkdir {
                path: clean.display().to_string(),
                reason: "mounting Windows system directory is forbidden".to_owned(),
            });
        }
        if let Some(pos) = segs.iter().position(|p| p == "appdata") {
            let temp_canon = std::fs::canonicalize(std::env::temp_dir())
                .unwrap_or_else(|_| std::env::temp_dir());
            let temp_cmp = normalize_cmp(&temp_canon);
            let is_temp_subdir = !temp_cmp.is_empty() && cmp.starts_with(&format!("{temp_cmp}/"));
            let is_local_temp_subdir = segs.get(pos + 1).map(String::as_str) == Some("local")
                && segs.get(pos + 2).map(String::as_str) == Some("temp")
                && segs.len() >= pos + 4;
            if !is_temp_subdir && !is_local_temp_subdir {
                return Err(SandboxError::InvalidWorkdir {
                    path: clean.display().to_string(),
                    reason: "mounting Windows AppData directory is forbidden".to_owned(),
                });
            }
        }
    }
    #[cfg(not(windows))]
    {
        for sys_root in [
            "/etc", "/usr", "/var", "/bin", "/sbin", "/lib", "/lib64", "/proc", "/sys", "/dev",
            "/root", "/boot", "/mnt", "/run", "/media", "/opt",
        ] {
            if cmp == sys_root || cmp.starts_with(&format!("{sys_root}/")) {
                return Err(SandboxError::InvalidWorkdir {
                    path: clean.display().to_string(),
                    reason: format!("mounting system directory '{sys_root}' is forbidden"),
                });
            }
        }
        let parts: Vec<&str> = cmp.split('/').collect();
        if parts.len() >= 2 && parts.len() <= 3 && parts[1] == "home" {
            return Err(SandboxError::InvalidWorkdir {
                path: clean.display().to_string(),
                reason: "mounting /home or a user home directory is forbidden".to_owned(),
            });
        }
    }

    // Refuse any path inside sensitive credential/runtime directories on all platforms.
    for comp in clean.components() {
        if let Component::Normal(os) = comp {
            let seg = os.to_string_lossy();
            let seg_lower = fold_name_for_policy(&seg);
            if matches!(seg_lower.as_str(), ".git" | ".orca")
                || is_credential_dir_folded(&seg_lower)
            {
                return Err(SandboxError::InvalidWorkdir {
                    path: clean.display().to_string(),
                    reason: format!("mounting sensitive directory '{seg}' is forbidden"),
                });
            }
        }
    }

    Ok(clean)
}

/// Folds a filename for policy comparisons: NFKC compatibility normalization
/// (so fullwidth/mathematical/compatibility forms collapse to ASCII), Unicode
/// lowercasing, and removal of combining marks (so e.g. `.GİT` folds to `.git`).
pub fn fold_name_for_policy(name: &str) -> String {
    let nfkc: String = name.nfkc().collect();
    let lower = nfkc.to_lowercase();
    let mut out = String::with_capacity(lower.len());
    for ch in lower.chars() {
        let cp = ch as u32;
        // Drop combining marks (e.g. the dot left by lowercasing U+0130).
        if (0x0300..=0x036F).contains(&cp)
            || (0x1AB0..=0x1AFF).contains(&cp)
            || (0x1DC0..=0x1DFF).contains(&cp)
            || (0x20D0..=0x20FF).contains(&cp)
            || (0xFE20..=0xFE2F).contains(&cp)
        {
            continue;
        }
        match ch {
            '\u{017F}' | '\u{03C2}' => out.push('s'),
            '\u{0131}' => out.push('i'),
            _ => out.push(ch),
        }
    }
    out
}

const CREDENTIAL_DIR_NAMES: [&str; 7] = [
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".docker",
    ".azure",
    ".password-store",
];

fn is_credential_dir_folded(folded: &str) -> bool {
    CREDENTIAL_DIR_NAMES.contains(&folded)
}

fn is_credential_filename_folded(folded: &str) -> bool {
    matches!(
        folded,
        ".netrc"
            | "_netrc"
            | "credentials"
            | "credentials.json"
            | "credentials.yaml"
            | "credentials.yml"
            | "credentials.yml.enc"
            | "known_hosts"
            | "authorized_keys"
            | "id_dsa"
            | "id_ecdsa"
            | "id_rsa"
            | "id_ed25519"
            | "id_ecdsa_sk"
            | "id_ed25519_sk"
            | ".git-credentials"
            | ".npmrc"
            | ".pypirc"
            | ".pgpass"
            | ".htpasswd"
            | ".dockercfg"
            | ".vault-token"
            | "secrets.json"
            | "secrets.yaml"
            | "secrets.yml"
    )
}

/// Returns `true` if `name` is a Unicode-fold, case-insensitive danger
/// filename that must be masked or excluded from staging/sync-back.
pub fn is_danger_filename(name: &str) -> bool {
    let folded = fold_name_for_policy(name);
    folded == ".git"
        || folded == ".orca"
        || folded == ".env"
        || folded.starts_with(".env.")
        || folded == "soul.md"
        || folded == "values.md"
        || is_blocked_filename(&folded).is_some()
        || is_credential_filename_folded(&folded)
}

/// Returns `true` if `name` is a directory skipped during staging and refused
/// on sync-back (Unicode-folded `.git`, `.orca`, build dirs, credential stores).
pub fn is_staging_excluded_dir(name: &str) -> bool {
    let folded = fold_name_for_policy(name);
    folded == ".git"
        || folded == ".orca"
        || folded == "target"
        || folded == "node_modules"
        || is_credential_dir_folded(&folded)
}

/// Bounded walk (max depth 32, never following symlinks) discovering files and
/// directories inside `workdir` that must be masked read-only inside the jail:
/// - `.git` (case-insensitive; if regular file → mask as `File`, if dir → mask
///   the `.git` directory itself as `Dir` with RO tmpfs so `rename` returns EBUSY
///   and nested `hooks`/`config`/`config.worktree`/`modules/*` are all sealed)
/// - `.env`, `.env.*`, `SOUL.md`, `VALUES.md`, and `secrets::is_blocked_filename` (`File`)
pub fn discover_danger_masks(workdir: &Path) -> Vec<DangerMask> {
    let mut masks = BTreeSet::new();
    walk_danger_masks(workdir, "", 0, &mut masks);
    masks.into_iter().collect()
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
        // Never follow symlinks or Windows reparse points so we cannot escape `workdir`.
        if crate::tar_stage::is_symlink_or_reparse_point(&meta) {
            continue;
        }
        let folded = fold_name_for_policy(&name);
        if folded == ".git" || folded == ".orca" {
            if ft.is_file() {
                out.insert(DangerMask {
                    rel_path: rel,
                    kind: DangerMaskKind::File,
                });
            } else if ft.is_dir() {
                out.insert(DangerMask {
                    rel_path: rel,
                    kind: DangerMaskKind::Dir,
                });
            }
            continue;
        }
        if ft.is_dir() && is_credential_dir_folded(&folded) {
            out.insert(DangerMask {
                rel_path: rel,
                kind: DangerMaskKind::Dir,
            });
            continue;
        }
        if ft.is_file() && is_danger_filename(&name) {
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
        assert_eq!(validate_allow_host("*.github.com").unwrap(), "*.github.com");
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
            "intranet",
            "16843009",
            "1.1",
            "0x01010101",
            "1.0x01",
        ] {
            assert!(
                validate_allow_host(bad).is_err(),
                "expected '{bad}' rejected"
            );
        }
    }

    #[test]
    fn validates_env_allowlist_and_blocks_secrets() {
        let mut ok = BTreeMap::new();
        ok.insert("MY_APP_MODE".to_owned(), "test".to_owned());
        ok.insert("AUTHOR_NAME".to_owned(), "alice".to_owned());
        ok.insert("BYPASS_CACHE".to_owned(), "1".to_owned());
        ok.insert(
            "DATABASE_URL".to_owned(),
            "postgres://localhost:5432/mydb".to_owned(),
        );
        assert!(validate_env_allowlist(&ok).is_ok());

        for bad_key in [
            "PATH",
            "HOME",
            "TMPDIR",
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
            "WSL_INTEROP",
            "LC_ALL",
            "LC_CTYPE",
            "HTTP_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "NO_PROXY",
            "FTP_PROXY",
            "GOPROXY",
            "BASH_ENV",
            "ENV",
            "IFS",
            "SHELLOPTS",
            "PS4",
            "CDPATH",
            "PROMPT_COMMAND",
            "PYTHONSTARTUP",
            "PYTHONPATH",
            "PYTHONHOME",
            "PYTHONWARNINGS",
            "NODE_OPTIONS",
            "NODE_PATH",
            "NODE_EXTRA_CA_CERTS",
            "PERL5OPT",
            "PERL5LIB",
            "RUBYOPT",
            "RUBYLIB",
            "GIT_SSH_COMMAND",
            "GIT_CONFIG_COUNT",
            "JAVA_TOOL_OPTIONS",
            "_JAVA_OPTIONS",
            "GCONV_PATH",
            "HOSTALIASES",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
            "MY_SECRET",
            "APISECRET",
            "GITHUB_TOKEN",
            "MYTOKEN",
            "AUTHTOKEN",
            "API_KEY",
            "DB_PASSWORD",
            "PGPASSWORD",
            "MYSQL_PWD",
            "DBPWD",
            "DB_PASS",
            "PGPASSFILE",
            "PRIVATE_KEY_DATA",
            "PRIVATEKEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_ACCESS_KEY",
            "ACCESS_KEY_ID",
            "MY_APIKEY",
            "GCP_SERVICE_ACCOUNT_CREDENTIALS",
            "SIGNING_KEY",
            "DB_PASSPHRASE",
            "CONNECTION_STRING",
            "REDIS_CONN_STR",
            "SENTRY_DSN",
            "SESSION_COOKIE",
            "JWT_AUDIENCE",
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

        let mut kv_secret = BTreeMap::new();
        let fake_kv = ["api", "_key=", "abcdefghijklmnopqrstuvwxyz123456"].concat();
        kv_secret.insert("AUTH_VALUE".to_owned(), fake_kv);
        assert!(matches!(
            validate_env_allowlist(&kv_secret),
            Err(SandboxError::SecretInEnv { .. })
        ));

        let mut url_secret = BTreeMap::new();
        let fake_pg = ["postgres://", "user", ":", "pass", "@host/db"].concat();
        url_secret.insert("DATABASE_URL".to_owned(), fake_pg);
        assert!(matches!(
            validate_env_allowlist(&url_secret),
            Err(SandboxError::SecretInEnv { .. })
        ));

        let mut redis_secret = BTreeMap::new();
        let fake_redis = ["redis://", ":", "s3cr3t", "@127.0.0.1:6379/0"].concat();
        redis_secret.insert("CACHE_URL".to_owned(), fake_redis);
        assert!(matches!(
            validate_env_allowlist(&redis_secret),
            Err(SandboxError::SecretInEnv { .. })
        ));
    }

    #[test]
    fn rejects_invalid_workdir_roots() {
        if cfg!(windows) {
            assert!(validate_workdir(Path::new(r"C:\")).is_err());
            assert!(validate_workdir(Path::new(r"D:\")).is_err());
            assert!(validate_workdir(Path::new(r"C:\Users")).is_err());
            if let Ok(up) = std::env::var("USERPROFILE") {
                assert!(validate_workdir(Path::new(&up)).is_err());
            }
            // UNC, verbatim UNC, device namespace, and verbatim volume paths
            // must be rejected BEFORE any filesystem I/O (no SMB/NTLM).
            for bad_win_prefix in [
                r"\\localhost\c$\Users\Public",
                r"\\?\UNC\localhost\c$\Users\Public",
                r"\\attacker\share",
                "//attacker/share",
                r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\",
                r"\\.\C:\Windows",
            ] {
                let err = validate_workdir(Path::new(bad_win_prefix))
                    .expect_err(&format!("expected '{bad_win_prefix}' rejected"));
                let msg = err.to_string();
                assert!(
                    msg.contains("UNC") || msg.contains("device/volume"),
                    "expected prefix rejection (not exists/io error) for '{bad_win_prefix}', got: {msg}"
                );
            }
        } else {
            assert!(validate_workdir(Path::new("/")).is_err());
            assert!(validate_workdir(Path::new("/etc")).is_err());
            assert!(validate_workdir(Path::new("/usr")).is_err());
            assert!(validate_workdir(Path::new("/mnt")).is_err());
            assert!(validate_workdir(Path::new("/run")).is_err());
        }
        let tmp = TempDir::new().unwrap();
        assert!(validate_workdir(tmp.path()).is_ok());
        for sensitive in [
            ".git",
            ".ssh",
            ".orca",
            ".gnupg",
            ".aws",
            ".kube",
            ".docker",
            ".azure",
            ".AZURE",
            ".password-store",
            ".azure/cliextensions",
            ".password-store/work",
        ] {
            let dir = tmp.path().join(sensitive);
            fs::create_dir_all(&dir).unwrap();
            assert!(
                validate_workdir(&dir).is_err(),
                "expected {sensitive} rejected"
            );
        }
        let nested_git = tmp.path().join("repo/.git/hooks");
        fs::create_dir_all(&nested_git).unwrap();
        assert!(validate_workdir(&nested_git).is_err());
    }

    #[test]
    fn unicode_compat_and_casefold_aliases_are_dangerous() {
        for bad in [
            ".GİT",
            "．ｇｉｔ",
            ".orca",
            ".ORCA",
            "．ｏｒｃａ",
            "ｓｏｕｌ.ｍｄ",
            "𝔰𝔬𝔲𝔩.𝔪𝔡",
            ".ＥＮＶ",
            ".env.production",
            "SOUL.MD",
            "Values.md",
            "credentials",
            "Credentials.json",
            "known_hosts",
            "id_ed25519",
            ".netrc",
            "server.PEM",
        ] {
            assert!(
                is_danger_filename(bad),
                "expected danger filename for '{bad}' (folded='{}')",
                fold_name_for_policy(bad)
            );
        }
        for excluded_dir in [
            ".GIT",
            "．ｇｉｔ",
            ".orca",
            ".ORCA",
            "．ｏｒｃａ",
            ".SSH",
            ".aws",
            ".Gnupg",
            ".kube",
            ".docker",
            ".azure",
            ".password-store",
            "target",
            "node_modules",
        ] {
            assert!(
                is_staging_excluded_dir(excluded_dir),
                "expected excluded dir for '{excluded_dir}' (folded='{}')",
                fold_name_for_policy(excluded_dir)
            );
        }
        for safe in ["readme.md", "src", ".github", "credentials_helper.rs"] {
            assert!(!is_danger_filename(safe), "unexpected danger: {safe}");
            assert!(
                !is_staging_excluded_dir(safe),
                "unexpected excluded dir: {safe}"
            );
        }
    }

    #[test]
    fn discovers_danger_masks_and_ignores_symlinks() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join(".git/hooks")).unwrap();
        fs::write(root.join(".git/config"), "[core]\n").unwrap();
        fs::create_dir_all(root.join(".orca")).unwrap();
        fs::write(root.join(".orca/state.json"), "{}\n").unwrap();
        fs::write(root.join(".env"), "FOO=bar\n").unwrap();
        fs::write(root.join(".env.local"), "BAZ=qux\n").unwrap();
        fs::write(root.join("SOUL.md"), "identity\n").unwrap();
        fs::write(root.join("VALUES.md"), "values\n").unwrap();
        fs::write(root.join("server.pem"), "key\n").unwrap();
        fs::write(root.join("id_ed25519"), "sshkey\n").unwrap();
        fs::create_dir_all(root.join("sub/.GIT/hooks")).unwrap();
        fs::write(root.join("sub/.env.prod"), "PROD=1\n").unwrap();
        fs::create_dir_all(root.join("nested")).unwrap();
        fs::write(root.join("nested/.git"), "gitdir: ../elsewhere\n").unwrap();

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
        expect(".git", DangerMaskKind::Dir);
        expect(".orca", DangerMaskKind::Dir);
        expect("sub/.GIT", DangerMaskKind::Dir);
        expect("nested/.git", DangerMaskKind::File);
        expect(".env", DangerMaskKind::File);
        expect(".env.local", DangerMaskKind::File);
        expect("SOUL.md", DangerMaskKind::File);
        expect("VALUES.md", DangerMaskKind::File);
        expect("server.pem", DangerMaskKind::File);
        expect("id_ed25519", DangerMaskKind::File);
        expect("sub/.env.prod", DangerMaskKind::File);
        assert!(!masks.iter().any(|m| m.rel_path == ".env.link"));
    }
}
