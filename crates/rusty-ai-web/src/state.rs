use crate::error::WebError;
use rusty_ai_core::config::{resolve_relative, EnvStore, WorkspacePaths};
use rusty_ai_core::release::ReleaseManifest;
use rusty_ai_memory::{resolve_embedder_selection, EmbedderSelection};
use rusty_ai_proactive::DEFAULT_MODEL_ALIAS;
use rusty_ai_supervisor::effective_inference_api_key;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

pub const DEFAULT_WEB_BIND: &str = "127.0.0.1:8082";
pub const DEFAULT_PROXY_URL: &str = "http://127.0.0.1:8081";
pub const MAX_BODY_BYTES: usize = 256 * 1024;
pub const PROXY_HEALTH_TIMEOUT: Duration = Duration::from_millis(1500);
pub const PROXY_CHAT_TIMEOUT: Duration = Duration::from_secs(180);

/// Normalized base proxy origin URL (no trailing slash, no trailing `/v1`,
/// no query, fragment, userinfo, or backslash).
pub fn normalize_proxy_base_url(raw: &str) -> Result<String, WebError> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(WebError::InvalidProxyUrl(raw.to_owned()));
    }
    if trimmed.contains(['?', '#', '\\'])
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(WebError::InvalidProxyUrl(raw.to_owned()));
    }
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return Err(WebError::InvalidProxyUrl(raw.to_owned()));
    };
    if !matches!(scheme.to_ascii_lowercase().as_str(), "http" | "https") {
        return Err(WebError::InvalidProxyUrl(raw.to_owned()));
    }
    if rest.is_empty() || rest.starts_with('/') || rest.contains('@') {
        return Err(WebError::InvalidProxyUrl(raw.to_owned()));
    }
    let authority = rest.split('/').next().unwrap_or("");
    let host = parse_proxy_authority_host(authority)
        .ok_or_else(|| WebError::InvalidProxyUrl(raw.to_owned()))?;
    if host.is_empty() {
        return Err(WebError::InvalidProxyUrl(raw.to_owned()));
    }
    let base = trimmed
        .strip_suffix("/v1")
        .unwrap_or(trimmed)
        .trim_end_matches('/');
    Ok(base.to_owned())
}

fn parse_proxy_authority_host(authority: &str) -> Option<String> {
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        let ip_str = &rest[..end];
        let ip = IpAddr::from_str(ip_str).ok()?;
        if !ip.is_ipv6() {
            return None;
        }
        let tail = &rest[end + 1..];
        if !tail.is_empty() {
            let port_str = tail.strip_prefix(':')?;
            let port: u16 = port_str.parse().ok()?;
            if port == 0 {
                return None;
            }
        }
        Some(ip.to_string())
    } else {
        if authority.contains(['[', ']']) {
            return None;
        }
        let (host, port_opt) = match authority.split_once(':') {
            Some((h, p)) => {
                if p.contains(':') {
                    return None;
                }
                (h, Some(p))
            }
            None => (authority, None),
        };
        if host.is_empty() {
            return None;
        }
        if let Some(p) = port_opt {
            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let port: u16 = p.parse().ok()?;
            if port == 0 {
                return None;
            }
        }
        Some(host.to_ascii_lowercase())
    }
}

/// Returns `true` if the normalized proxy URL points to a loopback host (`127.0.0.1`, `localhost`, `::1`).
pub fn is_proxy_url_loopback(url: &str) -> bool {
    let Some((_, rest)) = url.split_once("://") else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    let Some(host) = parse_proxy_authority_host(authority) else {
        return false;
    };
    if host == "localhost" {
        return true;
    }
    IpAddr::from_str(&host).is_ok_and(|ip| ip.is_loopback())
}

#[derive(Debug, Clone)]
pub struct WebConfig {
    pub bind_addr: SocketAddr,
    pub allow_remote_bind: bool,
    pub proxy_base_url: String,
    pub workspace_root: PathBuf,
    pub memory_dir: PathBuf,
    pub state_db: PathBuf,
    pub memory_index_db: PathBuf,
    pub model_alias: String,
    pub send_chat_template_kwargs: bool,
    pub api_key: Option<String>,
    pub embedder_selection: EmbedderSelection,
    pub feed_urls: Vec<String>,
    pub read_roots: Vec<PathBuf>,
    /// Built Amadeus Console directory (`web/dist`). When `<web_dir>/index.html` is missing the
    /// server falls back to the built-in status page.
    pub web_dir: Option<PathBuf>,
}

impl WebConfig {
    pub fn from_workspace(
        bind_addr: SocketAddr,
        allow_remote_bind: bool,
        proxy_url: &str,
        paths: &WorkspacePaths,
        env: &EnvStore,
    ) -> Result<Self, WebError> {
        let proxy_base_url = normalize_proxy_base_url(proxy_url)?;
        let manifest = ReleaseManifest::load(&paths.release_manifest).ok();
        let model_alias = manifest
            .as_ref()
            .map(|m| m.inference.model_alias.clone())
            .unwrap_or_else(|| DEFAULT_MODEL_ALIAS.to_owned());
        let send_chat_template_kwargs = manifest
            .as_ref()
            .map(|m| m.inference.should_send_chat_template_kwargs())
            .unwrap_or(true);
        let embedder_selection =
            resolve_embedder_selection(None, false, None, None, env).unwrap_or_default();
        let backend = manifest
            .as_ref()
            .and_then(|m| m.inference.backend().ok())
            .unwrap_or_default();
        let auth_key = effective_inference_api_key(backend, env).map(|s| s.expose().to_owned());
        let feed_urls = env
            .get_prefixed("EXPLORE_FEEDS")
            .map(|raw| {
                raw.split([',', ';', '\n'])
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let read_roots = env
            .get_prefixed("EXPLORE_READ_ROOTS")
            .map(|raw| {
                std::env::split_paths(&raw)
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| {
                        if p.is_absolute() {
                            p
                        } else {
                            resolve_relative(&p.to_string_lossy(), &paths.workspace_root)
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(Self {
            bind_addr,
            allow_remote_bind,
            proxy_base_url,
            workspace_root: paths.workspace_root.clone(),
            memory_dir: paths.memory_dir.clone(),
            state_db: paths.state_db.clone(),
            memory_index_db: paths.memory_index_db.clone(),
            model_alias,
            send_chat_template_kwargs,
            api_key: auth_key,
            embedder_selection,
            feed_urls,
            read_roots,
            web_dir: Some(paths.agent_dir.join("web").join("dist")),
        })
    }
}

#[derive(Clone)]
pub struct WebState {
    pub config: Arc<WebConfig>,
    pub avatar: Arc<rusty_ai_avatar::AvatarHost>,
    pub health_client: reqwest::Client,
    pub chat_client: reqwest::Client,
    /// Non-blocking guard (`try_lock_owned`) preventing concurrent explore/heartbeat runs.
    pub action_guard: Arc<Mutex<()>>,
}

impl WebState {
    pub fn new(config: WebConfig) -> Result<Self, WebError> {
        let health_client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(PROXY_HEALTH_TIMEOUT)
            .build()?;
        let chat_client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(PROXY_CHAT_TIMEOUT)
            .build()?;
        Ok(Self {
            config: Arc::new(config),
            avatar: rusty_ai_avatar::AvatarHost::new(),
            health_client,
            chat_client,
            action_guard: Arc::new(Mutex::new(())),
        })
    }

    pub fn proxy_v1_url(&self) -> String {
        format!("{}/v1", self.config.proxy_base_url)
    }

    pub fn proxy_health_url(&self) -> String {
        format!("{}/health", self.config.proxy_base_url)
    }

    pub fn proxy_chat_completions_url(&self) -> String {
        format!("{}/v1/chat/completions", self.config.proxy_base_url)
    }
}
