use anyhow::Context;
use clap::Args;
use rusty_ai_core::config::{EnvStore, WorkspacePaths};
use rusty_ai_web::{
    is_proxy_url_loopback, serve_until_ctrl_c, validate_bind_addr, WebConfig, DEFAULT_PROXY_URL,
    DEFAULT_WEB_BIND,
};
use std::net::SocketAddr;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub struct WebArgs {
    /// Socket address to bind the web API server to (loopback-only unless --allow-remote-bind).
    #[arg(long, default_value = DEFAULT_WEB_BIND)]
    pub bind: String,
    /// Base URL of the local OpenAI-compatible rusty-ai-proxy.
    #[arg(long, default_value = DEFAULT_PROXY_URL)]
    pub proxy_url: String,
    /// Explicitly allow binding to a non-loopback interface (disabled by default for security).
    #[arg(long)]
    pub allow_remote_bind: bool,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Directory containing the built Amadeus Console (`index.html` + `assets/`).
    /// Defaults to `<agent_dir>/web/dist`; falls back to a built-in status page when absent.
    #[arg(long)]
    pub web_dir: Option<PathBuf>,
}

pub fn run(args: WebArgs) -> anyhow::Result<()> {
    let bind_addr: SocketAddr = args
        .bind
        .trim()
        .parse()
        .with_context(|| format!("invalid --bind socket address '{}'", args.bind))?;
    // Fail fast before resolving workspace or spawning runtime if non-loopback is disallowed.
    validate_bind_addr(bind_addr, args.allow_remote_bind)?;

    let paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&paths.env_file)?;
    let paths = paths.with_env(&env);
    let mut config = WebConfig::from_workspace(
        bind_addr,
        args.allow_remote_bind,
        &args.proxy_url,
        &paths,
        &env,
    )?;
    if let Some(dir) = args.web_dir.as_ref() {
        config.web_dir = Some(dir.clone());
    }
    if !is_proxy_url_loopback(&config.proxy_base_url) {
        eprintln!(
            "WARNING: --proxy-url '{}' points to a non-loopback host; prompts and recalled memories will leave localhost.",
            config.proxy_base_url
        );
    }

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(serve_until_ctrl_c(config))?;
    Ok(())
}
