pub mod error;
pub mod git_info;
pub mod routes;
pub mod security;
pub mod state;
pub mod static_files;

pub use error::{ApiError, WebError};
pub use git_info::{list_identity_proposal_branches, read_memory_diffs, GitCommitDiff, GitDiffsReport};
pub use routes::build_router;
pub use security::{
    validate_bind_addr, validate_host_header, validate_origin_for_request, validate_origin_header,
    SecurityPolicy, CSP_POLICY,
};
pub use state::{
    is_proxy_url_loopback, normalize_proxy_base_url, WebConfig, WebState, DEFAULT_PROXY_URL,
    DEFAULT_WEB_BIND, MAX_BODY_BYTES,
};

use std::net::SocketAddr;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

pub struct WebServer {
    pub local_addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
}

impl WebServer {
    /// Validate bind address, bind TCP listener, update bound port for Host/Origin checks,
    /// and spawn the axum HTTP server.
    pub async fn start(mut config: WebConfig) -> Result<Self, WebError> {
        validate_bind_addr(config.bind_addr, config.allow_remote_bind)?;
        let listener = TcpListener::bind(config.bind_addr).await?;
        let local_addr = listener.local_addr()?;
        config.bind_addr = local_addr;

        let state = WebState::new(config)?;
        let router = build_router(state);

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let join = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await
        });

        Ok(Self {
            local_addr,
            shutdown_tx: Some(shutdown_tx),
            join: Some(join),
        })
    }

    pub async fn shutdown(mut self) -> std::io::Result<()> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(join) = self.join.take() {
            match join.await {
                Ok(res) => res,
                Err(err) => Err(std::io::Error::new(
                    std::io::ErrorKind::Other,
                    format!("web server task join error: {err}"),
                )),
            }
        } else {
            Ok(())
        }
    }
}

/// Returns the configured web directory when `<web_dir>/index.html` exists.
fn config_web_dir_status(state: &WebState) -> Option<std::path::PathBuf> {
    if static_files::web_console_available(state) {
        state.config.web_dir.clone()
    } else {
        None
    }
}

/// Blocking convenience runner for CLI usage with Ctrl-C graceful shutdown.
pub async fn serve_until_ctrl_c(mut config: WebConfig) -> Result<(), WebError> {
    validate_bind_addr(config.bind_addr, config.allow_remote_bind)?;
    let listener = TcpListener::bind(config.bind_addr).await?;
    let local_addr = listener.local_addr()?;
    config.bind_addr = local_addr;

    let state = WebState::new(config)?;
    let console_dir = config_web_dir_status(&state);
    let router = build_router(state);

    eprintln!(
        "rusty-ai web listening on http://{local_addr} (API under /api/*, Ctrl-C to stop)"
    );
    match console_dir {
        Some(dir) => eprintln!("Amadeus Console: serving {}", dir.display()),
        None => eprintln!(
            "Amadeus Console not built; serving status page (run `pnpm --dir web install && pnpm --dir web build` or pass --web-dir)."
        ),
    }

    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
