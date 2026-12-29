use anyhow::Context;
use clap::Args;
use rusty_ai_core::config::{display_path, EnvStore, WorkspacePaths};
use rusty_ai_core::release::{InferenceBackend, ReleaseManifest};
use rusty_ai_proxy::{ProxyConfig, ProxyServer, DEFAULT_PROXY_BIND, DEFAULT_UPSTREAM_URL};
use rusty_ai_supervisor::{effective_inference_api_key, query_gpu_vram};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Args)]
pub struct ProxyArgs {
    /// Loopback bind address (non-loopback rejected in M1).
    #[arg(long, default_value = DEFAULT_PROXY_BIND)]
    pub bind: String,
    /// Upstream OpenAI-compatible server URL.
    #[arg(long, default_value = DEFAULT_UPSTREAM_URL)]
    pub upstream: String,
    /// Override path to state.db.
    #[arg(long)]
    pub db: Option<PathBuf>,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
}

type VramCache = Arc<Mutex<Option<(Instant, Option<u64>)>>>;

fn cached_vram_sampler() -> Arc<dyn Fn() -> Option<u64> + Send + Sync> {
    let cache: VramCache = Arc::new(Mutex::new(None));
    Arc::new(move || {
        let mut guard = cache.lock().ok()?;
        let now = Instant::now();
        if let Some((ts, val)) = *guard {
            if now.duration_since(ts) < Duration::from_secs(5) {
                return val;
            }
        }
        let val = query_gpu_vram().map(|g| g.free_mib);
        *guard = Some((now, val));
        val
    })
}

pub fn run(args: ProxyArgs) -> anyhow::Result<()> {
    let bind_addr: SocketAddr = args
        .bind
        .parse()
        .with_context(|| format!("invalid bind address '{}'", args.bind))?;
    let base_paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&base_paths.env_file)?;
    let paths = base_paths.with_env(&env);
    let db_path = args.db.unwrap_or(paths.state_db);
    let manifest = ReleaseManifest::load(&paths.release_manifest).ok();
    let backend = manifest
        .as_ref()
        .and_then(|m| m.inference.backend().ok())
        .unwrap_or(InferenceBackend::LlamaServer);
    let strata_no_api_key = backend == InferenceBackend::Strata
        && manifest
            .as_ref()
            .and_then(|m| m.inference.strata.as_ref())
            .is_some_and(|s| s.no_api_key);
    let upstream_key = if strata_no_api_key {
        None
    } else {
        effective_inference_api_key(backend, &env)
    };
    let upstream_health_path = manifest
        .as_ref()
        .map(|m| m.inference.effective_health_path().to_owned())
        .unwrap_or_else(|| "/health".to_owned());
    let upstream_model_override = manifest
        .as_ref()
        .and_then(|m| m.inference.effective_rewrite_model_alias().map(str::to_owned));

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let mut cfg = ProxyConfig::new(bind_addr, args.upstream.clone(), db_path.clone());
        cfg.upstream_health_path = upstream_health_path;
        cfg.upstream_model_override = upstream_model_override;
        cfg.upstream_api_key = upstream_key;
        cfg.vram_sampler = Some(cached_vram_sampler());

        let server = ProxyServer::bind(cfg).await?;
        let local_addr = server.local_addr();
        let shutdown_tx = server.shutdown_sender();

        println!(
            "rusty-ai proxy listening on http://{local_addr} -> {} (db: {})",
            args.upstream,
            display_path(&db_path)
        );

        let sig_tx = shutdown_tx.clone();
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            let _ = sig_tx.send(true);
        });

        let stats = server.run_until_shutdown().await?;
        println!(
            "Proxy stopped cleanly (traces written={}, failed={}).",
            stats.written, stats.failed
        );
        Ok(())
    })
}
