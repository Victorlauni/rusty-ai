use anyhow::{bail, Context};
use clap::{Args, ValueEnum};
use rusty_ai_core::config::{display_path, EnvStore, WorkspacePaths};
use rusty_ai_core::release::{ReleaseManifest, VramTier};
use rusty_ai_proxy::{
    start_minimal_control_server, ProxyConfig, ProxyServer, ShutdownCallback, ShutdownTarget,
};
use rusty_ai_supervisor::{
    build_llama_server_argv, classify_vram_status, clear_runtime_metadata_if_owned,
    compute_release_fingerprint, current_process_identity, effective_llama_api_key,
    evaluate_context_vram_guardrails, evaluate_vram_gate, is_identity_alive, probe_http_health,
    query_gpu_vram, read_runtime_metadata, redact_argv_for_display, send_shutdown_request,
    spawn_detached_supervisor, spawn_managed_child, terminate_verified_process,
    wait_for_http_health, write_runtime_metadata, BrakeCheck, ControlRuntimeInfo, CrashBrakeState,
    HealthProbeResult, InferenceRuntimeInfo, ManagedChild, ProxyRuntimeInfo, RuntimeMetadata,
    SpawnConfig, VramStatus, DEFAULT_HEALTH_TIMEOUT_SECS, PROCESS_EXIT_GRACE_MS,
};
use serde::Serialize;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OnlyComponent {
    Inference,
    Proxy,
}

impl OnlyComponent {
    fn as_str(self) -> &'static str {
        match self {
            Self::Inference => "inference",
            Self::Proxy => "proxy",
        }
    }
}

#[derive(Debug, Args)]
pub struct StartArgs {
    /// Start only a single component instead of inference + proxy.
    #[arg(long, value_enum)]
    pub only: Option<OnlyComponent>,
    /// Run supervisor in the foreground with Ctrl-C graceful shutdown.
    #[arg(long)]
    pub foreground: bool,
    /// Allow launch when free VRAM is below min_free_vram_mib.
    #[arg(long)]
    pub allow_tight_vram: bool,
    /// Skip SHA-256 verification of base model / adapter before launch.
    #[arg(long)]
    pub skip_hash: bool,
    /// Reset a tripped crash-loop brake before starting.
    #[arg(long)]
    pub force: bool,
    /// Proxy loopback port.
    #[arg(long, default_value_t = 8081)]
    pub proxy_port: u16,
    /// Inference llama-server loopback port (defaults to agent-release.yaml).
    #[arg(long)]
    pub inference_port: Option<u16>,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct StopArgs {
    /// Stop only a single component instead of the full stack.
    #[arg(long, value_enum)]
    pub only: Option<OnlyComponent>,
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct StatusArgs {
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct SuperviseArgs {
    #[arg(long, value_enum)]
    pub only: Option<OnlyComponent>,
    #[arg(long)]
    pub allow_tight_vram: bool,
    #[arg(long)]
    pub skip_hash: bool,
    #[arg(long)]
    pub force: bool,
    #[arg(long, default_value_t = 8081)]
    pub proxy_port: u16,
    #[arg(long)]
    pub inference_port: Option<u16>,
    #[arg(long)]
    pub root: Option<PathBuf>,
    #[arg(long)]
    pub runtime_id: Option<String>,
    #[arg(long)]
    pub preflight_verified: bool,
}

#[derive(Debug, Serialize)]
struct StartReport {
    ok: bool,
    runtime_id: String,
    supervisor_pid: u32,
    inference_pid: Option<u32>,
    inference_url: Option<String>,
    proxy_url: Option<String>,
    vram_free_mib: Option<u64>,
    vram_tier: Option<VramTier>,
}

#[derive(Debug, Serialize)]
struct StopReport {
    ok: bool,
    stopped: bool,
    component: String,
    method: String,
    vram_before_free_mib: Option<u64>,
    vram_after_free_mib: Option<u64>,
    vram_reclaimed_mib: Option<i64>,
}

#[derive(Debug, Serialize)]
struct StatusReport {
    running: bool,
    runtime_id: Option<String>,
    release_id: String,
    supervisor_pid: Option<u32>,
    supervisor_alive: bool,
    inference_pid: Option<u32>,
    inference_alive: bool,
    inference_url: Option<String>,
    inference_health: Option<HealthProbeResult>,
    proxy_url: Option<String>,
    proxy_health: Option<HealthProbeResult>,
    vram_total_mib: Option<u64>,
    vram_used_mib: Option<u64>,
    vram_free_mib: Option<u64>,
    vram_status: Option<VramStatus>,
    vram_label: Option<String>,
    vram_tier: Option<VramTier>,
    crash_brake_tripped: bool,
    crash_brake_failures_in_window: usize,
    crash_brake_last_error: Option<String>,
}

fn is_inference_running_and_healthy(alive: bool, health: Option<&HealthProbeResult>) -> bool {
    alive
        && health
            .and_then(|h| h.status_code)
            .is_some_and(|c| (200..300).contains(&c))
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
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

fn run_inference_preflight(
    paths: &WorkspacePaths,
    env: &EnvStore,
    manifest: &ReleaseManifest,
    allow_tight_vram: bool,
    skip_hash: bool,
    force: bool,
    quiet_stdout: bool,
) -> anyhow::Result<(PathBuf, String, Option<u64>, VramTier)> {
    let llama_bin = paths
        .find_llama_server(env)
        .context("llama-server binary not found (set LLAMA_SERVER_BIN or place in .tools/llama.cpp)")?;

    let fingerprint = compute_release_fingerprint(
        &manifest.release_id,
        &manifest.inference.base_model_sha256,
        if manifest.adapter.enabled {
            manifest.adapter.sha256.as_deref()
        } else {
            None
        },
        Some(&llama_bin),
    );
    let mut brake = CrashBrakeState::load(&paths.crash_brake_json)?
        .unwrap_or_else(|| CrashBrakeState::new(fingerprint.clone()));
    match brake.check(&fingerprint, now_ms(), force) {
        BrakeCheck::Tripped { failures_in_window } => {
            bail!(
                "crash-loop brake is tripped ({failures_in_window} failures in 15m; pass --force or change release fingerprint to reset)"
            );
        }
        BrakeCheck::Allow { reset_reason } => {
            if let Some(reason) = reset_reason {
                brake.save(&paths.crash_brake_json)?;
                eprintln!("[INFO] Reset crash-loop brake ({reason}).");
            }
        }
    }

    let gpu = query_gpu_vram().context("failed to query GPU VRAM via nvidia-smi")?;
    let ctx_guard = evaluate_context_vram_guardrails(
        &manifest.inference,
        Some(gpu.total_mib),
        Some(gpu.free_mib),
    );
    if !ctx_guard.allowed {
        bail!(
            "{}",
            ctx_guard
                .error
                .unwrap_or_else(|| "context/KV guardrail rejected launch".to_owned())
        );
    }
    for warn in &ctx_guard.warnings {
        eprintln!("WARNING: {warn}");
    }
    let gate = evaluate_vram_gate(gpu.free_mib, &manifest.inference, allow_tight_vram);
    if !gate.allowed {
        bail!("{}", gate.message);
    }
    if gate.tier != VramTier::Ok || gate.tight_override_used {
        eprintln!("{}", gate.message);
    } else if !quiet_stdout {
        eprintln!("[OK] {}", gate.message);
    }

    if !skip_hash && !quiet_stdout {
        eprintln!("[INFO] Verifying SHA-256 of pinned model artifact(s)...");
    }
    let verification = manifest.verify_artifacts(&paths.agent_dir, skip_hash);
    if !verification.ok {
        let failures: Vec<String> = verification
            .checks
            .iter()
            .filter(|c| c.status == "fail")
            .map(|c| format!("{}: {} ({})", c.name, c.detail, display_path(&c.path)))
            .collect();
        bail!("artifact verification failed: {}", failures.join("; "));
    }
    if !skip_hash && !quiet_stdout {
        eprintln!("[OK] Artifact SHA-256 verified.");
    }

    Ok((llama_bin, fingerprint, Some(gpu.free_mib), gate.tier))
}

fn spawn_and_wait_inference(
    paths: &WorkspacePaths,
    env: &EnvStore,
    manifest: &ReleaseManifest,
    llama_bin: &Path,
    inference_port: u16,
) -> anyhow::Result<ManagedChild> {
    let api_key = effective_llama_api_key(env);
    let argv = build_llama_server_argv(
        manifest,
        &paths.agent_dir,
        env,
        Some(inference_port),
        api_key.as_ref(),
    )?;
    eprintln!(
        "[INFO] Launching {} {}",
        display_path(llama_bin),
        redact_argv_for_display(&argv).join(" ")
    );
    let log_dir = paths.agent_dir.join("logs");
    let cfg = SpawnConfig {
        program: llama_bin.to_path_buf(),
        args: argv,
        cwd: Some(paths.agent_dir.clone()),
        env: Vec::new(),
        stdout_log: Some(log_dir.join("llama-server.out.log")),
        stderr_log: Some(log_dir.join("llama-server.err.log")),
    };
    let child = spawn_managed_child(&cfg)?;
    Ok(child)
}

async fn wait_child_health(
    child: &mut ManagedChild,
    inference_port: u16,
) -> anyhow::Result<()> {
    let health_url = format!("http://127.0.0.1:{inference_port}/health");
    wait_for_http_health(
        &health_url,
        Duration::from_secs(DEFAULT_HEALTH_TIMEOUT_SECS),
        || child.try_wait(),
    )
    .await?;
    Ok(())
}

fn record_crash(paths: &WorkspacePaths, fingerprint: &str, err: String) -> (bool, u64, usize) {
    let mut brake = CrashBrakeState::load(&paths.crash_brake_json)
        .ok()
        .flatten()
        .unwrap_or_else(|| CrashBrakeState::new(fingerprint.to_owned()));
    if brake.fingerprint != fingerprint {
        brake = CrashBrakeState::new(fingerprint.to_owned());
    }
    let outcome = brake.record_failure(now_ms(), Some(err));
    let _ = brake.save(&paths.crash_brake_json);
    (outcome.tripped, outcome.backoff_ms, outcome.failures_in_window)
}

pub fn run_start(args: StartArgs) -> anyhow::Result<bool> {
    let base_paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&base_paths.env_file)?;
    let paths = base_paths.with_env(&env);
    let manifest = ReleaseManifest::load(&paths.release_manifest)?;
    manifest.validate()?;

    let run_inference = !matches!(args.only, Some(OnlyComponent::Proxy));
    let run_proxy = !matches!(args.only, Some(OnlyComponent::Inference));
    let inference_port = args.inference_port.unwrap_or(manifest.inference.port);

    if let Some(existing) = read_runtime_metadata(&paths.runtime_json)? {
        if is_identity_alive(&existing.supervisor) {
            bail!(
                "rusty-ai runtime is already running (supervisor PID {}, runtime_id {})",
                existing.supervisor.pid,
                existing.runtime_id
            );
        }
        let _ = clear_runtime_metadata_if_owned(
            &paths.runtime_json,
            existing.supervisor.pid,
            &existing.runtime_id,
        );
    }

    let (vram_free_mib, vram_tier) = if run_inference {
        let (_, _, free_mib, tier) = run_inference_preflight(
            &paths,
            &env,
            &manifest,
            args.allow_tight_vram,
            args.skip_hash,
            args.force,
            args.json,
        )?;
        (free_mib, Some(tier))
    } else {
        let gpu = query_gpu_vram();
        let tier = gpu.as_ref().map(|g| manifest.inference.evaluate_vram(g.free_mib));
        (gpu.map(|g| g.free_mib), tier)
    };

    let runtime_id = Uuid::new_v4().to_string();

    if args.foreground {
        let sup_args = SuperviseArgs {
            only: args.only,
            allow_tight_vram: args.allow_tight_vram,
            skip_hash: args.skip_hash,
            force: args.force,
            proxy_port: args.proxy_port,
            inference_port: Some(inference_port),
            root: args.root,
            runtime_id: Some(runtime_id),
            preflight_verified: true,
        };
        return run_supervise(sup_args);
    }

    // Detached background mode: spawn `rusty-ai supervise ...` which holds the Win32 Job Object.
    let exe = std::env::current_exe().context("failed to determine current executable path")?;
    let mut cmd_args = vec![
        "supervise".to_owned(),
        "--runtime-id".to_owned(),
        runtime_id.clone(),
        "--proxy-port".to_owned(),
        args.proxy_port.to_string(),
        "--inference-port".to_owned(),
        inference_port.to_string(),
        "--preflight-verified".to_owned(),
    ];
    if let Some(only) = args.only {
        cmd_args.push("--only".to_owned());
        cmd_args.push(only.as_str().to_owned());
    }
    if args.allow_tight_vram {
        cmd_args.push("--allow-tight-vram".to_owned());
    }
    if args.skip_hash {
        cmd_args.push("--skip-hash".to_owned());
    }
    if args.force {
        cmd_args.push("--force".to_owned());
    }
    if let Some(root) = &args.root {
        cmd_args.push("--root".to_owned());
        cmd_args.push(display_path(root));
    }

    let sup_log = paths.agent_dir.join("logs").join("supervisor.log");
    let sup_id = spawn_detached_supervisor(&exe, &cmd_args, &paths.agent_dir, Some(&sup_log))?;

    let wait_secs = if run_inference { 90 } else { 15 };
    let deadline = Instant::now() + Duration::from_secs(wait_secs);
    let rt = tokio::runtime::Runtime::new()?;

    let ready_meta = rt.block_on(async {
        loop {
            if let Ok(Some(meta)) = read_runtime_metadata(&paths.runtime_json) {
                if meta.runtime_id == runtime_id {
                    let inf_ok = if run_inference {
                        if let Some(inf) = &meta.inference {
                            let url = format!("http://127.0.0.1:{}/health", inf.port);
                            let p = probe_http_health(&url, Duration::from_secs(2)).await;
                            p.status_code.is_some_and(|c| (200..300).contains(&c))
                        } else {
                            false
                        }
                    } else {
                        true
                    };
                    let proxy_ok = if run_proxy {
                        if let Some(prx) = &meta.proxy {
                            let url = format!("http://{}/health", prx.bind_addr);
                            let p = probe_http_health(&url, Duration::from_secs(2)).await;
                            p.status_code.is_some_and(|c| (200..300).contains(&c))
                        } else {
                            false
                        }
                    } else {
                        true
                    };
                    if inf_ok && proxy_ok {
                        return Ok(meta);
                    }
                }
            }
            if sup_id.start_time_ticks > 0 && !is_identity_alive(&sup_id) {
                bail!(
                    "detached supervisor PID {} exited before runtime became ready; inspect {}",
                    sup_id.pid,
                    display_path(&sup_log)
                );
            }
            if Instant::now() >= deadline {
                bail!(
                    "timed out after {wait_secs}s waiting for supervisor PID {} to become healthy; inspect {}",
                    sup_id.pid,
                    display_path(&sup_log)
                );
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    })?;

    let report = StartReport {
        ok: true,
        runtime_id: ready_meta.runtime_id,
        supervisor_pid: ready_meta.supervisor.pid,
        inference_pid: ready_meta.inference.as_ref().map(|i| i.pid),
        inference_url: ready_meta
            .inference
            .as_ref()
            .map(|i| format!("http://127.0.0.1:{}/v1", i.port)),
        proxy_url: ready_meta
            .proxy
            .as_ref()
            .map(|p| format!("http://{}", p.bind_addr)),
        vram_free_mib,
        vram_tier,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("rusty-ai started (supervisor PID {})", report.supervisor_pid);
        if let (Some(pid), Some(url)) = (report.inference_pid, &report.inference_url) {
            println!("  inference: PID {pid} | {url}");
        }
        if let Some(url) = &report.proxy_url {
            println!("  proxy:     {url}");
        }
        if let (Some(free), Some(tier)) = (report.vram_free_mib, &report.vram_tier) {
            println!("  VRAM:      {free} MiB free ({tier:?})");
        }
    }

    Ok(true)
}

async fn wait_for_termination_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

pub fn run_supervise(args: SuperviseArgs) -> anyhow::Result<bool> {
    let base_paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&base_paths.env_file)?;
    let paths = base_paths.with_env(&env);
    let manifest = ReleaseManifest::load(&paths.release_manifest)?;
    manifest.validate()?;

    let run_inference = !matches!(args.only, Some(OnlyComponent::Proxy));
    let run_proxy = !matches!(args.only, Some(OnlyComponent::Inference));
    let inference_port = args.inference_port.unwrap_or(manifest.inference.port);
    let runtime_id = args
        .runtime_id
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let shutdown_token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let self_id = current_process_identity()?;

    let llama_info = if run_inference {
        if args.preflight_verified {
            let llama_bin = paths
                .find_llama_server(&env)
                .context("llama-server binary not found")?;
            let fp = compute_release_fingerprint(
                &manifest.release_id,
                &manifest.inference.base_model_sha256,
                if manifest.adapter.enabled {
                    manifest.adapter.sha256.as_deref()
                } else {
                    None
                },
                Some(&llama_bin),
            );
            Some((llama_bin, fp))
        } else {
            let (bin, fp, _, _) = run_inference_preflight(
                &paths,
                &env,
                &manifest,
                args.allow_tight_vram,
                args.skip_hash,
                args.force,
                true,
            )?;
            Some((bin, fp))
        }
    } else {
        None
    };

    let rt = tokio::runtime::Runtime::new()?;
    let result = rt.block_on(async move {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<ShutdownTarget>();
        let cb: ShutdownCallback = Arc::new(move |target| {
            let _ = cmd_tx.send(target);
        });

        let mut inference_child: Option<ManagedChild> = None;
        let mut inference_info: Option<InferenceRuntimeInfo> = None;

        if let Some((ref llama_bin, ref fp)) = llama_info {
            let mut child =
                spawn_and_wait_inference(&paths, &env, &manifest, llama_bin, inference_port)?;
            if let Err(err) = wait_child_health(&mut child, inference_port).await {
                let _ = child.stop(PROCESS_EXIT_GRACE_MS);
                record_crash(&paths, fp, err.to_string());
                return Err(err);
            }
            let id = child.identity().clone();
            inference_info = Some(InferenceRuntimeInfo {
                pid: id.pid,
                start_time_ticks: id.start_time_ticks,
                port: inference_port,
                host: "127.0.0.1".to_owned(),
                model_alias: manifest.inference.model_alias.clone(),
            });
            inference_child = Some(child);
        }

        let mut proxy_shutdown_tx = None;
        let mut proxy_task = None;
        let mut proxy_info: Option<ProxyRuntimeInfo> = None;
        let mut control_shutdown_tx = None;
        let mut control_task = None;
        let mut control_info: Option<ControlRuntimeInfo> = None;

        if run_proxy {
            let bind_addr: SocketAddr = format!("127.0.0.1:{}", args.proxy_port).parse()?;
            let upstream_url = format!("http://127.0.0.1:{inference_port}");
            let mut cfg = ProxyConfig::new(bind_addr, upstream_url.clone(), paths.state_db.clone());
            cfg.shutdown_token = Some(shutdown_token.clone());
            cfg.upstream_api_key = effective_llama_api_key(&env);
            cfg.vram_sampler = Some(cached_vram_sampler());
            cfg.shutdown_callback = Some(cb.clone());

            let server = match ProxyServer::bind(cfg).await {
                Ok(s) => s,
                Err(err) => {
                    if let Some(ref mut ch) = inference_child {
                        let _ = ch.stop(PROCESS_EXIT_GRACE_MS);
                    }
                    return Err(err.into());
                }
            };
            let local_addr = server.local_addr();
            proxy_shutdown_tx = Some(server.shutdown_sender());
            proxy_info = Some(ProxyRuntimeInfo {
                bind_addr: local_addr.to_string(),
                port: local_addr.port(),
                shutdown_token: shutdown_token.clone(),
                upstream_url,
            });
            proxy_task = Some(tokio::spawn(async move {
                if let Err(err) = server.run_until_shutdown().await {
                    eprintln!("ERROR: proxy server failed: {err}");
                }
            }));
        } else {
            let bind_addr: SocketAddr = "127.0.0.1:0".parse()?;
            let ctrl = start_minimal_control_server(
                bind_addr,
                shutdown_token.clone(),
                Some(cb.clone()),
            )
            .await?;
            let local_addr = ctrl.local_addr();
            control_shutdown_tx = Some(ctrl.shutdown_sender());
            control_info = Some(ControlRuntimeInfo {
                bind_addr: local_addr.to_string(),
                shutdown_token: shutdown_token.clone(),
            });
            control_task = Some(tokio::spawn(async move {
                let _ = ctrl.run_until_shutdown().await;
            }));
        }

        let mut meta = RuntimeMetadata {
            runtime_id: runtime_id.clone(),
            supervisor: self_id.clone(),
            inference: inference_info,
            proxy: proxy_info,
            control: control_info,
            started_at_ms: now_ms(),
            release_id: manifest.release_id.clone(),
        };
        write_runtime_metadata(&paths.runtime_json, &meta)?;

        let mut monitor_tick = tokio::time::interval(Duration::from_millis(500));
        let mut restart_blocked = false;
        let mut pending_restart_at: Option<Instant> = None;

        let signal_fut = wait_for_termination_signal();
        tokio::pin!(signal_fut);

        loop {
            tokio::select! {
                _ = &mut signal_fut => {
                    eprintln!("[INFO] Supervisor received termination signal; shutting down.");
                    break;
                }
                maybe_cmd = cmd_rx.recv() => {
                    match maybe_cmd {
                        Some(ShutdownTarget::All) | None => break,
                        Some(ShutdownTarget::Proxy) => {
                            if let Some(tx) = proxy_shutdown_tx.take() {
                                let _ = tx.send(true);
                            }
                            if let Some(task) = proxy_task.take() {
                                let _ = task.await;
                            }
                            meta.proxy = None;
                            // Spin up minimal control endpoint if inference stays alive so `stop` can still reach us.
                            if inference_child.is_some() && control_task.is_none() {
                                if let Ok(ctrl) = start_minimal_control_server(
                                    "127.0.0.1:0".parse().unwrap(),
                                    shutdown_token.clone(),
                                    Some(cb.clone()),
                                ).await {
                                    let local_addr = ctrl.local_addr();
                                    control_shutdown_tx = Some(ctrl.shutdown_sender());
                                    meta.control = Some(ControlRuntimeInfo {
                                        bind_addr: local_addr.to_string(),
                                        shutdown_token: shutdown_token.clone(),
                                    });
                                    control_task = Some(tokio::spawn(async move {
                                        let _ = ctrl.run_until_shutdown().await;
                                    }));
                                }
                            }
                            let _ = write_runtime_metadata(&paths.runtime_json, &meta);
                            if inference_child.is_none() && pending_restart_at.is_none() {
                                break;
                            }
                        }
                        Some(ShutdownTarget::Inference) => {
                            pending_restart_at = None;
                            restart_blocked = true;
                            if let Some(ref mut ch) = inference_child.take() {
                                let _ = ch.stop(PROCESS_EXIT_GRACE_MS);
                            }
                            meta.inference = None;
                            let _ = write_runtime_metadata(&paths.runtime_json, &meta);
                            if proxy_task.is_none() {
                                break;
                            }
                        }
                    }
                }
                _ = monitor_tick.tick() => {
                    if let Some(ref mut ch) = inference_child {
                        if let Ok(Some(code)) = ch.try_wait() {
                            eprintln!("[WARN] llama-server exited unexpectedly with code {code}.");
                            inference_child = None;
                            meta.inference = None;
                            let _ = write_runtime_metadata(&paths.runtime_json, &meta);
                            if let Some((_, ref fp)) = llama_info {
                                let (tripped, backoff_ms, count) = record_crash(
                                    &paths,
                                    fp,
                                    format!("llama-server exited with code {code}"),
                                );
                                if tripped {
                                    eprintln!(
                                        "[ERROR] Crash-loop brake tripped after {count} failures in 15m; halting restarts."
                                    );
                                    restart_blocked = true;
                                    if proxy_task.is_none() {
                                        break;
                                    }
                                } else {
                                    eprintln!(
                                        "[INFO] Scheduling llama-server restart in {backoff_ms}ms (failure {count}/6 in 15m)."
                                    );
                                    pending_restart_at =
                                        Some(Instant::now() + Duration::from_millis(backoff_ms));
                                }
                            }
                        }
                    } else if !restart_blocked {
                        if let Some(restart_at) = pending_restart_at {
                            if Instant::now() >= restart_at {
                                pending_restart_at = None;
                                if let Some((ref llama_bin, ref fp)) = llama_info {
                                    let gpu = query_gpu_vram();
                                    let vram_ok = gpu
                                        .as_ref()
                                        .is_some_and(|g| {
                                            evaluate_vram_gate(
                                                g.free_mib,
                                                &manifest.inference,
                                                args.allow_tight_vram,
                                            )
                                            .allowed
                                        });
                                    if !vram_ok {
                                        let (tripped, backoff_ms, _) = record_crash(
                                            &paths,
                                            fp,
                                            "VRAM gate blocked restart".to_owned(),
                                        );
                                        if tripped {
                                            restart_blocked = true;
                                            if proxy_task.is_none() {
                                                break;
                                            }
                                        } else {
                                            pending_restart_at = Some(
                                                Instant::now() + Duration::from_millis(backoff_ms),
                                            );
                                        }
                                        continue;
                                    }
                                    match spawn_and_wait_inference(
                                        &paths,
                                        &env,
                                        &manifest,
                                        llama_bin,
                                        inference_port,
                                    ) {
                                        Ok(mut child) => {
                                            match wait_child_health(&mut child, inference_port).await
                                            {
                                                Ok(()) => {
                                                    let id = child.identity().clone();
                                                    meta.inference = Some(InferenceRuntimeInfo {
                                                        pid: id.pid,
                                                        start_time_ticks: id.start_time_ticks,
                                                        port: inference_port,
                                                        host: "127.0.0.1".to_owned(),
                                                        model_alias: manifest
                                                            .inference
                                                            .model_alias
                                                            .clone(),
                                                    });
                                                    let _ = write_runtime_metadata(
                                                        &paths.runtime_json,
                                                        &meta,
                                                    );
                                                    inference_child = Some(child);
                                                }
                                                Err(err) => {
                                                    let _ = child.stop(PROCESS_EXIT_GRACE_MS);
                                                    let (tripped, backoff_ms, _) =
                                                        record_crash(&paths, fp, err.to_string());
                                                    if tripped {
                                                        restart_blocked = true;
                                                        if proxy_task.is_none() {
                                                            break;
                                                        }
                                                    } else {
                                                        pending_restart_at = Some(
                                                            Instant::now()
                                                                + Duration::from_millis(backoff_ms),
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            let (tripped, backoff_ms, _) =
                                                record_crash(&paths, fp, err.to_string());
                                            if tripped {
                                                restart_blocked = true;
                                                if proxy_task.is_none() {
                                                    break;
                                                }
                                            } else {
                                                pending_restart_at = Some(
                                                    Instant::now()
                                                        + Duration::from_millis(backoff_ms),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Graceful shutdown: drain proxy traces first, then stop control server and llama-server.
        if let Some(tx) = proxy_shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(task) = proxy_task.take() {
            let _ = task.await;
        }
        if let Some(tx) = control_shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(task) = control_task.take() {
            let _ = task.await;
        }
        if let Some(ref mut ch) = inference_child.take() {
            let _ = ch.stop(PROCESS_EXIT_GRACE_MS);
        }
        let _ = clear_runtime_metadata_if_owned(&paths.runtime_json, self_id.pid, &runtime_id);
        Ok::<(), anyhow::Error>(())
    });

    result?;
    Ok(true)
}

pub fn run_stop(args: StopArgs) -> anyhow::Result<bool> {
    let base_paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&base_paths.env_file)?;
    let paths = base_paths.with_env(&env);

    let vram_before = query_gpu_vram().map(|g| g.free_mib);
    let component = args.only.map(OnlyComponent::as_str).unwrap_or("all");

    let Some(meta) = read_runtime_metadata(&paths.runtime_json)? else {
        let vram_after = vram_before;
        let report = StopReport {
            ok: true,
            stopped: false,
            component: component.to_owned(),
            method: "not_running".to_owned(),
            vram_before_free_mib: vram_before,
            vram_after_free_mib: vram_after,
            vram_reclaimed_mib: None,
        };
        if args.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            println!("rusty-ai is not running (no runtime.json).");
        }
        return Ok(true);
    };

    let rt = tokio::runtime::Runtime::new()?;
    let mut method = "control_http".to_owned();
    let mut stopped = false;

    if let Some((bind_addr, token)) = meta.control_endpoint() {
        let sent = rt
            .block_on(send_shutdown_request(
                bind_addr,
                token,
                Some(component),
                Duration::from_secs(5),
            ))
            .unwrap_or(false);
        if sent {
            stopped = true;
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                if args.only.is_some() {
                    if let Ok(Some(cur)) = read_runtime_metadata(&paths.runtime_json) {
                        let done = match args.only {
                            Some(OnlyComponent::Inference) => cur.inference.is_none(),
                            Some(OnlyComponent::Proxy) => cur.proxy.is_none(),
                            None => false,
                        };
                        if done {
                            break;
                        }
                    } else {
                        break;
                    }
                } else if !is_identity_alive(&meta.supervisor) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }

    if args.only.is_none() {
        if is_identity_alive(&meta.supervisor) {
            method = "verified_os_terminate".to_owned();
            if terminate_verified_process(&meta.supervisor, PROCESS_EXIT_GRACE_MS)? {
                stopped = true;
            }
        }
        if let Some(inf) = &meta.inference {
            if is_identity_alive(&inf.identity()) {
                method = "verified_os_terminate".to_owned();
                if terminate_verified_process(&inf.identity(), PROCESS_EXIT_GRACE_MS)? {
                    stopped = true;
                }
            }
        }
        let _ = clear_runtime_metadata_if_owned(
            &paths.runtime_json,
            meta.supervisor.pid,
            &meta.runtime_id,
        );
    }

    if stopped {
        // Brief settle so CUDA driver releases freed VRAM before re-sampling nvidia-smi.
        std::thread::sleep(Duration::from_millis(500));
    }
    let vram_after = query_gpu_vram().map(|g| g.free_mib);
    let reclaimed = match (stopped, vram_before, vram_after) {
        (true, Some(before), Some(after)) => Some(after as i64 - before as i64),
        _ => None,
    };

    let report = StopReport {
        ok: true,
        stopped,
        component: component.to_owned(),
        method,
        vram_before_free_mib: vram_before,
        vram_after_free_mib: vram_after,
        vram_reclaimed_mib: reclaimed,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if stopped {
        let vram_msg = match (vram_after, reclaimed) {
            (Some(after), Some(delta)) => {
                format!(" | VRAM: {after} MiB free ({delta:+} MiB reclaimed)")
            }
            (Some(after), None) => format!(" | VRAM: {after} MiB free"),
            _ => String::new(),
        };
        println!("Stopped ({component}) via {}{vram_msg}", report.method);
    } else {
        println!("No live target process found ({component}); cleaned up stale metadata.");
    }

    Ok(true)
}

pub fn run_status(args: StatusArgs) -> anyhow::Result<bool> {
    let base_paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&base_paths.env_file)?;
    let paths = base_paths.with_env(&env);
    let manifest = ReleaseManifest::load(&paths.release_manifest)?;

    let meta = read_runtime_metadata(&paths.runtime_json)?;
    let gpu = query_gpu_vram();

    let (brake_tripped, brake_failures, brake_last_error) =
        match CrashBrakeState::load(&paths.crash_brake_json)? {
            Some(mut b) => {
                b.prune_window(now_ms());
                (b.tripped, b.failure_timestamps_ms.len(), b.last_error)
            }
            None => (false, 0, None),
        };

    let rt = tokio::runtime::Runtime::new()?;

    let (supervisor_pid, supervisor_alive, inference_pid, inference_alive, inf_url, inf_health, prx_url, prx_health, runtime_id) =
        match meta {
            Some(m) => {
                let sup_alive = is_identity_alive(&m.supervisor);
                let (inf_pid, inf_alive, inf_url, inf_health) = match &m.inference {
                    Some(inf) => {
                        let alive = is_identity_alive(&inf.identity());
                        let host = if inf.host.is_empty() {
                            "127.0.0.1"
                        } else {
                            inf.host.as_str()
                        };
                        let health_url = format!("http://{host}:{}/health", inf.port);
                        let probe = rt.block_on(probe_http_health(&health_url, Duration::from_secs(2)));
                        (
                            Some(inf.pid),
                            alive,
                            Some(format!("http://{host}:{}/v1", inf.port)),
                            Some(probe),
                        )
                    }
                    None => (None, false, None, None),
                };
                let (prx_url, prx_health) = match &m.proxy {
                    Some(prx) => {
                        let health_url = format!("http://{}/health", prx.bind_addr);
                        let probe = rt.block_on(probe_http_health(&health_url, Duration::from_secs(2)));
                        (Some(format!("http://{}", prx.bind_addr)), Some(probe))
                    }
                    None => (None, None),
                };
                (
                    Some(m.supervisor.pid),
                    sup_alive,
                    inf_pid,
                    inf_alive,
                    inf_url,
                    inf_health,
                    prx_url,
                    prx_health,
                    Some(m.runtime_id),
                )
            }
            None => (None, false, None, false, None, None, None, None, None),
        };

    let running = supervisor_alive || inference_alive;
    let inference_healthy = is_inference_running_and_healthy(inference_alive, inf_health.as_ref());
    let vram_summary = gpu
        .as_ref()
        .map(|g| classify_vram_status(g, &manifest.inference, inference_healthy));
    let report = StatusReport {
        running,
        runtime_id,
        release_id: manifest.release_id,
        supervisor_pid,
        supervisor_alive,
        inference_pid,
        inference_alive,
        inference_url: inf_url,
        inference_health: inf_health,
        proxy_url: prx_url,
        proxy_health: prx_health,
        vram_total_mib: gpu.as_ref().map(|g| g.total_mib),
        vram_used_mib: gpu.as_ref().map(|g| g.used_mib),
        vram_free_mib: gpu.as_ref().map(|g| g.free_mib),
        vram_status: vram_summary.as_ref().map(|s| s.status),
        vram_label: vram_summary.as_ref().map(|s| s.label.clone()),
        vram_tier: vram_summary.as_ref().and_then(|s| s.cold_start_tier.clone()),
        crash_brake_tripped: brake_tripped,
        crash_brake_failures_in_window: brake_failures,
        crash_brake_last_error: brake_last_error,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== rusty-ai Status ({}) ===", report.release_id);
        println!("State:       {}", if report.running { "RUNNING" } else { "STOPPED" });
        if let Some(pid) = report.supervisor_pid {
            println!(
                "Supervisor:  PID {pid} ({})",
                if report.supervisor_alive { "alive" } else { "stale/dead" }
            );
        }
        if let Some(pid) = report.inference_pid {
            let health_str = report
                .inference_health
                .as_ref()
                .and_then(|h| h.status_code)
                .map(|c| format!("HTTP {c}"))
                .unwrap_or_else(|| "unreachable".to_owned());
            println!(
                "Inference:   PID {pid} ({}) | {health_str} | {}",
                if report.inference_alive { "alive" } else { "dead" },
                report.inference_url.as_deref().unwrap_or("-")
            );
        }
        if let Some(url) = &report.proxy_url {
            let health_str = report
                .proxy_health
                .as_ref()
                .and_then(|h| h.status_code)
                .map(|c| format!("HTTP {c}"))
                .unwrap_or_else(|| "unreachable".to_owned());
            println!("Proxy:       {health_str} | {url}");
        }
        if let (Some(total), Some(used), Some(free), Some(label)) = (
            report.vram_total_mib,
            report.vram_used_mib,
            report.vram_free_mib,
            report.vram_label.as_deref(),
        ) {
            println!("GPU VRAM:    {used}/{total} MiB used, {free} MiB free ({label})");
        }
        println!(
            "Crash Brake: {} ({}/6 failures in 15m)",
            if report.crash_brake_tripped { "TRIPPED" } else { "ok" },
            report.crash_brake_failures_in_window
        );
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe(status_code: Option<u16>) -> HealthProbeResult {
        HealthProbeResult {
            reachable: status_code.is_some(),
            status_code,
            body: None,
            error: None,
        }
    }

    #[test]
    fn inference_running_and_healthy_checks_both_alive_and_2xx() {
        assert!(is_inference_running_and_healthy(true, Some(&probe(Some(200)))));
        assert!(is_inference_running_and_healthy(true, Some(&probe(Some(204)))));
        assert!(!is_inference_running_and_healthy(true, Some(&probe(Some(503)))));
        assert!(!is_inference_running_and_healthy(true, Some(&probe(None))));
        assert!(!is_inference_running_and_healthy(true, None));
        assert!(!is_inference_running_and_healthy(false, Some(&probe(Some(200)))));
    }
}
