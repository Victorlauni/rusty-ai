use anyhow::{bail, Context};
use clap::{Args, ValueEnum};
use rusty_ai_core::config::{display_path, EnvStore, WorkspacePaths};
use rusty_ai_core::release::{InferenceBackend, ReleaseManifest, VramTier};
use rusty_ai_proxy::{
    start_minimal_control_server, ProxyConfig, ProxyServer, ShutdownCallback, ShutdownTarget,
};
use rusty_ai_supervisor::{
    build_health_url, build_llama_server_argv, build_strata_launch_argv, classify_vram_status,
    clear_runtime_metadata_if_owned, compute_release_fingerprint, current_process_identity,
    effective_inference_api_key, effective_llama_api_key, evaluate_context_vram_guardrails,
    evaluate_vram_gate, is_identity_alive, probe_http_health, query_gpu_vram,
    read_runtime_metadata, redact_argv_for_display, run_strata_launch_and_wait, run_strata_status,
    run_strata_stop, send_shutdown_request, spawn_detached_supervisor, spawn_managed_child,
    terminate_verified_process, wait_for_http_health, write_runtime_metadata, BrakeCheck,
    ControlRuntimeInfo, CrashBrakeState, HealthProbeResult, InferenceRuntimeInfo, ManagedChild,
    ProxyRuntimeInfo, RuntimeMetadata, SpawnConfig, VramStatus, strata_env_with_data_dir,
    DEFAULT_STRATA_STOP_TIMEOUT_SECS, PROCESS_EXIT_GRACE_MS, STRATA_API_KEY_ENV_VAR,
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
    backend: String,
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
    backend: String,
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

struct PreflightResult {
    binary: Option<PathBuf>,
    fingerprint: String,
    vram_free_mib: Option<u64>,
    vram_tier: Option<VramTier>,
}

fn check_and_reset_crash_brake(
    paths: &WorkspacePaths,
    fingerprint: &str,
    force: bool,
) -> anyhow::Result<()> {
    let mut brake = CrashBrakeState::load(&paths.crash_brake_json)?
        .unwrap_or_else(|| CrashBrakeState::new(fingerprint.to_owned()));
    match brake.check(fingerprint, now_ms(), force) {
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
    Ok(())
}

fn strata_fingerprint(manifest: &ReleaseManifest, strata_bin: &Path) -> String {
    let selection = manifest
        .inference
        .strata
        .as_ref()
        .map(|s| s.selection_fingerprint())
        .unwrap_or_default();
    compute_release_fingerprint(&manifest.release_id, &selection, None, Some(strata_bin))
}

fn run_inference_preflight(
    paths: &WorkspacePaths,
    env: &EnvStore,
    manifest: &ReleaseManifest,
    allow_tight_vram: bool,
    skip_hash: bool,
    force: bool,
    quiet_stdout: bool,
) -> anyhow::Result<PreflightResult> {
    let backend = manifest.inference.backend()?;
    match backend {
        InferenceBackend::External => {
            let gpu = query_gpu_vram();
            if let Some(g) = &gpu {
                if !quiet_stdout {
                    eprintln!(
                        "[INFO] External backend mode: skipping binary/GGUF/VRAM gate ({} MiB free on {}).",
                        g.free_mib, g.name
                    );
                }
            }
            return Ok(PreflightResult {
                binary: None,
                fingerprint: String::new(),
                vram_free_mib: gpu.map(|g| g.free_mib),
                vram_tier: None,
            });
        }
        InferenceBackend::Strata => {
            let strata_bin = paths.find_strata(env).context(
                "strata binary not found (set RUSTY_AI_STRATA_BIN or STRATA_BIN, or add strata to PATH)",
            )?;
            let fingerprint = strata_fingerprint(manifest, &strata_bin);
            check_and_reset_crash_brake(paths, &fingerprint, force)?;
            let gpu = query_gpu_vram();
            if let Some(g) = &gpu {
                let _ = evaluate_context_vram_guardrails(
                    &manifest.inference,
                    Some(g.total_mib),
                    Some(g.free_mib),
                );
                if !quiet_stdout {
                    eprintln!(
                        "[INFO] Strata backend telemetry: {} MiB free / {} MiB total on {} (Strata manages its own VRAM/RAM tiering).",
                        g.free_mib, g.total_mib, g.name
                    );
                }
            } else if !quiet_stdout {
                eprintln!("[INFO] nvidia-smi unavailable; continuing Strata launch without VRAM telemetry.");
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
            return Ok(PreflightResult {
                binary: Some(strata_bin),
                fingerprint,
                vram_free_mib: gpu.map(|g| g.free_mib),
                vram_tier: None,
            });
        }
        InferenceBackend::LlamaServer => {}
    }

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
    check_and_reset_crash_brake(paths, &fingerprint, force)?;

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

    Ok(PreflightResult {
        binary: Some(llama_bin),
        fingerprint,
        vram_free_mib: Some(gpu.free_mib),
        vram_tier: Some(gate.tier),
    })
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
    health_path: &str,
    timeout: Duration,
) -> anyhow::Result<()> {
    let health_url = build_health_url(&format!("http://127.0.0.1:{inference_port}"), health_path);
    wait_for_http_health(&health_url, timeout, || child.try_wait()).await?;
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

const STRATA_MAX_CONSECUTIVE_HEALTH_FAILURES: u32 = 3;

fn format_host_for_url(host: &str) -> String {
    let h = host.trim();
    let h = if h.is_empty() { "127.0.0.1" } else { h };
    if h.contains(':') && !h.starts_with('[') {
        format!("[{h}]")
    } else {
        h.to_owned()
    }
}

fn validate_inference_port_override(
    manifest: &ReleaseManifest,
    backend: InferenceBackend,
    inference_port: Option<u16>,
) -> anyhow::Result<()> {
    if backend == InferenceBackend::External
        && inference_port.is_some()
        && manifest
            .inference
            .upstream_url
            .as_deref()
            .is_some_and(|u| !u.trim().is_empty())
    {
        bail!(
            "--inference-port cannot be combined with external backend when inference.upstream_url is explicitly configured in agent-release.yaml"
        );
    }
    Ok(())
}

pub fn run_start(args: StartArgs) -> anyhow::Result<bool> {
    let base_paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&base_paths.env_file)?;
    let paths = base_paths.with_env(&env);
    let manifest = ReleaseManifest::load(&paths.release_manifest)?;
    manifest.validate()?;

    let backend = manifest.inference.backend()?;
    validate_inference_port_override(&manifest, backend, args.inference_port)?;
    let run_inference = !matches!(args.only, Some(OnlyComponent::Proxy));
    let run_proxy = !matches!(args.only, Some(OnlyComponent::Inference));
    let startup_timeout_secs = manifest.inference.effective_startup_timeout_secs();
    let health_path = manifest.inference.effective_health_path().to_owned();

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
        let pre = run_inference_preflight(
            &paths,
            &env,
            &manifest,
            args.allow_tight_vram,
            args.skip_hash,
            args.force,
            args.json,
        )?;
        (pre.vram_free_mib, pre.vram_tier)
    } else {
        let gpu = query_gpu_vram();
        let tier = if backend == InferenceBackend::LlamaServer {
            gpu.as_ref()
                .map(|g| manifest.inference.evaluate_vram(g.free_mib))
        } else {
            None
        };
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
            inference_port: args.inference_port,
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
        "--preflight-verified".to_owned(),
    ];
    if let Some(port) = args.inference_port {
        cmd_args.push("--inference-port".to_owned());
        cmd_args.push(port.to_string());
    }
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

    let wait_secs = if run_inference && backend != InferenceBackend::External {
        startup_timeout_secs + 30
    } else {
        15
    };
    let deadline = Instant::now() + Duration::from_secs(wait_secs);
    let rt = tokio::runtime::Runtime::new()?;

    let ready_meta = rt.block_on(async {
        loop {
            if let Ok(Some(meta)) = read_runtime_metadata(&paths.runtime_json) {
                if meta.runtime_id == runtime_id {
                    let inf_ok = if run_inference && backend != InferenceBackend::External {
                        if let Some(inf) = &meta.inference {
                            let url_host = format_host_for_url(&inf.host);
                            let url = build_health_url(
                                &format!("http://{url_host}:{}", inf.port),
                                inf.effective_health_path(),
                            );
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
        backend: backend.as_str().to_owned(),
        runtime_id: ready_meta.runtime_id,
        supervisor_pid: ready_meta.supervisor.pid,
        inference_pid: ready_meta
            .inference
            .as_ref()
            .filter(|i| i.is_managed_process())
            .map(|i| i.pid),
        inference_url: ready_meta
            .inference
            .as_ref()
            .map(|i| format!("http://{}:{}/v1", format_host_for_url(&i.host), i.port))
            .or_else(|| {
                (backend == InferenceBackend::External).then(|| {
                    format!(
                        "{}/v1",
                        manifest.inference.effective_upstream_url(args.inference_port)
                    )
                })
            }),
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
        println!(
            "rusty-ai started (backend={}, supervisor PID {})",
            report.backend, report.supervisor_pid
        );
        if let Some(url) = &report.inference_url {
            if let Some(pid) = report.inference_pid {
                println!("  inference: PID {pid} | {url} ({health_path})");
            } else {
                println!("  inference: {} | {url} ({health_path})", report.backend);
            }
        }
        if let Some(url) = &report.proxy_url {
            println!("  proxy:     {url}");
        }
        if let (Some(free), Some(tier)) = (report.vram_free_mib, &report.vram_tier) {
            println!("  VRAM:      {free} MiB free ({tier:?})");
        } else if let Some(free) = report.vram_free_mib {
            println!("  VRAM:      {free} MiB free");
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

    let backend = manifest.inference.backend()?;
    validate_inference_port_override(&manifest, backend, args.inference_port)?;
    let run_inference = !matches!(args.only, Some(OnlyComponent::Proxy));
    let run_proxy = !matches!(args.only, Some(OnlyComponent::Inference));
    let inference_port = args.inference_port.unwrap_or(manifest.inference.port);
    let startup_timeout = Duration::from_secs(manifest.inference.effective_startup_timeout_secs());
    let health_path = manifest.inference.effective_health_path().to_owned();
    let upstream_url = manifest
        .inference
        .effective_upstream_url(args.inference_port);
    let strata_no_api_key = backend == InferenceBackend::Strata
        && manifest
            .inference
            .strata
            .as_ref()
            .is_some_and(|s| s.no_api_key);
    let upstream_key = if strata_no_api_key {
        None
    } else {
        effective_inference_api_key(backend, &env)
    };
    let runtime_id = args
        .runtime_id
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let shutdown_token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let self_id = current_process_identity()?;

    let backend_info = if run_inference && backend != InferenceBackend::External {
        if args.preflight_verified {
            match backend {
                InferenceBackend::LlamaServer => {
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
                }
                InferenceBackend::Strata => {
                    let strata_bin = paths.find_strata(&env).context("strata binary not found")?;
                    let fp = strata_fingerprint(&manifest, &strata_bin);
                    Some((strata_bin, fp))
                }
                InferenceBackend::External => None,
            }
        } else {
            let pre = run_inference_preflight(
                &paths,
                &env,
                &manifest,
                args.allow_tight_vram,
                args.skip_hash,
                args.force,
                true,
            )?;
            pre.binary.map(|bin| (bin, pre.fingerprint))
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
        let mut strata_active_bin: Option<PathBuf> = None;
        let strata_control_env = strata_env_with_data_dir(
            manifest
                .inference
                .strata
                .as_ref()
                .and_then(|s| s.data_dir.as_deref()),
        );
        let mut strata_last_healthy = true;
        let mut strata_consecutive_failures: u32 = 0;
        let mut strata_probe_in_flight = false;
        let mut last_strata_probe = Instant::now();
        let (strata_probe_tx, mut strata_probe_rx) = mpsc::unbounded_channel::<HealthProbeResult>();
        let mut inference_info: Option<InferenceRuntimeInfo> = None;
        let log_dir = paths.agent_dir.join("logs");

        match backend {
            InferenceBackend::LlamaServer => {
                if let Some((ref llama_bin, ref fp)) = backend_info {
                    let mut child = spawn_and_wait_inference(
                        &paths,
                        &env,
                        &manifest,
                        llama_bin,
                        inference_port,
                    )?;
                    if let Err(err) =
                        wait_child_health(&mut child, inference_port, &health_path, startup_timeout)
                            .await
                    {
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
                        backend: backend.as_str().to_owned(),
                        health_path: health_path.clone(),
                    });
                    inference_child = Some(child);
                }
            }
            InferenceBackend::Strata => {
                if let Some((ref strata_bin, ref fp)) = backend_info {
                    let argv = build_strata_launch_argv(
                        &manifest,
                        Some(inference_port),
                        upstream_key.as_ref(),
                    )?;
                    eprintln!(
                        "[INFO] Launching {} {}",
                        display_path(strata_bin),
                        redact_argv_for_display(&argv).join(" ")
                    );
                    let mut child_env = strata_control_env.clone();
                    if let Some(ref key) = upstream_key {
                        child_env.push((
                            STRATA_API_KEY_ENV_VAR.to_owned(),
                            key.expose().to_owned(),
                        ));
                    }
                    let health_url =
                        build_health_url(&format!("http://127.0.0.1:{inference_port}"), &health_path);
                    if let Err(err) = run_strata_launch_and_wait(
                        strata_bin,
                        &argv,
                        &paths.agent_dir,
                        &child_env,
                        Some(&log_dir),
                        &health_url,
                        startup_timeout,
                    )
                    .await
                    {
                        record_crash(&paths, fp, err.to_string());
                        return Err(err.into());
                    }
                    inference_info = Some(InferenceRuntimeInfo {
                        pid: 0,
                        start_time_ticks: 0,
                        port: inference_port,
                        host: "127.0.0.1".to_owned(),
                        model_alias: manifest.inference.model_alias.clone(),
                        backend: backend.as_str().to_owned(),
                        health_path: health_path.clone(),
                    });
                    strata_active_bin = Some(strata_bin.clone());
                }
            }
            InferenceBackend::External => {
                let probe_url = build_health_url(&upstream_url, &health_path);
                let probe = probe_http_health(&probe_url, Duration::from_secs(2)).await;
                if probe.status_code.is_some_and(|c| (200..300).contains(&c)) {
                    eprintln!("[OK] External inference upstream healthy at {probe_url}");
                } else {
                    eprintln!(
                        "[WARN] External inference upstream degraded at {probe_url} (status={:?}, err={:?}); proxy will still start.",
                        probe.status_code, probe.error
                    );
                }
            }
        }

        let mut proxy_shutdown_tx = None;
        let mut proxy_task = None;
        let mut proxy_info: Option<ProxyRuntimeInfo> = None;
        let mut control_shutdown_tx = None;
        let mut control_task = None;
        let mut control_info: Option<ControlRuntimeInfo> = None;

        if run_proxy {
            let bind_addr: SocketAddr = format!("127.0.0.1:{}", args.proxy_port).parse()?;
            let mut cfg = ProxyConfig::new(bind_addr, upstream_url.clone(), paths.state_db.clone());
            cfg.upstream_health_path = health_path.clone();
            cfg.upstream_model_override = manifest
                .inference
                .effective_rewrite_model_alias()
                .map(str::to_owned);
            cfg.shutdown_token = Some(shutdown_token.clone());
            cfg.upstream_api_key = upstream_key.clone();
            cfg.vram_sampler = Some(cached_vram_sampler());
            cfg.shutdown_callback = Some(cb.clone());

            let server = match ProxyServer::bind(cfg).await {
                Ok(s) => s,
                Err(err) => {
                    if let Some(ref mut ch) = inference_child {
                        let _ = ch.stop(PROCESS_EXIT_GRACE_MS);
                    }
                    if let Some(ref sbin) = strata_active_bin {
                        let _ = run_strata_stop(
                            sbin,
                            &paths.agent_dir,
                            &strata_control_env,
                            Duration::from_secs(DEFAULT_STRATA_STOP_TIMEOUT_SECS),
                            Some(&log_dir),
                        );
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

        let mut shutdown_error: Option<anyhow::Error> = None;
        let signal_fut = wait_for_termination_signal();
        tokio::pin!(signal_fut);

        loop {
            tokio::select! {
                _ = &mut signal_fut => {
                    eprintln!("[INFO] Supervisor received termination signal; shutting down.");
                    break;
                }
                Some(p) = strata_probe_rx.recv() => {
                    strata_probe_in_flight = false;
                    if strata_active_bin.is_some() {
                        let url = build_health_url(
                            &format!("http://127.0.0.1:{inference_port}"),
                            &health_path,
                        );
                        let ok = p.status_code.is_some_and(|c| (200..300).contains(&c));
                        if ok {
                            if !strata_last_healthy {
                                eprintln!("[INFO] Strata health recovered at {url}");
                            }
                            strata_last_healthy = true;
                            strata_consecutive_failures = 0;
                        } else {
                            strata_consecutive_failures = strata_consecutive_failures.saturating_add(1);
                            if strata_last_healthy {
                                eprintln!(
                                    "[WARN] Strata health check degraded at {url} (status={:?}, err={:?})",
                                    p.status_code, p.error
                                );
                            }
                            strata_last_healthy = false;
                            if strata_consecutive_failures >= STRATA_MAX_CONSECUTIVE_HEALTH_FAILURES {
                                let status_note = if let Some(ref sbin) = strata_active_bin {
                                    let sbin_c = sbin.clone();
                                    let cwd_c = paths.agent_dir.clone();
                                    let logs_c = log_dir.clone();
                                    let env_c = strata_control_env.clone();
                                    let res = tokio::task::spawn_blocking(move || {
                                        run_strata_status(
                                            &sbin_c,
                                            &cwd_c,
                                            &env_c,
                                            Duration::from_secs(5),
                                            Some(&logs_c),
                                        )
                                    })
                                    .await;
                                    match res {
                                        Ok(Ok(Some(true))) => "strata status=running".to_owned(),
                                        Ok(Ok(Some(false))) => "strata status=stopped".to_owned(),
                                        Ok(Ok(None)) => "strata status=timeout".to_owned(),
                                        Ok(Err(e)) => format!("strata status error: {e}"),
                                        Err(e) => format!("strata status join error: {e}"),
                                    }
                                } else {
                                    "no active binary".to_owned()
                                };
                                eprintln!(
                                    "[ERROR] Strata failed {strata_consecutive_failures} consecutive health checks at {url} ({status_note}); marking inference down."
                                );
                                if let Some((_, ref fp)) = backend_info {
                                    record_crash(
                                        &paths,
                                        fp,
                                        format!(
                                            "Strata failed {strata_consecutive_failures} consecutive health checks at {url} ({status_note})"
                                        ),
                                    );
                                }
                                strata_active_bin = None;
                                meta.inference = None;
                                let _ = write_runtime_metadata(&paths.runtime_json, &meta);
                                if proxy_task.is_none() {
                                    break;
                                }
                            }
                        }
                    }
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
                            if (inference_child.is_some() || strata_active_bin.is_some())
                                && control_task.is_none()
                            {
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
                            if inference_child.is_none()
                                && strata_active_bin.is_none()
                                && pending_restart_at.is_none()
                            {
                                break;
                            }
                        }
                        Some(ShutdownTarget::Inference) => {
                            pending_restart_at = None;
                            restart_blocked = true;
                            if let Some(ref mut ch) = inference_child.take() {
                                let _ = ch.stop(PROCESS_EXIT_GRACE_MS);
                            }
                            if let Some(sbin) = strata_active_bin.take() {
                                match run_strata_stop(
                                    &sbin,
                                    &paths.agent_dir,
                                    &strata_control_env,
                                    Duration::from_secs(DEFAULT_STRATA_STOP_TIMEOUT_SECS),
                                    Some(&log_dir),
                                ) {
                                    Ok(true) => {
                                        eprintln!("[INFO] Stopped Strata daemon cleanly.");
                                        meta.inference = None;
                                    }
                                    Ok(false) => {
                                        let msg = "strata launch --stop did not exit successfully"
                                            .to_owned();
                                        eprintln!("[ERROR] {msg}");
                                        shutdown_error = Some(anyhow::anyhow!(msg));
                                        strata_active_bin = Some(sbin);
                                    }
                                    Err(err) => {
                                        eprintln!("[ERROR] Failed running strata launch --stop: {err}");
                                        shutdown_error = Some(err.into());
                                        strata_active_bin = Some(sbin);
                                    }
                                }
                            } else {
                                meta.inference = None;
                            }
                            let _ = write_runtime_metadata(&paths.runtime_json, &meta);
                            if proxy_task.is_none() || shutdown_error.is_some() {
                                break;
                            }
                        }
                    }
                }
                _ = monitor_tick.tick() => {
                    if strata_active_bin.is_some()
                        && !strata_probe_in_flight
                        && last_strata_probe.elapsed() >= Duration::from_secs(5)
                    {
                        last_strata_probe = Instant::now();
                        strata_probe_in_flight = true;
                        let url = build_health_url(
                            &format!("http://127.0.0.1:{inference_port}"),
                            &health_path,
                        );
                        let tx = strata_probe_tx.clone();
                        tokio::spawn(async move {
                            let p = probe_http_health(&url, Duration::from_secs(2)).await;
                            let _ = tx.send(p);
                        });
                    }
                    if let Some(ref mut ch) = inference_child {
                        if let Ok(Some(code)) = ch.try_wait() {
                            eprintln!("[WARN] llama-server exited unexpectedly with code {code}.");
                            inference_child = None;
                            meta.inference = None;
                            let _ = write_runtime_metadata(&paths.runtime_json, &meta);
                            if let Some((_, ref fp)) = backend_info {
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
                    } else if backend == InferenceBackend::LlamaServer && !restart_blocked {
                        if let Some(restart_at) = pending_restart_at {
                            if Instant::now() >= restart_at {
                                pending_restart_at = None;
                                if let Some((ref llama_bin, ref fp)) = backend_info {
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
                                            match wait_child_health(
                                                &mut child,
                                                inference_port,
                                                &health_path,
                                                startup_timeout,
                                            )
                                            .await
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
                                                        backend: backend.as_str().to_owned(),
                                                        health_path: health_path.clone(),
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

        // Graceful shutdown: drain proxy traces first, then stop control server and inference backend.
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
        if let Some(sbin) = strata_active_bin.take() {
            match run_strata_stop(
                &sbin,
                &paths.agent_dir,
                &strata_control_env,
                Duration::from_secs(DEFAULT_STRATA_STOP_TIMEOUT_SECS),
                Some(&log_dir),
            ) {
                Ok(true) => eprintln!("[INFO] Stopped Strata daemon cleanly."),
                Ok(false) => {
                    let msg = "Strata stop command did not exit successfully".to_owned();
                    eprintln!("[ERROR] {msg}");
                    if shutdown_error.is_none() {
                        shutdown_error = Some(anyhow::anyhow!(msg));
                    }
                }
                Err(err) => {
                    eprintln!("[ERROR] Failed running strata launch --stop: {err}");
                    if shutdown_error.is_none() {
                        shutdown_error = Some(err.into());
                    }
                }
            }
        }
        let _ = clear_runtime_metadata_if_owned(&paths.runtime_json, self_id.pid, &runtime_id);
        if let Some(err) = shutdown_error {
            return Err(err);
        }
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
    let is_strata_inference = meta
        .inference
        .as_ref()
        .is_some_and(|i| i.effective_backend() == "strata")
        && !matches!(args.only, Some(OnlyComponent::Proxy));
    let shutdown_wait = if is_strata_inference {
        Duration::from_secs(DEFAULT_STRATA_STOP_TIMEOUT_SECS + 5)
    } else {
        Duration::from_secs(5)
    };

    let strata_health_url = meta.inference.as_ref().filter(|_| is_strata_inference).map(|inf| {
        let url_host = format_host_for_url(&inf.host);
        build_health_url(
            &format!("http://{url_host}:{}", inf.port),
            inf.effective_health_path(),
        )
    });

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
            let deadline = Instant::now() + shutdown_wait;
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
            if inf.is_managed_process() && is_identity_alive(&inf.identity()) {
                method = "verified_os_terminate".to_owned();
                if terminate_verified_process(&inf.identity(), PROCESS_EXIT_GRACE_MS)? {
                    stopped = true;
                }
            }
        }
    }

    let mut ok = true;
    if let Some(ref health_url) = strata_health_url {
        let still_healthy = rt
            .block_on(probe_http_health(health_url, Duration::from_secs(2)))
            .status_code
            .is_some_and(|c| (200..300).contains(&c));
        if still_healthy || !stopped {
            if let Some(strata_bin) = paths.find_strata(&env) {
                let log_dir = paths.agent_dir.join("logs");
                let stop_env = ReleaseManifest::load(&paths.release_manifest)
                    .ok()
                    .and_then(|m| m.inference.strata.and_then(|s| s.data_dir))
                    .map(|d| strata_env_with_data_dir(Some(&d)))
                    .unwrap_or_default();
                if run_strata_stop(
                    &strata_bin,
                    &paths.agent_dir,
                    &stop_env,
                    Duration::from_secs(DEFAULT_STRATA_STOP_TIMEOUT_SECS),
                    Some(&log_dir),
                )? {
                    method = "strata_launch_stop".to_owned();
                    stopped = true;
                }
            }
        }
        let post_healthy = rt
            .block_on(probe_http_health(health_url, Duration::from_secs(2)))
            .status_code
            .is_some_and(|c| (200..300).contains(&c));
        if post_healthy {
            eprintln!(
                "[ERROR] Strata health endpoint {health_url} is still serving 2xx after stop attempt."
            );
            ok = false;
            stopped = false;
        }
    }

    if args.only.is_none() && ok {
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
        ok,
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
    } else if !ok {
        println!("Failed to confirm stop ({component}); Strata is still responding.");
    } else {
        println!("No live target process found ({component}); cleaned up stale metadata.");
    }

    Ok(ok)
}

pub fn run_status(args: StatusArgs) -> anyhow::Result<bool> {
    let base_paths = WorkspacePaths::resolve(args.root.as_deref())?;
    let env = EnvStore::load(&base_paths.env_file)?;
    let paths = base_paths.with_env(&env);
    let manifest = ReleaseManifest::load(&paths.release_manifest)?;
    let backend = manifest.inference.backend().unwrap_or_default();
    let default_health_path = manifest.inference.effective_health_path().to_owned();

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

    let (
        supervisor_pid,
        supervisor_alive,
        inference_pid,
        inference_alive,
        inf_url,
        inf_health,
        prx_url,
        prx_health,
        runtime_id,
    ) = match meta {
        Some(m) => {
            let sup_alive = is_identity_alive(&m.supervisor);
            let (inf_pid, inf_alive, inf_url, inf_health) = match &m.inference {
                Some(inf) => {
                    let url_host = format_host_for_url(&inf.host);
                    let hp = if inf.health_path.trim().is_empty() {
                        default_health_path.as_str()
                    } else {
                        inf.health_path.trim()
                    };
                    let health_url =
                        build_health_url(&format!("http://{url_host}:{}", inf.port), hp);
                    let probe =
                        rt.block_on(probe_http_health(&health_url, Duration::from_secs(2)));
                    let alive = if inf.is_managed_process() {
                        is_identity_alive(&inf.identity())
                    } else {
                        probe.status_code.is_some_and(|c| (200..300).contains(&c))
                    };
                    (
                        inf.is_managed_process().then_some(inf.pid),
                        alive,
                        Some(format!("http://{url_host}:{}/v1", inf.port)),
                        Some(probe),
                    )
                }
                None if backend == InferenceBackend::External => {
                    let upstream = manifest.inference.effective_upstream_url(None);
                    let health_url = build_health_url(&upstream, &default_health_path);
                    let probe =
                        rt.block_on(probe_http_health(&health_url, Duration::from_secs(2)));
                    let alive = probe.status_code.is_some_and(|c| (200..300).contains(&c));
                    (None, alive, Some(format!("{upstream}/v1")), Some(probe))
                }
                None => (None, false, None, None),
            };
            let (prx_url, prx_health) = match &m.proxy {
                Some(prx) => {
                    let health_url = format!("http://{}/health", prx.bind_addr);
                    let probe =
                        rt.block_on(probe_http_health(&health_url, Duration::from_secs(2)));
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
        None if backend == InferenceBackend::External => {
            let upstream = manifest.inference.effective_upstream_url(None);
            let health_url = build_health_url(&upstream, &default_health_path);
            let probe = rt.block_on(probe_http_health(&health_url, Duration::from_secs(2)));
            let alive = probe.status_code.is_some_and(|c| (200..300).contains(&c));
            (
                None,
                false,
                None,
                alive,
                Some(format!("{upstream}/v1")),
                Some(probe),
                None,
                None,
                None,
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
        backend: backend.as_str().to_owned(),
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
        println!(
            "=== rusty-ai Status ({}, backend={}) ===",
            report.release_id, report.backend
        );
        println!("State:       {}", if report.running { "RUNNING" } else { "STOPPED" });
        if let Some(pid) = report.supervisor_pid {
            println!(
                "Supervisor:  PID {pid} ({})",
                if report.supervisor_alive { "alive" } else { "stale/dead" }
            );
        }
        if let Some(url) = &report.inference_url {
            let health_str = report
                .inference_health
                .as_ref()
                .and_then(|h| h.status_code)
                .map(|c| format!("HTTP {c}"))
                .unwrap_or_else(|| "unreachable".to_owned());
            if let Some(pid) = report.inference_pid {
                println!(
                    "Inference:   PID {pid} ({}) | {health_str} | {url}",
                    if report.inference_alive { "alive" } else { "dead" },
                );
            } else {
                println!(
                    "Inference:   {} ({}) | {health_str} | {url}",
                    report.backend,
                    if report.inference_alive { "healthy" } else { "offline" },
                );
            }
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

    #[test]
    fn format_host_for_url_brackets_ipv6_and_defaults_empty() {
        assert_eq!(format_host_for_url(""), "127.0.0.1");
        assert_eq!(format_host_for_url("127.0.0.1"), "127.0.0.1");
        assert_eq!(format_host_for_url("::1"), "[::1]");
        assert_eq!(format_host_for_url("[::1]"), "[::1]");
    }

    #[test]
    fn external_rejects_inference_port_when_upstream_url_is_explicit() {
        let yaml = r#"
schema_version: 1
release_id: "ext-test"
status: "dev"
inference:
  runtime: "external"
  host: "127.0.0.1"
  port: 8080
  upstream_url: "http://127.0.0.1:9999"
  model_alias: "m"
adapter:
  enabled: false
  scale: 1.0
prompts:
  system_prompt_path: "a"
  system_prompt_sha256: "0000000000000000000000000000000000000000000000000000000000000000"
  reflection_prompt_path: "b"
  reflection_prompt_sha256: "0000000000000000000000000000000000000000000000000000000000000000"
memory:
  repo_path: "../memory"
  git_object_format: "sha256"
  commit_sha: "0000000000000000000000000000000000000000000000000000000000000000"
  embed_model: "e"
  embed_device: "cpu"
"#;
        let manifest = ReleaseManifest::from_yaml_str(yaml).unwrap();
        manifest.validate().unwrap();
        assert!(validate_inference_port_override(&manifest, InferenceBackend::External, None).is_ok());
        assert!(
            validate_inference_port_override(&manifest, InferenceBackend::External, Some(8080))
                .is_err()
        );
        assert!(
            validate_inference_port_override(&manifest, InferenceBackend::Strata, Some(8080))
                .is_ok()
        );
    }
}
