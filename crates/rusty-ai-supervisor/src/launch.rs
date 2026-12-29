use crate::error::SupervisorError;
use rusty_ai_core::config::{display_path, resolve_relative, strip_verbatim_prefix, EnvStore, SecretValue};
use rusty_ai_core::release::{InferenceBackend, ReleaseManifest};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const DEFAULT_HEALTH_TIMEOUT_SECS: u64 = 60;
pub const STRATA_API_KEY_ENV_VAR: &str = "STRATA_API_KEY";
pub const STRATA_DATA_DIR_ENV_VAR: &str = "STRATA_DATA_DIR";
pub const DEFAULT_STRATA_STOP_TIMEOUT_SECS: u64 = 30;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthProbeResult {
    pub reachable: bool,
    pub status_code: Option<u16>,
    pub body: Option<Value>,
    pub error: Option<String>,
}

/// Extract `LLAMA_API_KEY` from `.env`, returning `None` for empty or `local-no-auth`.
pub fn effective_llama_api_key(env: &EnvStore) -> Option<SecretValue> {
    let raw = env.get_prefixed("LLAMA_API_KEY")?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("local-no-auth") {
        None
    } else {
        Some(SecretValue::new(trimmed.to_owned()))
    }
}

/// Extract `STRATA_API_KEY` from `.env`, falling back to `LLAMA_API_KEY` if unset.
pub fn effective_strata_api_key(env: &EnvStore) -> Option<SecretValue> {
    if let Some(raw) = env.get_prefixed("STRATA_API_KEY") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("local-no-auth") {
            return Some(SecretValue::new(trimmed.to_owned()));
        }
    }
    effective_llama_api_key(env)
}

/// Extract the effective upstream API key for the configured inference backend.
pub fn effective_inference_api_key(
    backend: InferenceBackend,
    env: &EnvStore,
) -> Option<SecretValue> {
    match backend {
        InferenceBackend::LlamaServer => effective_llama_api_key(env),
        InferenceBackend::Strata | InferenceBackend::External => effective_strata_api_key(env),
    }
}

/// Normalize a base URL and health path into a full HTTP health probe URL.
pub fn build_health_url(base_url: &str, health_path: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    let path = health_path.trim();
    if path.is_empty() {
        format!("{base}/health")
    } else if path.starts_with('/') {
        format!("{base}{path}")
    } else {
        format!("{base}/{path}")
    }
}

pub fn resolve_model_path(agent_dir: &Path, manifest: &ReleaseManifest, env: &EnvStore) -> PathBuf {
    let raw = env
        .get_prefixed("LLAMA_MODEL_PATH")
        .unwrap_or_else(|| manifest.inference.base_model_path.clone());
    strip_verbatim_prefix(&resolve_relative(&raw, agent_dir))
}

pub fn build_llama_server_argv(
    manifest: &ReleaseManifest,
    agent_dir: &Path,
    env: &EnvStore,
    port_override: Option<u16>,
    api_key: Option<&SecretValue>,
) -> Result<Vec<String>, SupervisorError> {
    let inf = &manifest.inference;
    inf.validate_context_profile()?;
    let port = port_override.unwrap_or(inf.port);
    let model_path = resolve_model_path(agent_dir, manifest, env);

    let mut argv = vec![
        "--host".to_owned(),
        "127.0.0.1".to_owned(),
        "--port".to_owned(),
        port.to_string(),
        "--model".to_owned(),
        display_path(&model_path),
        "--alias".to_owned(),
        inf.model_alias.clone(),
        "--ctx-size".to_owned(),
        inf.ctx_size.to_string(),
        "--parallel".to_owned(),
        inf.parallel.to_string(),
        "--cache-reuse".to_owned(),
        inf.cache_reuse.to_string(),
        "--batch-size".to_owned(),
        inf.batch_size.to_string(),
        "--ubatch-size".to_owned(),
        inf.ubatch_size.to_string(),
        "--n-gpu-layers".to_owned(),
        inf.n_gpu_layers.to_string(),
        "--cache-type-k".to_owned(),
        inf.cache_type_k.clone(),
        "--cache-type-v".to_owned(),
        inf.cache_type_v.clone(),
        "--flash-attn".to_owned(),
        inf.flash_attn.clone(),
        "--load-mode".to_owned(),
        "none".to_owned(),
    ];

    if inf.no_mmap {
        argv.push("--no-mmap".to_owned());
    }

    if inf.metrics {
        argv.push("--metrics".to_owned());
    }

    if inf.jinja {
        argv.push("--jinja".to_owned());
    }

    if manifest.adapter.enabled {
        let adapter_raw = manifest.adapter.path.as_deref().unwrap_or("").trim();
        if adapter_raw.is_empty() {
            return Err(SupervisorError::ArtifactVerificationFailed {
                detail: "adapter.enabled is true but adapter.path is empty".to_owned(),
            });
        }
        let adapter_path = strip_verbatim_prefix(&resolve_relative(adapter_raw, agent_dir));
        argv.push("--lora-scaled".to_owned());
        argv.push(format!(
            "{}:{}",
            display_path(&adapter_path),
            manifest.adapter.scale
        ));
    }

    if let Some(key) = api_key {
        if !key.expose().trim().is_empty() {
            argv.push("--api-key".to_owned());
            argv.push(key.expose().to_owned());
        }
    }

    Ok(argv)
}

pub fn build_strata_launch_argv(
    manifest: &ReleaseManifest,
    port_override: Option<u16>,
    api_key: Option<&SecretValue>,
) -> Result<Vec<String>, SupervisorError> {
    let inf = &manifest.inference;
    let strata = inf
        .strata
        .as_ref()
        .ok_or_else(|| SupervisorError::InvalidStrataConfig {
            detail: "inference.strata config is missing".to_owned(),
        })?;
    strata.validate()?;

    let port = port_override.unwrap_or(inf.port);
    let mut argv = vec!["launch".to_owned()];

    if let Some(preset) = strata
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        argv.push("--preset".to_owned());
        argv.push(preset.to_owned());
    } else if let (Some(family), Some(model)) = (
        strata
            .family
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
        strata
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
    ) {
        argv.push("--family".to_owned());
        argv.push(family.to_owned());
        argv.push("--model".to_owned());
        argv.push(model.to_owned());
    }

    if let Some(model_path) = strata
        .model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        argv.push("--model-path".to_owned());
        argv.push(model_path.to_owned());
    }
    if let Some(data_dir) = strata
        .data_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        argv.push("--data-dir".to_owned());
        argv.push(data_dir.to_owned());
    }
    if let Some(context) = strata
        .context
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        argv.push("--context".to_owned());
        argv.push(context.to_owned());
    }
    if let Some(vision) = strata
        .vision
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        argv.push("--vision".to_owned());
        argv.push(vision.to_owned());
    }
    if let Some(parallel) = strata.parallel {
        argv.push("--parallel".to_owned());
        argv.push(parallel.to_string());
    }
    if let Some(vram_reserve_mib) = strata.vram_reserve_mib {
        argv.push("--vram-reserve-mib".to_owned());
        argv.push(vram_reserve_mib.to_string());
    }

    argv.push("--port".to_owned());
    argv.push(port.to_string());
    argv.push("--access".to_owned());
    argv.push("local".to_owned());

    let has_key = api_key.is_some_and(|k| !k.expose().trim().is_empty());
    if strata.no_api_key || !has_key {
        argv.push("--no-api-key".to_owned());
    } else {
        argv.push("--api-key-env".to_owned());
        argv.push(STRATA_API_KEY_ENV_VAR.to_owned());
    }

    argv.push("--yes".to_owned());
    argv.push("--no-tui".to_owned());

    for extra in &strata.extra_args {
        argv.push(extra.clone());
    }

    Ok(argv)
}

pub fn build_strata_status_argv() -> Vec<String> {
    vec!["launch".to_owned(), "--status".to_owned()]
}

pub fn build_strata_stop_argv() -> Vec<String> {
    vec!["launch".to_owned(), "--stop".to_owned()]
}

fn is_sensitive_flag(flag: &str) -> bool {
    flag.eq_ignore_ascii_case("--api-key")
        || flag.eq_ignore_ascii_case("--token")
        || flag.eq_ignore_ascii_case("--secret")
        || flag.eq_ignore_ascii_case("--password")
        || flag.eq_ignore_ascii_case("--authorization")
}

pub fn redact_argv_for_display(argv: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(argv.len());
    let mut redact_next = false;
    for arg in argv {
        if redact_next {
            out.push("<redacted>".to_owned());
            redact_next = false;
            continue;
        }
        if is_sensitive_flag(arg.as_str()) {
            out.push(arg.clone());
            redact_next = true;
        } else if let Some((flag, _)) = arg.split_once('=') {
            if is_sensitive_flag(flag) {
                out.push(format!("{flag}=<redacted>"));
            } else {
                out.push(arg.clone());
            }
        } else {
            out.push(arg.clone());
        }
    }
    out
}

fn open_command_log(path: &Path) -> Result<std::fs::File, SupervisorError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(OpenOptions::new().create(true).append(true).open(path)?)
}

fn configure_background_command(
    program: &Path,
    args: &[String],
    cwd: &Path,
    env: &[(String, String)],
    stdout_log: Option<&Path>,
    stderr_log: Option<&Path>,
) -> Result<Command, SupervisorError> {
    let mut cmd = Command::new(strip_verbatim_prefix(program));
    cmd.args(args).current_dir(strip_verbatim_prefix(cwd));
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::null());
    match stdout_log {
        Some(path) => {
            cmd.stdout(Stdio::from(open_command_log(path)?));
        }
        None => {
            cmd.stdout(Stdio::null());
        }
    }
    match stderr_log {
        Some(path) => {
            cmd.stderr(Stdio::from(open_command_log(path)?));
        }
        None => {
            cmd.stderr(Stdio::null());
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    Ok(cmd)
}

/// Launch Strata via `strata launch ...` and poll `health_url` up to `timeout`.
///
/// Fails fast if `health_url` is already serving HTTP 2xx before spawning so an unrelated
/// listener is never silently adopted. Also fails fast if the launcher exits with a
/// non-zero exit code before health is ready, and includes the stderr log path on errors.
pub async fn run_strata_launch_and_wait(
    strata_bin: &Path,
    argv: &[String],
    cwd: &Path,
    env: &[(String, String)],
    log_dir: Option<&Path>,
    health_url: &str,
    timeout: Duration,
) -> Result<(), SupervisorError> {
    let pre = probe_http_health(health_url, Duration::from_millis(750)).await;
    if pre.status_code.is_some_and(|c| (200..300).contains(&c)) {
        return Err(SupervisorError::PortAlreadyHealthy {
            url: health_url.to_owned(),
        });
    }

    let stdout_log = log_dir.map(|d| d.join("strata-launch.out.log"));
    let stderr_log = log_dir.map(|d| d.join("strata-launch.err.log"));
    let stderr_hint = stderr_log
        .as_ref()
        .map(|p| format!(" (inspect {})", display_path(p)))
        .unwrap_or_default();
    let mut cmd = configure_background_command(
        strata_bin,
        argv,
        cwd,
        env,
        stdout_log.as_deref(),
        stderr_log.as_deref(),
    )?;
    let mut child = cmd.spawn().map_err(|e| {
        SupervisorError::ProcessSpawn(format!("failed to spawn strata: {e}{stderr_hint}"))
    })?;
    let mut launcher_done = false;

    let res = wait_for_http_health(health_url, timeout, || {
        if launcher_done {
            return Ok(None);
        }
        match child.try_wait()? {
            Some(status) => {
                launcher_done = true;
                if status.success() {
                    Ok(None)
                } else {
                    Ok(Some(status.code().unwrap_or(-1)))
                }
            }
            None => Ok(None),
        }
    })
    .await;

    if let Err(err) = res {
        if !launcher_done {
            if let Ok(None) = child.try_wait() {
                let _ = child.kill();
            }
            let _ = child.wait();
        }
        return Err(SupervisorError::StrataLaunchFailed {
            detail: format!("{err}{stderr_hint}"),
        });
    }

    if !launcher_done {
        let reap_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < reap_deadline {
            if child.try_wait()?.is_some() {
                launcher_done = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        if !launcher_done {
            // Reap the launcher process on a background thread once it exits.
            let _ = std::thread::Builder::new()
                .name("strata-launcher-reaper".to_owned())
                .spawn(move || {
                    let _ = child.wait();
                });
        }
    }
    Ok(())
}

/// Build child environment overrides with `STRATA_DATA_DIR` set when `data_dir` is non-empty.
pub fn strata_env_with_data_dir(
    data_dir: Option<&str>,
) -> Vec<(String, String)> {
    data_dir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|d| vec![(STRATA_DATA_DIR_ENV_VAR.to_owned(), d.to_owned())])
        .unwrap_or_default()
}

/// Query Strata daemon status via `strata launch --status`, bounded by `timeout`.
/// Returns `Ok(Some(exit_success))` when command finished, or `Ok(None)` on timeout.
pub fn run_strata_status(
    strata_bin: &Path,
    cwd: &Path,
    env: &[(String, String)],
    timeout: Duration,
    log_dir: Option<&Path>,
) -> Result<Option<bool>, SupervisorError> {
    let argv = build_strata_status_argv();
    let stdout_log = log_dir.map(|d| d.join("strata-status.out.log"));
    let stderr_log = log_dir.map(|d| d.join("strata-status.err.log"));
    let mut cmd = configure_background_command(
        strata_bin,
        &argv,
        cwd,
        env,
        stdout_log.as_deref(),
        stderr_log.as_deref(),
    )?;
    let mut child = cmd.spawn().map_err(|e| {
        SupervisorError::ProcessControl(format!("failed to spawn strata launch --status: {e}"))
    })?;
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status.success()));
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Stop a running Strata daemon via `strata launch --stop`, bounded by `timeout`.
pub fn run_strata_stop(
    strata_bin: &Path,
    cwd: &Path,
    env: &[(String, String)],
    timeout: Duration,
    log_dir: Option<&Path>,
) -> Result<bool, SupervisorError> {
    let argv = build_strata_stop_argv();
    let stdout_log = log_dir.map(|d| d.join("strata-stop.out.log"));
    let stderr_log = log_dir.map(|d| d.join("strata-stop.err.log"));
    let mut cmd = configure_background_command(
        strata_bin,
        &argv,
        cwd,
        env,
        stdout_log.as_deref(),
        stderr_log.as_deref(),
    )?;
    let mut child = cmd.spawn().map_err(|e| {
        SupervisorError::ProcessControl(format!("failed to spawn strata launch --stop: {e}"))
    })?;
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status.success());
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(false);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

pub async fn wait_for_detached_http_health(
    url: &str,
    timeout: Duration,
) -> Result<(), SupervisorError> {
    wait_for_http_health(url, timeout, || Ok(None)).await
}

pub async fn probe_http_health(url: &str, timeout: Duration) -> HealthProbeResult {
    let client = match reqwest::Client::builder().timeout(timeout).build() {
        Ok(c) => c,
        Err(err) => {
            return HealthProbeResult {
                reachable: false,
                status_code: None,
                body: None,
                error: Some(err.to_string()),
            };
        }
    };
    match client.get(url).send().await {
        Ok(resp) => {
            let status_code = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            let body = serde_json::from_str::<Value>(&text).ok();
            HealthProbeResult {
                reachable: true,
                status_code: Some(status_code),
                body,
                error: None,
            }
        }
        Err(err) => HealthProbeResult {
            reachable: false,
            status_code: None,
            body: None,
            error: Some(err.to_string()),
        },
    }
}

pub async fn wait_for_http_health<F>(
    url: &str,
    timeout: Duration,
    mut check_child_exited: F,
) -> Result<(), SupervisorError>
where
    F: FnMut() -> Result<Option<i32>, SupervisorError>,
{
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()?;
    let deadline = Instant::now() + timeout;

    loop {
        if let Some(code) = check_child_exited()? {
            return Err(SupervisorError::ChildExitedEarly { code: Some(code) });
        }
        if let Ok(resp) = client.get(url).send().await {
            if resp.status().is_success() {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            return Err(SupervisorError::HealthTimeout {
                url: url.to_owned(),
                timeout_secs: timeout.as_secs(),
            });
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

pub async fn send_shutdown_request(
    bind_addr: &str,
    token: &str,
    component: Option<&str>,
    timeout: Duration,
) -> Result<bool, SupervisorError> {
    let client = reqwest::Client::builder().timeout(timeout).build()?;
    let url = match component {
        Some(c) if !c.trim().is_empty() => {
            format!("http://{bind_addr}/_internal/shutdown?component={c}")
        }
        _ => format!("http://{bind_addr}/_internal/shutdown"),
    };
    let resp = client
        .post(url)
        .header("Authorization", format!("Bearer {token}"))
        .send()
        .await;
    match resp {
        Ok(r) => Ok(r.status().is_success()),
        Err(_) => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusty_ai_core::release::{
        AdapterConfig, InferenceConfig, MemoryConfig, PromptsConfig, ReleaseManifest,
    };

    fn sample_manifest(adapter_enabled: bool) -> ReleaseManifest {
        ReleaseManifest {
            schema_version: 1,
            release_id: "0.1.0-test".to_owned(),
            status: "dev".to_owned(),
            inference: InferenceConfig {
                runtime: "llama-server".to_owned(),
                host: "127.0.0.1".to_owned(),
                port: 8080,
                model_alias: "Qwen3.5-9B-Q5_K_M".to_owned(),
                base_model_repo: "unsloth/Qwen3.5-9B-GGUF".to_owned(),
                base_model_path: "models/base/model.gguf".to_owned(),
                base_model_sha256: "0".repeat(64),
                vram_budget_mib: 10500,
                warn_free_vram_mib: 9000,
                min_free_vram_mib: 8200,
                ctx_size: 32768,
                parallel: 1,
                cache_reuse: 256,
                batch_size: 1024,
                ubatch_size: 512,
                metrics: true,
                active_step_token_cap: 16384,
                soft_compact_tokens: 8192,
                hard_reset_tokens: 12288,
                cache_type_k: "q8_0".to_owned(),
                cache_type_v: "q8_0".to_owned(),
                flash_attn: "on".to_owned(),
                n_gpu_layers: 999,
                jinja: true,
                no_mmap: true,
                startup_timeout_secs: None,
                health_path: None,
                upstream_url: None,
                allow_remote_upstream: false,
                send_chat_template_kwargs: None,
                rewrite_model_alias: None,
                strata: None,
            },
            adapter: AdapterConfig {
                enabled: adapter_enabled,
                path: adapter_enabled.then(|| "models/adapters/lora.gguf".to_owned()),
                sha256: adapter_enabled.then(|| "1".repeat(64)),
                scale: 0.75,
                training_run_id: None,
            },
            prompts: PromptsConfig {
                system_prompt_path: "prompts/sys.md".to_owned(),
                system_prompt_sha256: "0".repeat(64),
                reflection_prompt_path: "prompts/ref.md".to_owned(),
                reflection_prompt_sha256: "0".repeat(64),
            },
            skills: vec![],
            memory: MemoryConfig {
                repo_path: "../memory".to_owned(),
                git_object_format: "sha256".to_owned(),
                commit_sha: "0".repeat(64),
                embed_model: "m".to_owned(),
                embed_device: "cpu".to_owned(),
            },
            datasets: None,
            eval_gate: None,
            roles: rusty_ai_core::release::InferenceRolesConfig::default(),
        }
    }

    #[test]
    fn builds_argv_with_optional_lora_and_redacts_api_key() {
        let env = EnvStore::from_str_content("LLAMA_API_KEY=local-no-auth\n");
        assert!(effective_llama_api_key(&env).is_none());

        let fake_key = ["test", "key", "value", "123456"].join("-");
        let key_env = EnvStore::from_str_content(&format!("RUSTY_AI_LLAMA_API_KEY={fake_key}\n"));
        let api_key = effective_llama_api_key(&key_env).unwrap();

        let manifest = sample_manifest(true);
        let argv = build_llama_server_argv(
            &manifest,
            Path::new("/agent"),
            &key_env,
            Some(9090),
            Some(&api_key),
        )
        .unwrap();

        assert!(argv.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(argv.windows(2).any(|w| w == ["--port", "9090"]));
        assert!(argv.windows(2).any(|w| w == ["--ctx-size", "32768"]));
        assert!(argv.windows(2).any(|w| w == ["--parallel", "1"]));
        assert!(argv.windows(2).any(|w| w == ["--cache-reuse", "256"]));
        assert!(argv.windows(2).any(|w| w == ["--batch-size", "1024"]));
        assert!(argv.windows(2).any(|w| w == ["--ubatch-size", "512"]));
        assert!(argv.windows(2).any(|w| w == ["--flash-attn", "on"]));
        assert!(argv.windows(2).any(|w| w == ["--cache-type-k", "q8_0"]));
        assert!(argv.windows(2).any(|w| w == ["--cache-type-v", "q8_0"]));
        assert!(argv.windows(2).any(|w| w == ["--load-mode", "none"]));
        assert!(argv.contains(&"--no-mmap".to_owned()));
        assert!(argv.contains(&"--metrics".to_owned()));
        assert!(argv.contains(&"--jinja".to_owned()));
        assert!(argv.iter().any(|a| a == "--lora-scaled"));
        assert!(argv.iter().any(|a| a.ends_with(":0.75")));

        let redacted = redact_argv_for_display(&argv);
        assert!(!redacted.iter().any(|a| a.contains(&fake_key)));
        assert!(redacted.windows(2).any(|w| w == ["--api-key", "<redacted>"]));
    }

    #[test]
    fn omits_no_mmap_and_metrics_when_disabled_and_rejects_oversized_ctx() {
        let env = EnvStore::from_str_content("");
        let mut manifest = sample_manifest(false);
        manifest.inference.no_mmap = false;
        manifest.inference.metrics = false;

        let argv = build_llama_server_argv(&manifest, Path::new("/agent"), &env, None, None).unwrap();
        assert!(!argv.contains(&"--no-mmap".to_owned()));
        assert!(!argv.contains(&"--metrics".to_owned()));

        manifest.inference.ctx_size = 131_073;
        assert!(build_llama_server_argv(&manifest, Path::new("/agent"), &env, None, None).is_err());
    }

    #[test]
    fn builds_strata_launch_status_stop_argv_and_redacts_secrets() {
        use rusty_ai_core::release::StrataConfig;

        let mut manifest = sample_manifest(false);
        manifest.inference.runtime = "strata".to_owned();
        manifest.inference.strata = Some(StrataConfig {
            family: Some("qwen4".to_owned()),
            model: Some("35b-a3b-compact".to_owned()),
            data_dir: Some("D:\\StrataData".to_owned()),
            context: Some("32k".to_owned()),
            vision: Some("off".to_owned()),
            parallel: Some(1),
            vram_reserve_mib: Some(1280),
            extra_args: vec!["--kv-quant".to_owned(), "q8_0".to_owned()],
            no_api_key: false,
            ..Default::default()
        });

        let fake_key = ["strata", "test", "secret"].join("-");
        let key_env = EnvStore::from_str_content(&format!("RUSTY_AI_STRATA_API_KEY={fake_key}\n"));
        let strata_key = effective_strata_api_key(&key_env).unwrap();

        let argv = build_strata_launch_argv(&manifest, Some(8080), Some(&strata_key)).unwrap();
        assert_eq!(argv[0], "launch");
        assert!(argv.windows(2).any(|w| w == ["--family", "qwen4"]));
        assert!(argv.windows(2).any(|w| w == ["--model", "35b-a3b-compact"]));
        assert!(argv.windows(2).any(|w| w == ["--data-dir", "D:\\StrataData"]));
        assert!(argv.windows(2).any(|w| w == ["--context", "32k"]));
        assert!(argv.windows(2).any(|w| w == ["--vision", "off"]));
        assert!(argv.windows(2).any(|w| w == ["--parallel", "1"]));
        assert!(argv.windows(2).any(|w| w == ["--vram-reserve-mib", "1280"]));
        assert!(argv.windows(2).any(|w| w == ["--port", "8080"]));
        assert!(argv.windows(2).any(|w| w == ["--access", "local"]));
        assert!(argv.windows(2).any(|w| w == ["--api-key-env", STRATA_API_KEY_ENV_VAR]));
        assert!(argv.contains(&"--yes".to_owned()));
        assert!(argv.contains(&"--no-tui".to_owned()));
        assert!(argv.windows(2).any(|w| w == ["--kv-quant", "q8_0"]));
        assert!(!argv.iter().any(|a| a.contains(&fake_key)));

        // Preset takes precedence and no_api_key forces --no-api-key.
        manifest.inference.strata = Some(StrataConfig {
            preset: Some("qwen4-compact".to_owned()),
            family: Some("ignored".to_owned()),
            model: Some("ignored".to_owned()),
            no_api_key: true,
            ..Default::default()
        });
        let preset_argv = build_strata_launch_argv(&manifest, None, Some(&strata_key)).unwrap();
        assert!(preset_argv.windows(2).any(|w| w == ["--preset", "qwen4-compact"]));
        assert!(!preset_argv.contains(&"--family".to_owned()));
        assert!(!preset_argv.contains(&"--vram-reserve-mib".to_owned()));
        assert!(preset_argv.contains(&"--no-api-key".to_owned()));

        assert_eq!(build_strata_status_argv(), vec!["launch", "--status"]);
        assert_eq!(build_strata_stop_argv(), vec!["launch", "--stop"]);

        let redacted = redact_argv_for_display(&[
            "--API-KEY".to_owned(),
            "abc".to_owned(),
            "--Token=xyz".to_owned(),
            "--port".to_owned(),
            "8080".to_owned(),
        ]);
        assert_eq!(
            redacted,
            vec!["--API-KEY", "<redacted>", "--Token=<redacted>", "--port", "8080"]
        );

        assert_eq!(
            build_health_url("http://127.0.0.1:8080/", "/v1/health"),
            "http://127.0.0.1:8080/v1/health"
        );
        assert_eq!(
            build_health_url("http://127.0.0.1:8080", "ready"),
            "http://127.0.0.1:8080/ready"
        );
        assert_eq!(
            build_health_url("http://127.0.0.1:8080", ""),
            "http://127.0.0.1:8080/health"
        );
        assert!(strata_env_with_data_dir(None).is_empty());
        assert!(strata_env_with_data_dir(Some("  ")).is_empty());
        assert_eq!(
            strata_env_with_data_dir(Some(" D:\\Strata-data ")),
            vec![(
                STRATA_DATA_DIR_ENV_VAR.to_owned(),
                "D:\\Strata-data".to_owned()
            )]
        );
    }

    #[tokio::test]
    async fn wait_for_detached_http_health_succeeds_and_times_out() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let resp = if req.starts_with("GET /custom/ready ") {
                        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                    } else {
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    };
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let ok_url = format!("http://{addr}/custom/ready");
        wait_for_detached_http_health(&ok_url, Duration::from_secs(3))
            .await
            .unwrap();

        let miss_url = format!("http://{addr}/never");
        let err = wait_for_detached_http_health(&miss_url, Duration::from_millis(350))
            .await
            .unwrap_err();
        assert!(matches!(err, SupervisorError::HealthTimeout { .. }));

        server.abort();
    }

    #[tokio::test]
    async fn run_strata_launch_and_wait_rejects_preexisting_healthy_port() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let url = format!("http://{addr}/health");
        let err = run_strata_launch_and_wait(
            Path::new("nonexistent-strata-binary"),
            &["launch".to_owned()],
            Path::new("."),
            &[],
            None,
            &url,
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, SupervisorError::PortAlreadyHealthy { .. }));

        server.abort();
    }
}
