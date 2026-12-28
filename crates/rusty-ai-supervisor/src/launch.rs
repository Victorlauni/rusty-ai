use crate::error::SupervisorError;
use rusty_ai_core::config::{display_path, resolve_relative, strip_verbatim_prefix, EnvStore, SecretValue};
use rusty_ai_core::release::ReleaseManifest;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const DEFAULT_HEALTH_TIMEOUT_SECS: u64 = 60;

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

pub fn redact_argv_for_display(argv: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(argv.len());
    let mut redact_next = false;
    for arg in argv {
        if redact_next {
            out.push("<redacted>".to_owned());
            redact_next = false;
            continue;
        }
        if arg == "--api-key" {
            out.push(arg.clone());
            redact_next = true;
        } else {
            out.push(arg.clone());
        }
    }
    out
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
}
