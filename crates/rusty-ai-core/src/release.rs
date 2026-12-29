use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const DEFAULT_WARN_FREE_VRAM_MIB: u64 = 9000;
pub const DEFAULT_MIN_FREE_VRAM_MIB: u64 = 8200;
pub const DEFAULT_CTX_SIZE: u32 = 32_768;
pub const MAX_CTX_SIZE: u32 = 131_072;
pub const HIGH_CTX_QUANT_THRESHOLD: u32 = 65_536;
pub const DEFAULT_PARALLEL_SLOTS: u32 = 1;
pub const DEFAULT_CACHE_REUSE: u32 = 256;
pub const DEFAULT_BATCH_SIZE: u32 = 1024;
pub const DEFAULT_UBATCH_SIZE: u32 = 512;
pub const DEFAULT_ACTIVE_STEP_TOKEN_CAP: u32 = 16_384;
pub const DEFAULT_SOFT_COMPACT_TOKENS: u32 = 8_192;
pub const DEFAULT_HARD_RESET_TOKENS: u32 = 12_288;
pub const DEFAULT_LOOPBACK_INFERENCE_BASE_URL: &str = "http://127.0.0.1:8081/v1";
pub const DEFAULT_INFERENCE_RUNTIME: &str = "llama-server";
pub const DEFAULT_INFERENCE_HEALTH_PATH: &str = "/health";
pub const DEFAULT_LLAMA_STARTUP_TIMEOUT_SECS: u64 = 60;
pub const DEFAULT_STRATA_STARTUP_TIMEOUT_SECS: u64 = 240;
pub const DEFAULT_EXTERNAL_STARTUP_TIMEOUT_SECS: u64 = 15;
pub const DEFAULT_ORCHESTRATOR_MODEL: &str = "Qwen3.5-9B-Q5_K_M";
pub const DEFAULT_ORCHESTRATOR_TEMPERATURE: f32 = 0.2;
pub const DEFAULT_ORCHESTRATOR_MAX_TOKENS: u32 = 2048;
pub const DEFAULT_WORKER_TEMPERATURE: f32 = 0.0;
pub const DEFAULT_WORKER_MAX_TOKENS: u32 = 1024;
pub const DEFAULT_WORKER_ACTIVE_STEP_TOKEN_CAP: u32 = 8_192;

fn default_warn_free_vram_mib() -> u64 {
    DEFAULT_WARN_FREE_VRAM_MIB
}

fn default_min_free_vram_mib() -> u64 {
    DEFAULT_MIN_FREE_VRAM_MIB
}

fn default_parallel_slots() -> u32 {
    DEFAULT_PARALLEL_SLOTS
}

fn default_cache_reuse() -> u32 {
    DEFAULT_CACHE_REUSE
}

fn default_batch_size() -> u32 {
    DEFAULT_BATCH_SIZE
}

fn default_ubatch_size() -> u32 {
    DEFAULT_UBATCH_SIZE
}

fn default_true() -> bool {
    true
}

fn default_runtime() -> String {
    DEFAULT_INFERENCE_RUNTIME.to_owned()
}

fn default_ctx_size() -> u32 {
    DEFAULT_CTX_SIZE
}

fn default_cache_type() -> String {
    "q8_0".to_owned()
}

fn default_flash_attn() -> String {
    "on".to_owned()
}

fn default_n_gpu_layers() -> i32 {
    999
}

fn default_active_step_token_cap() -> u32 {
    DEFAULT_ACTIVE_STEP_TOKEN_CAP
}

fn default_soft_compact_tokens() -> u32 {
    DEFAULT_SOFT_COMPACT_TOKENS
}

fn default_hard_reset_tokens() -> u32 {
    DEFAULT_HARD_RESET_TOKENS
}

fn default_worker_max_tokens() -> u32 {
    DEFAULT_WORKER_MAX_TOKENS
}

fn default_orchestrator_role() -> LoopRoleConfig {
    LoopRoleConfig {
        base_url: DEFAULT_LOOPBACK_INFERENCE_BASE_URL.to_owned(),
        model: DEFAULT_ORCHESTRATOR_MODEL.to_owned(),
        thinking_enabled: true,
        temperature: DEFAULT_ORCHESTRATOR_TEMPERATURE,
        max_tokens: DEFAULT_ORCHESTRATOR_MAX_TOKENS,
        active_step_token_cap: DEFAULT_ACTIVE_STEP_TOKEN_CAP,
    }
}

fn default_worker_role() -> LoopRoleConfig {
    LoopRoleConfig {
        base_url: DEFAULT_LOOPBACK_INFERENCE_BASE_URL.to_owned(),
        model: DEFAULT_ORCHESTRATOR_MODEL.to_owned(),
        thinking_enabled: false,
        temperature: DEFAULT_WORKER_TEMPERATURE,
        max_tokens: DEFAULT_WORKER_MAX_TOKENS,
        active_step_token_cap: DEFAULT_WORKER_ACTIVE_STEP_TOKEN_CAP,
    }
}

/// Returns `true` when `raw_url` uses `http` or `https` and targets a strict
/// loopback host (`127.0.0.1`, `localhost`, or `::1`) without userinfo or backslashes.
pub fn is_loopback_http_url(raw_url: &str) -> bool {
    let trimmed = raw_url.trim();
    if trimmed.contains('\\')
        || trimmed
            .chars()
            .any(|c| c.is_ascii_control() || c.is_ascii_whitespace())
    {
        return false;
    }
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6, after_close)) = after_open.split_once(']') else {
            return false;
        };
        if !after_close.is_empty() {
            let Some(port_str) = after_close.strip_prefix(':') else {
                return false;
            };
            if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            if port_str.parse::<u16>().is_err() {
                return false;
            }
        }
        ipv6
    } else {
        match authority.split_once(':') {
            Some((h, port_str)) => {
                if port_str.is_empty()
                    || !port_str.bytes().all(|b| b.is_ascii_digit())
                    || port_str.parse::<u16>().is_err()
                {
                    return false;
                }
                h
            }
            None => authority,
        }
    };
    host == "127.0.0.1" || host == "::1" || host.eq_ignore_ascii_case("localhost")
}

#[derive(Debug, Error)]
pub enum ReleaseError {
    #[error("failed to read release manifest or artifact '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse release manifest YAML: {0}")]
    Yaml(#[from] serde_yaml::Error),
    #[error("invalid release manifest: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramTier {
    Ok,
    Warn,
    BelowMin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InferenceBackend {
    #[default]
    #[serde(rename = "llama-server")]
    LlamaServer,
    #[serde(rename = "strata")]
    Strata,
    #[serde(rename = "external")]
    External,
}

impl InferenceBackend {
    pub fn parse(raw: &str) -> Result<Self, ReleaseError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "llama-server" | "llama_server" | "llama" => Ok(Self::LlamaServer),
            "strata" => Ok(Self::Strata),
            "external" => Ok(Self::External),
            other => Err(ReleaseError::Validation(format!(
                "unsupported inference.runtime '{other}' (expected 'llama-server', 'strata', or 'external')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LlamaServer => "llama-server",
            Self::Strata => "strata",
            Self::External => "external",
        }
    }

    pub fn default_startup_timeout_secs(self) -> u64 {
        match self {
            Self::LlamaServer => DEFAULT_LLAMA_STARTUP_TIMEOUT_SECS,
            Self::Strata => DEFAULT_STRATA_STARTUP_TIMEOUT_SECS,
            Self::External => DEFAULT_EXTERNAL_STARTUP_TIMEOUT_SECS,
        }
    }

    pub fn default_send_chat_template_kwargs(self) -> bool {
        matches!(self, Self::LlamaServer)
    }
}

impl std::fmt::Display for InferenceBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataConfig {
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub model_path: Option<String>,
    #[serde(default)]
    pub data_dir: Option<String>,
    #[serde(default)]
    pub context: Option<String>,
    #[serde(default)]
    pub vision: Option<String>,
    #[serde(default)]
    pub parallel: Option<u32>,
    #[serde(default)]
    pub vram_reserve_mib: Option<u32>,
    #[serde(default)]
    pub extra_args: Vec<String>,
    #[serde(default)]
    pub no_api_key: bool,
}

fn has_whitespace_or_control(s: &str) -> bool {
    s.chars()
        .any(|c| c.is_ascii_control() || c.is_whitespace())
}

fn has_control(s: &str) -> bool {
    s.chars().any(|c| c.is_ascii_control())
}

fn non_empty_trimmed(opt: &Option<String>) -> Option<&str> {
    opt.as_deref().map(str::trim).filter(|s| !s.is_empty())
}

const DISALLOWED_STRATA_EXTRA_FLAGS: &[&str] = &[
    "--access",
    "--host",
    "--port",
    "--api-key",
    "--api-key-env",
    "--no-api-key",
    "--stop",
    "--status",
    "--yes",
    "--no-tui",
    "--restart",
    "--vram-reserve-mib",
];

fn is_disallowed_strata_extra_arg(arg: &str) -> bool {
    let flag = arg.split_once('=').map_or(arg, |(f, _)| f);
    DISALLOWED_STRATA_EXTRA_FLAGS
        .iter()
        .any(|disallowed| flag.eq_ignore_ascii_case(disallowed))
}

impl StrataConfig {
    pub fn validate(&self) -> Result<(), ReleaseError> {
        let preset = non_empty_trimmed(&self.preset);
        let family = non_empty_trimmed(&self.family);
        let model = non_empty_trimmed(&self.model);
        let model_path = non_empty_trimmed(&self.model_path);

        let has_family_model = family.is_some() && model.is_some();
        if family.is_some() != model.is_some() {
            return Err(ReleaseError::Validation(
                "inference.strata.family and inference.strata.model must both be set when using family/model selection".to_owned(),
            ));
        }
        if preset.is_none() && !has_family_model && model_path.is_none() {
            return Err(ReleaseError::Validation(
                "inference.strata requires one of: preset, (family + model), or model_path"
                    .to_owned(),
            ));
        }

        for (label, val) in [
            ("inference.strata.preset", preset),
            ("inference.strata.family", family),
            ("inference.strata.model", model),
            ("inference.strata.context", non_empty_trimmed(&self.context)),
            ("inference.strata.vision", non_empty_trimmed(&self.vision)),
        ] {
            if let Some(v) = val {
                if has_whitespace_or_control(v) {
                    return Err(ReleaseError::Validation(format!(
                        "{label} must not contain whitespace or control characters"
                    )));
                }
                if v.starts_with('-') {
                    return Err(ReleaseError::Validation(format!(
                        "{label} must not start with '-'"
                    )));
                }
            }
        }

        for (label, val) in [
            ("inference.strata.model_path", model_path),
            (
                "inference.strata.data_dir",
                non_empty_trimmed(&self.data_dir),
            ),
        ] {
            if let Some(v) = val {
                if has_control(v) {
                    return Err(ReleaseError::Validation(format!(
                        "{label} must not contain control characters"
                    )));
                }
                if v.starts_with('-') {
                    return Err(ReleaseError::Validation(format!(
                        "{label} must not start with '-'"
                    )));
                }
            }
        }

        if let Some(p) = self.parallel {
            if p == 0 {
                return Err(ReleaseError::Validation(
                    "inference.strata.parallel must be >= 1".to_owned(),
                ));
            }
        }

        for (idx, arg) in self.extra_args.iter().enumerate() {
            if arg.is_empty() || has_whitespace_or_control(arg) {
                return Err(ReleaseError::Validation(format!(
                    "inference.strata.extra_args[{idx}] must be non-empty and contain no whitespace or control characters"
                )));
            }
            if is_disallowed_strata_extra_arg(arg) {
                return Err(ReleaseError::Validation(format!(
                    "inference.strata.extra_args[{idx}] cannot override managed/sensitive flag '{arg}'"
                )));
            }
        }

        Ok(())
    }

    pub fn selection_fingerprint(&self) -> String {
        let mut parts = Vec::new();
        if let Some(p) = non_empty_trimmed(&self.preset) {
            parts.push(format!("preset={p}"));
        }
        if let Some(f) = non_empty_trimmed(&self.family) {
            parts.push(format!("family={f}"));
        }
        if let Some(m) = non_empty_trimmed(&self.model) {
            parts.push(format!("model={m}"));
        }
        if let Some(mp) = non_empty_trimmed(&self.model_path) {
            parts.push(format!("model_path={mp}"));
        }
        if let Some(c) = non_empty_trimmed(&self.context) {
            parts.push(format!("context={c}"));
        }
        if let Some(v) = non_empty_trimmed(&self.vision) {
            parts.push(format!("vision={v}"));
        }
        if let Some(p) = self.parallel {
            parts.push(format!("parallel={p}"));
        }
        if let Some(reserve) = self.vram_reserve_mib {
            parts.push(format!("vram_reserve_mib={reserve}"));
        }
        parts.join(";")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub schema_version: u32,
    pub release_id: String,
    pub status: String,
    pub inference: InferenceConfig,
    pub adapter: AdapterConfig,
    pub prompts: PromptsConfig,
    #[serde(default)]
    pub skills: Vec<PinnedFile>,
    pub memory: MemoryConfig,
    #[serde(default)]
    pub datasets: Option<DatasetsConfig>,
    #[serde(default)]
    pub eval_gate: Option<EvalGateConfig>,
    #[serde(default)]
    pub roles: InferenceRolesConfig,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopRoleConfig {
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub thinking_enabled: bool,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default = "default_worker_max_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_active_step_token_cap")]
    pub active_step_token_cap: u32,
}

impl LoopRoleConfig {
    pub fn is_loopback(&self) -> bool {
        is_loopback_http_url(&self.base_url)
    }

    pub fn validate(&self, role_name: &str) -> Result<(), ReleaseError> {
        let url = self.base_url.trim();
        if !url.starts_with("http://") && !url.starts_with("https://") {
            return Err(ReleaseError::Validation(format!(
                "roles.{role_name}.base_url must use http:// or https://, got '{url}'"
            )));
        }
        if self.model.trim().is_empty() {
            return Err(ReleaseError::Validation(format!(
                "roles.{role_name}.model must not be empty"
            )));
        }
        if !self.temperature.is_finite() || !(0.0..=2.0).contains(&self.temperature) {
            return Err(ReleaseError::Validation(format!(
                "roles.{role_name}.temperature must be finite and within 0.0..=2.0, got {}",
                self.temperature
            )));
        }
        if self.max_tokens == 0 {
            return Err(ReleaseError::Validation(format!(
                "roles.{role_name}.max_tokens must be > 0"
            )));
        }
        if self.active_step_token_cap == 0 {
            return Err(ReleaseError::Validation(format!(
                "roles.{role_name}.active_step_token_cap must be > 0"
            )));
        }
        Ok(())
    }
}

/// Independent role routing seam for the anti-rot loop.
///
/// Both roles default to local loopback inference; `orchestrator` runs with
/// thinking enabled and can be pointed at a larger local or cloud endpoint
/// without altering `worker` subcalls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceRolesConfig {
    #[serde(default = "default_orchestrator_role")]
    pub orchestrator: LoopRoleConfig,
    #[serde(default = "default_worker_role")]
    pub worker: LoopRoleConfig,
}

impl Default for InferenceRolesConfig {
    fn default() -> Self {
        Self {
            orchestrator: default_orchestrator_role(),
            worker: default_worker_role(),
        }
    }
}

impl InferenceRolesConfig {
    pub fn validate(&self) -> Result<(), ReleaseError> {
        self.orchestrator.validate("orchestrator")?;
        self.worker.validate("worker")?;
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceConfig {
    #[serde(default = "default_runtime")]
    pub runtime: String,
    pub host: String,
    pub port: u16,
    pub model_alias: String,
    #[serde(default)]
    pub base_model_repo: String,
    #[serde(default)]
    pub base_model_path: String,
    #[serde(default)]
    pub base_model_sha256: String,
    #[serde(default)]
    pub vram_budget_mib: u64,
    #[serde(default = "default_warn_free_vram_mib")]
    pub warn_free_vram_mib: u64,
    #[serde(default = "default_min_free_vram_mib")]
    pub min_free_vram_mib: u64,
    #[serde(default = "default_ctx_size")]
    pub ctx_size: u32,
    #[serde(default = "default_parallel_slots")]
    pub parallel: u32,
    #[serde(default = "default_cache_reuse")]
    pub cache_reuse: u32,
    #[serde(default = "default_batch_size")]
    pub batch_size: u32,
    #[serde(default = "default_ubatch_size")]
    pub ubatch_size: u32,
    #[serde(default = "default_true")]
    pub metrics: bool,
    #[serde(default = "default_active_step_token_cap")]
    pub active_step_token_cap: u32,
    #[serde(default = "default_soft_compact_tokens")]
    pub soft_compact_tokens: u32,
    #[serde(default = "default_hard_reset_tokens")]
    pub hard_reset_tokens: u32,
    #[serde(default = "default_cache_type")]
    pub cache_type_k: String,
    #[serde(default = "default_cache_type")]
    pub cache_type_v: String,
    #[serde(default = "default_flash_attn")]
    pub flash_attn: String,
    #[serde(default = "default_n_gpu_layers")]
    pub n_gpu_layers: i32,
    #[serde(default)]
    pub jinja: bool,
    #[serde(default)]
    pub no_mmap: bool,
    #[serde(default)]
    pub startup_timeout_secs: Option<u64>,
    #[serde(default)]
    pub health_path: Option<String>,
    #[serde(default)]
    pub upstream_url: Option<String>,
    #[serde(default)]
    pub allow_remote_upstream: bool,
    #[serde(default)]
    pub send_chat_template_kwargs: Option<bool>,
    #[serde(default)]
    pub rewrite_model_alias: Option<String>,
    #[serde(default)]
    pub strata: Option<StrataConfig>,
}

impl InferenceConfig {
    pub fn backend(&self) -> Result<InferenceBackend, ReleaseError> {
        InferenceBackend::parse(&self.runtime)
    }

    pub fn effective_startup_timeout_secs(&self) -> u64 {
        self.startup_timeout_secs
            .unwrap_or_else(|| self.backend().unwrap_or_default().default_startup_timeout_secs())
            .max(1)
    }

    pub fn effective_health_path(&self) -> &str {
        self.health_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_INFERENCE_HEALTH_PATH)
    }

    pub fn effective_upstream_url(&self, port_override: Option<u16>) -> String {
        let host = if self.host.trim().is_empty() {
            "127.0.0.1"
        } else {
            self.host.trim()
        };
        let url_host = if host.contains(':') && !host.starts_with('[') {
            format!("[{host}]")
        } else {
            host.to_owned()
        };
        if let Some(p) = port_override {
            return format!("http://{url_host}:{p}");
        }
        if let Some(url) = non_empty_trimmed(&self.upstream_url) {
            return url.trim_end_matches('/').to_owned();
        }
        format!("http://{url_host}:{}", self.port)
    }

    pub fn should_send_chat_template_kwargs(&self) -> bool {
        self.send_chat_template_kwargs.unwrap_or_else(|| {
            self.backend()
                .unwrap_or_default()
                .default_send_chat_template_kwargs()
        })
    }

    pub fn effective_rewrite_model_alias(&self) -> Option<&str> {
        non_empty_trimmed(&self.rewrite_model_alias)
    }

    pub fn validate_common_fields(&self) -> Result<(), ReleaseError> {
        if let Some(timeout) = self.startup_timeout_secs {
            if timeout == 0 {
                return Err(ReleaseError::Validation(
                    "inference.startup_timeout_secs must be >= 1".to_owned(),
                ));
            }
        }
        if let Some(path) = non_empty_trimmed(&self.health_path) {
            if !path.starts_with('/') {
                return Err(ReleaseError::Validation(format!(
                    "inference.health_path must start with '/', got '{path}'"
                )));
            }
            if has_whitespace_or_control(path) {
                return Err(ReleaseError::Validation(
                    "inference.health_path must not contain whitespace or control characters"
                        .to_owned(),
                ));
            }
        }
        if let Some(alias) = non_empty_trimmed(&self.rewrite_model_alias) {
            if has_control(alias) {
                return Err(ReleaseError::Validation(
                    "inference.rewrite_model_alias must not contain control characters".to_owned(),
                ));
            }
        }
        Ok(())
    }

    pub fn effective_warn_vram_mib(&self) -> u64 {
        self.warn_free_vram_mib.max(self.min_free_vram_mib)
    }

    pub fn effective_active_step_token_cap(&self) -> u32 {
        self.active_step_token_cap.min(self.ctx_size)
    }

    pub fn evaluate_vram(&self, free_mib: u64) -> VramTier {
        let effective_warn = self.effective_warn_vram_mib();
        if free_mib >= effective_warn {
            VramTier::Ok
        } else if free_mib >= self.min_free_vram_mib {
            VramTier::Warn
        } else {
            VramTier::BelowMin
        }
    }

    pub fn validate_context_profile(&self) -> Result<(), ReleaseError> {
        if self.ctx_size == 0 || self.ctx_size > MAX_CTX_SIZE {
            return Err(ReleaseError::Validation(format!(
                "inference.ctx_size must be in 1..={MAX_CTX_SIZE}, got {}",
                self.ctx_size
            )));
        }
        if self.parallel == 0 {
            return Err(ReleaseError::Validation(
                "inference.parallel must be >= 1".to_owned(),
            ));
        }
        if self.batch_size == 0 || self.ubatch_size == 0 || self.ubatch_size > self.batch_size {
            return Err(ReleaseError::Validation(format!(
                "inference batch sizes invalid: batch_size={}, ubatch_size={} (require 1 <= ubatch_size <= batch_size)",
                self.batch_size, self.ubatch_size
            )));
        }
        if self.active_step_token_cap == 0 {
            return Err(ReleaseError::Validation(
                "inference.active_step_token_cap must be > 0".to_owned(),
            ));
        }
        if self.soft_compact_tokens > self.hard_reset_tokens
            || self.hard_reset_tokens > self.active_step_token_cap
        {
            return Err(ReleaseError::Validation(format!(
                "inference token thresholds must satisfy soft_compact ({}) <= hard_reset ({}) <= active_step_token_cap ({})",
                self.soft_compact_tokens, self.hard_reset_tokens, self.active_step_token_cap
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterConfig {
    pub enabled: bool,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    pub scale: f64,
    #[serde(default)]
    pub training_run_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptsConfig {
    pub system_prompt_path: String,
    pub system_prompt_sha256: String,
    pub reflection_prompt_path: String,
    pub reflection_prompt_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinnedFile {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    pub repo_path: String,
    pub git_object_format: String,
    pub commit_sha: String,
    pub embed_model: String,
    pub embed_device: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetsConfig {
    pub sft_dvc: String,
    pub dpo_dvc: String,
    pub dvc_remote: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalGateConfig {
    pub suite: String,
    pub min_pass_rate: f64,
    #[serde(default)]
    pub last_run_id: Option<String>,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HashVerification {
    pub path: PathBuf,
    pub expected_sha256: String,
    pub actual_sha256: String,
    pub size_bytes: u64,
    pub matched: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactCheck {
    pub name: String,
    pub path: PathBuf,
    pub exists: bool,
    pub expected_sha256: Option<String>,
    pub actual_sha256: Option<String>,
    pub size_bytes: Option<u64>,
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactVerificationReport {
    pub ok: bool,
    pub checks: Vec<ArtifactCheck>,
}

impl ReleaseManifest {
    pub fn load(path: &Path) -> Result<Self, ReleaseError> {
        let content = fs::read_to_string(path).map_err(|source| ReleaseError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_yaml_str(&content)
    }

    pub fn from_yaml_str(content: &str) -> Result<Self, ReleaseError> {
        let manifest: Self = serde_yaml::from_str(content)?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<(), ReleaseError> {
        if self.schema_version < 1 {
            return Err(ReleaseError::Validation(format!(
                "schema_version must be >= 1, got {}",
                self.schema_version
            )));
        }
        if self.release_id.trim().is_empty() {
            return Err(ReleaseError::Validation(
                "release_id must not be empty".to_owned(),
            ));
        }
        let backend = self.inference.backend()?;
        self.inference.validate_common_fields()?;
        match backend {
            InferenceBackend::LlamaServer => {
                if self.inference.base_model_path.trim().is_empty() {
                    return Err(ReleaseError::Validation(
                        "inference.base_model_path must not be empty".to_owned(),
                    ));
                }
                if !is_valid_sha256_hex(&self.inference.base_model_sha256) {
                    return Err(ReleaseError::Validation(
                        "inference.base_model_sha256 must be a 64-character hex digest".to_owned(),
                    ));
                }
                self.inference.validate_context_profile()?;
            }
            InferenceBackend::Strata => {
                if self.inference.port == 0 {
                    return Err(ReleaseError::Validation(
                        "inference.port must be > 0 for strata backend".to_owned(),
                    ));
                }
                let strata = self.inference.strata.as_ref().ok_or_else(|| {
                    ReleaseError::Validation(
                        "inference.strata configuration is required when inference.runtime is 'strata'".to_owned(),
                    )
                })?;
                strata.validate()?;
            }
            InferenceBackend::External => {
                if let Some(raw_url) = non_empty_trimmed(&self.inference.upstream_url) {
                    if !is_valid_http_url(raw_url) {
                        return Err(ReleaseError::Validation(format!(
                            "inference.upstream_url must be a valid http(s) origin URL without whitespace, userinfo, backslashes, query, fragment, or trailing /v1, got '{raw_url}'"
                        )));
                    }
                    if !self.inference.allow_remote_upstream && !is_loopback_http_url(raw_url) {
                        return Err(ReleaseError::Validation(format!(
                            "inference.upstream_url must target loopback unless inference.allow_remote_upstream is true, got '{raw_url}'"
                        )));
                    }
                } else {
                    if self.inference.host.trim().is_empty() || self.inference.port == 0 {
                        return Err(ReleaseError::Validation(
                            "external backend requires either inference.upstream_url or non-empty inference.host and port > 0".to_owned(),
                        ));
                    }
                    let derived = self.inference.effective_upstream_url(None);
                    if !self.inference.allow_remote_upstream && !is_loopback_http_url(&derived) {
                        return Err(ReleaseError::Validation(format!(
                            "external backend host '{}' must be loopback unless inference.allow_remote_upstream is true",
                            self.inference.host.trim()
                        )));
                    }
                }
            }
        }
        self.roles.validate()?;
        if self.adapter.enabled {
            let path = self.adapter.path.as_deref().unwrap_or("").trim();
            if path.is_empty() {
                return Err(ReleaseError::Validation(
                    "adapter.path is required when adapter.enabled is true".to_owned(),
                ));
            }
            let sha = self.adapter.sha256.as_deref().unwrap_or("");
            if !is_valid_sha256_hex(sha) {
                return Err(ReleaseError::Validation(
                    "adapter.sha256 must be a 64-character hex digest when adapter.enabled is true"
                        .to_owned(),
                ));
            }
        } else if let Some(sha) = self.adapter.sha256.as_deref().filter(|s| !s.is_empty()) {
            if !is_valid_sha256_hex(sha) {
                return Err(ReleaseError::Validation(
                    "adapter.sha256 must be a 64-character hex digest if provided".to_owned(),
                ));
            }
        }
        Ok(())
    }

    pub fn verify_artifacts(&self, agent_dir: &Path, skip_hash: bool) -> ArtifactVerificationReport {
        let backend = self.inference.backend().unwrap_or_default();
        if backend == InferenceBackend::External {
            return ArtifactVerificationReport {
                ok: true,
                checks: Vec::new(),
            };
        }

        let mut checks = Vec::new();
        let mut all_ok = true;

        if backend == InferenceBackend::LlamaServer {
            let base_path = resolve_artifact_path(agent_dir, &self.inference.base_model_path);
            let base_check = verify_single_artifact(
                "base_model",
                &base_path,
                Some(&self.inference.base_model_sha256),
                skip_hash,
            );
            if base_check.status == "fail" {
                all_ok = false;
            }
            checks.push(base_check);
        }

        if self.adapter.enabled || self.adapter.path.as_deref().is_some_and(|p| !p.trim().is_empty()) {
            let adapter_rel = self.adapter.path.as_deref().unwrap_or("");
            let adapter_path = resolve_artifact_path(agent_dir, adapter_rel);
            let adapter_check = verify_single_artifact(
                "adapter",
                &adapter_path,
                self.adapter.sha256.as_deref(),
                skip_hash,
            );
            if adapter_check.status == "fail" {
                all_ok = false;
            }
            checks.push(adapter_check);
        }

        ArtifactVerificationReport { ok: all_ok, checks }
    }
}

fn is_valid_http_url(raw_url: &str) -> bool {
    let trimmed = raw_url.trim();
    if trimmed.contains(['\\', '?', '#'])
        || trimmed
            .chars()
            .any(|c| c.is_ascii_control() || c.is_whitespace())
    {
        return false;
    }
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let norm_path = path.trim_end_matches('/');
    if norm_path.eq_ignore_ascii_case("/v1")
        || norm_path.to_ascii_lowercase().ends_with("/v1")
    {
        return false;
    }
    if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6, after_close)) = after_open.split_once(']') else {
            return false;
        };
        if ipv6.is_empty() {
            return false;
        }
        if !after_close.is_empty() {
            let Some(port_str) = after_close.strip_prefix(':') else {
                return false;
            };
            if port_str.is_empty()
                || !port_str.bytes().all(|b| b.is_ascii_digit())
                || port_str.parse::<u16>().is_err()
            {
                return false;
            }
        }
        true
    } else {
        match authority.split_once(':') {
            Some((host, port_str)) => {
                !host.is_empty()
                    && !port_str.is_empty()
                    && port_str.bytes().all(|b| b.is_ascii_digit())
                    && port_str.parse::<u16>().is_ok()
            }
            None => true,
        }
    }
}

fn resolve_artifact_path(agent_dir: &Path, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw.trim());
    if p.is_absolute() {
        p
    } else {
        agent_dir.join(p)
    }
}

fn verify_single_artifact(
    name: &str,
    path: &Path,
    expected_sha: Option<&str>,
    skip_hash: bool,
) -> ArtifactCheck {
    if !path.is_file() {
        return ArtifactCheck {
            name: name.to_owned(),
            path: path.to_path_buf(),
            exists: false,
            expected_sha256: expected_sha.map(str::to_ascii_lowercase),
            actual_sha256: None,
            size_bytes: None,
            status: "fail".to_owned(),
            detail: "artifact file missing".to_owned(),
        };
    }

    let size_meta = fs::metadata(path).map(|m| m.len()).ok();
    if skip_hash {
        return ArtifactCheck {
            name: name.to_owned(),
            path: path.to_path_buf(),
            exists: true,
            expected_sha256: expected_sha.map(str::to_ascii_lowercase),
            actual_sha256: None,
            size_bytes: size_meta,
            status: "ok".to_owned(),
            detail: "exists (SHA-256 skipped)".to_owned(),
        };
    }

    let Some(expected) = expected_sha.filter(|s| !s.is_empty()) else {
        return match sha256_file(path) {
            Ok((actual, size_bytes)) => ArtifactCheck {
                name: name.to_owned(),
                path: path.to_path_buf(),
                exists: true,
                expected_sha256: None,
                actual_sha256: Some(actual),
                size_bytes: Some(size_bytes),
                status: "warn".to_owned(),
                detail: "no expected SHA-256 pinned".to_owned(),
            },
            Err(err) => ArtifactCheck {
                name: name.to_owned(),
                path: path.to_path_buf(),
                exists: true,
                expected_sha256: None,
                actual_sha256: None,
                size_bytes: size_meta,
                status: "fail".to_owned(),
                detail: err.to_string(),
            },
        };
    };

    match verify_file_sha256(path, expected) {
        Ok(res) if res.matched => ArtifactCheck {
            name: name.to_owned(),
            path: res.path,
            exists: true,
            expected_sha256: Some(res.expected_sha256),
            actual_sha256: Some(res.actual_sha256),
            size_bytes: Some(res.size_bytes),
            status: "ok".to_owned(),
            detail: format!("SHA-256 verified ({} bytes)", res.size_bytes),
        },
        Ok(res) => ArtifactCheck {
            name: name.to_owned(),
            path: res.path,
            exists: true,
            expected_sha256: Some(res.expected_sha256.clone()),
            actual_sha256: Some(res.actual_sha256.clone()),
            size_bytes: Some(res.size_bytes),
            status: "fail".to_owned(),
            detail: format!(
                "SHA-256 mismatch (expected {}, got {})",
                res.expected_sha256, res.actual_sha256
            ),
        },
        Err(err) => ArtifactCheck {
            name: name.to_owned(),
            path: path.to_path_buf(),
            exists: true,
            expected_sha256: Some(expected.to_ascii_lowercase()),
            actual_sha256: None,
            size_bytes: size_meta,
            status: "fail".to_owned(),
            detail: err.to_string(),
        },
    }
}

pub fn is_valid_sha256_hex(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn sha256_file(path: &Path) -> Result<(String, u64), ReleaseError> {
    let mut file = File::open(path).map_err(|source| ReleaseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total: u64 = 0;
    loop {
        let read = file.read(&mut buf).map_err(|source| ReleaseError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
        total += read as u64;
    }
    Ok((hex::encode(hasher.finalize()), total))
}

pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<HashVerification, ReleaseError> {
    let (actual_sha256, size_bytes) = sha256_file(path)?;
    let expected_norm = expected_hex.trim().to_ascii_lowercase();
    let matched = actual_sha256 == expected_norm;
    Ok(HashVerification {
        path: path.to_path_buf(),
        expected_sha256: expected_norm,
        actual_sha256,
        size_bytes,
        matched,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn loads_and_validates_live_agent_release_yaml() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../agent-release.yaml");
        let manifest = ReleaseManifest::load(&manifest_path).expect("live manifest must parse");
        manifest.validate().expect("live manifest must validate");
        assert_eq!(manifest.schema_version, 1);
        assert_eq!(
            manifest.inference.backend().unwrap(),
            InferenceBackend::Strata
        );
        assert_eq!(manifest.inference.model_alias, "Qwen4-35B-A3B");
        assert_eq!(manifest.inference.port, 8080);
        assert_eq!(manifest.inference.vram_budget_mib, 11_264);
        assert_eq!(manifest.inference.effective_startup_timeout_secs(), 240);
        assert!(!manifest.inference.should_send_chat_template_kwargs());
        let strata = manifest
            .inference
            .strata
            .as_ref()
            .expect("strata config required");
        assert_eq!(strata.family.as_deref(), Some("qwen4-35b-a3b"));
        assert_eq!(strata.model.as_deref(), Some("Compact"));
        assert_eq!(strata.data_dir.as_deref(), Some("D:\\Strata-data"));
        assert_eq!(strata.context.as_deref(), Some("32k"));
        assert_eq!(strata.vision.as_deref(), Some("off"));
        assert_eq!(strata.vram_reserve_mib, Some(1280));
        assert!(strata.no_api_key);
        assert!(manifest.roles.orchestrator.thinking_enabled);
        assert!(manifest.roles.orchestrator.is_loopback());
        assert!(!manifest.roles.worker.thinking_enabled);
        assert_eq!(manifest.roles.worker.temperature, 0.0);
        assert!(manifest.roles.worker.is_loopback());
        assert_eq!(manifest.skills.len(), 3);
    }

    #[test]
    fn roles_config_defaults_and_independent_orchestrator_override() {
        let defaults = InferenceRolesConfig::default();
        defaults.validate().unwrap();
        assert_eq!(defaults.orchestrator.base_url, "http://127.0.0.1:8081/v1");
        assert_eq!(defaults.worker.base_url, "http://127.0.0.1:8081/v1");
        assert!(defaults.orchestrator.is_loopback());
        assert!(defaults.worker.is_loopback());
        assert!(defaults.orchestrator.thinking_enabled);
        assert!(!defaults.worker.thinking_enabled);
        assert_eq!(defaults.worker.temperature, 0.0);
        assert_eq!(defaults.orchestrator.active_step_token_cap, 16_384);

        let yaml = r#"
orchestrator:
  base_url: "https://api.example.com/v1"
  model: "large-reasoning-model"
  thinking_enabled: false
  temperature: 0.4
  max_tokens: 4096
  active_step_token_cap: 32768
"#;
        let overridden: InferenceRolesConfig = serde_yaml::from_str(yaml).unwrap();
        overridden.validate().unwrap();
        assert_eq!(overridden.orchestrator.base_url, "https://api.example.com/v1");
        assert_eq!(overridden.orchestrator.model, "large-reasoning-model");
        assert!(!overridden.orchestrator.thinking_enabled);
        assert!(!overridden.orchestrator.is_loopback());
        assert_eq!(overridden.orchestrator.max_tokens, 4096);
        assert_eq!(overridden.orchestrator.active_step_token_cap, 32_768);
        // Worker keeps local defaults independently.
        assert!(overridden.worker.is_loopback());
        assert_eq!(overridden.worker.base_url, "http://127.0.0.1:8081/v1");
        assert!(!overridden.worker.thinking_enabled);
        assert_eq!(overridden.worker.temperature, 0.0);

        let mut bad = overridden.clone();
        bad.orchestrator.base_url = "ftp://example.com".to_owned();
        assert!(bad.validate().is_err());

        assert!(is_loopback_http_url("http://127.0.0.1:8081/v1"));
        assert!(is_loopback_http_url("http://localhost:8080/tokenize"));
        assert!(is_loopback_http_url("http://[::1]:8080"));
        assert!(!is_loopback_http_url("http://127.0.0.1.evil.com:8080"));
        assert!(!is_loopback_http_url("http://user:pass@127.0.0.1:8080"));
        assert!(!is_loopback_http_url("http://127.0.0.1:8080\\evil"));
        assert!(!is_loopback_http_url("http://127.0.0.1:8080/x\r\nX-Injected: 1"));
        assert!(!is_loopback_http_url("http://127.0.0.1:8080/bad\npath"));
        assert!(!is_loopback_http_url("http://127.0.0.1:8080/bad\0path"));
        assert!(!is_loopback_http_url("http://127.0.0.1:8080/bad path"));
        assert!(!is_loopback_http_url("http://127.0.0.1:8080/bad\tpath"));
    }

    #[test]
    fn context_profile_rejects_oversized_ctx_and_bad_thresholds() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../agent-release.llama.yaml");
        let mut manifest = ReleaseManifest::load(&manifest_path).unwrap();

        manifest.inference.ctx_size = MAX_CTX_SIZE + 1;
        assert!(manifest.validate().is_err());

        manifest.inference.ctx_size = DEFAULT_CTX_SIZE;
        manifest.inference.parallel = 0;
        assert!(manifest.validate().is_err());

        manifest.inference.parallel = 1;
        manifest.inference.ubatch_size = manifest.inference.batch_size + 1;
        assert!(manifest.validate().is_err());

        manifest.inference.ubatch_size = 512;
        manifest.inference.soft_compact_tokens = manifest.inference.hard_reset_tokens + 1;
        assert!(manifest.validate().is_err());
    }

    #[test]
    fn default_two_tier_vram_thresholds_and_evaluation() {
        let yaml = r#"
schema_version: 1
release_id: "test"
status: "dev"
inference:
  runtime: "llama-server"
  host: "127.0.0.1"
  port: 8080
  model_alias: "m"
  base_model_repo: "r"
  base_model_path: "models/m.gguf"
  base_model_sha256: "0000000000000000000000000000000000000000000000000000000000000000"
  vram_budget_mib: 10000
  ctx_size: 4096
  cache_type_k: "q8_0"
  cache_type_v: "q8_0"
  flash_attn: "on"
  n_gpu_layers: 999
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
        assert_eq!(manifest.inference.parallel, 1);
        assert_eq!(manifest.inference.cache_reuse, 256);
        assert_eq!(manifest.inference.batch_size, 1024);
        assert_eq!(manifest.inference.ubatch_size, 512);
        assert!(manifest.inference.metrics);
        assert_eq!(manifest.inference.effective_active_step_token_cap(), 4096);
        assert!(manifest.roles.orchestrator.thinking_enabled);
        assert!(!manifest.roles.worker.thinking_enabled);
        assert_eq!(manifest.roles.worker.temperature, 0.0);
        assert_eq!(manifest.inference.warn_free_vram_mib, 9000);
        assert_eq!(manifest.inference.min_free_vram_mib, 8200);
        assert_eq!(manifest.inference.evaluate_vram(9500), VramTier::Ok);
        assert_eq!(manifest.inference.evaluate_vram(9000), VramTier::Ok);
        assert_eq!(manifest.inference.evaluate_vram(8600), VramTier::Warn);
        assert_eq!(manifest.inference.evaluate_vram(8200), VramTier::Warn);
        assert_eq!(manifest.inference.evaluate_vram(8199), VramTier::BelowMin);
    }

    #[test]
    fn streaming_sha256_matches_and_detects_mismatch() {
        let temp = TempDir::new().unwrap();
        let file = temp.path().join("blob.bin");
        fs::write(&file, b"hello rusty-ai").unwrap();
        let (digest, size) = sha256_file(&file).unwrap();
        assert_eq!(size, 14);
        assert!(verify_file_sha256(&file, &digest.to_ascii_uppercase())
            .unwrap()
            .matched);
        assert!(!verify_file_sha256(&file, &"f".repeat(64)).unwrap().matched);
    }

    #[test]
    fn strata_manifest_validates_without_gguf_hash_and_skips_base_artifact_check() {
        let yaml = r#"
schema_version: 1
release_id: "0.2.0-strata-test"
status: "dev"
inference:
  runtime: "strata"
  host: "127.0.0.1"
  port: 8080
  model_alias: "Qwen4-35B-A3B"
  strata:
    family: "qwen4"
    model: "35b-a3b-compact"
    context: "32k"
    no_api_key: true
adapter:
  enabled: false
  scale: 1.0
prompts:
  system_prompt_path: "prompts/partner-system.v1.md"
  system_prompt_sha256: "0000000000000000000000000000000000000000000000000000000000000000"
  reflection_prompt_path: "prompts/proactive-reflection.v1.md"
  reflection_prompt_sha256: "0000000000000000000000000000000000000000000000000000000000000000"
memory:
  repo_path: "../memory"
  git_object_format: "sha256"
  commit_sha: "0000000000000000000000000000000000000000000000000000000000000000"
  embed_model: "nomic-ai/nomic-embed-text-v1.5"
  embed_device: "cpu"
"#;
        let mut manifest = ReleaseManifest::from_yaml_str(yaml).unwrap();
        manifest.validate().unwrap();
        assert_eq!(manifest.inference.backend().unwrap(), InferenceBackend::Strata);
        assert_eq!(manifest.inference.effective_startup_timeout_secs(), 240);
        assert_eq!(manifest.inference.effective_health_path(), "/health");
        assert!(!manifest.inference.should_send_chat_template_kwargs());

        // Explicit override works.
        manifest.inference.send_chat_template_kwargs = Some(true);
        assert!(manifest.inference.should_send_chat_template_kwargs());

        let temp = TempDir::new().unwrap();
        let report = manifest.verify_artifacts(temp.path(), false);
        assert!(report.ok);
        assert!(report.checks.is_empty());

        // Reject bad health_path.
        manifest.inference.health_path = Some("health".to_owned());
        assert!(manifest.validate().is_err());
        manifest.inference.health_path = Some("/health check".to_owned());
        assert!(manifest.validate().is_err());
        manifest.inference.health_path = Some("/v1/health".to_owned());
        assert!(manifest.validate().is_ok());

        // Reject missing/partial strata selection and bad extra_args.
        manifest.inference.strata = Some(StrataConfig {
            family: Some("qwen4".to_owned()),
            ..Default::default()
        });
        assert!(manifest.validate().is_err());

        manifest.inference.strata = Some(StrataConfig {
            preset: Some("compact".to_owned()),
            extra_args: vec!["--bad arg".to_owned()],
            ..Default::default()
        });
        assert!(manifest.validate().is_err());

        // Reject managed/sensitive flags in extra_args (case-insensitive, with or without =).
        for bad_flag in [
            "--port",
            "--PORT=9999",
            "--access",
            "--access=public",
            "--host=0.0.0.0",
            "--api-key",
            "--api-key-env",
            "--no-api-key",
            "--stop",
            "--status",
            "--yes",
            "--no-tui",
            "--restart",
            "--vram-reserve-mib",
            "--VRAM-RESERVE-MIB=1024",
        ] {
            manifest.inference.strata = Some(StrataConfig {
                preset: Some("compact".to_owned()),
                extra_args: vec![bad_flag.to_owned()],
                ..Default::default()
            });
            assert!(
                manifest.validate().is_err(),
                "expected extra_args flag {bad_flag} to be rejected"
            );
        }

        // Reject leading '-' in non-flag StrataConfig fields.
        for bad_cfg in [
            StrataConfig {
                preset: Some("-evil".to_owned()),
                ..Default::default()
            },
            StrataConfig {
                family: Some("--host".to_owned()),
                model: Some("35b".to_owned()),
                ..Default::default()
            },
            StrataConfig {
                family: Some("qwen4".to_owned()),
                model: Some("-bad".to_owned()),
                ..Default::default()
            },
            StrataConfig {
                preset: Some("compact".to_owned()),
                context: Some("-32k".to_owned()),
                ..Default::default()
            },
            StrataConfig {
                preset: Some("compact".to_owned()),
                vision: Some("-off".to_owned()),
                ..Default::default()
            },
            StrataConfig {
                model_path: Some("-/path".to_owned()),
                ..Default::default()
            },
            StrataConfig {
                preset: Some("compact".to_owned()),
                data_dir: Some("-/data".to_owned()),
                ..Default::default()
            },
        ] {
            manifest.inference.strata = Some(bad_cfg);
            assert!(manifest.validate().is_err());
        }

        manifest.inference.strata = Some(StrataConfig {
            model_path: Some("C:\\Models\\Qwen4".to_owned()),
            parallel: Some(0),
            ..Default::default()
        });
        assert!(manifest.validate().is_err());

        manifest.inference.strata = Some(StrataConfig {
            model_path: Some("C:\\Models\\Qwen4".to_owned()),
            parallel: Some(2),
            vram_reserve_mib: Some(1280),
            ..Default::default()
        });
        assert!(manifest.validate().is_ok());
        assert!(manifest
            .inference
            .strata
            .as_ref()
            .unwrap()
            .selection_fingerprint()
            .contains("vram_reserve_mib=1280"));
    }

    #[test]
    fn external_manifest_validates_and_skips_artifact_checks() {
        let yaml = r#"
schema_version: 1
release_id: "0.2.0-external-test"
status: "dev"
inference:
  runtime: "external"
  host: "127.0.0.1"
  port: 8080
  upstream_url: "http://127.0.0.1:8080"
  model_alias: "external-model"
  rewrite_model_alias: "strata/qwen4-35b"
adapter:
  enabled: true
  path: "models/missing.gguf"
  sha256: "0000000000000000000000000000000000000000000000000000000000000000"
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
        let mut manifest = ReleaseManifest::from_yaml_str(yaml).unwrap();
        manifest.validate().unwrap();
        assert_eq!(manifest.inference.backend().unwrap(), InferenceBackend::External);
        assert_eq!(manifest.inference.effective_startup_timeout_secs(), 15);
        assert!(!manifest.inference.should_send_chat_template_kwargs());
        assert_eq!(manifest.inference.effective_upstream_url(None), "http://127.0.0.1:8080");
        assert_eq!(
            manifest.inference.effective_rewrite_model_alias(),
            Some("strata/qwen4-35b")
        );

        let temp = TempDir::new().unwrap();
        let report = manifest.verify_artifacts(temp.path(), false);
        assert!(report.ok);
        assert!(report.checks.is_empty());

        manifest.inference.upstream_url = Some("ftp://127.0.0.1:8080".to_owned());
        assert!(manifest.validate().is_err());

        manifest.inference.upstream_url =
            Some(["http://", "user", ":", "pass", "@127.0.0.1:8080"].concat());
        assert!(manifest.validate().is_err());

        // Reject query, fragment, trailing /v1, and non-digit port prefix like +80.
        for bad_url in [
            "http://127.0.0.1:8080?foo=bar",
            "http://127.0.0.1:8080#frag",
            "http://127.0.0.1:8080/v1",
            "http://127.0.0.1:8080/v1/",
            "http://127.0.0.1:+80",
            "http://[::1]:+8080",
        ] {
            manifest.inference.upstream_url = Some(bad_url.to_owned());
            assert!(
                manifest.validate().is_err(),
                "expected bad upstream_url {bad_url} to be rejected"
            );
        }

        // Non-loopback rejected by default; allowed only with allow_remote_upstream = true.
        manifest.inference.upstream_url = Some("https://llm.internal.example:8443".to_owned());
        assert!(manifest.validate().is_err());
        manifest.inference.allow_remote_upstream = true;
        assert!(manifest.validate().is_ok());
        assert_eq!(
            manifest.inference.effective_upstream_url(None),
            "https://llm.internal.example:8443"
        );
        manifest.inference.allow_remote_upstream = false;

        // Bare IPv6 host is bracketed in effective_upstream_url.
        manifest.inference.upstream_url = None;
        manifest.inference.host = "::1".to_owned();
        manifest.inference.port = 8089;
        assert!(manifest.validate().is_ok());
        assert_eq!(
            manifest.inference.effective_upstream_url(None),
            "http://[::1]:8089"
        );
        assert_eq!(
            manifest.inference.effective_upstream_url(Some(9090)),
            "http://[::1]:9090"
        );

        // Non-loopback host without allow_remote_upstream is rejected.
        manifest.inference.host = "192.168.1.50".to_owned();
        assert!(manifest.validate().is_err());
        manifest.inference.allow_remote_upstream = true;
        assert!(manifest.validate().is_ok());
        manifest.inference.allow_remote_upstream = false;

        manifest.inference.host = "127.0.0.1".to_owned();
        manifest.inference.upstream_url = None;
        manifest.inference.port = 0;
        assert!(manifest.validate().is_err());

        manifest.inference.runtime = "unknown-backend".to_owned();
        assert!(manifest.validate().is_err());
    }

    #[test]
    fn loads_and_validates_llama_fallback_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../agent-release.llama.yaml");
        let manifest =
            ReleaseManifest::load(&manifest_path).expect("agent-release.llama.yaml must parse");
        manifest
            .validate()
            .expect("agent-release.llama.yaml must validate");
        assert_eq!(
            manifest.inference.backend().unwrap(),
            InferenceBackend::LlamaServer
        );
        assert_eq!(manifest.inference.model_alias, "Qwen3.5-9B-Q5_K_M");
        assert_eq!(manifest.inference.ctx_size, DEFAULT_CTX_SIZE);
        assert_eq!(manifest.inference.parallel, 1);
        assert_eq!(manifest.inference.cache_reuse, 256);
        assert_eq!(manifest.inference.batch_size, 1024);
        assert_eq!(manifest.inference.ubatch_size, 512);
        assert!(manifest.inference.metrics);
        assert_eq!(manifest.inference.active_step_token_cap, 16_384);
        assert_eq!(manifest.inference.soft_compact_tokens, 8_192);
        assert_eq!(manifest.inference.hard_reset_tokens, 12_288);
        assert_eq!(manifest.inference.warn_free_vram_mib, DEFAULT_WARN_FREE_VRAM_MIB);
        assert_eq!(manifest.inference.min_free_vram_mib, 9000);
        assert!(manifest.roles.orchestrator.thinking_enabled);
        assert!(manifest.roles.orchestrator.is_loopback());
        assert!(!manifest.roles.worker.thinking_enabled);
        assert_eq!(manifest.roles.worker.temperature, 0.0);
        assert!(manifest.roles.worker.is_loopback());
        assert_eq!(manifest.skills.len(), 3);
    }
}
