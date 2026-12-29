use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SupervisorError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("release error: {0}")]
    Release(#[from] rusty_ai_core::release::ReleaseError),
    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),
    #[error(
        "VRAM gate refused launch: free VRAM {free_mib} MiB is below minimum {min_mib} MiB (pass --allow-tight-vram to override)"
    )]
    VramGateBlocked { free_mib: u64, min_mib: u64 },
    #[error("context/KV guardrail rejected launch: {detail}")]
    ContextGuardrailRejected { detail: String },
    #[error("crash-loop brake tripped after {failures} failures in 15m (pass --force or change release fingerprint to reset)")]
    CrashBrakeTripped { failures: usize },
    #[error("artifact verification failed: {detail}")]
    ArtifactVerificationFailed { detail: String },
    #[error("llama-server binary not found (set LLAMA_SERVER_BIN or place it under .tools/llama.cpp)")]
    BinaryNotFound,
    #[error("strata binary not found (set RUSTY_AI_STRATA_BIN or STRATA_BIN, or add strata to PATH)")]
    StrataBinaryNotFound,
    #[error("invalid strata configuration: {detail}")]
    InvalidStrataConfig { detail: String },
    #[error("model file not found: {0}")]
    ModelNotFound(PathBuf),
    #[error("failed to query GPU VRAM via nvidia-smi")]
    VramQueryFailed,
    #[error("failed to spawn process: {0}")]
    ProcessSpawn(String),
    #[error("process control error: {0}")]
    ProcessControl(String),
    #[error("managed child exited early with code {code:?} before becoming healthy")]
    ChildExitedEarly { code: Option<i32> },
    #[error("timed out waiting for health endpoint {url} after {timeout_secs}s")]
    HealthTimeout { url: String, timeout_secs: u64 },
    #[error("refusing to launch strata: health endpoint {url} is already serving 2xx (stop existing listener or choose another port)")]
    PortAlreadyHealthy { url: String },
    #[error("strata launch failed: {detail}")]
    StrataLaunchFailed { detail: String },
    #[error("rusty-ai runtime is already running (supervisor PID {pid}, runtime_id {runtime_id})")]
    AlreadyRunning { pid: u32, runtime_id: String },
}
