pub mod brake;
pub mod error;
pub mod identity;
pub mod launch;
pub mod process;
pub mod vram;

pub use brake::{
    compute_release_fingerprint, BrakeCheck, CrashBrakeState, FailureOutcome, BASE_BACKOFF_MS,
    CRASH_WINDOW_MS, JITTER_FRACTION, MAX_BACKOFF_MS, MAX_FAILURES_IN_WINDOW,
};
pub use error::SupervisorError;
pub use identity::{
    clear_runtime_metadata_if_owned, current_process_identity, is_identity_alive,
    parse_linux_proc_stat_and_btime, query_process_start_time, read_runtime_metadata,
    write_runtime_metadata, ControlRuntimeInfo, InferenceRuntimeInfo, ProcessIdentity,
    ProxyRuntimeInfo, RuntimeMetadata,
};
pub use launch::{
    build_health_url, build_llama_server_argv, build_strata_launch_argv,
    build_strata_status_argv, build_strata_stop_argv, effective_inference_api_key,
    effective_llama_api_key, effective_strata_api_key, probe_http_health, redact_argv_for_display,
    resolve_model_path, run_strata_launch_and_wait, run_strata_status, run_strata_stop,
    send_shutdown_request, strata_env_with_data_dir,
    wait_for_detached_http_health, wait_for_http_health, HealthProbeResult,
    DEFAULT_HEALTH_TIMEOUT_SECS, DEFAULT_STRATA_STOP_TIMEOUT_SECS, STRATA_API_KEY_ENV_VAR,
    STRATA_DATA_DIR_ENV_VAR,
};
pub use process::{
    spawn_detached_supervisor, spawn_managed_child, terminate_verified_process, ManagedChild,
    SpawnConfig, PROCESS_EXIT_GRACE_MS,
};
pub use vram::{
    classify_vram_status, estimate_gpu_footprint_mib, evaluate_context_vram_guardrails,
    evaluate_context_vram_guardrails_for_platform, evaluate_vram_gate, parse_nvidia_smi_csv,
    query_gpu_vram, ContextGuardrailOutcome, GpuVramInfo, VramGateOutcome, VramStatus,
    VramStatusSummary, TWELVE_GB_GPU_CEILING_MIB,
};
