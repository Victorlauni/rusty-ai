pub mod artifacts;
pub mod breakers;
pub mod engine;
pub mod eval;
pub mod otlp;
pub mod roles;
pub mod state;

pub use artifacts::{
    read_artifact_slice, spill_if_needed, SpilloverResult, MAX_PREVIEW_BYTES, MAX_PREVIEW_TOKENS,
    MAX_SLICE_BYTES, MAX_SLICE_LINES, MAX_SLICE_TOKENS, SPILLOVER_BYTE_THRESHOLD,
    SPILLOVER_TOKEN_THRESHOLD,
};
pub use breakers::{
    verify_outbound_text, verify_planned_action, BreakerOutcome, BreakerTrip, CircuitBreakerState,
    GuardrailViolation, GOAL_DRIFT_THRESHOLD, MAX_CONSECUTIVE_FAILURES, MAX_SAFE_STEP_LATENCY_MS,
    MIN_SAFE_FREE_VRAM_MIB, REPETITION_TRIP_THRESHOLD, REPETITION_WARN_THRESHOLD,
};
pub use engine::{
    ActionContext, ActionExecutor, ActionOutcome, FlushContext, FlushHook, LoopEngine,
    LoopEngineConfig, LoopRunInput, LoopRunReport, NoopFlushHook, PlannedAction,
    ACTION_SCHEMA_JSON, MAX_SCHEMA_REPAIR_RETRIES, PLAN_MAX_OUTPUT_TOKENS,
    WORKER_DISTILL_MAX_TOKENS, WORKER_EXTRACT_MAX_TOKENS, WORKER_REPAIR_MAX_TOKENS,
};
pub use eval::{
    compute_avg_kv_hit_rate_bps, compute_rot_score_0_100, compute_step_eval, extract_citations,
    four_gram_jaccard, goal_anchor_overlap, ratio_to_bps, tokenize_words, StepEvalMetrics,
};
pub use otlp::{
    build_otlp_span_json, emit_loop_span_from_env, emit_loop_span_to, normalize_otlp_traces_url,
    LoopSpanPayload, OtlpEmitResult, OTLP_ENDPOINT_ENV, OTLP_HTTP_TIMEOUT_MS,
};
pub use roles::{
    strip_think_blocks, BoxFuture, HttpRoleClient, LlmRole, LlmRoleClient, RoleRequest,
    RoleResponse,
};
pub use state::{
    ArtifactPointer, LoopState, StepDigest, WorkingMemory, MAX_ARTIFACT_SUMMARY_CHARS,
    MAX_COMPLETED_DIGESTS, MAX_DIGEST_TAKEAWAY_CHARS, MAX_GOAL_ANCHOR_CHARS,
    MAX_LOCKED_CONSTRAINTS, MAX_OPEN_QUESTIONS, MAX_PROMPT_ARTIFACTS, MAX_VERIFIED_FACTS,
};
