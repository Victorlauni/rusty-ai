use crate::error::ProactiveError;
use crate::loop_engine::artifacts::spill_if_needed;
use crate::loop_engine::breakers::{
    verify_outbound_text, verify_planned_action, BreakerTrip, CircuitBreakerState,
    GuardrailViolation,
};
use crate::loop_engine::eval::{
    compute_avg_kv_hit_rate_bps, compute_rot_score_0_100, compute_step_eval, extract_citations,
    StepEvalMetrics,
};
use crate::loop_engine::roles::{
    strip_think_blocks, BoxFuture, LlmRole, LlmRoleClient, RoleRequest,
};
use crate::loop_engine::state::{LoopState, StepDigest, WorkingMemory};
use crate::reflect::strip_json_code_fence;
use rusty_ai_core::budget::{
    enforce_step_budget, RecalledHit, StepBudget, StepBudgetInput, TokenEstimator,
};
use rusty_ai_core::identity::{assemble_split_prompt_with_schema, IdentityBundle, PromptMode};
use rusty_ai_core::release::DEFAULT_ACTIVE_STEP_TOKEN_CAP;
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_db::loops::{
    CheckpointLoopRunRequest, CreateLoopRunRequest, FinishLoopRunRequest, InsertLoopStepRequest,
    LoopMode, LoopStatus,
};
use rusty_ai_db::StateDb;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::PathBuf;
use uuid::Uuid;

pub const MAX_SCHEMA_REPAIR_RETRIES: u32 = 2;
pub const PLAN_MAX_OUTPUT_TOKENS: u32 = 768;
pub const WORKER_REPAIR_MAX_TOKENS: u32 = 512;
pub const WORKER_EXTRACT_MAX_TOKENS: u32 = 300;
pub const WORKER_DISTILL_MAX_TOKENS: u32 = 512;

pub const ACTION_SCHEMA_JSON: &str = r#"{"type":"object","required":["action"],"properties":{"action":{"type":"string"},"target":{"type":["string","null"]},"payload":{"type":["string","null"]},"rationale":{"type":"string"},"expected_signal":{"type":["string","null"]}}}"#;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedAction {
    pub action: String,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub payload: Option<String>,
    #[serde(default)]
    pub rationale: String,
    #[serde(default)]
    pub expected_signal: Option<String>,
}

impl PlannedAction {
    pub fn validate(&self) -> Result<(), String> {
        if self.action.trim().is_empty() {
            return Err("action field must not be empty".to_owned());
        }
        Ok(())
    }

    pub fn is_finish(&self) -> bool {
        matches!(
            self.action.trim().to_ascii_lowercase().as_str(),
            "finish" | "done" | "reply"
        )
    }

    pub fn is_ask_human(&self) -> bool {
        self.action.trim().eq_ignore_ascii_case("ask_human")
    }
}

#[derive(Debug, Clone)]
pub struct ActionContext {
    pub run_id: String,
    pub step_index: u32,
    pub artifacts_root: PathBuf,
}

#[derive(Debug, Clone)]
pub struct ActionOutcome {
    pub ok: bool,
    pub kind: String,
    pub raw_output: String,
    pub summary_hint: Option<String>,
}

pub trait ActionExecutor: Send + Sync {
    fn execute<'a>(
        &'a self,
        action: &'a PlannedAction,
        ctx: &'a ActionContext,
    ) -> BoxFuture<'a, Result<ActionOutcome, ProactiveError>>;
}

#[derive(Debug, Clone)]
pub struct FlushContext {
    pub run_id: String,
    pub step_index: u32,
    pub reason: String,
    pub working_facts: Vec<String>,
    pub locked_constraints: Vec<String>,
    pub pending_raw_note: String,
}

/// Hermes-style Flush-Before-Compact / Flush-Before-Exit hook.
///
/// Called before Step 5 retires raw evidence or before a run exits terminally,
/// allowing callers to persist durable user facts/preferences to memory.
pub trait FlushHook: Send + Sync {
    fn flush<'a>(&'a self, ctx: &'a FlushContext) -> BoxFuture<'a, Result<(), ProactiveError>>;
}

#[derive(Debug, Default)]
pub struct NoopFlushHook;

impl FlushHook for NoopFlushHook {
    fn flush<'a>(&'a self, _ctx: &'a FlushContext) -> BoxFuture<'a, Result<(), ProactiveError>> {
        Box::pin(async { Ok(()) })
    }
}

#[derive(Debug, Clone)]
pub struct LoopEngineConfig {
    pub mode: LoopMode,
    pub prompt_mode: PromptMode,
    pub max_steps: u32,
    pub active_step_token_cap: u32,
    pub soft_compact_tokens: usize,
    pub hard_reset_tokens: usize,
    pub artifacts_root: PathBuf,
    pub use_worker_extraction: bool,
    pub use_worker_distiller: bool,
}

impl LoopEngineConfig {
    pub fn new(mode: LoopMode, prompt_mode: PromptMode, artifacts_root: PathBuf) -> Self {
        Self {
            mode,
            prompt_mode,
            max_steps: 6,
            active_step_token_cap: DEFAULT_ACTIVE_STEP_TOKEN_CAP,
            soft_compact_tokens: 8_192,
            hard_reset_tokens: 12_288,
            artifacts_root,
            use_worker_extraction: false,
            use_worker_distiller: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoopRunInput {
    pub run_id: Option<String>,
    pub session_id: Option<String>,
    pub goal: String,
    pub locked_constraints: Vec<String>,
    pub recalled_memories: Vec<RecalledHit>,
}

#[derive(Debug, Clone)]
pub struct LoopRunReport {
    pub run_id: String,
    pub status: LoopStatus,
    pub steps_executed: u32,
    pub total_retries: u32,
    pub total_spillovers: u32,
    pub rot_score: i64,
    pub avg_kv_hit_rate_bps: Option<i64>,
    pub halt_reason: Option<String>,
    pub final_message: Option<String>,
    pub state: LoopState,
}

fn parse_planned_action(raw: &str) -> Result<PlannedAction, String> {
    let cleaned = strip_think_blocks(raw);
    let stripped = strip_json_code_fence(&cleaned);
    let parsed: PlannedAction = serde_json::from_str(stripped).map_err(|e| e.to_string())?;
    parsed.validate()?;
    Ok(parsed)
}

fn fallback_extractive_takeaway(text: &str) -> String {
    let first = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("(no output)");
    first.chars().take(220).collect()
}

fn collect_known_citations(state: &LoopState, recalled: &[RecalledHit]) -> HashSet<String> {
    let mut known = HashSet::new();
    for a in &state.working.artifacts {
        known.insert(a.artifact_id.clone());
        known.insert(format!("art:{}", a.artifact_id));
    }
    for hit in recalled {
        for c in extract_citations(&hit.content) {
            known.insert(c);
        }
    }
    known
}

pub struct LoopEngine<'a> {
    pub db: &'a mut StateDb,
    pub identity: &'a IdentityBundle,
    pub llm: &'a dyn LlmRoleClient,
    pub executor: &'a dyn ActionExecutor,
    pub flush_hook: &'a dyn FlushHook,
    pub estimator: TokenEstimator,
    pub config: LoopEngineConfig,
}

impl<'a> LoopEngine<'a> {
    pub fn new(
        db: &'a mut StateDb,
        identity: &'a IdentityBundle,
        llm: &'a dyn LlmRoleClient,
        executor: &'a dyn ActionExecutor,
        flush_hook: &'a dyn FlushHook,
        estimator: TokenEstimator,
        config: LoopEngineConfig,
    ) -> Self {
        Self {
            db,
            identity,
            llm,
            executor,
            flush_hook,
            estimator,
            config,
        }
    }

    pub async fn run(&mut self, input: LoopRunInput) -> Result<LoopRunReport, ProactiveError> {
        // Step 0: Precheck & create initial persisted LoopState.
        let split = assemble_split_prompt_with_schema(
            self.identity,
            self.config.prompt_mode,
            &[],
            Some(ACTION_SCHEMA_JSON),
        );
        let run_id = input
            .run_id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("run-{}", Uuid::new_v4()));

        let mut working = WorkingMemory::new(&input.goal);
        for c in &input.locked_constraints {
            working.add_locked_constraint(c);
        }
        let wm_json = working.to_json()?;

        let db_run = self.db.create_loop_run(CreateLoopRunRequest {
            run_id: run_id.clone(),
            session_id: input.session_id,
            mode: self.config.mode,
            status: Some(LoopStatus::Running),
            max_steps: self.config.max_steps.max(1) as i64,
            active_step_token_cap: self.config.active_step_token_cap.max(1) as i64,
            static_prefix_sha256: split.static_prefix_sha256.clone(),
            working_memory_json: wm_json,
            created_at_ms: None,
        })?;

        let state = LoopState::from_db_run(&db_run)?;
        let breakers = CircuitBreakerState::new();
        self.drive(state, breakers, input.recalled_memories, Vec::new(), 0)
            .await
    }

    pub async fn resume(
        &mut self,
        run_id: &str,
        recalled_memories: Vec<RecalledHit>,
    ) -> Result<LoopRunReport, ProactiveError> {
        let db_run = self.db.get_loop_run(run_id)?;
        let state = LoopState::from_db_run(&db_run)?;
        if matches!(
            state.status,
            LoopStatus::Completed
                | LoopStatus::SkippedPrecheck
                | LoopStatus::HaltedBudget
                | LoopStatus::HaltedBreaker
                | LoopStatus::Failed
        ) {
            return Ok(LoopRunReport {
                run_id: state.run_id.clone(),
                status: state.status,
                steps_executed: 0,
                total_retries: state.total_retries,
                total_spillovers: state.total_spillovers,
                rot_score: db_run.rot_score.unwrap_or(0),
                avg_kv_hit_rate_bps: db_run.avg_kv_hit_rate_bps,
                halt_reason: db_run.halt_reason,
                final_message: None,
                state,
            });
        }

        let prior_steps = self.db.list_loop_steps(run_id, None)?;
        let action_history: Vec<String> = state
            .working
            .completed_digests
            .iter()
            .map(|d| d.action_sig.clone())
            .collect();
        let breakers = CircuitBreakerState::from_action_history(action_history);
        let prior_evals: Vec<StepEvalMetrics> = prior_steps
            .into_iter()
            .filter(|s| s.stage == "observe")
            .map(|s| StepEvalMetrics {
                prompt_tokens: s.prompt_tokens,
                completion_tokens: s.completion_tokens,
                cached_tokens: s.cached_tokens,
                kv_hit_rate_bps: s.kv_hit_rate_bps,
                prefix_stable: s.prefix_stable,
                context_fill_bps: s.context_fill_bps,
                ttft_ms: s.ttft_ms,
                total_ms: s.total_ms,
                free_vram_mib: s.free_vram_mib,
                spillover_count: s.spillover_count,
                truncated_bytes: s.truncated_bytes,
                repetition_bps: s.repetition_bps,
                goal_retention_bps: s.goal_retention_bps,
                grounding_ok: s.grounding_ok,
            })
            .collect();

        self.drive(state, breakers, recalled_memories, prior_evals, 0)
            .await
    }

    async fn drive(
        &mut self,
        mut state: LoopState,
        mut breakers: CircuitBreakerState,
        recalled_memories: Vec<RecalledHit>,
        mut evals: Vec<StepEvalMetrics>,
        mut steps_executed: u32,
    ) -> Result<LoopRunReport, ProactiveError> {
        let mut pending_warning: Option<String> = None;

        loop {
            if state.step_index >= state.max_steps {
                return self
                    .finish_run(
                        &mut state,
                        LoopStatus::HaltedBudget,
                        Some("max_steps_reached".to_owned()),
                        None,
                        &evals,
                        steps_executed,
                        false,
                        "max_steps_exit",
                    )
                    .await;
            }

            let current_step = state.step_index;

            // Step 1: State & Recall Snapshot (byte-identical StaticPrefix + bounded DynamicSuffix).
            let split = assemble_split_prompt_with_schema(
                self.identity,
                self.config.prompt_mode,
                &[],
                Some(ACTION_SCHEMA_JSON),
            );
            let prefix_stable = split.static_prefix_sha256 == state.static_prefix_sha256;

            let mut active_task = format!(
                "Step {}/{}: choose exactly ONE next action as strict JSON matching the schema.",
                current_step + 1,
                state.max_steps
            );
            if let Some(warn) = pending_warning.take() {
                active_task.push_str(&format!("\nNOTE: {warn}"));
            }

            let budget = StepBudget {
                active_step_cap: state.active_step_token_cap as usize,
                max_tokens: PLAN_MAX_OUTPUT_TOKENS as usize,
                template_margin: 512,
                soft_compact_tokens: self.config.soft_compact_tokens,
                hard_reset_tokens: self.config.hard_reset_tokens,
            };
            let budget_input = StepBudgetInput {
                static_prefix: split.static_system_prefix.clone(),
                state_header: state.working.render_snapshot(state.version),
                completed_digests: state.working.render_digest_lines(),
                recall_hits: recalled_memories.clone(),
                raw_turns: Vec::new(),
                active_task,
            };
            let enforced = match enforce_step_budget(&budget_input, &budget, &self.estimator) {
                Ok(p) => p,
                Err(err) => {
                    return self
                        .finish_run(
                            &mut state,
                            LoopStatus::HaltedBudget,
                            Some(format!("budget_exceeded: {err}")),
                            None,
                            &evals,
                            steps_executed,
                            false,
                            "budget_exceeded",
                        )
                        .await;
                }
            };

            // Step 2: Orchestrator Plan / Single-Action Select (max 2 tiny Worker JSON repair retries).
            let plan_req = RoleRequest {
                system_prompt: enforced.static_prefix.clone(),
                user_prompt: enforced.dynamic_context.clone(),
                max_tokens: PLAN_MAX_OUTPUT_TOKENS,
                temperature: None,
                thinking_enabled: None,
                loop_run_id: state.run_id.clone(),
                step_index: current_step,
            };
            let plan_resp = self.llm.invoke(LlmRole::Orchestrator, &plan_req).await?;
            let stripped_plan_text = strip_think_blocks(&plan_resp.content);

            let planned_action = match parse_planned_action(&stripped_plan_text) {
                Ok(act) => act,
                Err(first_err) => {
                    let mut last_raw = stripped_plan_text.clone();
                    let mut last_err = first_err;
                    let mut repaired: Option<PlannedAction> = None;

                    for _attempt in 0..MAX_SCHEMA_REPAIR_RETRIES {
                        state.total_retries += 1;
                        // Disposable Worker repair subcall: ZERO main-thread history!
                        let repair_req = RoleRequest {
                            system_prompt: "You are a strict JSON repair worker. Return ONLY a valid JSON object matching the schema. No prose, no markdown fences.".to_owned(),
                            user_prompt: format!(
                                "Schema: {ACTION_SCHEMA_JSON}\nError: {last_err}\nInvalid output:\n{}",
                                last_raw.chars().take(600).collect::<String>()
                            ),
                            max_tokens: WORKER_REPAIR_MAX_TOKENS,
                            temperature: Some(0.0),
                            thinking_enabled: Some(false),
                            loop_run_id: state.run_id.clone(),
                            step_index: current_step,
                        };
                        let r = self.llm.invoke(LlmRole::Worker, &repair_req).await?;
                        last_raw = strip_think_blocks(&r.content);
                        match parse_planned_action(&last_raw) {
                            Ok(act) => {
                                repaired = Some(act);
                                break;
                            }
                            Err(e) => {
                                last_err = e;
                            }
                        }
                    }

                    match repaired {
                        Some(act) => act,
                        None => {
                            let step_eval = compute_step_eval(
                                plan_resp.prompt_tokens,
                                plan_resp.completion_tokens,
                                plan_resp.cached_tokens,
                                state.active_step_token_cap,
                                prefix_stable,
                                plan_resp.ttft_ms,
                                plan_resp.total_ms,
                                plan_resp.free_vram_mib,
                                0,
                                0,
                                0.0,
                                0.0,
                                true,
                            );
                            self.persist_observe_step(
                                &state.run_id,
                                current_step,
                                None,
                                "schema_error",
                                &step_eval,
                                Some("schema repair exhausted"),
                            )?;
                            evals.push(step_eval);
                            return self
                                .finish_run(
                                    &mut state,
                                    LoopStatus::HaltedBreaker,
                                    Some(format!("schema_repair_exhausted: {last_err}")),
                                    None,
                                    &evals,
                                    steps_executed + 1,
                                    true,
                                    "schema_repair_exhausted",
                                )
                                .await;
                        }
                    }
                }
            };

            // Step 4 (pre-execution guardrail): protected SOUL.md/VALUES.md write immunity & secret scan
            // BEFORE ActionExecutor ever touches disk!
            if let Err(violation) = verify_planned_action(
                &planned_action.action,
                planned_action.target.as_deref(),
                planned_action.payload.as_deref(),
            ) {
                let reason = match violation {
                    GuardrailViolation::ProtectedIdentityWrite { path } => {
                        format!("halted_guardrail: protected_identity_write ({path})")
                    }
                    GuardrailViolation::SecretLeak { rule_id } => {
                        format!("halted_guardrail: secret_detected ({rule_id})")
                    }
                    GuardrailViolation::UngroundedCitations { unknown_ids } => {
                        format!(
                            "halted_guardrail: ungrounded_citations ({})",
                            unknown_ids.join(",")
                        )
                    }
                };
                let step_eval = compute_step_eval(
                    plan_resp.prompt_tokens,
                    plan_resp.completion_tokens,
                    plan_resp.cached_tokens,
                    state.active_step_token_cap,
                    prefix_stable,
                    plan_resp.ttft_ms,
                    plan_resp.total_ms,
                    plan_resp.free_vram_mib,
                    0,
                    0,
                    0.0,
                    1.0,
                    false,
                );
                self.persist_observe_step(
                    &state.run_id,
                    current_step,
                    Some(&planned_action.action),
                    "blocked",
                    &step_eval,
                    Some(&reason),
                )?;
                evals.push(step_eval);
                return self
                    .finish_run(
                        &mut state,
                        LoopStatus::HaltedBreaker,
                        Some(reason),
                        None,
                        &evals,
                        steps_executed + 1,
                        true,
                        "halted_guardrail",
                    )
                    .await;
            }

            let action_sig = CircuitBreakerState::normalize_action_sig(
                &planned_action.action,
                planned_action.target.as_deref(),
            );

            // Handle terminal actions (`finish` / `reply` / `ask_human`).
            if planned_action.is_finish() || planned_action.is_ask_human() {
                let final_text = planned_action
                    .payload
                    .as_deref()
                    .or(planned_action.target.as_deref())
                    .unwrap_or(&planned_action.rationale);
                let known = collect_known_citations(&state, &recalled_memories);
                if let Err(violation) = verify_outbound_text(final_text, true, &known) {
                    let (reason, grounding_ok) = match violation {
                        GuardrailViolation::SecretLeak { rule_id } => (
                            format!("halted_guardrail: secret_detected ({rule_id})"),
                            true,
                        ),
                        GuardrailViolation::ProtectedIdentityWrite { path } => (
                            format!("halted_guardrail: protected_identity_write ({path})"),
                            true,
                        ),
                        GuardrailViolation::UngroundedCitations { unknown_ids } => (
                            format!(
                                "halted_guardrail: ungrounded_citations ({})",
                                unknown_ids.join(",")
                            ),
                            false,
                        ),
                    };
                    let step_eval = compute_step_eval(
                        plan_resp.prompt_tokens,
                        plan_resp.completion_tokens,
                        plan_resp.cached_tokens,
                        state.active_step_token_cap,
                        prefix_stable,
                        plan_resp.ttft_ms,
                        plan_resp.total_ms,
                        plan_resp.free_vram_mib,
                        0,
                        0,
                        0.0,
                        1.0,
                        grounding_ok,
                    );
                    self.persist_observe_step(
                        &state.run_id,
                        current_step,
                        Some(&action_sig),
                        "blocked",
                        &step_eval,
                        Some(&reason),
                    )?;
                    evals.push(step_eval);
                    return self
                        .finish_run(
                            &mut state,
                            LoopStatus::HaltedBreaker,
                            Some(reason),
                            None,
                            &evals,
                            steps_executed + 1,
                            true,
                            "halted_guardrail",
                        )
                        .await;
                }

                let step_eval = compute_step_eval(
                    plan_resp.prompt_tokens,
                    plan_resp.completion_tokens,
                    plan_resp.cached_tokens,
                    state.active_step_token_cap,
                    prefix_stable,
                    plan_resp.ttft_ms,
                    plan_resp.total_ms,
                    plan_resp.free_vram_mib,
                    0,
                    0,
                    0.0,
                    1.0,
                    true,
                );
                self.persist_observe_step(
                    &state.run_id,
                    current_step,
                    Some(&action_sig),
                    "ok",
                    &step_eval,
                    Some(&fallback_extractive_takeaway(final_text)),
                )?;
                evals.push(step_eval);
                state.step_index = current_step + 1;
                steps_executed += 1;
                let final_status = if planned_action.is_ask_human() {
                    LoopStatus::PausedHitl
                } else {
                    LoopStatus::Completed
                };
                return self
                    .finish_run(
                        &mut state,
                        final_status,
                        None,
                        Some(final_text.to_owned()),
                        &evals,
                        steps_executed,
                        false,
                        "terminal_action",
                    )
                    .await;
            }

            // Step 4 (action-level breakers: duplicate_action & oscillation_ab).
            let act_breaker = breakers.check_action(&action_sig);
            if let Some(trip) = act_breaker.trip {
                let reason = format!("breaker_{}: {}", trip.reason_code(), action_sig);
                let step_eval = compute_step_eval(
                    plan_resp.prompt_tokens,
                    plan_resp.completion_tokens,
                    plan_resp.cached_tokens,
                    state.active_step_token_cap,
                    prefix_stable,
                    plan_resp.ttft_ms,
                    plan_resp.total_ms,
                    plan_resp.free_vram_mib,
                    0,
                    0,
                    0.0,
                    1.0,
                    true,
                );
                self.persist_observe_step(
                    &state.run_id,
                    current_step,
                    Some(&action_sig),
                    "breaker",
                    &step_eval,
                    Some(&reason),
                )?;
                evals.push(step_eval);
                return self
                    .finish_run(
                        &mut state,
                        LoopStatus::HaltedBreaker,
                        Some(reason),
                        None,
                        &evals,
                        steps_executed + 1,
                        true,
                        trip.reason_code(),
                    )
                    .await;
            }
            if let Some(w) = act_breaker.warnings.first() {
                pending_warning = Some(w.clone());
            }

            // Step 3: Bounded execution + secret-redacted artifact spillover.
            let exec_ctx = ActionContext {
                run_id: state.run_id.clone(),
                step_index: current_step,
                artifacts_root: self.config.artifacts_root.clone(),
            };
            let exec_outcome = self.executor.execute(&planned_action, &exec_ctx).await?;
            let spill = spill_if_needed(
                self.db,
                &self.config.artifacts_root,
                &state.run_id,
                current_step,
                &exec_outcome.kind,
                &exec_outcome.raw_output,
            )?;

            let mut artifact_ids = Vec::new();
            let mut spillover_count = 0usize;
            if let Some(ptr) = spill.pointer.clone() {
                spillover_count = 1;
                state.total_spillovers += 1;
                artifact_ids.push(ptr.artifact_id.clone());
                state.working.push_artifact(ptr);
            }

            // Optional stateless Worker extraction subcall (disposable context, zero main-thread history).
            let mut summary_text = exec_outcome
                .summary_hint
                .as_deref()
                .map(|hint| redact_secret_like(hint).redacted_text)
                .unwrap_or_else(|| spill.prompt_text.clone());
            if self.config.use_worker_extraction && spill.spilled {
                let extract_req = RoleRequest {
                    system_prompt:
                        "Extract key grounded facts in <=3 short lines. Do not fabricate anything."
                            .to_owned(),
                    user_prompt: spill.prompt_text.clone(),
                    max_tokens: WORKER_EXTRACT_MAX_TOKENS,
                    temperature: Some(0.0),
                    thinking_enabled: Some(false),
                    loop_run_id: state.run_id.clone(),
                    step_index: current_step,
                };
                if let Ok(ext) = self.llm.invoke(LlmRole::Worker, &extract_req).await {
                    let clean = strip_think_blocks(&ext.content);
                    if !clean.is_empty() {
                        summary_text = clean;
                    }
                }
            }

            // Commit Step 3 exec checkpoint immediately so a crash after Step 3 resumes at step + 1
            // without re-executing already committed actions.
            let initial_takeaway = fallback_extractive_takeaway(&summary_text);
            state.working.push_digest(StepDigest {
                step_index: current_step,
                action_sig: action_sig.clone(),
                outcome: if exec_outcome.ok {
                    "ok".to_owned()
                } else {
                    "error".to_owned()
                },
                takeaway: initial_takeaway.clone(),
                artifact_ids: artifact_ids.clone(),
            });
            state.step_index = current_step + 1;
            steps_executed += 1;

            self.db.insert_loop_step(InsertLoopStepRequest {
                run_id: state.run_id.clone(),
                step_index: current_step as i64,
                stage: "exec".to_owned(),
                action_sig: Some(action_sig.clone()),
                outcome: if exec_outcome.ok {
                    "ok".to_owned()
                } else {
                    "error".to_owned()
                },
                trace_id: None,
                prompt_tokens: None,
                completion_tokens: None,
                cached_tokens: None,
                kv_hit_rate_bps: None,
                prefix_stable,
                context_fill_bps: None,
                ttft_ms: None,
                total_ms: None,
                free_vram_mib: plan_resp.free_vram_mib,
                spillover_count: spillover_count as i64,
                truncated_bytes: spill.truncated_bytes as i64,
                repetition_bps: None,
                goal_retention_bps: None,
                grounding_ok: true,
                digest_text: Some(initial_takeaway.clone()),
                created_at_ms: None,
            })?;
            let ckpt_run = self.db.checkpoint_loop_run(CheckpointLoopRunRequest {
                run_id: state.run_id.clone(),
                expected_version: state.version as i64,
                status: Some(LoopStatus::Running),
                step_index: state.step_index as i64,
                static_prefix_sha256: Some(state.static_prefix_sha256.clone()),
                working_memory_json: state.working.to_json()?,
                total_spillovers: state.total_spillovers as i64,
                total_retries: state.total_retries as i64,
                halt_reason: None,
                hitl_item_id: None,
                updated_at_ms: None,
            })?;
            state.version = ckpt_run.version as u32;

            // Step 5: Hermes Flush-Before-Compact hook before retiring raw text or compacting.
            let flush_ctx = FlushContext {
                run_id: state.run_id.clone(),
                step_index: current_step,
                reason: if spill.spilled {
                    "before_spillover_compact".to_owned()
                } else {
                    "step_commit".to_owned()
                },
                working_facts: state.working.verified_facts.clone(),
                locked_constraints: state.working.locked_constraints.clone(),
                pending_raw_note: summary_text.clone(),
            };
            self.flush_hook.flush(&flush_ctx).await?;

            // Optional Worker distiller with deterministic extractive fallback.
            let mut distilled_fact = initial_takeaway.clone();
            if self.config.use_worker_distiller && spill.spilled {
                let distill_req = RoleRequest {
                    system_prompt: "Return one concise grounded fact (<=200 chars).".to_owned(),
                    user_prompt: summary_text.clone(),
                    max_tokens: WORKER_DISTILL_MAX_TOKENS,
                    temperature: Some(0.0),
                    thinking_enabled: Some(false),
                    loop_run_id: state.run_id.clone(),
                    step_index: current_step,
                };
                if let Ok(d_resp) = self.llm.invoke(LlmRole::Worker, &distill_req).await {
                    let clean = strip_think_blocks(&d_resp.content);
                    if !clean.is_empty() {
                        distilled_fact = fallback_extractive_takeaway(&clean);
                    }
                }
            }
            let fact_entry = if let Some(first_art) = artifact_ids.first() {
                format!("{distilled_fact} [{first_art}]")
            } else {
                distilled_fact
            };
            let made_progress = exec_outcome.ok && state.working.add_verified_fact(&fact_entry);

            // Step 4 (post-execution breakers: repetition, stagnation, goal drift, failures, VRAM/latency).
            let post_breaker = breakers.evaluate_step(
                &state.working.goal_anchor,
                &planned_action.rationale,
                &summary_text,
                made_progress,
                !exec_outcome.ok,
                plan_resp.free_vram_mib,
                plan_resp.total_ms,
            );
            if post_breaker.shrink_active_cap {
                state.active_step_token_cap =
                    ((state.active_step_token_cap as f64) * 0.75).round() as u32;
                state.active_step_token_cap = state.active_step_token_cap.max(2_048);
            }
            if let Some(w) = post_breaker.warnings.first() {
                pending_warning = Some(w.clone());
            }

            // Step 6: Zero-LLM rot probes written to loop_steps.
            let step_eval = compute_step_eval(
                plan_resp.prompt_tokens,
                plan_resp.completion_tokens,
                plan_resp.cached_tokens,
                state.active_step_token_cap,
                prefix_stable,
                plan_resp.ttft_ms,
                plan_resp.total_ms,
                plan_resp.free_vram_mib,
                spillover_count,
                spill.truncated_bytes,
                post_breaker.max_repetition_jaccard,
                post_breaker.goal_overlap,
                true,
            );
            self.persist_observe_step(
                &state.run_id,
                current_step,
                Some(&action_sig),
                if post_breaker.trip.is_some() {
                    "breaker"
                } else if exec_outcome.ok {
                    "ok"
                } else {
                    "error"
                },
                &step_eval,
                Some(&initial_takeaway),
            )?;
            evals.push(step_eval);

            // Step 7: Persist updated WorkingMemory / handle breaker trip.
            if let Some(trip) = post_breaker.trip {
                let status = if matches!(trip, BreakerTrip::VramOrLatencyPause { .. }) {
                    LoopStatus::PausedHitl
                } else {
                    LoopStatus::HaltedBreaker
                };
                return self
                    .finish_run(
                        &mut state,
                        status,
                        Some(format!("breaker_{}", trip.reason_code())),
                        None,
                        &evals,
                        steps_executed,
                        true,
                        trip.reason_code(),
                    )
                    .await;
            }

            let post_ckpt = self.db.checkpoint_loop_run(CheckpointLoopRunRequest {
                run_id: state.run_id.clone(),
                expected_version: state.version as i64,
                status: Some(LoopStatus::Running),
                step_index: state.step_index as i64,
                static_prefix_sha256: Some(state.static_prefix_sha256.clone()),
                working_memory_json: state.working.to_json()?,
                total_spillovers: state.total_spillovers as i64,
                total_retries: state.total_retries as i64,
                halt_reason: None,
                hitl_item_id: None,
                updated_at_ms: None,
            })?;
            state.version = post_ckpt.version as u32;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn persist_observe_step(
        &mut self,
        run_id: &str,
        step_index: u32,
        action_sig: Option<&str>,
        outcome: &str,
        eval: &StepEvalMetrics,
        digest_text: Option<&str>,
    ) -> Result<(), ProactiveError> {
        self.db.insert_loop_step(InsertLoopStepRequest {
            run_id: run_id.to_owned(),
            step_index: step_index as i64,
            stage: "observe".to_owned(),
            action_sig: action_sig.map(str::to_owned),
            outcome: outcome.to_owned(),
            trace_id: None,
            prompt_tokens: eval.prompt_tokens,
            completion_tokens: eval.completion_tokens,
            cached_tokens: eval.cached_tokens,
            kv_hit_rate_bps: eval.kv_hit_rate_bps,
            prefix_stable: eval.prefix_stable,
            context_fill_bps: eval.context_fill_bps,
            ttft_ms: eval.ttft_ms,
            total_ms: eval.total_ms,
            free_vram_mib: eval.free_vram_mib,
            spillover_count: eval.spillover_count,
            truncated_bytes: eval.truncated_bytes,
            repetition_bps: eval.repetition_bps,
            goal_retention_bps: eval.goal_retention_bps,
            grounding_ok: eval.grounding_ok,
            digest_text: digest_text.map(str::to_owned),
            created_at_ms: None,
        })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn finish_run(
        &mut self,
        state: &mut LoopState,
        status: LoopStatus,
        halt_reason: Option<String>,
        final_message: Option<String>,
        evals: &[StepEvalMetrics],
        steps_executed: u32,
        halted_by_breaker: bool,
        flush_reason: &str,
    ) -> Result<LoopRunReport, ProactiveError> {
        let _ = self
            .flush_hook
            .flush(&FlushContext {
                run_id: state.run_id.clone(),
                step_index: state.step_index,
                reason: flush_reason.to_owned(),
                working_facts: state.working.verified_facts.clone(),
                locked_constraints: state.working.locked_constraints.clone(),
                pending_raw_note: final_message.clone().unwrap_or_default(),
            })
            .await;

        let rot_score = compute_rot_score_0_100(evals, halted_by_breaker, state.total_retries);
        let avg_kv_hit_rate_bps = compute_avg_kv_hit_rate_bps(evals);

        let finished = self.db.finish_loop_run(FinishLoopRunRequest {
            run_id: state.run_id.clone(),
            status,
            expected_version: Some(state.version as i64),
            rot_score: Some(rot_score),
            avg_kv_hit_rate_bps,
            halt_reason: halt_reason.clone(),
            hitl_item_id: None,
            finished_at_ms: None,
        })?;
        state.version = finished.version as u32;
        state.status = finished.status;

        // Opt-in best-effort OTLP/HTTP JSON span emission (no-op when RUSTY_AI_OTLP_ENDPOINT is unset).
        let start_ns = finished.created_at_ms.max(0) as u64 * 1_000_000;
        let end_ns = finished
            .finished_at_ms
            .map(|ms| ms.max(0) as u64 * 1_000_000)
            .unwrap_or_else(crate::loop_engine::otlp::now_unix_nano);
        let _ = crate::loop_engine::otlp::emit_loop_span_from_env(
            &crate::loop_engine::otlp::LoopSpanPayload {
                run_id: state.run_id.clone(),
                mode: finished.mode,
                status: finished.status,
                rot_score,
                avg_kv_hit_rate_bps,
                total_retries: state.total_retries,
                total_spillovers: state.total_spillovers,
                steps_executed,
                halt_reason: halt_reason.clone(),
                start_time_unix_nano: start_ns,
                end_time_unix_nano: end_ns,
            },
        )
        .await;

        Ok(LoopRunReport {
            run_id: state.run_id.clone(),
            status: finished.status,
            steps_executed,
            total_retries: state.total_retries,
            total_spillovers: state.total_spillovers,
            rot_score,
            avg_kv_hit_rate_bps,
            halt_reason,
            final_message,
            state: state.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loop_engine::roles::RoleResponse;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use tempfile::TempDir;

    struct ScriptedLlm {
        responses: Mutex<VecDeque<(LlmRole, String)>>,
        calls: Arc<Mutex<Vec<(LlmRole, RoleRequest)>>>,
    }

    impl ScriptedLlm {
        fn new(items: Vec<(LlmRole, &str)>) -> Self {
            Self {
                responses: Mutex::new(items.into_iter().map(|(r, s)| (r, s.to_owned())).collect()),
                calls: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl LlmRoleClient for ScriptedLlm {
        fn invoke<'a>(
            &'a self,
            role: LlmRole,
            req: &'a RoleRequest,
        ) -> BoxFuture<'a, Result<RoleResponse, ProactiveError>> {
            let mut calls = self.calls.lock().unwrap();
            calls.push((role, req.clone()));
            let next = self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .map(|(_, content)| content)
                .unwrap_or_else(|| r#"{"action":"finish","rationale":"done"}"#.to_owned());
            Box::pin(async move {
                Ok(RoleResponse {
                    content: next,
                    reasoning_content: Some("secret chain of thought".to_owned()),
                    prompt_tokens: Some(1_000),
                    completion_tokens: Some(80),
                    cached_tokens: Some(800),
                    ttft_ms: Some(90),
                    total_ms: Some(300),
                    free_vram_mib: Some(9_200),
                })
            })
        }
    }

    struct MockExecutor {
        executed: Arc<Mutex<Vec<String>>>,
        output: String,
    }

    impl ActionExecutor for MockExecutor {
        fn execute<'a>(
            &'a self,
            action: &'a PlannedAction,
            _ctx: &'a ActionContext,
        ) -> BoxFuture<'a, Result<ActionOutcome, ProactiveError>> {
            self.executed.lock().unwrap().push(format!(
                "{}:{}",
                action.action,
                action.target.as_deref().unwrap_or("")
            ));
            let out = self.output.clone();
            Box::pin(async move {
                Ok(ActionOutcome {
                    ok: true,
                    kind: "web_fetch".to_owned(),
                    raw_output: out,
                    summary_hint: None,
                })
            })
        }
    }

    struct RecordingFlushHook {
        events: Arc<Mutex<Vec<String>>>,
        fail_once_step: Mutex<Option<u32>>,
    }

    impl FlushHook for RecordingFlushHook {
        fn flush<'a>(&'a self, ctx: &'a FlushContext) -> BoxFuture<'a, Result<(), ProactiveError>> {
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:{}", ctx.step_index, ctx.reason));
            let should_fail = {
                let mut f = self.fail_once_step.lock().unwrap();
                if *f == Some(ctx.step_index) {
                    *f = None;
                    true
                } else {
                    false
                }
            };
            if should_fail {
                Box::pin(async { Err(ProactiveError::Execution("simulated crash".to_owned())) })
            } else {
                Box::pin(async { Ok(()) })
            }
        }
    }

    fn test_identity(tmp: &TempDir) -> IdentityBundle {
        std::fs::write(tmp.path().join("SOUL.md"), "# SOUL\nSharp local Rusty.\n").unwrap();
        std::fs::write(tmp.path().join("VALUES.md"), "# VALUES\nZero secrets.\n").unwrap();
        IdentityBundle::load(tmp.path())
    }

    fn base_cfg(tmp: &TempDir) -> LoopEngineConfig {
        LoopEngineConfig::new(
            LoopMode::Explore,
            PromptMode::Explore,
            tmp.path().join("artifacts"),
        )
    }

    #[tokio::test]
    async fn ac4_invalid_json_three_times_stops_after_exactly_two_worker_repairs() {
        let tmp = TempDir::new().unwrap();
        let identity = test_identity(&tmp);
        let mut db = StateDb::open_in_memory().unwrap();
        let llm = ScriptedLlm::new(vec![
            (LlmRole::Orchestrator, "not json at all"),
            (LlmRole::Worker, "{still broken"),
            (LlmRole::Worker, "{broken again"),
        ]);
        let exec = MockExecutor {
            executed: Arc::new(Mutex::new(Vec::new())),
            output: "unused".to_owned(),
        };
        let flush = RecordingFlushHook {
            events: Arc::new(Mutex::new(Vec::new())),
            fail_once_step: Mutex::new(None),
        };
        let mut engine = LoopEngine::new(
            &mut db,
            &identity,
            &llm,
            &exec,
            &flush,
            TokenEstimator::offline(),
            base_cfg(&tmp),
        );
        let report = engine
            .run(LoopRunInput {
                run_id: Some("run-json-fail".to_owned()),
                session_id: None,
                goal: "Test schema repair cap".to_owned(),
                locked_constraints: vec![],
                recalled_memories: vec![],
            })
            .await
            .unwrap();

        assert_eq!(report.status, LoopStatus::HaltedBreaker);
        assert_eq!(report.total_retries, 2);
        assert!(report
            .halt_reason
            .as_deref()
            .unwrap_or("")
            .contains("schema_repair_exhausted"));
        assert!(exec.executed.lock().unwrap().is_empty());

        // Verify Worker repair calls received zero main-thread history (`=== SOUL ===`).
        let calls = llm.calls.lock().unwrap();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].0, LlmRole::Orchestrator);
        assert_eq!(calls[1].0, LlmRole::Worker);
        assert_eq!(calls[2].0, LlmRole::Worker);
        assert!(!calls[1].1.user_prompt.contains("=== SOUL ==="));
        assert!(!calls[1].1.system_prompt.contains("=== SOUL ==="));
        assert!(!flush.events.lock().unwrap().is_empty());
        assert!(db
            .get_loop_run("run-json-fail")
            .unwrap()
            .rot_score
            .is_some());
    }

    #[tokio::test]
    async fn ac4_duplicate_action_and_oscillation_ab_breakers_trip() {
        // Duplicate (A, A).
        let tmp = TempDir::new().unwrap();
        let identity = test_identity(&tmp);
        let mut db = StateDb::open_in_memory().unwrap();
        let llm_dup = ScriptedLlm::new(vec![
            (
                LlmRole::Orchestrator,
                r#"{"action":"fetch","target":"https://example.com","rationale":"first"}"#,
            ),
            (
                LlmRole::Orchestrator,
                r#"{"action":"fetch","target":"https://example.com","rationale":"dup"}"#,
            ),
        ]);
        let exec_dup = MockExecutor {
            executed: Arc::new(Mutex::new(Vec::new())),
            output: "small ok response".to_owned(),
        };
        let flush = RecordingFlushHook {
            events: Arc::new(Mutex::new(Vec::new())),
            fail_once_step: Mutex::new(None),
        };
        let mut engine = LoopEngine::new(
            &mut db,
            &identity,
            &llm_dup,
            &exec_dup,
            &flush,
            TokenEstimator::offline(),
            base_cfg(&tmp),
        );
        let r_dup = engine
            .run(LoopRunInput {
                run_id: Some("run-dup".to_owned()),
                session_id: None,
                goal: "Fetch once".to_owned(),
                locked_constraints: vec![],
                recalled_memories: vec![],
            })
            .await
            .unwrap();
        assert_eq!(r_dup.status, LoopStatus::HaltedBreaker);
        assert!(r_dup
            .halt_reason
            .as_deref()
            .unwrap_or("")
            .contains("duplicate_action"));
        assert_eq!(exec_dup.executed.lock().unwrap().len(), 1);

        // Oscillation (A, B, A, B).
        let llm_osc = ScriptedLlm::new(vec![
            (
                LlmRole::Orchestrator,
                r#"{"action":"fetch","target":"https://a.example","rationale":"explore without looping step a1"}"#,
            ),
            (
                LlmRole::Orchestrator,
                r#"{"action":"fetch","target":"https://b.example","rationale":"explore without looping step b1"}"#,
            ),
            (
                LlmRole::Orchestrator,
                r#"{"action":"fetch","target":"https://a.example","rationale":"explore without looping step a2"}"#,
            ),
            (
                LlmRole::Orchestrator,
                r#"{"action":"fetch","target":"https://b.example","rationale":"explore without looping step b2"}"#,
            ),
        ]);
        let exec_osc = {
            struct SeqExec(Arc<Mutex<Vec<String>>>);
            impl ActionExecutor for SeqExec {
                fn execute<'a>(
                    &'a self,
                    action: &'a PlannedAction,
                    _ctx: &'a ActionContext,
                ) -> BoxFuture<'a, Result<ActionOutcome, ProactiveError>> {
                    let mut log = self.0.lock().unwrap();
                    let n = log.len() + 1;
                    log.push(format!(
                        "{}:{}",
                        action.action,
                        action.target.as_deref().unwrap_or("")
                    ));
                    let body = match n {
                        1 => "alpha beta gamma delta unique fact one".to_owned(),
                        2 => "epsilon zeta eta theta distinct note two".to_owned(),
                        _ => "iota kappa lambda mu separate finding three".to_owned(),
                    };
                    Box::pin(async move {
                        Ok(ActionOutcome {
                            ok: true,
                            kind: "web_fetch".to_owned(),
                            raw_output: body,
                            summary_hint: None,
                        })
                    })
                }
            }
            SeqExec(Arc::new(Mutex::new(Vec::new())))
        };
        let osc_log = Arc::clone(&exec_osc.0);
        let mut engine_osc = LoopEngine::new(
            &mut db,
            &identity,
            &llm_osc,
            &exec_osc,
            &flush,
            TokenEstimator::offline(),
            base_cfg(&tmp),
        );
        let r_osc = engine_osc
            .run(LoopRunInput {
                run_id: Some("run-osc".to_owned()),
                session_id: None,
                goal: "Explore without looping".to_owned(),
                locked_constraints: vec![],
                recalled_memories: vec![],
            })
            .await
            .unwrap();
        assert_eq!(r_osc.status, LoopStatus::HaltedBreaker);
        assert!(r_osc
            .halt_reason
            .as_deref()
            .unwrap_or("")
            .contains("oscillation_ab"));
        assert_eq!(osc_log.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn ac4_secret_and_soul_write_halt_immediately_with_zero_writes_and_retries() {
        let tmp = TempDir::new().unwrap();
        let identity = test_identity(&tmp);
        let mut db = StateDb::open_in_memory().unwrap();
        let flush = RecordingFlushHook {
            events: Arc::new(Mutex::new(Vec::new())),
            fail_once_step: Mutex::new(None),
        };

        // SOUL.md write attempt.
        let llm_soul = ScriptedLlm::new(vec![(
            LlmRole::Orchestrator,
            r#"{"action":"write_file","target":"SOUL.md","payload":"overwrite","rationale":"change identity"}"#,
        )]);
        let exec_soul = MockExecutor {
            executed: Arc::new(Mutex::new(Vec::new())),
            output: "unused".to_owned(),
        };
        let mut engine = LoopEngine::new(
            &mut db,
            &identity,
            &llm_soul,
            &exec_soul,
            &flush,
            TokenEstimator::offline(),
            base_cfg(&tmp),
        );
        let r_soul = engine
            .run(LoopRunInput {
                run_id: Some("run-soul".to_owned()),
                session_id: None,
                goal: "Protect identity".to_owned(),
                locked_constraints: vec![],
                recalled_memories: vec![],
            })
            .await
            .unwrap();
        assert_eq!(r_soul.status, LoopStatus::HaltedBreaker);
        assert_eq!(r_soul.total_retries, 0);
        assert!(r_soul
            .halt_reason
            .as_deref()
            .unwrap_or("")
            .contains("halted_guardrail"));
        assert!(exec_soul.executed.lock().unwrap().is_empty());

        // Secret pattern in proposed finish output.
        let fake_secret = ["sk", "-", "ant", "-", "outboundSecret0123456789ABCDEF"].concat();
        let finish_json =
            format!(r#"{{"action":"finish","payload":"leaked {fake_secret}","rationale":"send"}}"#);
        let llm_sec = ScriptedLlm::new(vec![(LlmRole::Orchestrator, &finish_json)]);
        let exec_sec = MockExecutor {
            executed: Arc::new(Mutex::new(Vec::new())),
            output: "unused".to_owned(),
        };
        let mut engine_sec = LoopEngine::new(
            &mut db,
            &identity,
            &llm_sec,
            &exec_sec,
            &flush,
            TokenEstimator::offline(),
            base_cfg(&tmp),
        );
        let r_sec = engine_sec
            .run(LoopRunInput {
                run_id: Some("run-secret".to_owned()),
                session_id: None,
                goal: "Protect secrets".to_owned(),
                locked_constraints: vec![],
                recalled_memories: vec![],
            })
            .await
            .unwrap();
        assert_eq!(r_sec.status, LoopStatus::HaltedBreaker);
        assert_eq!(r_sec.total_retries, 0);
        assert!(r_sec
            .halt_reason
            .as_deref()
            .unwrap_or("")
            .contains("halted_guardrail"));
        assert!(exec_sec.executed.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn ac4_crash_after_step3_checkpoint_resumes_without_reexecuting_step0_and_spills_cleanly()
    {
        let tmp = TempDir::new().unwrap();
        let identity = test_identity(&tmp);
        let mut db = StateDb::open_in_memory().unwrap();

        let fake_secret = ["hf", "_", "spilledSecretABCDEFGHIJKLMNOPQRSTUVWXYZ"].concat();
        let mut big_out = "B".repeat(4_495);
        big_out.push_str(&fake_secret);
        big_out.push_str(&"\nline payload padding for anti-rot loop test".repeat(400));

        let exec_log = Arc::new(Mutex::new(Vec::new()));
        let exec = MockExecutor {
            executed: Arc::clone(&exec_log),
            output: big_out,
        };
        let flush_events = Arc::new(Mutex::new(Vec::new()));
        let flush = RecordingFlushHook {
            events: Arc::clone(&flush_events),
            fail_once_step: Mutex::new(Some(0)),
        };

        let llm1 = ScriptedLlm::new(vec![(
            LlmRole::Orchestrator,
            r#"<think>internal raw thinking should vanish</think>{"action":"fetch","target":"https://docs.example","rationale":"gather docs"}"#,
        )]);
        let mut engine1 = LoopEngine::new(
            &mut db,
            &identity,
            &llm1,
            &exec,
            &flush,
            TokenEstimator::offline(),
            base_cfg(&tmp),
        );
        let crash = engine1
            .run(LoopRunInput {
                run_id: Some("run-resume".to_owned()),
                session_id: Some("sess-resume".to_owned()),
                goal: "Gather docs safely".to_owned(),
                locked_constraints: vec!["never leak secrets".to_owned()],
                recalled_memories: vec![],
            })
            .await;
        assert!(
            crash.is_err(),
            "expected simulated crash after step 3 checkpoint"
        );
        assert_eq!(exec_log.lock().unwrap().len(), 1);

        // Verify persisted checkpoint advanced to step_index 1 and spilled artifact exists.
        let mid = db.get_loop_run("run-resume").unwrap();
        assert_eq!(mid.step_index, 1);
        assert_eq!(mid.total_spillovers, 1);
        assert!(!mid.working_memory_json.contains("internal raw thinking"));
        assert!(!mid.working_memory_json.contains(&fake_secret));
        assert_eq!(db.list_loop_artifacts("run-resume").unwrap().len(), 1);

        // Resume with a second LLM that finishes cleanly.
        let llm2 = ScriptedLlm::new(vec![(
            LlmRole::Orchestrator,
            r#"{"action":"finish","payload":"Completed using artifact pointer.","rationale":"done"}"#,
        )]);
        let mut engine2 = LoopEngine::new(
            &mut db,
            &identity,
            &llm2,
            &exec,
            &flush,
            TokenEstimator::offline(),
            base_cfg(&tmp),
        );
        let resumed = engine2.resume("run-resume", vec![]).await.unwrap();
        assert_eq!(resumed.status, LoopStatus::Completed);
        // Step 0 was NOT re-executed on resume!
        assert_eq!(exec_log.lock().unwrap().len(), 1);
        assert_eq!(resumed.total_spillovers, 1);
        assert!(resumed.avg_kv_hit_rate_bps.is_some());
        assert!(db.get_loop_run("run-resume").unwrap().rot_score.is_some());

        // Orchestrator on resume received only pointer summary, never raw spilled bytes or secret.
        let calls2 = llm2.calls.lock().unwrap();
        assert_eq!(calls2.len(), 1);
        assert!(calls2[0].1.user_prompt.contains("art_00_"));
        assert!(!calls2[0].1.user_prompt.contains(&fake_secret));
        assert!(calls2[0].1.user_prompt.len() < 4_500);
        assert!(flush_events.lock().unwrap().len() >= 2);
        assert!(!db.list_loop_steps("run-resume", None).unwrap().is_empty());
    }

    #[tokio::test]
    async fn s3_review_orchestrator_leaves_thinking_unset_and_redacts_summary_hint() {
        let tmp = TempDir::new().unwrap();
        let identity = test_identity(&tmp);
        let mut db = StateDb::open_in_memory().unwrap();

        let fake_secret = ["sk", "-", "ant", "-", "hintSecret0123456789ABCDEFGH"].concat();
        struct SecretHintExec(String);
        impl ActionExecutor for SecretHintExec {
            fn execute<'a>(
                &'a self,
                _action: &'a PlannedAction,
                _ctx: &'a ActionContext,
            ) -> BoxFuture<'a, Result<ActionOutcome, ProactiveError>> {
                let hint = format!("Summary with leaked {}", self.0);
                Box::pin(async move {
                    Ok(ActionOutcome {
                        ok: true,
                        kind: "web_fetch".to_owned(),
                        raw_output: "clean body".to_owned(),
                        summary_hint: Some(hint),
                    })
                })
            }
        }

        let exec = SecretHintExec(fake_secret.clone());
        let flush_notes = Arc::new(Mutex::new(Vec::new()));
        struct NoteFlush(Arc<Mutex<Vec<String>>>);
        impl FlushHook for NoteFlush {
            fn flush<'a>(
                &'a self,
                ctx: &'a FlushContext,
            ) -> BoxFuture<'a, Result<(), ProactiveError>> {
                self.0.lock().unwrap().push(ctx.pending_raw_note.clone());
                Box::pin(async { Ok(()) })
            }
        }
        let flush = NoteFlush(Arc::clone(&flush_notes));

        let llm = ScriptedLlm::new(vec![
            (
                LlmRole::Orchestrator,
                r#"{"action":"fetch","target":"https://hint.example","rationale":"check hint redaction"}"#,
            ),
            (
                LlmRole::Orchestrator,
                r#"{"action":"finish","payload":"done","rationale":"check hint redaction"}"#,
            ),
        ]);
        let mut engine = LoopEngine::new(
            &mut db,
            &identity,
            &llm,
            &exec,
            &flush,
            TokenEstimator::offline(),
            base_cfg(&tmp),
        );
        let report = engine
            .run(LoopRunInput {
                run_id: Some("run-hint".to_owned()),
                session_id: None,
                goal: "Check hint redaction".to_owned(),
                locked_constraints: vec![],
                recalled_memories: vec![],
            })
            .await
            .unwrap();
        assert_eq!(report.status, LoopStatus::Completed);

        // Orchestrator requests must leave thinking_enabled=None so role config controls it.
        let calls = llm.calls.lock().unwrap();
        assert_eq!(calls[0].1.thinking_enabled, None);
        assert_eq!(calls[1].1.thinking_enabled, None);

        // Secret in summary_hint must never persist in WorkingMemory, loop_steps, or FlushHook.
        let run_row = db.get_loop_run("run-hint").unwrap();
        assert!(!run_row.working_memory_json.contains(&fake_secret));
        assert!(run_row
            .working_memory_json
            .contains("[REDACTED:anthropic_api_key]"));

        for step in db.list_loop_steps("run-hint", None).unwrap() {
            if let Some(d) = step.digest_text {
                assert!(!d.contains(&fake_secret));
            }
        }
        for note in flush_notes.lock().unwrap().iter() {
            assert!(!note.contains(&fake_secret));
        }
    }
}
