use crate::error::ApiError;
use crate::state::WebState;
use rusty_ai_core::budget::{
    enforce_step_budget, estimate_tokens_fallback, RecalledHit, StepBudget, StepBudgetInput,
    TokenEstimator,
};
use rusty_ai_core::identity::SplitPrompt;
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_db::loops::{
    CheckpointLoopRunRequest, CreateLoopRunRequest, InsertLoopStepRequest, LoopMode, LoopStatus,
};
use rusty_ai_db::{DbError, StateDb};
use rusty_ai_proactive::loop_engine::{
    compute_step_eval, strip_think_blocks, LoopState, StepDigest, WorkingMemory,
};
use rusty_ai_proactive::reflect::strip_json_code_fence;
use rusty_ai_memory::sha256_hex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

pub const CHAT_ACTIVE_STEP_TOKEN_CAP: u32 = 16_384;
pub const CHAT_HARD_RESET_TOKENS: usize = 12_288;
pub const CHAT_SOFT_COMPACT_TOKENS: usize = 8_192;
pub const CHAT_MAX_OUTPUT_RESERVE_TOKENS: usize = 3_584; // 16,384 - 3,584 - 512 == 12,288 exact
pub const CHAT_TEMPLATE_MARGIN_TOKENS: usize = 512;
pub const CHAT_COMPACT_TURN_TRIGGER: u32 = 6;
pub const CHAT_DISTILL_MAX_TOKENS: u32 = 1_024;
pub const CHAT_MAX_ROLLING_SUMMARY_BYTES: usize = 1_200; // <= 400 tokens
const CHAT_DISTILL_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_CHAT_CAS_RETRIES: usize = 5;

#[derive(Debug, Clone)]
pub struct NumberedChatMessage {
    pub turn_num: u32,
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct PreparedChatTurn {
    pub state: LoopState,
    pub upstream_messages: Vec<Value>,
    pub estimated_prompt_tokens: usize,
    pub prefix_stable: bool,
    pub current_turn_watermark: u32,
    pub uncompacted_messages: Vec<NumberedChatMessage>,
    pub all_messages_numbered: Vec<NumberedChatMessage>,
    pub should_compact: bool,
    pub active_step_index: u32,
}

pub fn chat_run_id_for_session(session_id: &str) -> String {
    let trimmed = session_id.trim();
    if !trimmed.is_empty()
        && trimmed.len() <= 110
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        format!("chat-{trimmed}")
    } else {
        let digest = sha256_hex(trimmed.as_bytes());
        format!("chat-{}", &digest[..16])
    }
}

/// Assign 1-based user-turn numbers to incoming sanitized messages.
///
/// Supports both cumulative full-history payloads (`[u1, a1, u2, a2, ...]`)
/// and incremental single-turn payloads (`[u_t]`).
pub fn number_chat_messages(
    messages: &[Value],
    existing_step_index: u32,
) -> (Vec<NumberedChatMessage>, u32) {
    let user_count = messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .count();

    let mut out = Vec::with_capacity(messages.len());
    if user_count <= 1 {
        let turn_num = existing_step_index.saturating_add(1);
        for m in messages {
            let role = m
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user")
                .to_owned();
            let content = m
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            out.push(NumberedChatMessage {
                turn_num,
                role,
                content,
            });
        }
        return (out, turn_num);
    }

    let mut turn_num: u32 = 0;
    for m in messages {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_owned();
        let content = m
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if role == "user" {
            turn_num = turn_num.saturating_add(1);
        } else if turn_num == 0 {
            turn_num = 1;
        }
        out.push(NumberedChatMessage {
            turn_num,
            role,
            content,
        });
    }
    (out, turn_num.max(1))
}

/// Deterministic zero-LLM extractor for durable constraint lines from user messages.
pub fn extract_locked_constraints(messages: &[NumberedChatMessage]) -> Vec<String> {
    let mut found = Vec::new();
    for msg in messages {
        if msg.role != "user" {
            continue;
        }
        for line in msg.content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let is_constraint = lower.starts_with("rule:")
                || lower.starts_with("constraint:")
                || lower.starts_with("locked:")
                || lower.starts_with("prefers:")
                || lower.starts_with("decided:")
                || lower.starts_with("always ")
                || lower.starts_with("never ")
                || lower.starts_with("must ")
                || lower.contains("always ")
                || lower.contains("never ")
                || lower.contains("must ")
                || lower.contains("do not ")
                || lower.contains("don't ")
                || lower.contains("from now on");
            if is_constraint {
                let redacted = redact_secret_like(trimmed).redacted_text;
                let clipped: String = redacted.chars().take(180).collect();
                if !found.iter().any(|c| c == &clipped) {
                    found.push(clipped);
                }
            }
        }
    }
    found
}

pub fn load_or_create_chat_state(
    db: &mut StateDb,
    session_id: &str,
    static_prefix_sha256: &str,
    goal_hint: &str,
    initial_constraints: &[String],
) -> Result<LoopState, DbError> {
    let run_id = chat_run_id_for_session(session_id);
    if let Ok(existing) = db.get_loop_run(&run_id) {
        let state = LoopState::from_db_run(&existing)?;
        return Ok(state);
    }

    let mut working = WorkingMemory::new(goal_hint);
    for c in initial_constraints {
        working.add_locked_constraint(c);
    }
    let wm_json = working.to_json()?;

    let created = db.create_loop_run(CreateLoopRunRequest {
        run_id,
        session_id: Some(session_id.to_owned()),
        mode: LoopMode::Chat,
        status: Some(LoopStatus::WaitingUser),
        max_steps: 100_000,
        active_step_token_cap: CHAT_ACTIVE_STEP_TOKEN_CAP as i64,
        static_prefix_sha256: static_prefix_sha256.to_owned(),
        working_memory_json: wm_json,
        created_at_ms: None,
    })?;
    Ok(LoopState::from_db_run(&created)?)
}

fn format_raw_turn_line(msg: &NumberedChatMessage) -> String {
    format!("[turn {} {}]: {}", msg.turn_num, msg.role, msg.content)
}

/// Build strictly budgeted OpenAI-compatible upstream messages with:
/// - `messages[0]`: byte-identical `static_system_prefix`
/// - `messages[1]`: `dynamic_step_context` + `WorkingMemory` snapshot (+ first uncompacted user turn)
/// - remaining uncompacted raw turns (`turn_num > compacted_through_turn`)
///
/// Guarantees `estimated_prompt_tokens <= CHAT_HARD_RESET_TOKENS` (`12,288`).
pub fn prepare_chat_turn(
    db: &mut StateDb,
    session_id: Option<&str>,
    split: &SplitPrompt,
    incoming_messages: &[Value],
) -> Result<Option<PreparedChatTurn>, ApiError> {
    let estimator = TokenEstimator::offline();
    let Some(sid) = session_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };

    let (prelim_msgs, _) = number_chat_messages(incoming_messages, 0);
    let initial_goal = prelim_msgs
        .iter()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or("interactive chat");
    let turn1_msgs: Vec<NumberedChatMessage> = prelim_msgs
        .iter()
        .filter(|m| m.turn_num == 1)
        .cloned()
        .collect();
    let initial_constraints = extract_locked_constraints(&turn1_msgs);

    let mut state = load_or_create_chat_state(
        db,
        sid,
        &split.static_prefix_sha256,
        initial_goal,
        &initial_constraints,
    )?;
    let prefix_stable = split.static_prefix_sha256 == state.static_prefix_sha256;

    let (all_numbered, current_turn_watermark) =
        number_chat_messages(incoming_messages, state.step_index);

    // Flush-Before-Compact safety: always capture any new explicit constraints from
    // incoming user messages into WorkingMemory immediately so they survive compaction.
    for c in extract_locked_constraints(&all_numbered) {
        state.working.add_locked_constraint(&c);
    }

    let compacted_watermark = state.working.compacted_through_turn;
    let uncompacted: Vec<NumberedChatMessage> = all_numbered
        .iter()
        .filter(|m| m.turn_num > compacted_watermark)
        .cloned()
        .collect();

    // Ensure at least the latest user message is always kept in the active window.
    let active_uncompacted = if uncompacted.is_empty() {
        all_numbered
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .cloned()
            .into_iter()
            .collect()
    } else {
        uncompacted
    };

    let state_header = format!(
        "{}\n\n{}",
        split.dynamic_step_context.trim(),
        state.working.render_snapshot(state.version)
    );
    let raw_turn_strings: Vec<String> = active_uncompacted
        .iter()
        .map(format_raw_turn_line)
        .collect();

    let budget = StepBudget {
        active_step_cap: CHAT_ACTIVE_STEP_TOKEN_CAP as usize,
        max_tokens: CHAT_MAX_OUTPUT_RESERVE_TOKENS,
        template_margin: CHAT_TEMPLATE_MARGIN_TOKENS,
        soft_compact_tokens: CHAT_SOFT_COMPACT_TOKENS,
        hard_reset_tokens: CHAT_HARD_RESET_TOKENS,
    };

    // Split out the latest user message as `active_task` so older raw turns trim first.
    let (prior_raw, active_task_str) = match raw_turn_strings.split_last() {
        Some((last, rest)) => (rest.to_vec(), last.clone()),
        None => (Vec::new(), String::new()),
    };

    let budget_input = StepBudgetInput {
        static_prefix: split.static_system_prefix.clone(),
        state_header: state_header.clone(),
        completed_digests: state.working.render_digest_lines(),
        recall_hits: Vec::<RecalledHit>::new(),
        raw_turns: prior_raw,
        active_task: active_task_str,
    };

    let enforced = enforce_step_budget(&budget_input, &budget, &estimator).map_err(|err| {
        ApiError::bad_request("token_budget_exceeded", format!("chat budget exceeded: {err}"))
    })?;

    // Map kept prior raw turns back to actual message roles/contents (excluding dropped older turns).
    let kept_prior_count = enforced.kept_raw_turns.len();
    let total_active_len = active_uncompacted.len();
    let kept_start = total_active_len.saturating_sub(kept_prior_count + 1);
    let kept_slice = &active_uncompacted[kept_start..];

    let mut upstream_messages = Vec::with_capacity(kept_slice.len() + 2);
    upstream_messages.push(json!({
        "role": "system",
        "content": split.static_system_prefix,
    }));

    let context_block = if enforced.kept_completed_digests.is_empty() {
        state_header
    } else {
        format!(
            "{state_header}\n\n=== COMPLETED DIGESTS ===\n{}",
            enforced.kept_completed_digests.join("\n")
        )
    };

    if let Some((first, rest)) = kept_slice.split_first() {
        if first.role == "user" {
            upstream_messages.push(json!({
                "role": "user",
                "content": format!("{context_block}\n\n{}", first.content),
            }));
        } else {
            upstream_messages.push(json!({
                "role": "user",
                "content": context_block,
            }));
            upstream_messages.push(json!({
                "role": first.role,
                "content": first.content,
            }));
        }
        for m in rest {
            upstream_messages.push(json!({
                "role": m.role,
                "content": m.content,
            }));
        }
    } else {
        upstream_messages.push(json!({
            "role": "user",
            "content": context_block,
        }));
    }

    let uncompacted_turns = current_turn_watermark.saturating_sub(state.working.compacted_through_turn);
    let should_compact = uncompacted_turns >= CHAT_COMPACT_TURN_TRIGGER
        || enforced.estimated_prompt_tokens >= CHAT_SOFT_COMPACT_TOKENS;
    let active_step_index = state.step_index;

    Ok(Some(PreparedChatTurn {
        state,
        upstream_messages,
        estimated_prompt_tokens: enforced.estimated_prompt_tokens,
        prefix_stable,
        current_turn_watermark,
        uncompacted_messages: active_uncompacted,
        all_messages_numbered: all_numbered,
        should_compact,
        active_step_index,
    }))
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct DistillPatch {
    #[serde(default)]
    summary: String,
    #[serde(default)]
    facts: Vec<String>,
    #[serde(default)]
    constraints: Vec<String>,
}

/// Deterministic zero-LLM extractive fallback when Worker distillation fails or returns bad JSON.
pub fn extractive_compact(
    prior_summary: Option<&str>,
    window: &[NumberedChatMessage],
) -> DistillPatch {
    let mut bullets: Vec<String> = Vec::new();
    if let Some(prev) = prior_summary.map(str::trim).filter(|s| !s.is_empty()) {
        bullets.push(prev.to_owned());
    }
    let mut facts = Vec::new();
    for msg in window {
        let redacted = redact_secret_like(&msg.content).redacted_text;
        let first_line = redacted
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        if !first_line.is_empty() {
            let short: String = first_line.chars().take(120).collect();
            let entry = format!("t{} {}: {short}", msg.turn_num, msg.role);
            if msg.role == "user" && facts.len() < 4 {
                facts.push(entry.clone());
            }
            bullets.push(entry);
        }
    }
    let mut summary = bullets.join(" | ");
    if summary.len() > CHAT_MAX_ROLLING_SUMMARY_BYTES {
        let keep_from = summary.len() - CHAT_MAX_ROLLING_SUMMARY_BYTES;
        let mut cut = keep_from;
        while cut < summary.len() && !summary.is_char_boundary(cut) {
            cut += 1;
        }
        summary = summary[cut..].to_owned();
    }
    let constraints = extract_locked_constraints(window);
    DistillPatch {
        summary,
        facts,
        constraints,
    }
}

fn build_distill_request_body(
    model_alias: &str,
    transcript: &str,
    send_chat_template_kwargs: bool,
) -> Value {
    let mut body = json!({
        "model": model_alias,
        "messages": [
            {
                "role": "system",
                "content": "Distill the conversation window into strict JSON ONLY: {\"summary\":\"<=300 chars\",\"facts\":[\"...\"],\"constraints\":[\"...\"]}. No markdown, no prose."
            },
            {
                "role": "user",
                "content": transcript
            }
        ],
        "temperature": 0.0,
        "max_tokens": CHAT_DISTILL_MAX_TOKENS,
        "stream": false
    });
    if send_chat_template_kwargs {
        body["chat_template_kwargs"] = json!({ "enable_thinking": false });
    }
    body
}

async fn try_worker_distill(
    state: &WebState,
    loop_run_id: &str,
    step_index: u32,
    prior_summary: Option<&str>,
    window: &[NumberedChatMessage],
) -> Option<DistillPatch> {
    let mut transcript = String::new();
    if let Some(prev) = prior_summary.map(str::trim).filter(|s| !s.is_empty()) {
        transcript.push_str(&format!("Prior summary: {prev}\n\n"));
    }
    for msg in window {
        let redacted = redact_secret_like(&msg.content).redacted_text;
        let clipped: String = redacted.chars().take(400).collect();
        transcript.push_str(&format!("[t{} {}] {clipped}\n", msg.turn_num, msg.role));
    }

    let body = build_distill_request_body(
        &state.config.model_alias,
        &transcript,
        state.config.send_chat_template_kwargs,
    );

    let url = state.proxy_chat_completions_url();
    let mut req = state
        .chat_client
        .post(&url)
        .timeout(CHAT_DISTILL_TIMEOUT)
        .header("content-type", "application/json")
        .header("x-rusty-ai-loop-run-id", loop_run_id)
        .header("x-rusty-ai-step-index", step_index.to_string())
        .json(&body);
    if let Some(key) = state.config.api_key.as_deref().filter(|k| !k.is_empty()) {
        req = req.bearer_auth(key);
    }

    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let text = resp.text().await.ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    let raw_content = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)?;
    let stripped = strip_think_blocks(raw_content);
    let clean = strip_json_code_fence(&stripped);
    let patch: DistillPatch = serde_json::from_str(clean).ok()?;
    if patch.summary.trim().is_empty() {
        return None;
    }
    Some(patch)
}

fn clip_summary(raw: &str) -> String {
    let mut clipped = redact_secret_like(raw).redacted_text;
    if clipped.len() > CHAT_MAX_ROLLING_SUMMARY_BYTES {
        let mut end = CHAT_MAX_ROLLING_SUMMARY_BYTES;
        while end > 0 && !clipped.is_char_boundary(end) {
            end -= 1;
        }
        clipped.truncate(end);
    }
    clipped
}

/// Merge a turn's `WorkingMemory` delta and optional compaction patch into `latest_wm`
/// without clobbering newer concurrent checkpoints or rolling back compaction watermarks.
fn merge_chat_working_memory(
    latest_wm: &WorkingMemory,
    incoming_wm: &WorkingMemory,
    incoming_compact_summary: Option<(u32, &str, u32)>,
) -> WorkingMemory {
    let mut merged = latest_wm.clone();
    if merged.goal_anchor.trim().is_empty() && !incoming_wm.goal_anchor.trim().is_empty() {
        merged.goal_anchor = incoming_wm.goal_anchor.clone();
    }
    for c in &incoming_wm.locked_constraints {
        merged.add_locked_constraint(c);
    }
    for f in &incoming_wm.verified_facts {
        merged.add_verified_fact(f);
    }
    for q in &incoming_wm.open_questions {
        merged.add_open_question(q);
    }

    if let Some((target_watermark, summary, step_idx)) = incoming_compact_summary {
        if target_watermark > merged.compacted_through_turn {
            merged.rolling_chat_summary = Some(summary.to_owned());
            merged.compacted_through_turn = target_watermark;
            merged.push_digest(StepDigest {
                step_index: step_idx,
                action_sig: "compact:chat".to_owned(),
                outcome: "ok".to_owned(),
                takeaway: format!("Compacted chat through turn {target_watermark}"),
                artifact_ids: Vec::new(),
            });
        }
    }
    merged.compacted_through_turn = merged
        .compacted_through_turn
        .max(incoming_wm.compacted_through_turn);
    merged.enforce_bounds();
    merged
}

/// Persist a chat checkpoint using a bounded optimistic-locking CAS retry loop.
fn commit_chat_checkpoint_cas(
    db: &mut StateDb,
    run_id: &str,
    active_step_index: u32,
    static_prefix_sha256: &str,
    incoming_wm: &WorkingMemory,
    incoming_compact_summary: Option<(u32, &str, u32)>,
) -> Result<rusty_ai_db::loops::LoopRun, DbError> {
    let min_next_step = (active_step_index + 1) as i64;
    let mut last_err: Option<DbError> = None;

    for _attempt in 0..MAX_CHAT_CAS_RETRIES {
        let latest = db.get_loop_run(run_id)?;
        let latest_wm = WorkingMemory::from_json(&latest.working_memory_json)?;
        let merged_wm =
            merge_chat_working_memory(&latest_wm, incoming_wm, incoming_compact_summary);
        let next_step_index = latest.step_index.max(min_next_step);
        let next_sha = if latest.static_prefix_sha256.trim().is_empty() {
            static_prefix_sha256
        } else {
            &latest.static_prefix_sha256
        };

        match db.checkpoint_loop_run(CheckpointLoopRunRequest {
            run_id: run_id.to_owned(),
            expected_version: latest.version,
            status: Some(LoopStatus::WaitingUser),
            step_index: next_step_index,
            static_prefix_sha256: Some(next_sha.to_owned()),
            working_memory_json: merged_wm.to_json()?,
            total_spillovers: latest.total_spillovers,
            total_retries: latest.total_retries,
            halt_reason: None,
            hitl_item_id: None,
            updated_at_ms: None,
        }) {
            Ok(updated) => return Ok(updated),
            Err(err @ DbError::LoopVersionConflict { .. }) => {
                last_err = Some(err);
            }
            Err(other) => return Err(other),
        }
    }

    Err(last_err.unwrap_or_else(|| {
        DbError::ValidationError(format!(
            "exceeded {MAX_CHAT_CAS_RETRIES} CAS retries updating chat loop '{run_id}'"
        ))
    }))
}

/// Persist Step 6 telemetry, optionally run Flush-Before-Compact + Worker distillation
/// (with zero-LLM extractive fallback), and update `loop_runs` (`status = waiting_user`).
#[allow(clippy::too_many_arguments)]
pub async fn finalize_chat_turn(
    web_state: &WebState,
    mut prepared: PreparedChatTurn,
    assistant_text: &str,
    prompt_tokens_actual: Option<i64>,
    completion_tokens_actual: Option<i64>,
    cached_tokens_actual: Option<i64>,
    ttft_ms: Option<i64>,
    total_ms: i64,
) -> Result<(), String> {
    let assistant_clean = redact_secret_like(&strip_think_blocks(assistant_text)).redacted_text;
    let est_completion = completion_tokens_actual
        .unwrap_or_else(|| estimate_tokens_fallback(&assistant_clean) as i64);
    let prompt_tokens = prompt_tokens_actual.unwrap_or(prepared.estimated_prompt_tokens as i64);

    let step_eval = compute_step_eval(
        Some(prompt_tokens),
        Some(est_completion),
        cached_tokens_actual,
        prepared.state.active_step_token_cap,
        prepared.prefix_stable,
        ttft_ms,
        Some(total_ms),
        None,
        0,
        0,
        0.0,
        1.0,
        true,
    );

    let mut did_compact = false;
    let mut patch_opt: Option<DistillPatch> = None;

    if prepared.should_compact {
        // Flush-Before-Compact: always preserve explicit constraints before retiring raw turns.
        for c in extract_locked_constraints(&prepared.all_messages_numbered) {
            prepared.state.working.add_locked_constraint(&c);
        }
        // Attempt stateless Worker distillation (zero main-thread history); fallback cleanly.
        let patch = match try_worker_distill(
            web_state,
            &prepared.state.run_id,
            prepared.active_step_index,
            prepared.state.working.rolling_chat_summary.as_deref(),
            &prepared.uncompacted_messages,
        )
        .await
        {
            Some(p) => p,
            None => extractive_compact(
                prepared.state.working.rolling_chat_summary.as_deref(),
                &prepared.uncompacted_messages,
            ),
        };
        patch_opt = Some(patch);
        did_compact = true;
    }

    let db_path = web_state.config.state_db.clone();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let mut db = StateDb::open(&db_path).map_err(|e| e.to_string())?;
        if db.is_read_only() {
            return Ok(());
        }

        let compact_summary = patch_opt.map(|patch| {
            let clipped = clip_summary(&patch.summary);
            for f in patch.facts {
                let safe = redact_secret_like(&f).redacted_text;
                prepared.state.working.add_verified_fact(&safe);
            }
            for c in patch.constraints {
                let safe = redact_secret_like(&c).redacted_text;
                prepared.state.working.add_locked_constraint(&safe);
            }
            (
                prepared.current_turn_watermark,
                clipped,
                prepared.active_step_index,
            )
        });

        db.insert_loop_step(InsertLoopStepRequest {
            run_id: prepared.state.run_id.clone(),
            step_index: prepared.active_step_index as i64,
            stage: if did_compact { "distill" } else { "observe" }.to_owned(),
            action_sig: Some("chat:reply".to_owned()),
            outcome: "ok".to_owned(),
            trace_id: None,
            prompt_tokens: step_eval.prompt_tokens,
            completion_tokens: step_eval.completion_tokens,
            cached_tokens: step_eval.cached_tokens,
            kv_hit_rate_bps: step_eval.kv_hit_rate_bps,
            prefix_stable: step_eval.prefix_stable,
            context_fill_bps: step_eval.context_fill_bps,
            ttft_ms: step_eval.ttft_ms,
            total_ms: step_eval.total_ms,
            free_vram_mib: step_eval.free_vram_mib,
            spillover_count: 0,
            truncated_bytes: 0,
            repetition_bps: step_eval.repetition_bps,
            goal_retention_bps: step_eval.goal_retention_bps,
            grounding_ok: step_eval.grounding_ok,
            digest_text: Some(format!("turn {}", prepared.current_turn_watermark)),
            created_at_ms: None,
        })
        .map_err(|e| e.to_string())?;

        let compact_ref = compact_summary
            .as_ref()
            .map(|(wm, sum, idx)| (*wm, sum.as_str(), *idx));
        commit_chat_checkpoint_cas(
            &mut db,
            &prepared.state.run_id,
            prepared.active_step_index,
            &prepared.state.static_prefix_sha256,
            &prepared.state.working,
            compact_ref,
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cas_merge_preserves_newer_concurrent_compaction_and_unions_facts_constraints() {
        let mut db = StateDb::open_in_memory().unwrap();
        let run_id = "chat-concurrent-1";

        let mut initial_wm = WorkingMemory::new("initial goal");
        initial_wm.add_locked_constraint("Rule: keep responses concise.");
        db.create_loop_run(CreateLoopRunRequest {
            run_id: run_id.to_owned(),
            session_id: Some("concurrent-1".to_owned()),
            mode: LoopMode::Chat,
            status: Some(LoopStatus::WaitingUser),
            max_steps: 100,
            active_step_token_cap: CHAT_ACTIVE_STEP_TOKEN_CAP as i64,
            static_prefix_sha256: "a".repeat(64),
            working_memory_json: initial_wm.to_json().unwrap(),
            created_at_ms: Some(1_000),
        })
        .unwrap();

        // Request B finishes first, advancing version 1 -> 2, step_index 0 -> 6,
        // and compacting through turn 6 with a newer rolling summary, fact, and constraint.
        let mut newer_wm = initial_wm.clone();
        newer_wm.add_locked_constraint("Rule: cite exact line numbers.");
        newer_wm.add_verified_fact("turn-6 fact");
        newer_wm.rolling_chat_summary = Some("Newer turn-6 summary".to_owned());
        newer_wm.compacted_through_turn = 6;
        newer_wm.push_digest(StepDigest {
            step_index: 5,
            action_sig: "compact:chat".to_owned(),
            outcome: "ok".to_owned(),
            takeaway: "Compacted chat through turn 6".to_owned(),
            artifact_ids: Vec::new(),
        });
        db.checkpoint_loop_run(CheckpointLoopRunRequest {
            run_id: run_id.to_owned(),
            expected_version: 1,
            status: Some(LoopStatus::WaitingUser),
            step_index: 6,
            static_prefix_sha256: Some("a".repeat(64)),
            working_memory_json: newer_wm.to_json().unwrap(),
            total_spillovers: 0,
            total_retries: 0,
            halt_reason: None,
            hitl_item_id: None,
            updated_at_ms: Some(2_000),
        })
        .unwrap();

        // Stale Request A (started at v1, step_index=0, watermark=2) finishes later.
        let mut stale_wm = initial_wm;
        stale_wm.add_locked_constraint("Constraint: never leak secrets.");
        stale_wm.add_verified_fact("turn-2 fact");

        let updated = commit_chat_checkpoint_cas(
            &mut db,
            run_id,
            0,
            &"a".repeat(64),
            &stale_wm,
            Some((2, "Stale turn-2 summary", 0)),
        )
        .unwrap();

        assert_eq!(updated.version, 3);
        // Must NOT roll back step_index from 6 to 1.
        assert_eq!(updated.step_index, 6);

        let final_wm = WorkingMemory::from_json(&updated.working_memory_json).unwrap();
        // Must NOT roll back compacted_through_turn or overwrite newer rolling_chat_summary.
        assert_eq!(final_wm.compacted_through_turn, 6);
        assert_eq!(
            final_wm.rolling_chat_summary.as_deref(),
            Some("Newer turn-6 summary")
        );
        // Must preserve newer B entries AND merge in unique A entries without duplicates.
        assert!(final_wm
            .locked_constraints
            .contains(&"Rule: keep responses concise.".to_owned()));
        assert!(final_wm
            .locked_constraints
            .contains(&"Rule: cite exact line numbers.".to_owned()));
        assert!(final_wm
            .locked_constraints
            .contains(&"Constraint: never leak secrets.".to_owned()));
        assert!(final_wm.verified_facts.contains(&"turn-6 fact".to_owned()));
        assert!(final_wm.verified_facts.contains(&"turn-2 fact".to_owned()));
        // Stale compact:chat digest must NOT be appended.
        assert_eq!(final_wm.completed_digests.len(), 1);
        assert_eq!(
            final_wm.completed_digests[0].takeaway,
            "Compacted chat through turn 6"
        );
    }

    #[test]
    fn distill_request_body_gates_chat_template_kwargs() {
        let with_kwargs = build_distill_request_body("llama-m", "hi", true);
        assert_eq!(
            with_kwargs["chat_template_kwargs"]["enable_thinking"],
            false
        );

        let without_kwargs = build_distill_request_body("strata-m", "hi", false);
        assert!(without_kwargs.get("chat_template_kwargs").is_none());
        assert_eq!(without_kwargs["model"], "strata-m");
    }
}
