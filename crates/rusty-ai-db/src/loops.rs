use crate::db::{table_exists, StateDb};
use crate::error::DbError;
use rusqlite::{params, Row, Transaction, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAX_LOOP_LIST_LIMIT: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopMode {
    Chat,
    Explore,
    Heartbeat,
    Reflect,
    Brief,
    Task,
}

impl LoopMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Explore => "explore",
            Self::Heartbeat => "heartbeat",
            Self::Reflect => "reflect",
            Self::Brief => "brief",
            Self::Task => "task",
        }
    }
}

impl fmt::Display for LoopMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LoopMode {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "chat" => Ok(Self::Chat),
            "explore" => Ok(Self::Explore),
            "heartbeat" => Ok(Self::Heartbeat),
            "reflect" => Ok(Self::Reflect),
            "brief" => Ok(Self::Brief),
            "task" => Ok(Self::Task),
            other => Err(DbError::ValidationError(format!(
                "invalid loop mode '{other}' (expected chat, explore, heartbeat, reflect, brief, or task)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopStatus {
    Running,
    WaitingUser,
    PausedHitl,
    Completed,
    SkippedPrecheck,
    HaltedBudget,
    HaltedBreaker,
    Failed,
}

impl LoopStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::WaitingUser => "waiting_user",
            Self::PausedHitl => "paused_hitl",
            Self::Completed => "completed",
            Self::SkippedPrecheck => "skipped_precheck",
            Self::HaltedBudget => "halted_budget",
            Self::HaltedBreaker => "halted_breaker",
            Self::Failed => "failed",
        }
    }
}

impl fmt::Display for LoopStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LoopStatus {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "running" => Ok(Self::Running),
            "waiting_user" => Ok(Self::WaitingUser),
            "paused_hitl" => Ok(Self::PausedHitl),
            "completed" => Ok(Self::Completed),
            "skipped_precheck" => Ok(Self::SkippedPrecheck),
            "halted_budget" => Ok(Self::HaltedBudget),
            "halted_breaker" => Ok(Self::HaltedBreaker),
            "failed" => Ok(Self::Failed),
            other => Err(DbError::ValidationError(format!(
                "invalid loop status '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopRun {
    pub run_id: String,
    pub session_id: Option<String>,
    pub mode: LoopMode,
    pub status: LoopStatus,
    pub version: i64,
    pub step_index: i64,
    pub max_steps: i64,
    pub active_step_token_cap: i64,
    pub static_prefix_sha256: String,
    pub working_memory_json: String,
    pub rot_score: Option<i64>,
    pub avg_kv_hit_rate_bps: Option<i64>,
    pub total_spillovers: i64,
    pub total_retries: i64,
    pub halt_reason: Option<String>,
    pub hitl_item_id: Option<i64>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub finished_at_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopStep {
    pub id: i64,
    pub run_id: String,
    pub step_index: i64,
    pub stage: String,
    pub action_sig: Option<String>,
    pub outcome: String,
    pub trace_id: Option<i64>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub kv_hit_rate_bps: Option<i64>,
    pub prefix_stable: bool,
    pub context_fill_bps: Option<i64>,
    pub ttft_ms: Option<i64>,
    pub total_ms: Option<i64>,
    pub free_vram_mib: Option<i64>,
    pub spillover_count: i64,
    pub truncated_bytes: i64,
    pub repetition_bps: Option<i64>,
    pub goal_retention_bps: Option<i64>,
    pub grounding_ok: bool,
    pub digest_text: Option<String>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopArtifact {
    pub artifact_id: String,
    pub run_id: String,
    pub step_index: i64,
    pub kind: String,
    pub rel_path: String,
    pub sha256: String,
    pub total_bytes: i64,
    pub total_lines: i64,
    pub summary_1line: String,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone)]
pub struct CreateLoopRunRequest {
    pub run_id: String,
    pub session_id: Option<String>,
    pub mode: LoopMode,
    pub status: Option<LoopStatus>,
    pub max_steps: i64,
    pub active_step_token_cap: i64,
    pub static_prefix_sha256: String,
    pub working_memory_json: String,
    pub created_at_ms: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct ListLoopRunsFilter {
    pub status: Option<LoopStatus>,
    pub session_id: Option<String>,
    pub limit: usize,
}

impl Default for ListLoopRunsFilter {
    fn default() -> Self {
        Self {
            status: None,
            session_id: None,
            limit: 50,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CheckpointLoopRunRequest {
    pub run_id: String,
    pub expected_version: i64,
    pub status: Option<LoopStatus>,
    pub step_index: i64,
    pub static_prefix_sha256: Option<String>,
    pub working_memory_json: String,
    pub total_spillovers: i64,
    pub total_retries: i64,
    pub halt_reason: Option<String>,
    pub hitl_item_id: Option<i64>,
    pub updated_at_ms: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct FinishLoopRunRequest {
    pub run_id: String,
    pub status: LoopStatus,
    pub expected_version: Option<i64>,
    pub rot_score: Option<i64>,
    pub avg_kv_hit_rate_bps: Option<i64>,
    pub halt_reason: Option<String>,
    pub hitl_item_id: Option<i64>,
    pub finished_at_ms: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct InsertLoopStepRequest {
    pub run_id: String,
    pub step_index: i64,
    pub stage: String,
    pub action_sig: Option<String>,
    pub outcome: String,
    pub trace_id: Option<i64>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub kv_hit_rate_bps: Option<i64>,
    pub prefix_stable: bool,
    pub context_fill_bps: Option<i64>,
    pub ttft_ms: Option<i64>,
    pub total_ms: Option<i64>,
    pub free_vram_mib: Option<i64>,
    pub spillover_count: i64,
    pub truncated_bytes: i64,
    pub repetition_bps: Option<i64>,
    pub goal_retention_bps: Option<i64>,
    pub grounding_ok: bool,
    pub digest_text: Option<String>,
    pub created_at_ms: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct InsertLoopArtifactRequest {
    pub artifact_id: String,
    pub run_id: String,
    pub step_index: i64,
    pub kind: String,
    pub rel_path: String,
    pub sha256: String,
    pub total_bytes: i64,
    pub total_lines: i64,
    pub summary_1line: String,
    pub created_at_ms: Option<i64>,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn require_non_empty<'a>(val: &'a str, field: &str) -> Result<&'a str, DbError> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Err(DbError::ValidationError(format!(
            "{field} must not be empty"
        )));
    }
    Ok(trimmed)
}

fn validate_range(val: Option<i64>, min: i64, max: i64, field: &str) -> Result<(), DbError> {
    if let Some(v) = val {
        if !(min..=max).contains(&v) {
            return Err(DbError::ValidationError(format!(
                "{field} must be in {min}..={max}, got {v}"
            )));
        }
    }
    Ok(())
}

fn row_to_loop_run(row: &Row<'_>) -> Result<LoopRun, DbError> {
    let mode_raw: String = row.get(2)?;
    let status_raw: String = row.get(3)?;
    Ok(LoopRun {
        run_id: row.get(0)?,
        session_id: row.get(1)?,
        mode: LoopMode::from_str(&mode_raw)?,
        status: LoopStatus::from_str(&status_raw)?,
        version: row.get(4)?,
        step_index: row.get(5)?,
        max_steps: row.get(6)?,
        active_step_token_cap: row.get(7)?,
        static_prefix_sha256: row.get(8)?,
        working_memory_json: row.get(9)?,
        rot_score: row.get(10)?,
        avg_kv_hit_rate_bps: row.get(11)?,
        total_spillovers: row.get(12)?,
        total_retries: row.get(13)?,
        halt_reason: row.get(14)?,
        hitl_item_id: row.get(15)?,
        created_at_ms: row.get(16)?,
        updated_at_ms: row.get(17)?,
        finished_at_ms: row.get(18)?,
    })
}

fn row_to_loop_step(row: &Row<'_>) -> Result<LoopStep, DbError> {
    let prefix_stable_int: i64 = row.get(11)?;
    let grounding_ok_int: i64 = row.get(20)?;
    Ok(LoopStep {
        id: row.get(0)?,
        run_id: row.get(1)?,
        step_index: row.get(2)?,
        stage: row.get(3)?,
        action_sig: row.get(4)?,
        outcome: row.get(5)?,
        trace_id: row.get(6)?,
        prompt_tokens: row.get(7)?,
        completion_tokens: row.get(8)?,
        cached_tokens: row.get(9)?,
        kv_hit_rate_bps: row.get(10)?,
        prefix_stable: prefix_stable_int != 0,
        context_fill_bps: row.get(12)?,
        ttft_ms: row.get(13)?,
        total_ms: row.get(14)?,
        free_vram_mib: row.get(15)?,
        spillover_count: row.get(16)?,
        truncated_bytes: row.get(17)?,
        repetition_bps: row.get(18)?,
        goal_retention_bps: row.get(19)?,
        grounding_ok: grounding_ok_int != 0,
        digest_text: row.get(21)?,
        created_at_ms: row.get(22)?,
    })
}

fn row_to_loop_artifact(row: &Row<'_>) -> Result<LoopArtifact, DbError> {
    Ok(LoopArtifact {
        artifact_id: row.get(0)?,
        run_id: row.get(1)?,
        step_index: row.get(2)?,
        kind: row.get(3)?,
        rel_path: row.get(4)?,
        sha256: row.get(5)?,
        total_bytes: row.get(6)?,
        total_lines: row.get(7)?,
        summary_1line: row.get(8)?,
        created_at_ms: row.get(9)?,
    })
}

const LOOP_RUN_COLS: &str = "run_id, session_id, mode, status, version, step_index, max_steps,
    active_step_token_cap, static_prefix_sha256, working_memory_json,
    rot_score, avg_kv_hit_rate_bps, total_spillovers, total_retries,
    halt_reason, hitl_item_id, created_at_ms, updated_at_ms, finished_at_ms";

const LOOP_STEP_COLS: &str = "id, run_id, step_index, stage, action_sig, outcome, trace_id,
    prompt_tokens, completion_tokens, cached_tokens, kv_hit_rate_bps,
    prefix_stable, context_fill_bps, ttft_ms, total_ms, free_vram_mib,
    spillover_count, truncated_bytes, repetition_bps, goal_retention_bps,
    grounding_ok, digest_text, created_at_ms";

const LOOP_ARTIFACT_COLS: &str = "artifact_id, run_id, step_index, kind, rel_path, sha256,
    total_bytes, total_lines, summary_1line, created_at_ms";

fn fetch_loop_run_tx(tx: &Transaction<'_>, run_id: &str) -> Result<LoopRun, DbError> {
    let mut stmt = tx.prepare(&format!(
        "SELECT {LOOP_RUN_COLS} FROM loop_runs WHERE run_id = ?1;"
    ))?;
    let mut rows = stmt.query(params![run_id])?;
    let Some(row) = rows.next()? else {
        return Err(DbError::NotFound {
            entity: "loop_run",
            id: run_id.to_owned(),
        });
    };
    row_to_loop_run(row)
}

impl StateDb {
    pub fn create_loop_run(&mut self, req: CreateLoopRunRequest) -> Result<LoopRun, DbError> {
        self.ensure_writable()?;
        let run_id = require_non_empty(&req.run_id, "loop_run.run_id")?;
        let sha = require_non_empty(&req.static_prefix_sha256, "loop_run.static_prefix_sha256")?;
        let wm = require_non_empty(&req.working_memory_json, "loop_run.working_memory_json")?;
        if req.max_steps < 1 {
            return Err(DbError::ValidationError(format!(
                "loop_run.max_steps must be >= 1, got {}",
                req.max_steps
            )));
        }
        if req.active_step_token_cap < 1 {
            return Err(DbError::ValidationError(format!(
                "loop_run.active_step_token_cap must be >= 1, got {}",
                req.active_step_token_cap
            )));
        }

        let created_at_ms = req.created_at_ms.unwrap_or_else(now_ms);
        let status = req.status.unwrap_or(LoopStatus::Running);
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO loop_runs (
                run_id, session_id, mode, status, version, step_index, max_steps,
                active_step_token_cap, static_prefix_sha256, working_memory_json,
                total_spillovers, total_retries, created_at_ms, updated_at_ms
            ) VALUES (?1, ?2, ?3, ?4, 1, 0, ?5, ?6, ?7, ?8, 0, 0, ?9, ?9);",
            params![
                run_id,
                req.session_id.as_deref(),
                req.mode.as_str(),
                status.as_str(),
                req.max_steps,
                req.active_step_token_cap,
                sha,
                wm,
                created_at_ms,
            ],
        )?;
        let run = fetch_loop_run_tx(&tx, run_id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(run)
    }

    pub fn get_loop_run(&self, run_id: &str) -> Result<LoopRun, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "loop_runs")? {
            return Err(DbError::NotFound {
                entity: "loop_run",
                id: run_id.to_owned(),
            });
        }
        let mut stmt = self.conn().prepare(&format!(
            "SELECT {LOOP_RUN_COLS} FROM loop_runs WHERE run_id = ?1;"
        ))?;
        let mut rows = stmt.query(params![run_id])?;
        let Some(row) = rows.next()? else {
            return Err(DbError::NotFound {
                entity: "loop_run",
                id: run_id.to_owned(),
            });
        };
        row_to_loop_run(row)
    }

    pub fn list_loop_runs(&self, filter: ListLoopRunsFilter) -> Result<Vec<LoopRun>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "loop_runs")? {
            return Ok(Vec::new());
        }
        let limit = filter.limit.clamp(1, MAX_LOOP_LIST_LIMIT) as i64;
        let mut runs = Vec::new();
        match (filter.status, filter.session_id.as_deref()) {
            (Some(status), Some(session_id)) => {
                let mut stmt = self.conn().prepare(&format!(
                    "SELECT {LOOP_RUN_COLS} FROM loop_runs
                     WHERE status = ?1 AND session_id = ?2
                     ORDER BY updated_at_ms DESC, run_id DESC LIMIT ?3;"
                ))?;
                let mut rows = stmt.query(params![status.as_str(), session_id, limit])?;
                while let Some(row) = rows.next()? {
                    runs.push(row_to_loop_run(row)?);
                }
            }
            (Some(status), None) => {
                let mut stmt = self.conn().prepare(&format!(
                    "SELECT {LOOP_RUN_COLS} FROM loop_runs
                     WHERE status = ?1
                     ORDER BY updated_at_ms DESC, run_id DESC LIMIT ?2;"
                ))?;
                let mut rows = stmt.query(params![status.as_str(), limit])?;
                while let Some(row) = rows.next()? {
                    runs.push(row_to_loop_run(row)?);
                }
            }
            (None, Some(session_id)) => {
                let mut stmt = self.conn().prepare(&format!(
                    "SELECT {LOOP_RUN_COLS} FROM loop_runs
                     WHERE session_id = ?1
                     ORDER BY updated_at_ms DESC, run_id DESC LIMIT ?2;"
                ))?;
                let mut rows = stmt.query(params![session_id, limit])?;
                while let Some(row) = rows.next()? {
                    runs.push(row_to_loop_run(row)?);
                }
            }
            (None, None) => {
                let mut stmt = self.conn().prepare(&format!(
                    "SELECT {LOOP_RUN_COLS} FROM loop_runs
                     ORDER BY updated_at_ms DESC, run_id DESC LIMIT ?1;"
                ))?;
                let mut rows = stmt.query(params![limit])?;
                while let Some(row) = rows.next()? {
                    runs.push(row_to_loop_run(row)?);
                }
            }
        }
        Ok(runs)
    }

    pub fn checkpoint_loop_run(
        &mut self,
        req: CheckpointLoopRunRequest,
    ) -> Result<LoopRun, DbError> {
        self.ensure_writable()?;
        let run_id = require_non_empty(&req.run_id, "loop_run.run_id")?;
        let wm = require_non_empty(&req.working_memory_json, "loop_run.working_memory_json")?;
        if req.step_index < 0 {
            return Err(DbError::ValidationError(format!(
                "loop_run.step_index must be >= 0, got {}",
                req.step_index
            )));
        }
        if req.total_spillovers < 0 || req.total_retries < 0 {
            return Err(DbError::ValidationError(
                "loop_run spillover and retry totals must be >= 0".to_owned(),
            ));
        }

        let updated_at_ms = req.updated_at_ms.unwrap_or_else(now_ms);
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = fetch_loop_run_tx(&tx, run_id)?;
        if current.version != req.expected_version {
            return Err(DbError::LoopVersionConflict {
                run_id: run_id.to_owned(),
                expected: req.expected_version,
                actual: current.version,
            });
        }

        let next_status = req.status.unwrap_or(current.status);
        let next_sha = req
            .static_prefix_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&current.static_prefix_sha256);

        let affected = tx.execute(
            "UPDATE loop_runs
             SET status = ?1,
                 version = version + 1,
                 step_index = ?2,
                 static_prefix_sha256 = ?3,
                 working_memory_json = ?4,
                 total_spillovers = ?5,
                 total_retries = ?6,
                 halt_reason = ?7,
                 hitl_item_id = ?8,
                 updated_at_ms = ?9
             WHERE run_id = ?10 AND version = ?11;",
            params![
                next_status.as_str(),
                req.step_index,
                next_sha,
                wm,
                req.total_spillovers,
                req.total_retries,
                req.halt_reason.as_deref(),
                req.hitl_item_id,
                updated_at_ms,
                run_id,
                req.expected_version,
            ],
        )?;
        if affected == 0 {
            return Err(DbError::LoopVersionConflict {
                run_id: run_id.to_owned(),
                expected: req.expected_version,
                actual: current.version,
            });
        }

        let updated = fetch_loop_run_tx(&tx, run_id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(updated)
    }

    pub fn finish_loop_run(&mut self, req: FinishLoopRunRequest) -> Result<LoopRun, DbError> {
        self.ensure_writable()?;
        let run_id = require_non_empty(&req.run_id, "loop_run.run_id")?;
        if req.status == LoopStatus::Running {
            return Err(DbError::ValidationError(
                "finish_loop_run requires a non-running status".to_owned(),
            ));
        }
        validate_range(req.rot_score, 0, 100, "loop_run.rot_score")?;
        validate_range(
            req.avg_kv_hit_rate_bps,
            0,
            10_000,
            "loop_run.avg_kv_hit_rate_bps",
        )?;

        let finished_at_ms = req.finished_at_ms.unwrap_or_else(now_ms);
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = fetch_loop_run_tx(&tx, run_id)?;
        let expected_version = req.expected_version.unwrap_or(current.version);
        if current.version != expected_version {
            return Err(DbError::LoopVersionConflict {
                run_id: run_id.to_owned(),
                expected: expected_version,
                actual: current.version,
            });
        }

        tx.execute(
            "UPDATE loop_runs
             SET status = ?1,
                 version = version + 1,
                 rot_score = ?2,
                 avg_kv_hit_rate_bps = ?3,
                 halt_reason = ?4,
                 hitl_item_id = ?5,
                 updated_at_ms = ?6,
                 finished_at_ms = ?6
             WHERE run_id = ?7 AND version = ?8;",
            params![
                req.status.as_str(),
                req.rot_score,
                req.avg_kv_hit_rate_bps,
                req.halt_reason.as_deref(),
                req.hitl_item_id,
                finished_at_ms,
                run_id,
                expected_version,
            ],
        )?;
        let updated = fetch_loop_run_tx(&tx, run_id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(updated)
    }

    pub fn delete_loop_run(&mut self, run_id: &str) -> Result<bool, DbError> {
        self.ensure_writable()?;
        let affected = self
            .conn_mut()
            .execute("DELETE FROM loop_runs WHERE run_id = ?1;", params![run_id])?;
        self.harden_if_file_backed()?;
        Ok(affected > 0)
    }

    pub fn insert_loop_step(&mut self, req: InsertLoopStepRequest) -> Result<LoopStep, DbError> {
        self.ensure_writable()?;
        let run_id = require_non_empty(&req.run_id, "loop_step.run_id")?;
        let stage = require_non_empty(&req.stage, "loop_step.stage")?;
        let outcome = require_non_empty(&req.outcome, "loop_step.outcome")?;
        if req.step_index < 0 {
            return Err(DbError::ValidationError(format!(
                "loop_step.step_index must be >= 0, got {}",
                req.step_index
            )));
        }

        let created_at_ms = req.created_at_ms.unwrap_or_else(now_ms);
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO loop_steps (
                run_id, step_index, stage, action_sig, outcome, trace_id,
                prompt_tokens, completion_tokens, cached_tokens, kv_hit_rate_bps,
                prefix_stable, context_fill_bps, ttft_ms, total_ms, free_vram_mib,
                spillover_count, truncated_bytes, repetition_bps, goal_retention_bps,
                grounding_ok, digest_text, created_at_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22);",
            params![
                run_id,
                req.step_index,
                stage,
                req.action_sig.as_deref(),
                outcome,
                req.trace_id,
                req.prompt_tokens,
                req.completion_tokens,
                req.cached_tokens,
                req.kv_hit_rate_bps,
                if req.prefix_stable { 1 } else { 0 },
                req.context_fill_bps,
                req.ttft_ms,
                req.total_ms,
                req.free_vram_mib,
                req.spillover_count,
                req.truncated_bytes,
                req.repetition_bps,
                req.goal_retention_bps,
                if req.grounding_ok { 1 } else { 0 },
                req.digest_text.as_deref(),
                created_at_ms,
            ],
        )?;
        let id = tx.last_insert_rowid();
        let mut stmt = tx.prepare(&format!(
            "SELECT {LOOP_STEP_COLS} FROM loop_steps WHERE id = ?1;"
        ))?;
        let mut rows = stmt.query(params![id])?;
        let row = rows.next()?.ok_or_else(|| DbError::NotFound {
            entity: "loop_step",
            id: id.to_string(),
        })?;
        let step = row_to_loop_step(row)?;
        drop(rows);
        drop(stmt);
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(step)
    }

    pub fn list_loop_steps(
        &self,
        run_id: &str,
        limit: Option<usize>,
    ) -> Result<Vec<LoopStep>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "loop_steps")? {
            return Ok(Vec::new());
        }
        let mut steps = Vec::new();
        if let Some(lim) = limit {
            let lim = lim.clamp(1, MAX_LOOP_LIST_LIMIT * 5) as i64;
            let mut stmt = self.conn().prepare(&format!(
                "SELECT {LOOP_STEP_COLS} FROM loop_steps
                 WHERE run_id = ?1
                 ORDER BY step_index ASC, id ASC LIMIT ?2;"
            ))?;
            let mut rows = stmt.query(params![run_id, lim])?;
            while let Some(row) = rows.next()? {
                steps.push(row_to_loop_step(row)?);
            }
        } else {
            let mut stmt = self.conn().prepare(&format!(
                "SELECT {LOOP_STEP_COLS} FROM loop_steps
                 WHERE run_id = ?1
                 ORDER BY step_index ASC, id ASC;"
            ))?;
            let mut rows = stmt.query(params![run_id])?;
            while let Some(row) = rows.next()? {
                steps.push(row_to_loop_step(row)?);
            }
        }
        Ok(steps)
    }

    pub fn insert_loop_artifact(
        &mut self,
        req: InsertLoopArtifactRequest,
    ) -> Result<LoopArtifact, DbError> {
        self.ensure_writable()?;
        let artifact_id = require_non_empty(&req.artifact_id, "loop_artifact.artifact_id")?;
        let run_id = require_non_empty(&req.run_id, "loop_artifact.run_id")?;
        let kind = require_non_empty(&req.kind, "loop_artifact.kind")?;
        let rel_path = require_non_empty(&req.rel_path, "loop_artifact.rel_path")?;
        let sha256 = require_non_empty(&req.sha256, "loop_artifact.sha256")?;
        let summary_1line = require_non_empty(&req.summary_1line, "loop_artifact.summary_1line")?;
        if req.step_index < 0 || req.total_bytes < 0 || req.total_lines < 0 {
            return Err(DbError::ValidationError(
                "loop_artifact step_index, total_bytes, and total_lines must be >= 0".to_owned(),
            ));
        }

        let created_at_ms = req.created_at_ms.unwrap_or_else(now_ms);
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO loop_artifacts (
                artifact_id, run_id, step_index, kind, rel_path, sha256,
                total_bytes, total_lines, summary_1line, created_at_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10);",
            params![
                artifact_id,
                run_id,
                req.step_index,
                kind,
                rel_path,
                sha256,
                req.total_bytes,
                req.total_lines,
                summary_1line,
                created_at_ms,
            ],
        )?;
        let mut stmt = tx.prepare(&format!(
            "SELECT {LOOP_ARTIFACT_COLS} FROM loop_artifacts WHERE artifact_id = ?1;"
        ))?;
        let mut rows = stmt.query(params![artifact_id])?;
        let row = rows.next()?.ok_or_else(|| DbError::NotFound {
            entity: "loop_artifact",
            id: artifact_id.to_owned(),
        })?;
        let art = row_to_loop_artifact(row)?;
        drop(rows);
        drop(stmt);
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(art)
    }

    pub fn get_loop_artifact(&self, artifact_id: &str) -> Result<LoopArtifact, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "loop_artifacts")? {
            return Err(DbError::NotFound {
                entity: "loop_artifact",
                id: artifact_id.to_owned(),
            });
        }
        let mut stmt = self.conn().prepare(&format!(
            "SELECT {LOOP_ARTIFACT_COLS} FROM loop_artifacts WHERE artifact_id = ?1;"
        ))?;
        let mut rows = stmt.query(params![artifact_id])?;
        let Some(row) = rows.next()? else {
            return Err(DbError::NotFound {
                entity: "loop_artifact",
                id: artifact_id.to_owned(),
            });
        };
        row_to_loop_artifact(row)
    }

    pub fn list_loop_artifacts(&self, run_id: &str) -> Result<Vec<LoopArtifact>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "loop_artifacts")? {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn().prepare(&format!(
            "SELECT {LOOP_ARTIFACT_COLS} FROM loop_artifacts
             WHERE run_id = ?1
             ORDER BY step_index ASC, artifact_id ASC;"
        ))?;
        let mut rows = stmt.query(params![run_id])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(row_to_loop_artifact(row)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::WRITE_FLOOR_KEY;
    use tempfile::TempDir;

    fn sample_run(run_id: &str, session_id: Option<&str>) -> CreateLoopRunRequest {
        CreateLoopRunRequest {
            run_id: run_id.to_owned(),
            session_id: session_id.map(str::to_owned),
            mode: LoopMode::Explore,
            status: Some(LoopStatus::Running),
            max_steps: 4,
            active_step_token_cap: 16_384,
            static_prefix_sha256: "a".repeat(64),
            working_memory_json: r#"{"goal_anchor":"verify s2"}"#.to_owned(),
            created_at_ms: Some(1_000),
        }
    }

    #[test]
    fn loop_run_lifecycle_checkpoint_conflict_and_cascade_delete() {
        let mut db = StateDb::open_in_memory().unwrap();
        let created = db
            .create_loop_run(sample_run("run-1", Some("sess-1")))
            .unwrap();
        assert_eq!(created.version, 1);
        assert_eq!(created.status, LoopStatus::Running);
        assert_eq!(created.step_index, 0);

        let _other = db
            .create_loop_run(sample_run("run-2", Some("sess-2")))
            .unwrap();
        let by_sess = db
            .list_loop_runs(ListLoopRunsFilter {
                status: Some(LoopStatus::Running),
                session_id: Some("sess-1".to_owned()),
                limit: 10,
            })
            .unwrap();
        assert_eq!(by_sess.len(), 1);
        assert_eq!(by_sess[0].run_id, "run-1");

        // Valid checkpoint increments version 1 -> 2.
        let ckpt = db
            .checkpoint_loop_run(CheckpointLoopRunRequest {
                run_id: "run-1".to_owned(),
                expected_version: 1,
                status: Some(LoopStatus::Running),
                step_index: 1,
                static_prefix_sha256: None,
                working_memory_json: r#"{"goal_anchor":"verify s2","step":1}"#.to_owned(),
                total_spillovers: 1,
                total_retries: 0,
                halt_reason: None,
                hitl_item_id: None,
                updated_at_ms: Some(2_000),
            })
            .unwrap();
        assert_eq!(ckpt.version, 2);
        assert_eq!(ckpt.step_index, 1);
        assert_eq!(ckpt.total_spillovers, 1);

        // Stale version conflict must error and NOT mutate DB.
        let err = db
            .checkpoint_loop_run(CheckpointLoopRunRequest {
                run_id: "run-1".to_owned(),
                expected_version: 1,
                status: Some(LoopStatus::Failed),
                step_index: 99,
                static_prefix_sha256: None,
                working_memory_json: r#"{"corrupted":true}"#.to_owned(),
                total_spillovers: 99,
                total_retries: 99,
                halt_reason: Some("stale write".to_owned()),
                hitl_item_id: None,
                updated_at_ms: Some(9_000),
            })
            .unwrap_err();
        assert!(matches!(
            err,
            DbError::LoopVersionConflict {
                ref run_id,
                expected: 1,
                actual: 2
            } if run_id == "run-1"
        ));
        let unchanged = db.get_loop_run("run-1").unwrap();
        assert_eq!(unchanged.version, 2);
        assert_eq!(unchanged.step_index, 1);
        assert_eq!(unchanged.status, LoopStatus::Running);

        // Insert step & artifact linked to run-1.
        let step = db
            .insert_loop_step(InsertLoopStepRequest {
                run_id: "run-1".to_owned(),
                step_index: 1,
                stage: "plan".to_owned(),
                action_sig: Some("fetch:https://example.com".to_owned()),
                outcome: "ok".to_owned(),
                trace_id: None,
                prompt_tokens: Some(1200),
                completion_tokens: Some(150),
                cached_tokens: Some(900),
                kv_hit_rate_bps: Some(7500),
                prefix_stable: true,
                context_fill_bps: Some(732),
                ttft_ms: Some(180),
                total_ms: Some(640),
                free_vram_mib: Some(9100),
                spillover_count: 1,
                truncated_bytes: 4096,
                repetition_bps: Some(120),
                goal_retention_bps: Some(9500),
                grounding_ok: true,
                digest_text: Some("Fetched summary".to_owned()),
                created_at_ms: Some(2_100),
            })
            .unwrap();
        assert_eq!(step.cached_tokens, Some(900));
        assert_eq!(db.list_loop_steps("run-1", None).unwrap().len(), 1);

        let art = db
            .insert_loop_artifact(InsertLoopArtifactRequest {
                artifact_id: "art_001".to_owned(),
                run_id: "run-1".to_owned(),
                step_index: 1,
                kind: "web_fetch".to_owned(),
                rel_path: "data/artifacts/run-1/step-01-deadbeef.txt".to_owned(),
                sha256: "b".repeat(64),
                total_bytes: 8192,
                total_lines: 120,
                summary_1line: "Fetched documentation page".to_owned(),
                created_at_ms: Some(2_200),
            })
            .unwrap();
        assert_eq!(db.get_loop_artifact("art_001").unwrap(), art);
        assert_eq!(db.list_loop_artifacts("run-1").unwrap().len(), 1);

        // Finish run-1 cleanly.
        let finished = db
            .finish_loop_run(FinishLoopRunRequest {
                run_id: "run-1".to_owned(),
                status: LoopStatus::Completed,
                expected_version: Some(2),
                rot_score: Some(8),
                avg_kv_hit_rate_bps: Some(7500),
                halt_reason: None,
                hitl_item_id: None,
                finished_at_ms: Some(3_000),
            })
            .unwrap();
        assert_eq!(finished.version, 3);
        assert_eq!(finished.status, LoopStatus::Completed);
        assert_eq!(finished.rot_score, Some(8));
        assert_eq!(finished.finished_at_ms, Some(3_000));

        // Deleting run-1 cascades to loop_steps and loop_artifacts.
        assert!(db.delete_loop_run("run-1").unwrap());
        assert!(matches!(
            db.get_loop_run("run-1"),
            Err(DbError::NotFound {
                entity: "loop_run",
                ..
            })
        ));
        assert!(db.list_loop_steps("run-1", None).unwrap().is_empty());
        assert!(db.list_loop_artifacts("run-1").unwrap().is_empty());
        assert!(matches!(
            db.get_loop_artifact("art_001"),
            Err(DbError::NotFound {
                entity: "loop_artifact",
                ..
            })
        ));
    }

    #[test]
    fn write_floor_newer_blocks_loop_writes() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("state.db");
        {
            let db = StateDb::open(&db_path).unwrap();
            db.conn()
                .execute(
                    "UPDATE schema_meta SET value = '99' WHERE key = ?1;",
                    params![WRITE_FLOOR_KEY],
                )
                .unwrap();
        }

        let mut ro = StateDb::open(&db_path).unwrap();
        assert!(ro.is_read_only());
        assert!(ro
            .list_loop_runs(ListLoopRunsFilter::default())
            .unwrap()
            .is_empty());
        let err = ro.create_loop_run(sample_run("blocked", None)).unwrap_err();
        assert!(matches!(
            err,
            DbError::SchemaWriteFloorTooNew {
                db_write_floor: 99,
                supported_version: crate::schema::SUPPORTED_SCHEMA_VERSION
            }
        ));
    }
}
