use crate::db::StateDb;
use crate::error::DbError;
use rusqlite::{params, Row, Transaction, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

pub const FUTURE_SLOT_SKEW_MS: i64 = 60_000;
pub const DEFAULT_STALE_DISPATCH_MS: i64 = 15 * 60_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProactiveRunState {
    Pending,
    Dispatching,
    Completed,
    SkippedPrecheck,
    Stranded,
    Failed,
    Superseded,
}

impl ProactiveRunState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Dispatching => "dispatching",
            Self::Completed => "completed",
            Self::SkippedPrecheck => "skipped_precheck",
            Self::Stranded => "stranded",
            Self::Failed => "failed",
            Self::Superseded => "superseded",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed
                | Self::SkippedPrecheck
                | Self::Stranded
                | Self::Failed
                | Self::Superseded
        )
    }
}

impl fmt::Display for ProactiveRunState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProactiveRunState {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pending" => Ok(Self::Pending),
            "dispatching" => Ok(Self::Dispatching),
            "completed" => Ok(Self::Completed),
            "skipped_precheck" => Ok(Self::SkippedPrecheck),
            "stranded" => Ok(Self::Stranded),
            "failed" => Ok(Self::Failed),
            "superseded" => Ok(Self::Superseded),
            other => Err(DbError::ValidationError(format!(
                "invalid proactive run state '{other}' (expected pending, dispatching, completed, skipped_precheck, stranded, failed, or superseded)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProactiveRun {
    pub id: i64,
    pub job_name: String,
    pub scheduled_for_ms: i64,
    pub state: ProactiveRunState,
    pub precheck_exit: Option<i32>,
    pub summary: Option<String>,
    pub quiet: bool,
    pub created_at_ms: i64,
    pub finished_at_ms: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct CreateProactiveRunRequest {
    pub job_name: String,
    pub scheduled_for_ms: i64,
    pub initial_state: ProactiveRunState,
    pub summary: Option<String>,
    pub created_at_ms: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct TransitionProactiveRunRequest {
    pub id: i64,
    pub expected_from: Option<ProactiveRunState>,
    pub to_state: ProactiveRunState,
    pub precheck_exit: Option<i32>,
    pub summary: Option<String>,
    pub quiet: Option<bool>,
    pub finished_at_ms: Option<i64>,
}

#[derive(Debug, Clone, Default)]
pub struct ListProactiveRunsFilter {
    pub job_name: Option<String>,
    pub state: Option<ProactiveRunState>,
    pub limit: usize,
}

#[derive(Debug, Clone)]
pub struct CatchUpRequest {
    pub job_name: String,
    pub now_ms: i64,
    pub grace_window_ms: i64,
    pub owed_slots_ms: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatchUpDecision {
    pub claimed_run: Option<ProactiveRun>,
    pub stranded_dispatching_ids: Vec<i64>,
    pub collapsed_pending_ids: Vec<i64>,
    pub expired_pending_ids: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LiveSlotClaim {
    Claimed {
        run: ProactiveRun,
        stranded_stale_ids: Vec<i64>,
        collapsed_pending_ids: Vec<i64>,
        expired_pending_ids: Vec<i64>,
    },
    AlreadyRunning {
        active_run: ProactiveRun,
    },
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn row_to_proactive_run(row: &Row<'_>) -> Result<ProactiveRun, DbError> {
    let state_raw: String = row.get(3)?;
    let quiet_int: i64 = row.get(6)?;
    Ok(ProactiveRun {
        id: row.get(0)?,
        job_name: row.get(1)?,
        scheduled_for_ms: row.get(2)?,
        state: ProactiveRunState::from_str(&state_raw)?,
        precheck_exit: row.get(4)?,
        summary: row.get(5)?,
        quiet: quiet_int != 0,
        created_at_ms: row.get(7)?,
        finished_at_ms: row.get(8)?,
    })
}

fn fetch_run_tx(tx: &Transaction<'_>, id: i64) -> Result<ProactiveRun, DbError> {
    let mut stmt = tx.prepare(
        "SELECT id, job_name, scheduled_for_ms, state, precheck_exit,
                summary, quiet, created_at_ms, finished_at_ms
         FROM proactive_runs WHERE id = ?1;",
    )?;
    let mut rows = stmt.query(params![id])?;
    let Some(row) = rows.next()? else {
        return Err(DbError::NotFound {
            entity: "proactive_run",
            id: id.to_string(),
        });
    };
    row_to_proactive_run(row)
}

impl StateDb {
    pub fn create_proactive_run(
        &mut self,
        req: CreateProactiveRunRequest,
    ) -> Result<ProactiveRun, DbError> {
        self.ensure_writable()?;
        let job_name = req.job_name.trim();
        if job_name.is_empty() {
            return Err(DbError::ValidationError(
                "proactive run job_name must not be empty".to_owned(),
            ));
        }
        if !matches!(
            req.initial_state,
            ProactiveRunState::Pending | ProactiveRunState::Dispatching
        ) {
            return Err(DbError::ValidationError(format!(
                "initial proactive run state must be 'pending' or 'dispatching', got '{}'",
                req.initial_state
            )));
        }
        let created_at_ms = req.created_at_ms.unwrap_or_else(now_ms);
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO proactive_runs (
                job_name, scheduled_for_ms, state, precheck_exit, summary, quiet, created_at_ms, finished_at_ms
             ) VALUES (?1, ?2, ?3, NULL, ?4, 0, ?5, NULL);",
            params![
                job_name,
                req.scheduled_for_ms,
                req.initial_state.as_str(),
                req.summary,
                created_at_ms,
            ],
        )?;
        let id = tx.last_insert_rowid();
        let run = fetch_run_tx(&tx, id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(run)
    }

    pub fn transition_proactive_run(
        &mut self,
        req: TransitionProactiveRunRequest,
    ) -> Result<ProactiveRun, DbError> {
        self.ensure_writable()?;
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = fetch_run_tx(&tx, req.id)?;

        if current.state.is_terminal() {
            return Err(DbError::InvalidTransition {
                from: current.state.as_str().to_owned(),
                to: req.to_state.as_str().to_owned(),
                reason: "proactive run is already in a terminal state".to_owned(),
            });
        }
        if let Some(exp) = req.expected_from {
            if current.state != exp {
                return Err(DbError::InvalidTransition {
                    from: current.state.as_str().to_owned(),
                    to: req.to_state.as_str().to_owned(),
                    reason: format!("expected current state '{}'", exp.as_str()),
                });
            }
        }
        if current.state == ProactiveRunState::Dispatching
            && req.to_state == ProactiveRunState::Pending
        {
            return Err(DbError::InvalidTransition {
                from: current.state.as_str().to_owned(),
                to: req.to_state.as_str().to_owned(),
                reason: "cannot revert a dispatching run back to pending; mark stranded or failed"
                    .to_owned(),
            });
        }

        let precheck_exit = req.precheck_exit.or(current.precheck_exit);
        let summary = req.summary.or(current.summary);
        let quiet = req.quiet.unwrap_or(current.quiet);
        let finished_at_ms = if req.to_state.is_terminal() {
            Some(req.finished_at_ms.unwrap_or_else(now_ms))
        } else {
            None
        };

        tx.execute(
            "UPDATE proactive_runs
             SET state = ?1,
                 precheck_exit = ?2,
                 summary = ?3,
                 quiet = ?4,
                 finished_at_ms = ?5
             WHERE id = ?6;",
            params![
                req.to_state.as_str(),
                precheck_exit,
                summary,
                if quiet { 1 } else { 0 },
                finished_at_ms,
                req.id,
            ],
        )?;
        let updated = fetch_run_tx(&tx, req.id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(updated)
    }

    pub fn get_proactive_run(&self, id: i64) -> Result<ProactiveRun, DbError> {
        let mut stmt = self.conn().prepare(
            "SELECT id, job_name, scheduled_for_ms, state, precheck_exit,
                    summary, quiet, created_at_ms, finished_at_ms
             FROM proactive_runs WHERE id = ?1;",
        )?;
        let mut rows = stmt.query(params![id])?;
        let Some(row) = rows.next()? else {
            return Err(DbError::NotFound {
                entity: "proactive_run",
                id: id.to_string(),
            });
        };
        row_to_proactive_run(row)
    }

    pub fn list_proactive_runs(
        &self,
        filter: ListProactiveRunsFilter,
    ) -> Result<Vec<ProactiveRun>, DbError> {
        let limit = if filter.limit == 0 {
            50
        } else {
            filter.limit.min(crate::curiosity::MAX_LIST_LIMIT)
        } as i64;
        let mut out = Vec::new();
        match (filter.job_name.as_deref(), filter.state) {
            (Some(job), Some(state)) => {
                let mut stmt = self.conn().prepare(
                    "SELECT id, job_name, scheduled_for_ms, state, precheck_exit,
                            summary, quiet, created_at_ms, finished_at_ms
                     FROM proactive_runs
                     WHERE job_name = ?1 AND state = ?2
                     ORDER BY scheduled_for_ms DESC, id DESC
                     LIMIT ?3;",
                )?;
                let mut rows = stmt.query(params![job, state.as_str(), limit])?;
                while let Some(row) = rows.next()? {
                    out.push(row_to_proactive_run(row)?);
                }
            }
            (Some(job), None) => {
                let mut stmt = self.conn().prepare(
                    "SELECT id, job_name, scheduled_for_ms, state, precheck_exit,
                            summary, quiet, created_at_ms, finished_at_ms
                     FROM proactive_runs
                     WHERE job_name = ?1
                     ORDER BY scheduled_for_ms DESC, id DESC
                     LIMIT ?2;",
                )?;
                let mut rows = stmt.query(params![job, limit])?;
                while let Some(row) = rows.next()? {
                    out.push(row_to_proactive_run(row)?);
                }
            }
            (None, Some(state)) => {
                let mut stmt = self.conn().prepare(
                    "SELECT id, job_name, scheduled_for_ms, state, precheck_exit,
                            summary, quiet, created_at_ms, finished_at_ms
                     FROM proactive_runs
                     WHERE state = ?1
                     ORDER BY scheduled_for_ms DESC, id DESC
                     LIMIT ?2;",
                )?;
                let mut rows = stmt.query(params![state.as_str(), limit])?;
                while let Some(row) = rows.next()? {
                    out.push(row_to_proactive_run(row)?);
                }
            }
            (None, None) => {
                let mut stmt = self.conn().prepare(
                    "SELECT id, job_name, scheduled_for_ms, state, precheck_exit,
                            summary, quiet, created_at_ms, finished_at_ms
                     FROM proactive_runs
                     ORDER BY scheduled_for_ms DESC, id DESC
                     LIMIT ?1;",
                )?;
                let mut rows = stmt.query(params![limit])?;
                while let Some(row) = rows.next()? {
                    out.push(row_to_proactive_run(row)?);
                }
            }
        }
        Ok(out)
    }

    /// Single-slot crash/sleep catch-up for a named proactive job:
    /// 1. Marks every interrupted `dispatching` run as `stranded` (never blindly re-runs it).
    /// 2. Deduplicates and inserts any newly owed slots as `pending`.
    /// 3. Claims at most one newest `pending` slot within the grace window into `dispatching`.
    /// 4. Marks all other `pending` slots as `superseded` (collapsed or expired).
    pub fn recover_and_claim_slot(
        &mut self,
        req: CatchUpRequest,
    ) -> Result<CatchUpDecision, DbError> {
        self.ensure_writable()?;
        let job_name = req.job_name.trim().to_owned();
        if job_name.is_empty() {
            return Err(DbError::ValidationError(
                "catch-up job_name must not be empty".to_owned(),
            ));
        }
        if req.grace_window_ms < 0 {
            return Err(DbError::ValidationError(
                "grace_window_ms must be >= 0".to_owned(),
            ));
        }

        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;

        // 1. Mark interrupted dispatching runs as stranded.
        let dispatching_ids: Vec<i64> = {
            let mut stmt = tx.prepare(
                "SELECT id FROM proactive_runs
                 WHERE job_name = ?1 AND state = 'dispatching'
                 ORDER BY id ASC;",
            )?;
            let mapped = stmt.query_map(params![job_name], |r| r.get::<_, i64>(0))?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };
        for run_id in &dispatching_ids {
            tx.execute(
                "UPDATE proactive_runs
                 SET state = 'stranded',
                     summary = COALESCE(summary || '; ', '') || 'interrupted while dispatching; marked stranded on recovery',
                     finished_at_ms = ?1
                 WHERE id = ?2;",
                params![req.now_ms, run_id],
            )?;
        }

        // 2. Insert newly supplied owed slots as pending if not already recorded.
        let existing_slots: HashSet<i64> = {
            let mut stmt = tx.prepare(
                "SELECT scheduled_for_ms FROM proactive_runs WHERE job_name = ?1;",
            )?;
            let mapped = stmt.query_map(params![job_name], |r| r.get::<_, i64>(0))?;
            mapped.collect::<Result<HashSet<_>, _>>()?
        };
        let mut inserted_slots = existing_slots;
        for slot_ms in req.owed_slots_ms {
            if inserted_slots.insert(slot_ms) {
                tx.execute(
                    "INSERT INTO proactive_runs (
                        job_name, scheduled_for_ms, state, precheck_exit, summary, quiet, created_at_ms, finished_at_ms
                     ) VALUES (?1, ?2, 'pending', NULL, 'queued by catch-up', 0, ?3, NULL);",
                    params![job_name, slot_ms, req.now_ms],
                )?;
            }
        }

        // 3. Inspect all pending runs ordered newest-first.
        let pending_rows: Vec<(i64, i64)> = {
            let mut stmt = tx.prepare(
                "SELECT id, scheduled_for_ms FROM proactive_runs
                 WHERE job_name = ?1 AND state = 'pending'
                 ORDER BY scheduled_for_ms DESC, id DESC;",
            )?;
            let mapped = stmt.query_map(params![job_name], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };

        let mut claimed_id: Option<i64> = None;
        let mut collapsed_pending_ids = Vec::new();
        let mut expired_pending_ids = Vec::new();

        for (id, slot_ms) in pending_rows {
            // Leave future pending slots untouched until their scheduled time arrives.
            if slot_ms > req.now_ms.saturating_add(FUTURE_SLOT_SKEW_MS) {
                continue;
            }
            let age_ms = req.now_ms.saturating_sub(slot_ms);
            let within_grace = age_ms <= req.grace_window_ms;

            if claimed_id.is_none() && within_grace {
                tx.execute(
                    "UPDATE proactive_runs
                     SET state = 'dispatching',
                         summary = 'claimed by single-slot catch-up'
                     WHERE id = ?1;",
                    params![id],
                )?;
                claimed_id = Some(id);
            } else if let Some(winner) = claimed_id {
                tx.execute(
                    "UPDATE proactive_runs
                     SET state = 'superseded',
                         quiet = 1,
                         summary = ?1,
                         finished_at_ms = ?2
                     WHERE id = ?3;",
                    params![
                        format!("collapsed by single-slot catch-up (superseded by run #{winner})"),
                        req.now_ms,
                        id,
                    ],
                )?;
                collapsed_pending_ids.push(id);
            } else {
                tx.execute(
                    "UPDATE proactive_runs
                     SET state = 'superseded',
                         quiet = 1,
                         summary = 'expired outside grace window',
                         finished_at_ms = ?1
                     WHERE id = ?2;",
                    params![req.now_ms, id],
                )?;
                expired_pending_ids.push(id);
            }
        }

        let claimed_run = match claimed_id {
            Some(id) => Some(fetch_run_tx(&tx, id)?),
            None => None,
        };
        tx.commit()?;
        self.harden_if_file_backed()?;

        Ok(CatchUpDecision {
            claimed_run,
            stranded_dispatching_ids: dispatching_ids,
            collapsed_pending_ids,
            expired_pending_ids,
        })
    }

    /// Concurrency-safe live slot claim for periodic jobs (e.g., `heartbeat`):
    /// - Marks any `dispatching` run older than `stale_after_ms` as `stranded`.
    /// - If any non-stale `dispatching` run is still active, returns `AlreadyRunning`
    ///   without overlapping it.
    /// - Otherwise collapses/expires due `pending` runs (preserving future slots),
    ///   claims at most one newest in-grace `pending` slot, or inserts a fresh
    ///   `dispatching` row if none is due.
    pub fn claim_live_proactive_slot(
        &mut self,
        job_name: &str,
        now_ms: i64,
        stale_after_ms: i64,
        grace_window_ms: i64,
        summary: Option<String>,
    ) -> Result<LiveSlotClaim, DbError> {
        self.ensure_writable()?;
        let job = job_name.trim().to_owned();
        if job.is_empty() {
            return Err(DbError::ValidationError(
                "live slot job_name must not be empty".to_owned(),
            ));
        }
        if stale_after_ms < 0 {
            return Err(DbError::ValidationError(
                "stale_after_ms must be >= 0".to_owned(),
            ));
        }
        if grace_window_ms < 0 {
            return Err(DbError::ValidationError(
                "grace_window_ms must be >= 0".to_owned(),
            ));
        }

        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;

        let active_rows: Vec<(i64, i64)> = {
            let mut stmt = tx.prepare(
                "SELECT id, created_at_ms FROM proactive_runs
                 WHERE job_name = ?1 AND state = 'dispatching'
                 ORDER BY created_at_ms DESC, id DESC;",
            )?;
            let mapped = stmt.query_map(params![job], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };

        let mut stranded_stale_ids = Vec::new();
        let mut newest_live_id: Option<i64> = None;
        for (id, created_at_ms) in active_rows {
            if now_ms.saturating_sub(created_at_ms) >= stale_after_ms {
                tx.execute(
                    "UPDATE proactive_runs
                     SET state = 'stranded',
                         summary = COALESCE(summary || '; ', '') || 'stale dispatching run marked stranded on live slot claim',
                         finished_at_ms = ?1
                     WHERE id = ?2;",
                    params![now_ms, id],
                )?;
                stranded_stale_ids.push(id);
            } else if newest_live_id.is_none() {
                newest_live_id = Some(id);
            }
        }

        if let Some(live_id) = newest_live_id {
            let active_run = fetch_run_tx(&tx, live_id)?;
            tx.commit()?;
            self.harden_if_file_backed()?;
            return Ok(LiveSlotClaim::AlreadyRunning { active_run });
        }

        let pending_rows: Vec<(i64, i64)> = {
            let mut stmt = tx.prepare(
                "SELECT id, scheduled_for_ms FROM proactive_runs
                 WHERE job_name = ?1 AND state = 'pending'
                 ORDER BY scheduled_for_ms DESC, id DESC;",
            )?;
            let mapped = stmt.query_map(params![job], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };

        let mut claimed_id: Option<i64> = None;
        let mut collapsed_pending_ids = Vec::new();
        let mut expired_pending_ids = Vec::new();

        for (id, slot_ms) in pending_rows {
            if slot_ms > now_ms.saturating_add(FUTURE_SLOT_SKEW_MS) {
                continue;
            }
            let age_ms = now_ms.saturating_sub(slot_ms);
            let within_grace = age_ms <= grace_window_ms;
            if claimed_id.is_none() && within_grace {
                tx.execute(
                    "UPDATE proactive_runs
                     SET state = 'dispatching',
                         created_at_ms = ?1,
                         summary = COALESCE(?2, 'claimed by live slot guard')
                     WHERE id = ?3;",
                    params![now_ms, summary, id],
                )?;
                claimed_id = Some(id);
            } else if let Some(winner) = claimed_id {
                tx.execute(
                    "UPDATE proactive_runs
                     SET state = 'superseded',
                         quiet = 1,
                         summary = ?1,
                         finished_at_ms = ?2
                     WHERE id = ?3;",
                    params![
                        format!("collapsed by live slot guard (superseded by run #{winner})"),
                        now_ms,
                        id,
                    ],
                )?;
                collapsed_pending_ids.push(id);
            } else {
                tx.execute(
                    "UPDATE proactive_runs
                     SET state = 'superseded',
                         quiet = 1,
                         summary = 'expired outside grace window',
                         finished_at_ms = ?1
                     WHERE id = ?2;",
                    params![now_ms, id],
                )?;
                expired_pending_ids.push(id);
            }
        }

        let final_id = match claimed_id {
            Some(id) => id,
            None => {
                tx.execute(
                    "INSERT INTO proactive_runs (
                        job_name, scheduled_for_ms, state, precheck_exit, summary, quiet, created_at_ms, finished_at_ms
                     ) VALUES (?1, ?2, 'dispatching', NULL, ?3, 0, ?2, NULL);",
                    params![job, now_ms, summary],
                )?;
                tx.last_insert_rowid()
            }
        };
        let run = fetch_run_tx(&tx, final_id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;

        Ok(LiveSlotClaim::Claimed {
            run,
            stranded_stale_ids,
            collapsed_pending_ids,
            expired_pending_ids,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::WRITE_FLOOR_KEY;
    use tempfile::TempDir;

    #[test]
    fn proactive_run_transitions_and_terminal_guards() {
        let mut db = StateDb::open_in_memory().unwrap();
        let run = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "brief".to_owned(),
                scheduled_for_ms: 1_000,
                initial_state: ProactiveRunState::Pending,
                summary: None,
                created_at_ms: Some(1_000),
            })
            .unwrap();
        assert_eq!(run.state, ProactiveRunState::Pending);
        assert!(run.finished_at_ms.is_none());

        // Mismatched expected_from fails cleanly.
        let wrong_from = db
            .transition_proactive_run(TransitionProactiveRunRequest {
                id: run.id,
                expected_from: Some(ProactiveRunState::Dispatching),
                to_state: ProactiveRunState::Completed,
                precheck_exit: None,
                summary: None,
                quiet: None,
                finished_at_ms: Some(2_000),
            })
            .unwrap_err();
        assert!(matches!(wrong_from, DbError::InvalidTransition { .. }));

        // Pending -> Dispatching -> SkippedPrecheck succeeds.
        let disp = db
            .transition_proactive_run(TransitionProactiveRunRequest {
                id: run.id,
                expected_from: Some(ProactiveRunState::Pending),
                to_state: ProactiveRunState::Dispatching,
                precheck_exit: None,
                summary: None,
                quiet: None,
                finished_at_ms: None,
            })
            .unwrap();
        assert_eq!(disp.state, ProactiveRunState::Dispatching);

        // Cannot revert dispatching -> pending.
        let revert_err = db
            .transition_proactive_run(TransitionProactiveRunRequest {
                id: run.id,
                expected_from: Some(ProactiveRunState::Dispatching),
                to_state: ProactiveRunState::Pending,
                precheck_exit: None,
                summary: None,
                quiet: None,
                finished_at_ms: None,
            })
            .unwrap_err();
        assert!(matches!(revert_err, DbError::InvalidTransition { .. }));

        let skipped = db
            .transition_proactive_run(TransitionProactiveRunRequest {
                id: run.id,
                expected_from: Some(ProactiveRunState::Dispatching),
                to_state: ProactiveRunState::SkippedPrecheck,
                precheck_exit: Some(1),
                summary: Some("gate closed".to_owned()),
                quiet: Some(true),
                finished_at_ms: Some(3_000),
            })
            .unwrap();
        assert_eq!(skipped.state, ProactiveRunState::SkippedPrecheck);
        assert_eq!(skipped.precheck_exit, Some(1));
        assert!(skipped.quiet);
        assert_eq!(skipped.finished_at_ms, Some(3_000));

        // Transition out of terminal state is rejected.
        let term_err = db
            .transition_proactive_run(TransitionProactiveRunRequest {
                id: run.id,
                expected_from: None,
                to_state: ProactiveRunState::Completed,
                precheck_exit: None,
                summary: None,
                quiet: None,
                finished_at_ms: Some(4_000),
            })
            .unwrap_err();
        assert!(matches!(term_err, DbError::InvalidTransition { .. }));
    }

    #[test]
    fn catch_up_collapses_pending_and_strands_dispatching() {
        let mut db = StateDb::open_in_memory().unwrap();
        let now = 100_000_000i64;
        let grace = 6 * 3_600_000i64; // 6h

        // Simulate an interrupted dispatching run (must become stranded, never re-run).
        let crashed = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "brief".to_owned(),
                scheduled_for_ms: now - 5_000_000,
                initial_state: ProactiveRunState::Dispatching,
                summary: Some("started before sleep".to_owned()),
                created_at_ms: Some(now - 5_000_000),
            })
            .unwrap();

        // Add one old expired pending slot and two in-grace pending slots.
        let old_pending = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "brief".to_owned(),
                scheduled_for_ms: now - grace - 1_000,
                initial_state: ProactiveRunState::Pending,
                summary: None,
                created_at_ms: Some(now - grace - 1_000),
            })
            .unwrap();
        let older_grace = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "brief".to_owned(),
                scheduled_for_ms: now - 10_000,
                initial_state: ProactiveRunState::Pending,
                summary: None,
                created_at_ms: Some(now - 10_000),
            })
            .unwrap();
        let newest_grace = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "brief".to_owned(),
                scheduled_for_ms: now - 2_000,
                initial_state: ProactiveRunState::Pending,
                summary: None,
                created_at_ms: Some(now - 2_000),
            })
            .unwrap();

        let decision = db
            .recover_and_claim_slot(CatchUpRequest {
                job_name: "brief".to_owned(),
                now_ms: now,
                grace_window_ms: grace,
                owed_slots_ms: vec![now - 2_000, now - 10_000], // duplicate slots ignored
            })
            .unwrap();

        assert_eq!(decision.stranded_dispatching_ids, vec![crashed.id]);
        assert_eq!(
            decision.claimed_run.as_ref().map(|r| r.id),
            Some(newest_grace.id)
        );
        assert_eq!(
            decision.collapsed_pending_ids,
            vec![older_grace.id, old_pending.id]
        );
        assert!(decision.expired_pending_ids.is_empty());

        let reloaded_crashed = db.get_proactive_run(crashed.id).unwrap();
        assert_eq!(reloaded_crashed.state, ProactiveRunState::Stranded);
        assert!(reloaded_crashed.finished_at_ms.is_some());

        let reloaded_older = db.get_proactive_run(older_grace.id).unwrap();
        assert_eq!(reloaded_older.state, ProactiveRunState::Superseded);
        assert!(reloaded_older
            .summary
            .as_deref()
            .unwrap_or("")
            .contains(&format!("run #{}", newest_grace.id)));

        // If only expired slots exist, nothing is claimed and they go to expired_pending_ids.
        let dec2 = db
            .recover_and_claim_slot(CatchUpRequest {
                job_name: "reflect".to_owned(),
                now_ms: now,
                grace_window_ms: grace,
                owed_slots_ms: vec![now - grace - 5_000, now - grace - 10_000],
            })
            .unwrap();
        assert!(dec2.claimed_run.is_none());
        assert_eq!(dec2.expired_pending_ids.len(), 2);

        // Future pending slots beyond FUTURE_SLOT_SKEW_MS remain pending and are not superseded.
        let future_slot = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "future-job".to_owned(),
                scheduled_for_ms: now + FUTURE_SLOT_SKEW_MS + 60_000,
                initial_state: ProactiveRunState::Pending,
                summary: None,
                created_at_ms: Some(now),
            })
            .unwrap();
        let due_slot = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "future-job".to_owned(),
                scheduled_for_ms: now - 1_000,
                initial_state: ProactiveRunState::Pending,
                summary: None,
                created_at_ms: Some(now - 1_000),
            })
            .unwrap();
        let dec3 = db
            .recover_and_claim_slot(CatchUpRequest {
                job_name: "future-job".to_owned(),
                now_ms: now,
                grace_window_ms: grace,
                owed_slots_ms: Vec::new(),
            })
            .unwrap();
        assert_eq!(dec3.claimed_run.as_ref().map(|r| r.id), Some(due_slot.id));
        assert!(dec3.collapsed_pending_ids.is_empty());
        assert!(dec3.expired_pending_ids.is_empty());
        assert_eq!(
            db.get_proactive_run(future_slot.id).unwrap().state,
            ProactiveRunState::Pending
        );
    }

    #[test]
    fn read_only_write_floor_blocks_proactive_writes() {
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
        let err = ro
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "brief".to_owned(),
                scheduled_for_ms: 1,
                initial_state: ProactiveRunState::Pending,
                summary: None,
                created_at_ms: Some(1),
            })
            .unwrap_err();
        assert!(matches!(err, DbError::SchemaWriteFloorTooNew { .. }));
    }

    #[test]
    fn claim_live_proactive_slot_guards_overlap_and_recovers_stale() {
        let mut db = StateDb::open_in_memory().unwrap();
        let now = 10_000_000i64;
        let stale = DEFAULT_STALE_DISPATCH_MS;
        let grace = 6 * 3_600_000i64;

        let active = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "heartbeat".to_owned(),
                scheduled_for_ms: now - 10_000,
                initial_state: ProactiveRunState::Dispatching,
                summary: Some("still running".to_owned()),
                created_at_ms: Some(now - 10_000),
            })
            .unwrap();
        let old_stale = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "heartbeat".to_owned(),
                scheduled_for_ms: now - stale - 5_000,
                initial_state: ProactiveRunState::Dispatching,
                summary: Some("hung earlier".to_owned()),
                created_at_ms: Some(now - stale - 5_000),
            })
            .unwrap();

        match db
            .claim_live_proactive_slot("heartbeat", now, stale, grace, Some("overlap".to_owned()))
            .unwrap()
        {
            LiveSlotClaim::AlreadyRunning { active_run } => {
                assert_eq!(active_run.id, active.id);
            }
            other => panic!("expected AlreadyRunning, got {other:?}"),
        }
        assert_eq!(
            db.get_proactive_run(old_stale.id).unwrap().state,
            ProactiveRunState::Stranded
        );

        // Once active finishes, due pending slots collapse cleanly and newest is claimed.
        db.transition_proactive_run(TransitionProactiveRunRequest {
            id: active.id,
            expected_from: Some(ProactiveRunState::Dispatching),
            to_state: ProactiveRunState::Completed,
            precheck_exit: None,
            summary: Some("done".to_owned()),
            quiet: Some(true),
            finished_at_ms: Some(now + 100),
        })
        .unwrap();
        let older_p = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "heartbeat".to_owned(),
                scheduled_for_ms: now - 5_000,
                initial_state: ProactiveRunState::Pending,
                summary: None,
                created_at_ms: Some(now - 5_000),
            })
            .unwrap();
        let newest_p = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "heartbeat".to_owned(),
                scheduled_for_ms: now - 1_000,
                initial_state: ProactiveRunState::Pending,
                summary: None,
                created_at_ms: Some(now - 1_000),
            })
            .unwrap();

        match db
            .claim_live_proactive_slot("heartbeat", now + 200, stale, grace, Some("live".to_owned()))
            .unwrap()
        {
            LiveSlotClaim::Claimed {
                run,
                collapsed_pending_ids,
                ..
            } => {
                assert_eq!(run.id, newest_p.id);
                assert_eq!(run.state, ProactiveRunState::Dispatching);
                assert_eq!(collapsed_pending_ids, vec![older_p.id]);
            }
            other => panic!("expected Claimed, got {other:?}"),
        }
    }

    #[test]
    fn claim_live_proactive_slot_refreshes_created_at_on_pending_promotion() {
        let mut db = StateDb::open_in_memory().unwrap();
        let now = 50_000_000i64;
        let stale = DEFAULT_STALE_DISPATCH_MS;
        let grace = 6 * 3_600_000i64;
        let slot_ts = now - 2 * stale; // 30m old: inside grace window, older than 15m stale threshold

        let pending = db
            .create_proactive_run(CreateProactiveRunRequest {
                job_name: "heartbeat".to_owned(),
                scheduled_for_ms: slot_ts,
                initial_state: ProactiveRunState::Pending,
                summary: Some("queued earlier".to_owned()),
                created_at_ms: Some(slot_ts),
            })
            .unwrap();

        let claimed = match db
            .claim_live_proactive_slot("heartbeat", now, stale, grace, Some("promoted".to_owned()))
            .unwrap()
        {
            LiveSlotClaim::Claimed { run, .. } => run,
            other => panic!("expected Claimed, got {other:?}"),
        };
        assert_eq!(claimed.id, pending.id);
        assert_eq!(claimed.state, ProactiveRunState::Dispatching);
        assert_eq!(claimed.scheduled_for_ms, slot_ts);
        assert_eq!(claimed.created_at_ms, now);

        // An immediate concurrent heartbeat must see AlreadyRunning, not strand the promoted run as stale.
        match db
            .claim_live_proactive_slot(
                "heartbeat",
                now + 1_000,
                stale,
                grace,
                Some("concurrent".to_owned()),
            )
            .unwrap()
        {
            LiveSlotClaim::AlreadyRunning { active_run } => {
                assert_eq!(active_run.id, pending.id);
                assert_eq!(active_run.created_at_ms, now);
            }
            other => panic!("expected AlreadyRunning, got {other:?}"),
        }
    }
}
