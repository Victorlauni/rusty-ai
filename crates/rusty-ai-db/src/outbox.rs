use crate::curiosity::{row_to_exploration, ExplorationRun, MAX_LIST_LIMIT};
use crate::db::{table_exists, StateDb};
use crate::error::DbError;
use rusqlite::{params, Connection, OptionalExtension, Row, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutboxStatus {
    Pending,
    Delivered,
    Read,
    Dismissed,
    Suppressed,
}

impl OutboxStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Delivered => "delivered",
            Self::Read => "read",
            Self::Dismissed => "dismissed",
            Self::Suppressed => "suppressed",
        }
    }
}

impl fmt::Display for OutboxStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OutboxStatus {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pending" => Ok(Self::Pending),
            "delivered" => Ok(Self::Delivered),
            "read" => Ok(Self::Read),
            "dismissed" => Ok(Self::Dismissed),
            "suppressed" => Ok(Self::Suppressed),
            other => Err(DbError::ValidationError(format!(
                "invalid outbox status '{other}' (expected pending, delivered, read, dismissed, or suppressed)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutboxTriggerKind {
    Exploration,
    Callback,
    Checkin,
    BeliefShift,
}

impl OutboxTriggerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exploration => "exploration",
            Self::Callback => "callback",
            Self::Checkin => "checkin",
            Self::BeliefShift => "belief_shift",
        }
    }
}

impl fmt::Display for OutboxTriggerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OutboxTriggerKind {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "exploration" => Ok(Self::Exploration),
            "callback" => Ok(Self::Callback),
            "checkin" | "check_in" | "check-in" => Ok(Self::Checkin),
            "belief_shift" | "belief-shift" => Ok(Self::BeliefShift),
            other => Err(DbError::ValidationError(format!(
                "invalid outbox trigger_kind '{other}' (expected exploration, callback, checkin, or belief_shift)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RhythmProfile {
    ChattyFriend,
    HighSignal,
    QuietResearcher,
}

impl RhythmProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ChattyFriend => "chatty_friend",
            Self::HighSignal => "high_signal",
            Self::QuietResearcher => "quiet_researcher",
        }
    }
}

impl fmt::Display for RhythmProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RhythmProfile {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "chatty_friend" | "chatty-friend" => Ok(Self::ChattyFriend),
            "high_signal" | "high-signal" => Ok(Self::HighSignal),
            "quiet_researcher" | "quiet-researcher" => Ok(Self::QuietResearcher),
            other => Err(DbError::ValidationError(format!(
                "invalid rhythm profile '{other}' (expected chatty_friend, high_signal, or quiet_researcher)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboxMessage {
    pub id: i64,
    pub created_at_ms: i64,
    pub delivered_at_ms: Option<i64>,
    pub read_at_ms: Option<i64>,
    pub dismissed_at_ms: Option<i64>,
    pub status: OutboxStatus,
    pub trigger_kind: OutboxTriggerKind,
    pub exploration_run_id: Option<i64>,
    pub curiosity_id: Option<i64>,
    pub score: i64,
    pub reason: String,
    pub message: String,
    pub rhythm_profile: RhythmProfile,
}

#[derive(Debug, Clone)]
pub struct NewOutboxMessage {
    pub created_at_ms: Option<i64>,
    pub status: OutboxStatus,
    pub trigger_kind: OutboxTriggerKind,
    pub exploration_run_id: Option<i64>,
    pub curiosity_id: Option<i64>,
    pub score: i64,
    pub reason: String,
    pub message: String,
    pub rhythm_profile: RhythmProfile,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn row_to_outbox(row: &Row<'_>) -> Result<OutboxMessage, DbError> {
    let status_raw: String = row.get(5)?;
    let trigger_raw: String = row.get(6)?;
    let rhythm_raw: String = row.get(12)?;
    Ok(OutboxMessage {
        id: row.get(0)?,
        created_at_ms: row.get(1)?,
        delivered_at_ms: row.get(2)?,
        read_at_ms: row.get(3)?,
        dismissed_at_ms: row.get(4)?,
        status: OutboxStatus::from_str(&status_raw)?,
        trigger_kind: OutboxTriggerKind::from_str(&trigger_raw)?,
        exploration_run_id: row.get(7)?,
        curiosity_id: row.get(8)?,
        score: row.get(9)?,
        reason: row.get(10)?,
        message: row.get(11)?,
        rhythm_profile: RhythmProfile::from_str(&rhythm_raw)?,
    })
}

fn fetch_outbox_conn(conn: &Connection, id: i64) -> Result<OutboxMessage, DbError> {
    let mut stmt = conn.prepare(
        "SELECT id, created_at_ms, delivered_at_ms, read_at_ms, dismissed_at_ms,
                status, trigger_kind, exploration_run_id, curiosity_id,
                score, reason, message, rhythm_profile
         FROM outbox_messages WHERE id = ?1;",
    )?;
    let mut rows = stmt.query(params![id])?;
    let Some(row) = rows.next()? else {
        return Err(DbError::NotFound {
            entity: "outbox_message",
            id: id.to_string(),
        });
    };
    row_to_outbox(row)
}

impl StateDb {
    pub fn outbox_enqueue(&mut self, msg: &NewOutboxMessage) -> Result<OutboxMessage, DbError> {
        self.ensure_writable()?;
        if msg.reason.contains('\0') {
            return Err(DbError::ValidationError(
                "outbox reason must not contain NUL bytes".to_owned(),
            ));
        }
        if msg.message.contains('\0') {
            return Err(DbError::ValidationError(
                "outbox message must not contain NUL bytes".to_owned(),
            ));
        }
        let reason = msg.reason.trim();
        if reason.is_empty() {
            return Err(DbError::ValidationError(
                "outbox reason must not be empty".to_owned(),
            ));
        }
        let message = msg.message.trim();
        if msg.status != OutboxStatus::Suppressed && message.is_empty() {
            return Err(DbError::ValidationError(
                "outbox message must not be empty for non-suppressed entries".to_owned(),
            ));
        }
        let score = msg.score.clamp(0, 100);
        let ts = msg.created_at_ms.unwrap_or_else(now_ms);
        let delivered_at_ms = (msg.status == OutboxStatus::Delivered).then_some(ts);
        let read_at_ms = (msg.status == OutboxStatus::Read).then_some(ts);
        let dismissed_at_ms = (msg.status == OutboxStatus::Dismissed).then_some(ts);

        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        if let Some(eid) = msg.exploration_run_id {
            let exists: Option<i64> = tx
                .query_row(
                    "SELECT id FROM exploration_runs WHERE id = ?1;",
                    params![eid],
                    |r| r.get(0),
                )
                .optional()?;
            if exists.is_none() {
                return Err(DbError::NotFound {
                    entity: "exploration_run",
                    id: eid.to_string(),
                });
            }
        }
        if let Some(cid) = msg.curiosity_id {
            let exists: Option<i64> = tx
                .query_row(
                    "SELECT id FROM curiosity_items WHERE id = ?1;",
                    params![cid],
                    |r| r.get(0),
                )
                .optional()?;
            if exists.is_none() {
                return Err(DbError::NotFound {
                    entity: "curiosity_item",
                    id: cid.to_string(),
                });
            }
        }

        tx.execute(
            "INSERT INTO outbox_messages (
                created_at_ms, delivered_at_ms, read_at_ms, dismissed_at_ms,
                status, trigger_kind, exploration_run_id, curiosity_id,
                score, reason, message, rhythm_profile
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12);",
            params![
                ts,
                delivered_at_ms,
                read_at_ms,
                dismissed_at_ms,
                msg.status.as_str(),
                msg.trigger_kind.as_str(),
                msg.exploration_run_id,
                msg.curiosity_id,
                score,
                reason,
                message,
                msg.rhythm_profile.as_str(),
            ],
        )?;
        let id = tx.last_insert_rowid();
        let created = fetch_outbox_conn(&tx, id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(created)
    }

    pub fn outbox_list(
        &self,
        status_filter: Option<OutboxStatus>,
        limit: usize,
    ) -> Result<Vec<OutboxMessage>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "outbox_messages")? {
            return Ok(Vec::new());
        }
        let lim = if limit == 0 {
            50
        } else {
            limit.min(MAX_LIST_LIMIT)
        } as i64;
        let mut out = Vec::new();
        if let Some(status) = status_filter {
            let mut stmt = self.conn().prepare(
                "SELECT id, created_at_ms, delivered_at_ms, read_at_ms, dismissed_at_ms,
                        status, trigger_kind, exploration_run_id, curiosity_id,
                        score, reason, message, rhythm_profile
                 FROM outbox_messages
                 WHERE status = ?1
                 ORDER BY created_at_ms DESC, id DESC
                 LIMIT ?2;",
            )?;
            let mut rows = stmt.query(params![status.as_str(), lim])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_outbox(row)?);
            }
        } else {
            let mut stmt = self.conn().prepare(
                "SELECT id, created_at_ms, delivered_at_ms, read_at_ms, dismissed_at_ms,
                        status, trigger_kind, exploration_run_id, curiosity_id,
                        score, reason, message, rhythm_profile
                 FROM outbox_messages
                 ORDER BY created_at_ms DESC, id DESC
                 LIMIT ?1;",
            )?;
            let mut rows = stmt.query(params![lim])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_outbox(row)?);
            }
        }
        Ok(out)
    }

    pub fn outbox_get(&self, id: i64) -> Result<OutboxMessage, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "outbox_messages")? {
            return Err(DbError::NotFound {
                entity: "outbox_message",
                id: id.to_string(),
            });
        }
        fetch_outbox_conn(self.conn(), id)
    }

    pub fn outbox_mark_status(
        &mut self,
        id: i64,
        status: OutboxStatus,
        now_ms: i64,
    ) -> Result<OutboxMessage, DbError> {
        self.ensure_writable()?;
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = fetch_outbox_conn(&tx, id)?;
        if current.status == OutboxStatus::Suppressed {
            return Err(DbError::InvalidTransition {
                from: current.status.as_str().to_owned(),
                to: status.as_str().to_owned(),
                reason: "suppressed outbox messages cannot transition to another status".to_owned(),
            });
        }
        if matches!(status, OutboxStatus::Pending | OutboxStatus::Suppressed) {
            return Err(DbError::InvalidTransition {
                from: current.status.as_str().to_owned(),
                to: status.as_str().to_owned(),
                reason: format!(
                    "cannot transition outbox message back to '{}'",
                    status.as_str()
                ),
            });
        }
        let delivered_at_ms = match status {
            OutboxStatus::Delivered => current.delivered_at_ms.or(Some(now_ms)),
            _ => current.delivered_at_ms,
        };
        let read_at_ms = match status {
            OutboxStatus::Read => current.read_at_ms.or(Some(now_ms)),
            _ => current.read_at_ms,
        };
        let dismissed_at_ms = match status {
            OutboxStatus::Dismissed => current.dismissed_at_ms.or(Some(now_ms)),
            _ => current.dismissed_at_ms,
        };
        tx.execute(
            "UPDATE outbox_messages
             SET status = ?1,
                 delivered_at_ms = ?2,
                 read_at_ms = ?3,
                 dismissed_at_ms = ?4
             WHERE id = ?5;",
            params![
                status.as_str(),
                delivered_at_ms,
                read_at_ms,
                dismissed_at_ms,
                id,
            ],
        )?;
        let updated = fetch_outbox_conn(&tx, id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(updated)
    }

    pub fn outbox_dismiss_all_pending(&mut self, now_ms: i64) -> Result<usize, DbError> {
        self.ensure_writable()?;
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let updated = tx.execute(
            "UPDATE outbox_messages
             SET status = 'dismissed',
                 dismissed_at_ms = COALESCE(dismissed_at_ms, ?1)
             WHERE status = 'pending';",
            params![now_ms],
        )?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(updated)
    }

    pub fn outbox_pending_count(&self) -> Result<usize, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "outbox_messages")? {
            return Ok(0);
        }
        let count: i64 = self.conn().query_row(
            "SELECT COUNT(*) FROM outbox_messages WHERE status = 'pending';",
            [],
            |r| r.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    pub fn outbox_last_ping_at_ms(&self) -> Result<Option<i64>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "outbox_messages")? {
            return Ok(None);
        }
        let latest: Option<i64> = self.conn().query_row(
            "SELECT MAX(created_at_ms) FROM outbox_messages WHERE status != 'suppressed';",
            [],
            |r| r.get(0),
        )?;
        Ok(latest)
    }

    pub fn outbox_count_since_ms(&self, since_ms: i64) -> Result<usize, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "outbox_messages")? {
            return Ok(0);
        }
        let count: i64 = self.conn().query_row(
            "SELECT COUNT(*) FROM outbox_messages
             WHERE status != 'suppressed' AND created_at_ms >= ?1;",
            params![since_ms],
            |r| r.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    pub fn exploration_recent_unpinged(&self, limit: usize) -> Result<Vec<ExplorationRun>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "exploration_runs")? {
            return Ok(Vec::new());
        }
        let lim = if limit == 0 {
            5
        } else {
            limit.min(MAX_LIST_LIMIT)
        } as i64;
        let has_outbox = !self.is_read_only() || table_exists(self.conn(), "outbox_messages")?;
        let mut out = Vec::new();
        if has_outbox {
            let mut stmt = self.conn().prepare(
                "SELECT id, curiosity_id, started_at_ms, finished_at_ms, status, sources_json,
                        journal_rel_path, belief_updated, followups_spawned, novelty_score,
                        teaser, thought_summary, error_text
                 FROM exploration_runs
                 WHERE status = 'completed'
                   AND NOT EXISTS (
                       SELECT 1 FROM outbox_messages o
                       WHERE o.exploration_run_id = exploration_runs.id
                         AND o.status != 'suppressed'
                   )
                 ORDER BY COALESCE(novelty_score, 50) DESC,
                          COALESCE(finished_at_ms, started_at_ms) DESC,
                          id DESC
                 LIMIT ?1;",
            )?;
            let mut rows = stmt.query(params![lim])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_exploration(row)?);
            }
        } else {
            let mut stmt = self.conn().prepare(
                "SELECT id, curiosity_id, started_at_ms, finished_at_ms, status, sources_json,
                        journal_rel_path, belief_updated, followups_spawned, novelty_score,
                        teaser, thought_summary, error_text
                 FROM exploration_runs
                 WHERE status = 'completed'
                 ORDER BY COALESCE(novelty_score, 50) DESC,
                          COALESCE(finished_at_ms, started_at_ms) DESC,
                          id DESC
                 LIMIT ?1;",
            )?;
            let mut rows = stmt.query(params![lim])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_exploration(row)?);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curiosity::{
        AddCuriosityRequest, CuriosityDomain, CuriositySourceKind, ExplorationRunStatus,
        FinishExplorationRequest, StartExplorationRequest,
    };
    use crate::schema::{MIGRATION_V1_SQL, MIGRATION_V2_SQL, WRITE_FLOOR_KEY};
    use tempfile::TempDir;

    #[test]
    fn enum_parsing_accepts_expected_forms_and_rejects_invalid() {
        assert_eq!(OutboxStatus::from_str("pending").unwrap(), OutboxStatus::Pending);
        assert_eq!(OutboxStatus::from_str("SUPPRESSED").unwrap(), OutboxStatus::Suppressed);
        assert!(OutboxStatus::from_str("bogus").is_err());

        assert_eq!(
            OutboxTriggerKind::from_str("belief-shift").unwrap(),
            OutboxTriggerKind::BeliefShift
        );
        assert_eq!(
            OutboxTriggerKind::from_str("check_in").unwrap(),
            OutboxTriggerKind::Checkin
        );
        assert!(OutboxTriggerKind::from_str("invalid").is_err());

        assert_eq!(
            RhythmProfile::from_str("chatty-friend").unwrap(),
            RhythmProfile::ChattyFriend
        );
        assert_eq!(
            RhythmProfile::from_str("quiet_researcher").unwrap(),
            RhythmProfile::QuietResearcher
        );
        assert!(RhythmProfile::from_str("noisy").is_err());
    }

    #[test]
    fn outbox_crud_validation_clamping_and_timestamps() {
        let mut db = StateDb::open_in_memory().unwrap();

        // Validation: empty message rejected for pending, allowed for suppressed.
        assert!(db
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(1_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: 50,
                reason: "idle".to_owned(),
                message: "   ".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .is_err());
        assert!(db
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(1_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: 50,
                reason: " ".to_owned(),
                message: "hello".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .is_err());
        assert!(db
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(1_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: 50,
                reason: "bad\0reason".to_owned(),
                message: "hello".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .is_err());
        assert!(db
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(1_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: 50,
                reason: "ok".to_owned(),
                message: "bad\0msg".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .is_err());

        // Missing FK returns NotFound cleanly.
        assert!(matches!(
            db.outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(1_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Exploration,
                exploration_run_id: Some(999),
                curiosity_id: None,
                score: 60,
                reason: "missing fk".to_owned(),
                message: "ping".to_owned(),
                rhythm_profile: RhythmProfile::HighSignal,
            }),
            Err(DbError::NotFound {
                entity: "exploration_run",
                ..
            })
        ));

        let suppressed = db
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(5_000),
                status: OutboxStatus::Suppressed,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: -25,
                reason: "quiet hours".to_owned(),
                message: String::new(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();
        assert_eq!(suppressed.score, 0);
        assert_eq!(db.outbox_last_ping_at_ms().unwrap(), None);
        assert_eq!(db.outbox_count_since_ms(0).unwrap(), 0);
        assert_eq!(db.outbox_pending_count().unwrap(), 0);

        let p1 = db
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(2_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Callback,
                exploration_run_id: None,
                curiosity_id: None,
                score: 180,
                reason: "callback".to_owned(),
                message: "Hey Victor, remember LoRA?".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();
        assert_eq!(p1.score, 100);
        let p2 = db
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(3_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: 52,
                reason: "idle".to_owned(),
                message: "Still alive over there?".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();

        assert_eq!(db.outbox_pending_count().unwrap(), 2);
        // Latest ping ignores suppressed (5_000) and returns p2 (3_000).
        assert_eq!(db.outbox_last_ping_at_ms().unwrap(), Some(3_000));
        assert_eq!(db.outbox_count_since_ms(2_500).unwrap(), 1);
        assert_eq!(db.outbox_count_since_ms(2_000).unwrap(), 2);

        // Status transitions set timestamps idempotently.
        let deliv = db
            .outbox_mark_status(p1.id, OutboxStatus::Delivered, 4_000)
            .unwrap();
        assert_eq!(deliv.delivered_at_ms, Some(4_000));
        let read = db
            .outbox_mark_status(p1.id, OutboxStatus::Read, 4_500)
            .unwrap();
        assert_eq!(read.delivered_at_ms, Some(4_000));
        assert_eq!(read.read_at_ms, Some(4_500));
        assert!(read.dismissed_at_ms.is_none());

        let read_again = db
            .outbox_mark_status(p1.id, OutboxStatus::Read, 9_999)
            .unwrap();
        assert_eq!(read_again.read_at_ms, Some(4_500));

        // Limit clamping with usize::MAX must never wrap negative.
        let all = db.outbox_list(None, usize::MAX).unwrap();
        assert_eq!(all.len(), 3);
        let pending = db.outbox_list(Some(OutboxStatus::Pending), usize::MAX).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, p2.id);

        let cleared = db.outbox_dismiss_all_pending(6_000).unwrap();
        assert_eq!(cleared, 1);
        assert_eq!(db.outbox_pending_count().unwrap(), 0);
        assert_eq!(db.outbox_get(p2.id).unwrap().dismissed_at_ms, Some(6_000));
    }

    #[test]
    fn exploration_recent_unpinged_filters_and_orders_correctly() {
        let mut db = StateDb::open_in_memory().unwrap();
        let c = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Unpinged test".to_owned(),
                question: "Which run wins?".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(60),
                notes: None,
            })
            .unwrap()
            .item;

        let r_low = db
            .exploration_start(StartExplorationRequest {
                curiosity_id: Some(c.id),
                started_at_ms: Some(1_000),
            })
            .unwrap();
        db.exploration_finish(FinishExplorationRequest {
            id: r_low.id,
            status: ExplorationRunStatus::Completed,
            finished_at_ms: Some(1_100),
            sources: vec![],
            journal_rel_path: None,
            belief_updated: false,
            followups_spawned: 0,
            novelty_score: Some(40),
            teaser: None,
            thought_summary: Some("low".to_owned()),
            error_text: None,
        })
        .unwrap();

        let r_high = db
            .exploration_start(StartExplorationRequest {
                curiosity_id: Some(c.id),
                started_at_ms: Some(2_000),
            })
            .unwrap();
        db.exploration_finish(FinishExplorationRequest {
            id: r_high.id,
            status: ExplorationRunStatus::Completed,
            finished_at_ms: Some(2_100),
            sources: vec![],
            journal_rel_path: None,
            belief_updated: true,
            followups_spawned: 0,
            novelty_score: Some(85),
            teaser: Some("wow".to_owned()),
            thought_summary: Some("high".to_owned()),
            error_text: None,
        })
        .unwrap();

        let r_failed = db
            .exploration_start(StartExplorationRequest {
                curiosity_id: Some(c.id),
                started_at_ms: Some(3_000),
            })
            .unwrap();
        db.exploration_finish(FinishExplorationRequest {
            id: r_failed.id,
            status: ExplorationRunStatus::Failed,
            finished_at_ms: Some(3_100),
            sources: vec![],
            journal_rel_path: None,
            belief_updated: false,
            followups_spawned: 0,
            novelty_score: None,
            teaser: None,
            thought_summary: None,
            error_text: Some("boom".to_owned()),
        })
        .unwrap();

        // Suppressed outbox row must NOT hide r_high from unpinged candidates.
        db.outbox_enqueue(&NewOutboxMessage {
            created_at_ms: Some(2_200),
            status: OutboxStatus::Suppressed,
            trigger_kind: OutboxTriggerKind::BeliefShift,
            exploration_run_id: Some(r_high.id),
            curiosity_id: Some(c.id),
            score: 97,
            reason: "cooldown".to_owned(),
            message: String::new(),
            rhythm_profile: RhythmProfile::ChattyFriend,
        })
        .unwrap();

        let unpinged = db.exploration_recent_unpinged(usize::MAX).unwrap();
        assert_eq!(unpinged.len(), 2);
        assert_eq!(unpinged[0].id, r_high.id);
        assert_eq!(unpinged[1].id, r_low.id);

        // Non-suppressed ping hides r_high.
        db.outbox_enqueue(&NewOutboxMessage {
            created_at_ms: Some(2_500),
            status: OutboxStatus::Pending,
            trigger_kind: OutboxTriggerKind::BeliefShift,
            exploration_run_id: Some(r_high.id),
            curiosity_id: Some(c.id),
            score: 97,
            reason: "pinged".to_owned(),
            message: "Found something wild!".to_owned(),
            rhythm_profile: RhythmProfile::ChattyFriend,
        })
        .unwrap();

        let after = db.exploration_recent_unpinged(5).unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].id, r_low.id);
    }

    #[test]
    fn read_only_pre_v3_dbs_fall_back_gracefully() {
        let temp = TempDir::new().unwrap();

        // Pre-v2 (v1 only)
        let v1_path = temp.path().join("v1.db");
        {
            let conn = Connection::open(&v1_path).unwrap();
            conn.execute_batch(MIGRATION_V1_SQL).unwrap();
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES (?1, '1');",
                params![WRITE_FLOOR_KEY],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 1i64).unwrap();
        }
        let ro_v1 = StateDb::open_read_only_if_exists(&v1_path).unwrap().unwrap();
        assert!(ro_v1.outbox_list(None, 10).unwrap().is_empty());
        assert_eq!(ro_v1.outbox_pending_count().unwrap(), 0);
        assert_eq!(ro_v1.outbox_last_ping_at_ms().unwrap(), None);
        assert_eq!(ro_v1.outbox_count_since_ms(0).unwrap(), 0);
        assert!(ro_v1.exploration_recent_unpinged(5).unwrap().is_empty());
        assert!(matches!(
            ro_v1.outbox_get(1),
            Err(DbError::NotFound {
                entity: "outbox_message",
                ..
            })
        ));

        // Pre-v3 (v2 with completed exploration_run)
        let v2_path = temp.path().join("v2.db");
        {
            let conn = Connection::open(&v2_path).unwrap();
            conn.execute_batch(MIGRATION_V1_SQL).unwrap();
            conn.execute_batch(MIGRATION_V2_SQL).unwrap();
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES (?1, '2');",
                params![WRITE_FLOOR_KEY],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO exploration_runs (started_at_ms, finished_at_ms, status, sources_json, belief_updated, followups_spawned, novelty_score)
                 VALUES (100, 120, 'completed', '[]', 0, 0, 77);",
                [],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 2i64).unwrap();
        }
        let ro_v2 = StateDb::open_read_only_if_exists(&v2_path).unwrap().unwrap();
        assert!(ro_v2.outbox_list(None, 10).unwrap().is_empty());
        assert_eq!(ro_v2.outbox_pending_count().unwrap(), 0);
        assert_eq!(ro_v2.exploration_recent_unpinged(5).unwrap().len(), 1);
    }

    #[test]
    fn write_floor_blocks_outbox_writes() {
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
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(1_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: 50,
                reason: "test".to_owned(),
                message: "hi".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap_err();
        assert!(matches!(err, DbError::SchemaWriteFloorTooNew { .. }));
    }

    #[test]
    fn outbox_mark_status_enforces_state_transition_guards() {
        let mut db = StateDb::open_in_memory().unwrap();
        let suppressed = db
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(1_000),
                status: OutboxStatus::Suppressed,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: 40,
                reason: "cooldown".to_owned(),
                message: String::new(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();
        for target in [
            OutboxStatus::Pending,
            OutboxStatus::Delivered,
            OutboxStatus::Read,
            OutboxStatus::Dismissed,
            OutboxStatus::Suppressed,
        ] {
            let err = db
                .outbox_mark_status(suppressed.id, target, 2_000)
                .unwrap_err();
            assert!(
                matches!(err, DbError::InvalidTransition { .. }),
                "expected InvalidTransition for Suppressed -> {target}, got {err:?}"
            );
        }

        let msg = db
            .outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(1_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Callback,
                exploration_run_id: None,
                curiosity_id: None,
                score: 55,
                reason: "cb".to_owned(),
                message: "hello".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();
        for bad_target in [OutboxStatus::Pending, OutboxStatus::Suppressed] {
            let err = db.outbox_mark_status(msg.id, bad_target, 1_500).unwrap_err();
            assert!(matches!(err, DbError::InvalidTransition { .. }));
        }

        let deliv = db
            .outbox_mark_status(msg.id, OutboxStatus::Delivered, 2_000)
            .unwrap();
        assert_eq!(deliv.status, OutboxStatus::Delivered);
        for bad_target in [OutboxStatus::Pending, OutboxStatus::Suppressed] {
            let err = db.outbox_mark_status(msg.id, bad_target, 2_100).unwrap_err();
            assert!(matches!(err, DbError::InvalidTransition { .. }));
        }

        let read = db
            .outbox_mark_status(msg.id, OutboxStatus::Read, 2_500)
            .unwrap();
        assert_eq!(read.status, OutboxStatus::Read);
        assert_eq!(
            db.outbox_mark_status(msg.id, OutboxStatus::Read, 2_600)
                .unwrap()
                .read_at_ms,
            Some(2_500)
        );
        for bad_target in [OutboxStatus::Pending, OutboxStatus::Suppressed] {
            let err = db.outbox_mark_status(msg.id, bad_target, 2_700).unwrap_err();
            assert!(matches!(err, DbError::InvalidTransition { .. }));
        }

        let dismissed = db
            .outbox_mark_status(msg.id, OutboxStatus::Dismissed, 3_000)
            .unwrap();
        assert_eq!(dismissed.status, OutboxStatus::Dismissed);
        for bad_target in [OutboxStatus::Pending, OutboxStatus::Suppressed] {
            let err = db.outbox_mark_status(msg.id, bad_target, 3_100).unwrap_err();
            assert!(matches!(err, DbError::InvalidTransition { .. }));
        }
    }
}
