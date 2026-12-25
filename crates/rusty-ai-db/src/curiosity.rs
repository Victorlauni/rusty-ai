use crate::db::StateDb;
use crate::error::DbError;
use rusqlite::{params, Connection, OptionalExtension, Row, Transaction, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::net::Ipv6Addr;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAX_QUEUED_CURIOSITIES: usize = 50;
pub const MAX_LIST_LIMIT: usize = 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CuriosityDomain {
    AiTech,
    Philosophy,
    Culture,
    OwnerNotes,
    Serendipity,
}

impl CuriosityDomain {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AiTech => "ai_tech",
            Self::Philosophy => "philosophy",
            Self::Culture => "culture",
            Self::OwnerNotes => "owner_notes",
            Self::Serendipity => "serendipity",
        }
    }
}

impl fmt::Display for CuriosityDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CuriosityDomain {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ai_tech" | "ai-tech" => Ok(Self::AiTech),
            "philosophy" => Ok(Self::Philosophy),
            "culture" => Ok(Self::Culture),
            "owner_notes" | "owner-notes" => Ok(Self::OwnerNotes),
            "serendipity" => Ok(Self::Serendipity),
            other => Err(DbError::ValidationError(format!(
                "invalid curiosity domain '{other}' (expected ai_tech, philosophy, culture, owner_notes, or serendipity)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CuriositySourceKind {
    Seed,
    Conversation,
    Followup,
    Owner,
}

impl CuriositySourceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::Conversation => "conversation",
            Self::Followup => "followup",
            Self::Owner => "owner",
        }
    }
}

impl fmt::Display for CuriositySourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CuriositySourceKind {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "seed" => Ok(Self::Seed),
            "conversation" => Ok(Self::Conversation),
            "followup" => Ok(Self::Followup),
            "owner" => Ok(Self::Owner),
            other => Err(DbError::ValidationError(format!(
                "invalid curiosity source_kind '{other}' (expected seed, conversation, followup, or owner)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CuriosityStatus {
    Queued,
    Exploring,
    Explored,
    Parked,
    Dropped,
}

impl CuriosityStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Exploring => "exploring",
            Self::Explored => "explored",
            Self::Parked => "parked",
            Self::Dropped => "dropped",
        }
    }
}

impl fmt::Display for CuriosityStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CuriosityStatus {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "queued" => Ok(Self::Queued),
            "exploring" => Ok(Self::Exploring),
            "explored" => Ok(Self::Explored),
            "parked" => Ok(Self::Parked),
            "dropped" => Ok(Self::Dropped),
            other => Err(DbError::ValidationError(format!(
                "invalid curiosity status '{other}' (expected queued, exploring, explored, parked, or dropped)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExplorationRunStatus {
    Running,
    Completed,
    Skipped,
    Failed,
}

impl ExplorationRunStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Skipped => "skipped",
            Self::Failed => "failed",
        }
    }
}

impl fmt::Display for ExplorationRunStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ExplorationRunStatus {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "running" => Ok(Self::Running),
            "completed" => Ok(Self::Completed),
            "skipped" => Ok(Self::Skipped),
            "failed" => Ok(Self::Failed),
            other => Err(DbError::ValidationError(format!(
                "invalid exploration run status '{other}' (expected running, completed, skipped, or failed)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuriosityItem {
    pub id: i64,
    pub topic: String,
    pub question: String,
    pub domain: CuriosityDomain,
    pub source_kind: CuriositySourceKind,
    pub source_url: Option<String>,
    pub priority: i64,
    pub status: CuriosityStatus,
    pub attempts: i64,
    pub last_explored_at_ms: Option<i64>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub notes: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AddCuriosityRequest {
    pub topic: String,
    pub question: String,
    pub domain: CuriosityDomain,
    pub source_kind: CuriositySourceKind,
    pub source_url: Option<String>,
    pub priority: Option<i64>,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuriosityAddResult {
    pub item: CuriosityItem,
    pub deduplicated: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ListCuriositiesFilter {
    pub status: Option<CuriosityStatus>,
    pub limit: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplorationRun {
    pub id: i64,
    pub curiosity_id: Option<i64>,
    pub started_at_ms: i64,
    pub finished_at_ms: Option<i64>,
    pub status: ExplorationRunStatus,
    pub sources_json: String,
    pub journal_rel_path: Option<String>,
    pub belief_updated: bool,
    pub followups_spawned: i64,
    pub novelty_score: Option<i64>,
    pub teaser: Option<String>,
    pub thought_summary: Option<String>,
    pub error_text: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct StartExplorationRequest {
    pub curiosity_id: Option<i64>,
    pub started_at_ms: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct FinishExplorationRequest {
    pub id: i64,
    pub status: ExplorationRunStatus,
    pub finished_at_ms: Option<i64>,
    pub sources: Vec<serde_json::Value>,
    pub journal_rel_path: Option<String>,
    pub belief_updated: bool,
    pub followups_spawned: i64,
    pub novelty_score: Option<i64>,
    pub teaser: Option<String>,
    pub thought_summary: Option<String>,
    pub error_text: Option<String>,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn non_empty_trimmed(opt: Option<&str>) -> Option<String> {
    opt.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Normalize a curiosity topic for case-insensitive, whitespace-collapsed deduplication.
pub fn normalize_curiosity_topic(topic: &str) -> String {
    topic
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

#[derive(Debug, Clone)]
pub enum ClaimCuriosityTarget {
    NextQueued { fallback_seed: Option<AddCuriosityRequest> },
    ById(i64),
    EnqueueAndClaim(AddCuriosityRequest),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimedExploration {
    pub curiosity: CuriosityItem,
    pub prev_status: CuriosityStatus,
    pub run: ExplorationRun,
}

#[derive(Debug, Clone)]
pub struct CompleteExplorationRequest {
    pub run_id: i64,
    pub curiosity_id: i64,
    pub finished_at_ms: Option<i64>,
    pub sources: Vec<serde_json::Value>,
    pub journal_rel_path: Option<String>,
    pub belief_updated: bool,
    pub novelty_score: Option<i64>,
    pub teaser: Option<String>,
    pub thought_summary: Option<String>,
    pub curiosity_note: Option<String>,
    pub followups: Vec<AddCuriosityRequest>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompleteExplorationResult {
    pub run: ExplorationRun,
    pub curiosity: CuriosityItem,
    pub followups_spawned: usize,
    pub followup_warnings: Vec<String>,
}

fn validate_port(port_str: &str, trimmed: &str) -> Result<(), DbError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(DbError::ValidationError(format!(
            "invalid source_url '{trimmed}': invalid port '{port_str}'"
        )));
    }
    let port: u16 = port_str.parse().map_err(|_| {
        DbError::ValidationError(format!(
            "invalid source_url '{trimmed}': port '{port_str}' out of range"
        ))
    })?;
    if port == 0 {
        return Err(DbError::ValidationError(format!(
            "invalid source_url '{trimmed}': port must be in 1..=65535"
        )));
    }
    Ok(())
}

/// Validate that a source URL is strictly `http://` or `https://` with no embedded
/// userinfo (`user:pass@host`), no control characters, valid host (including strict
/// bracketed IPv6 literal parsing), and valid optional port (`1..=65535`).
pub fn validate_http_url(raw: &str) -> Result<String, DbError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(DbError::ValidationError("source_url must not be empty".to_owned()));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(DbError::ValidationError(
            "source_url must not contain whitespace or control characters".to_owned(),
        ));
    }
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return Err(DbError::ValidationError(format!(
            "invalid source_url '{trimmed}': must start with http:// or https://"
        )));
    };
    let scheme_lower = scheme.to_ascii_lowercase();
    if !matches!(scheme_lower.as_str(), "http" | "https") {
        return Err(DbError::ValidationError(format!(
            "disallowed source_url scheme '{scheme_lower}': only http:// and https:// are permitted"
        )));
    }
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return Err(DbError::ValidationError(format!(
            "invalid source_url '{trimmed}': missing host"
        )));
    }
    if authority.contains('@') {
        return Err(DbError::ValidationError(
            "source_url must not contain embedded userinfo (user:pass@host)".to_owned(),
        ));
    }
    if authority.starts_with('[') {
        let Some(end_bracket) = authority.find(']') else {
            return Err(DbError::ValidationError(format!(
                "invalid source_url '{trimmed}': unclosed IPv6 host bracket"
            )));
        };
        let ipv6_str = &authority[1..end_bracket];
        if Ipv6Addr::from_str(ipv6_str).is_err() {
            return Err(DbError::ValidationError(format!(
                "invalid source_url '{trimmed}': invalid IPv6 address literal '{ipv6_str}'"
            )));
        }
        let after_bracket = &authority[end_bracket + 1..];
        if !after_bracket.is_empty() {
            let Some(port_str) = after_bracket.strip_prefix(':') else {
                return Err(DbError::ValidationError(format!(
                    "invalid source_url '{trimmed}': unexpected trailing authority '{after_bracket}'"
                )));
            };
            validate_port(port_str, trimmed)?;
        }
    } else {
        if authority.contains('[') || authority.contains(']') {
            return Err(DbError::ValidationError(format!(
                "invalid source_url '{trimmed}': unexpected bracket in host"
            )));
        }
        let (host_part, port_opt) = match authority.split_once(':') {
            Some((h, p)) => {
                if p.contains(':') {
                    return Err(DbError::ValidationError(format!(
                        "invalid source_url '{trimmed}': multiple ':' in authority (bracket IPv6 literals)"
                    )));
                }
                (h, Some(p))
            }
            None => (authority, None),
        };
        if host_part.trim().is_empty() {
            return Err(DbError::ValidationError(format!(
                "invalid source_url '{trimmed}': empty host"
            )));
        }
        if let Some(port_str) = port_opt {
            validate_port(port_str, trimmed)?;
        }
    }
    Ok(trimmed.to_owned())
}

fn table_exists(conn: &Connection, name: &str) -> Result<bool, DbError> {
    let count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1;",
        params![name],
        |r| r.get(0),
    )?;
    Ok(count > 0)
}

fn row_to_curiosity(row: &Row<'_>) -> Result<CuriosityItem, DbError> {
    let domain_raw: String = row.get(3)?;
    let source_kind_raw: String = row.get(4)?;
    let status_raw: String = row.get(7)?;
    Ok(CuriosityItem {
        id: row.get(0)?,
        topic: row.get(1)?,
        question: row.get(2)?,
        domain: CuriosityDomain::from_str(&domain_raw)?,
        source_kind: CuriositySourceKind::from_str(&source_kind_raw)?,
        source_url: row.get(5)?,
        priority: row.get(6)?,
        status: CuriosityStatus::from_str(&status_raw)?,
        attempts: row.get(8)?,
        last_explored_at_ms: row.get(9)?,
        created_at_ms: row.get(10)?,
        updated_at_ms: row.get(11)?,
        notes: row.get(12)?,
    })
}

fn row_to_exploration(row: &Row<'_>) -> Result<ExplorationRun, DbError> {
    let status_raw: String = row.get(4)?;
    let belief_int: i64 = row.get(7)?;
    Ok(ExplorationRun {
        id: row.get(0)?,
        curiosity_id: row.get(1)?,
        started_at_ms: row.get(2)?,
        finished_at_ms: row.get(3)?,
        status: ExplorationRunStatus::from_str(&status_raw)?,
        sources_json: row.get(5)?,
        journal_rel_path: row.get(6)?,
        belief_updated: belief_int != 0,
        followups_spawned: row.get(8)?,
        novelty_score: row.get(9)?,
        teaser: row.get(10)?,
        thought_summary: row.get(11)?,
        error_text: row.get(12)?,
    })
}

fn find_active_duplicate_conn(conn: &Connection, topic: &str) -> Result<Option<CuriosityItem>, DbError> {
    let target = normalize_curiosity_topic(topic);
    if target.is_empty() {
        return Ok(None);
    }
    let mut stmt = conn.prepare(
        "SELECT id, topic, question, domain, source_kind, source_url, priority, status,
                attempts, last_explored_at_ms, created_at_ms, updated_at_ms, notes
         FROM curiosity_items
         WHERE status IN ('queued', 'exploring')
         ORDER BY priority DESC, created_at_ms ASC, id ASC;",
    )?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let item = row_to_curiosity(row)?;
        if normalize_curiosity_topic(&item.topic) == target {
            return Ok(Some(item));
        }
    }
    Ok(None)
}

fn fetch_curiosity_conn(conn: &Connection, id: i64) -> Result<CuriosityItem, DbError> {
    let mut stmt = conn.prepare(
        "SELECT id, topic, question, domain, source_kind, source_url, priority, status,
                attempts, last_explored_at_ms, created_at_ms, updated_at_ms, notes
         FROM curiosity_items WHERE id = ?1;",
    )?;
    let mut rows = stmt.query(params![id])?;
    let Some(row) = rows.next()? else {
        return Err(DbError::NotFound {
            entity: "curiosity_item",
            id: id.to_string(),
        });
    };
    row_to_curiosity(row)
}

fn fetch_exploration_conn(conn: &Connection, id: i64) -> Result<ExplorationRun, DbError> {
    let mut stmt = conn.prepare(
        "SELECT id, curiosity_id, started_at_ms, finished_at_ms, status, sources_json,
                journal_rel_path, belief_updated, followups_spawned, novelty_score,
                teaser, thought_summary, error_text
         FROM exploration_runs WHERE id = ?1;",
    )?;
    let mut rows = stmt.query(params![id])?;
    let Some(row) = rows.next()? else {
        return Err(DbError::NotFound {
            entity: "exploration_run",
            id: id.to_string(),
        });
    };
    row_to_exploration(row)
}

fn insert_curiosity_tx(
    tx: &Transaction<'_>,
    req: &AddCuriosityRequest,
    ts: i64,
) -> Result<CuriosityAddResult, DbError> {
    let topic = req.topic.trim();
    if topic.is_empty() {
        return Err(DbError::ValidationError(
            "curiosity topic must not be empty".to_owned(),
        ));
    }
    let question = req.question.trim();
    if question.is_empty() {
        return Err(DbError::ValidationError(
            "curiosity question must not be empty".to_owned(),
        ));
    }
    let source_url = match req.source_url.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(validate_http_url(raw)?),
        _ => None,
    };
    let priority = req.priority.unwrap_or(50).clamp(1, 100);
    let notes = non_empty_trimmed(req.notes.as_deref());

    if let Some(existing) = find_active_duplicate_conn(tx, topic)? {
        return Ok(CuriosityAddResult {
            item: existing,
            deduplicated: true,
        });
    }
    let active_count: i64 = tx.query_row(
        "SELECT COUNT(*) FROM curiosity_items WHERE status IN ('queued', 'exploring');",
        [],
        |r| r.get(0),
    )?;
    if active_count >= MAX_QUEUED_CURIOSITIES as i64 {
        return Err(DbError::ValidationError(format!(
            "active curiosity queue cap ({MAX_QUEUED_CURIOSITIES}) reached; park, drop, or explore existing items first"
        )));
    }
    tx.execute(
        "INSERT INTO curiosity_items (
            topic, question, domain, source_kind, source_url, priority,
            status, attempts, last_explored_at_ms, created_at_ms, updated_at_ms, notes
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'queued', 0, NULL, ?7, ?7, ?8);",
        params![
            topic,
            question,
            req.domain.as_str(),
            req.source_kind.as_str(),
            source_url,
            priority,
            ts,
            notes,
        ],
    )?;
    let id = tx.last_insert_rowid();
    let item = fetch_curiosity_conn(tx, id)?;
    Ok(CuriosityAddResult {
        item,
        deduplicated: false,
    })
}

fn pick_next_queued_conn(conn: &Connection) -> Result<Option<CuriosityItem>, DbError> {
    let mut stmt = conn.prepare(
        "SELECT id, topic, question, domain, source_kind, source_url, priority, status,
                attempts, last_explored_at_ms, created_at_ms, updated_at_ms, notes
         FROM curiosity_items
         WHERE status = 'queued'
         ORDER BY priority DESC, created_at_ms ASC, id ASC
         LIMIT 1;",
    )?;
    let mut rows = stmt.query([])?;
    match rows.next()? {
        Some(row) => Ok(Some(row_to_curiosity(row)?)),
        None => Ok(None),
    }
}

impl StateDb {
    pub fn curiosity_find_active_duplicate(&self, topic: &str) -> Result<Option<CuriosityItem>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "curiosity_items")? {
            return Ok(None);
        }
        find_active_duplicate_conn(self.conn(), topic)
    }

    pub fn curiosity_add(&mut self, req: AddCuriosityRequest) -> Result<CuriosityAddResult, DbError> {
        self.ensure_writable()?;
        let ts = now_ms();
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let res = insert_curiosity_tx(&tx, &req, ts)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(res)
    }

    /// Atomically select (or enqueue), transition a curiosity item to `exploring`,
    /// capture its prior status, and insert a `running` `exploration_runs` row
    /// inside a single `IMMEDIATE` transaction.
    pub fn curiosity_claim_and_start_exploration(
        &mut self,
        target: ClaimCuriosityTarget,
        started_at_ms: Option<i64>,
    ) -> Result<Option<ClaimedExploration>, DbError> {
        self.ensure_writable()?;
        let ts = started_at_ms.unwrap_or_else(now_ms);
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;

        let selected = match target {
            ClaimCuriosityTarget::ById(id) => {
                let item = fetch_curiosity_conn(&tx, id)?;
                if item.status == CuriosityStatus::Exploring {
                    return Err(DbError::InvalidTransition {
                        from: "exploring".to_owned(),
                        to: "exploring".to_owned(),
                        reason: format!("curiosity item #{id} is already being explored"),
                    });
                }
                item
            }
            ClaimCuriosityTarget::EnqueueAndClaim(req) => {
                let res = insert_curiosity_tx(&tx, &req, ts)?;
                if res.item.status == CuriosityStatus::Exploring {
                    return Err(DbError::InvalidTransition {
                        from: "exploring".to_owned(),
                        to: "exploring".to_owned(),
                        reason: format!(
                            "curiosity item #{} ('{}') is already being explored",
                            res.item.id, res.item.topic
                        ),
                    });
                }
                res.item
            }
            ClaimCuriosityTarget::NextQueued { fallback_seed } => {
                if let Some(next) = pick_next_queued_conn(&tx)? {
                    next
                } else if let Some(seed) = fallback_seed {
                    let res = insert_curiosity_tx(&tx, &seed, ts)?;
                    if res.item.status == CuriosityStatus::Exploring {
                        return Ok(None);
                    }
                    res.item
                } else {
                    return Ok(None);
                }
            }
        };

        let prev_status = selected.status;
        let attempts = selected.attempts.saturating_add(1);
        tx.execute(
            "UPDATE curiosity_items
             SET status = 'exploring',
                 attempts = ?1,
                 last_explored_at_ms = ?2,
                 updated_at_ms = ?2
             WHERE id = ?3;",
            params![attempts, ts, selected.id],
        )?;
        let curiosity = fetch_curiosity_conn(&tx, selected.id)?;

        tx.execute(
            "INSERT INTO exploration_runs (
                curiosity_id, started_at_ms, finished_at_ms, status, sources_json,
                journal_rel_path, belief_updated, followups_spawned, novelty_score,
                teaser, thought_summary, error_text
             ) VALUES (?1, ?2, NULL, 'running', '[]', NULL, 0, 0, NULL, NULL, NULL, NULL);",
            params![curiosity.id, ts],
        )?;
        let run_id = tx.last_insert_rowid();
        let run = fetch_exploration_conn(&tx, run_id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;

        Ok(Some(ClaimedExploration {
            curiosity,
            prev_status,
            run,
        }))
    }

    /// Atomically enqueue follow-ups, mark the curiosity `explored`, and finalize
    /// the `exploration_runs` row `completed` inside a single `IMMEDIATE` transaction.
    pub fn exploration_complete_tx(
        &mut self,
        req: CompleteExplorationRequest,
    ) -> Result<CompleteExplorationResult, DbError> {
        self.ensure_writable()?;
        if let Some(score) = req.novelty_score {
            if !(0..=100).contains(&score) {
                return Err(DbError::ValidationError(format!(
                    "novelty_score must be in 0..=100 (got {score})"
                )));
            }
        }
        let ts = req.finished_at_ms.unwrap_or_else(now_ms);
        let sources_json = serde_json::to_string(&req.sources)?;
        let journal_rel_path = non_empty_trimmed(req.journal_rel_path.as_deref());
        let teaser = non_empty_trimmed(req.teaser.as_deref());
        let thought_summary = non_empty_trimmed(req.thought_summary.as_deref());
        let curiosity_note = non_empty_trimmed(req.curiosity_note.as_deref());

        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let _ = fetch_exploration_conn(&tx, req.run_id)?;
        let current_curiosity = fetch_curiosity_conn(&tx, req.curiosity_id)?;

        let mut followups_spawned = 0usize;
        let mut followup_warnings = Vec::new();
        for fu in &req.followups {
            match insert_curiosity_tx(&tx, fu, ts) {
                Ok(res) if !res.deduplicated => followups_spawned += 1,
                Ok(_) => {}
                Err(DbError::ValidationError(msg)) if msg.contains("queue cap") => {
                    followup_warnings.push(format!("follow-up skipped: {msg}"));
                }
                Err(err) => return Err(err),
            }
        }

        let updated_notes = curiosity_note.or(current_curiosity.notes);
        tx.execute(
            "UPDATE curiosity_items
             SET status = 'explored',
                 last_explored_at_ms = ?1,
                 updated_at_ms = ?1,
                 notes = ?2
             WHERE id = ?3;",
            params![ts, updated_notes, req.curiosity_id],
        )?;
        let curiosity = fetch_curiosity_conn(&tx, req.curiosity_id)?;

        tx.execute(
            "UPDATE exploration_runs
             SET finished_at_ms = ?1,
                 status = 'completed',
                 sources_json = ?2,
                 journal_rel_path = ?3,
                 belief_updated = ?4,
                 followups_spawned = ?5,
                 novelty_score = ?6,
                 teaser = ?7,
                 thought_summary = ?8,
                 error_text = NULL
             WHERE id = ?9;",
            params![
                ts,
                sources_json,
                journal_rel_path,
                if req.belief_updated { 1 } else { 0 },
                followups_spawned as i64,
                req.novelty_score,
                teaser,
                thought_summary,
                req.run_id,
            ],
        )?;
        let run = fetch_exploration_conn(&tx, req.run_id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;

        Ok(CompleteExplorationResult {
            run,
            curiosity,
            followups_spawned,
            followup_warnings,
        })
    }

    /// Atomically mark an `exploration_runs` row `failed` and restore its curiosity
    /// item to `restore_status` (preserving `attempts` and `last_explored_at_ms`).
    pub fn exploration_fail_and_restore_curiosity(
        &mut self,
        run_id: i64,
        curiosity_id: i64,
        restore_status: CuriosityStatus,
        error_text: &str,
        finished_at_ms: Option<i64>,
    ) -> Result<(), DbError> {
        self.ensure_writable()?;
        let ts = finished_at_ms.unwrap_or_else(now_ms);
        let err_clean = non_empty_trimmed(Some(error_text));
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "UPDATE exploration_runs
             SET finished_at_ms = ?1,
                 status = 'failed',
                 error_text = ?2
             WHERE id = ?3;",
            params![ts, err_clean, run_id],
        )?;
        tx.execute(
            "UPDATE curiosity_items
             SET status = ?1,
                 updated_at_ms = ?2
             WHERE id = ?3;",
            params![restore_status.as_str(), ts, curiosity_id],
        )?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(())
    }

    pub fn curiosity_get(&self, id: i64) -> Result<CuriosityItem, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "curiosity_items")? {
            return Err(DbError::NotFound {
                entity: "curiosity_item",
                id: id.to_string(),
            });
        }
        fetch_curiosity_conn(self.conn(), id)
    }

    pub fn curiosity_list(&self, filter: ListCuriositiesFilter) -> Result<Vec<CuriosityItem>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "curiosity_items")? {
            return Ok(Vec::new());
        }
        let limit = if filter.limit == 0 {
            50
        } else {
            filter.limit.min(MAX_LIST_LIMIT)
        } as i64;
        let mut out = Vec::new();
        if let Some(status) = filter.status {
            let mut stmt = self.conn().prepare(
                "SELECT id, topic, question, domain, source_kind, source_url, priority, status,
                        attempts, last_explored_at_ms, created_at_ms, updated_at_ms, notes
                 FROM curiosity_items
                 WHERE status = ?1
                 ORDER BY priority DESC, created_at_ms ASC, id ASC
                 LIMIT ?2;",
            )?;
            let mut rows = stmt.query(params![status.as_str(), limit])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_curiosity(row)?);
            }
        } else {
            let mut stmt = self.conn().prepare(
                "SELECT id, topic, question, domain, source_kind, source_url, priority, status,
                        attempts, last_explored_at_ms, created_at_ms, updated_at_ms, notes
                 FROM curiosity_items
                 ORDER BY CASE status
                     WHEN 'exploring' THEN 0
                     WHEN 'queued' THEN 1
                     WHEN 'parked' THEN 2
                     WHEN 'explored' THEN 3
                     ELSE 4
                 END ASC,
                 priority DESC, created_at_ms ASC, id ASC
                 LIMIT ?1;",
            )?;
            let mut rows = stmt.query(params![limit])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_curiosity(row)?);
            }
        }
        Ok(out)
    }

    pub fn curiosity_pick_next(&self) -> Result<Option<CuriosityItem>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "curiosity_items")? {
            return Ok(None);
        }
        pick_next_queued_conn(self.conn())
    }

    pub fn curiosity_set_status(
        &mut self,
        id: i64,
        status: CuriosityStatus,
        notes: Option<String>,
    ) -> Result<CuriosityItem, DbError> {
        self.ensure_writable()?;
        let ts = now_ms();
        let notes_clean = non_empty_trimmed(notes.as_deref());
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = fetch_curiosity_conn(&tx, id)?;
        let attempts = if status == CuriosityStatus::Exploring {
            current.attempts.saturating_add(1)
        } else {
            current.attempts
        };
        let last_explored_at_ms = match status {
            CuriosityStatus::Exploring | CuriosityStatus::Explored => Some(ts),
            _ => current.last_explored_at_ms,
        };
        let updated_notes = notes_clean.or(current.notes);
        tx.execute(
            "UPDATE curiosity_items
             SET status = ?1,
                 attempts = ?2,
                 last_explored_at_ms = ?3,
                 updated_at_ms = ?4,
                 notes = ?5
             WHERE id = ?6;",
            params![
                status.as_str(),
                attempts,
                last_explored_at_ms,
                ts,
                updated_notes,
                id,
            ],
        )?;
        let item = fetch_curiosity_conn(&tx, id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(item)
    }

    pub fn curiosity_count_by_status(&self, status: CuriosityStatus) -> Result<usize, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "curiosity_items")? {
            return Ok(0);
        }
        let count: i64 = self
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM curiosity_items WHERE status = ?1;",
                params![status.as_str()],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);
        Ok(count.max(0) as usize)
    }

    pub fn exploration_start(&mut self, req: StartExplorationRequest) -> Result<ExplorationRun, DbError> {
        self.ensure_writable()?;
        let started_at_ms = req.started_at_ms.unwrap_or_else(now_ms);
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        if let Some(cid) = req.curiosity_id {
            let _ = fetch_curiosity_conn(&tx, cid)?;
        }
        tx.execute(
            "INSERT INTO exploration_runs (
                curiosity_id, started_at_ms, finished_at_ms, status, sources_json,
                journal_rel_path, belief_updated, followups_spawned, novelty_score,
                teaser, thought_summary, error_text
             ) VALUES (?1, ?2, NULL, 'running', '[]', NULL, 0, 0, NULL, NULL, NULL, NULL);",
            params![req.curiosity_id, started_at_ms],
        )?;
        let id = tx.last_insert_rowid();
        let run = fetch_exploration_conn(&tx, id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(run)
    }

    pub fn exploration_finish(&mut self, req: FinishExplorationRequest) -> Result<ExplorationRun, DbError> {
        self.ensure_writable()?;
        if req.status == ExplorationRunStatus::Running {
            return Err(DbError::ValidationError(
                "exploration_finish requires a terminal status (completed, skipped, or failed)"
                    .to_owned(),
            ));
        }
        if let Some(score) = req.novelty_score {
            if !(0..=100).contains(&score) {
                return Err(DbError::ValidationError(format!(
                    "novelty_score must be in 0..=100 (got {score})"
                )));
            }
        }
        let finished_at_ms = req.finished_at_ms.unwrap_or_else(now_ms);
        let sources_json = serde_json::to_string(&req.sources)?;
        let journal_rel_path = non_empty_trimmed(req.journal_rel_path.as_deref());
        let teaser = non_empty_trimmed(req.teaser.as_deref());
        let thought_summary = non_empty_trimmed(req.thought_summary.as_deref());
        let error_text = non_empty_trimmed(req.error_text.as_deref());

        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let _ = fetch_exploration_conn(&tx, req.id)?;
        tx.execute(
            "UPDATE exploration_runs
             SET finished_at_ms = ?1,
                 status = ?2,
                 sources_json = ?3,
                 journal_rel_path = ?4,
                 belief_updated = ?5,
                 followups_spawned = ?6,
                 novelty_score = ?7,
                 teaser = ?8,
                 thought_summary = ?9,
                 error_text = ?10
             WHERE id = ?11;",
            params![
                finished_at_ms,
                req.status.as_str(),
                sources_json,
                journal_rel_path,
                if req.belief_updated { 1 } else { 0 },
                req.followups_spawned.max(0),
                req.novelty_score,
                teaser,
                thought_summary,
                error_text,
                req.id,
            ],
        )?;
        let run = fetch_exploration_conn(&tx, req.id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(run)
    }

    pub fn exploration_get(&self, id: i64) -> Result<ExplorationRun, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "exploration_runs")? {
            return Err(DbError::NotFound {
                entity: "exploration_run",
                id: id.to_string(),
            });
        }
        fetch_exploration_conn(self.conn(), id)
    }

    pub fn exploration_list(&self, limit: usize) -> Result<Vec<ExplorationRun>, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "exploration_runs")? {
            return Ok(Vec::new());
        }
        let lim = if limit == 0 {
            20
        } else {
            limit.min(MAX_LIST_LIMIT)
        } as i64;
        let mut stmt = self.conn().prepare(
            "SELECT id, curiosity_id, started_at_ms, finished_at_ms, status, sources_json,
                    journal_rel_path, belief_updated, followups_spawned, novelty_score,
                    teaser, thought_summary, error_text
             FROM exploration_runs
             ORDER BY started_at_ms DESC, id DESC
             LIMIT ?1;",
        )?;
        let mut rows = stmt.query(params![lim])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(row_to_exploration(row)?);
        }
        Ok(out)
    }

    pub fn exploration_count(&self) -> Result<usize, DbError> {
        if self.is_read_only() && !table_exists(self.conn(), "exploration_runs")? {
            return Ok(0);
        }
        let count: i64 = self
            .conn()
            .query_row("SELECT COUNT(*) FROM exploration_runs;", [], |r| r.get(0))
            .optional()?
            .unwrap_or(0);
        Ok(count.max(0) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{MIGRATION_V1_SQL, WRITE_FLOOR_KEY};
    use serde_json::json;
    use tempfile::TempDir;

    #[test]
    fn url_validation_enforces_http_https_and_rejects_userinfo() {
        assert_eq!(
            validate_http_url("https://example.com/feed.xml").unwrap(),
            "https://example.com/feed.xml"
        );
        assert_eq!(
            validate_http_url(" http://arxiv.org/abs/2501.00001 ").unwrap(),
            "http://arxiv.org/abs/2501.00001"
        );
        assert_eq!(
            validate_http_url("http://example.com:8080/feed").unwrap(),
            "http://example.com:8080/feed"
        );
        assert_eq!(
            validate_http_url("https://[2606:2800:220:1:248:1893:25c8:1946]:443/rss").unwrap(),
            "https://[2606:2800:220:1:248:1893:25c8:1946]:443/rss"
        );
        for bad in [
            "",
            "file:///etc/passwd",
            "ftp://example.com/a",
            "data:text/plain,hello",
            "javascript:alert(1)",
            "http://user:pass@example.com/",
            "https://token@example.com/path",
            "http:///missing-host",
            "https://example.com/a b",
            "https://[::1/bad",
            "https://[not-ipv6]/",
            "https://[::1]junk/",
            "https://[::1]:0/",
            "https://example.com:0/",
            "https://example.com:65536/",
            "https://example.com:abc/",
            "https://example.com:/",
            "https://example.com:80:90/",
            "https://exa[mple.com/",
        ] {
            assert!(validate_http_url(bad).is_err(), "expected rejection for {bad:?}");
        }
    }

    #[test]
    fn domain_source_status_parsing_and_clamping() {
        assert_eq!(CuriosityDomain::from_str("ai-tech").unwrap(), CuriosityDomain::AiTech);
        assert_eq!(CuriosityDomain::from_str("owner_notes").unwrap(), CuriosityDomain::OwnerNotes);
        assert!(CuriosityDomain::from_str("unknown").is_err());
        assert_eq!(CuriositySourceKind::from_str("followup").unwrap(), CuriositySourceKind::Followup);
        assert_eq!(CuriosityStatus::from_str("parked").unwrap(), CuriosityStatus::Parked);
        assert_eq!(ExplorationRunStatus::from_str("skipped").unwrap(), ExplorationRunStatus::Skipped);

        let mut db = StateDb::open_in_memory().unwrap();
        let low = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Low".to_owned(),
                question: "How low?".to_owned(),
                domain: CuriosityDomain::Serendipity,
                source_kind: CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(-10),
                notes: None,
            })
            .unwrap();
        assert_eq!(low.item.priority, 1);

        let high = db
            .curiosity_add(AddCuriosityRequest {
                topic: "High".to_owned(),
                question: "How high?".to_owned(),
                domain: CuriosityDomain::Philosophy,
                source_kind: CuriositySourceKind::Owner,
                source_url: Some("https://example.com/article".to_owned()),
                priority: Some(250),
                notes: Some("urgent".to_owned()),
            })
            .unwrap();
        assert_eq!(high.item.priority, 100);
        assert_eq!(high.item.notes.as_deref(), Some("urgent"));
    }

    #[test]
    fn deduplication_queue_cap_and_pick_next_ordering() {
        let mut db = StateDb::open_in_memory().unwrap();
        let first = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Spiking   Neural  Networks".to_owned(),
                question: "Are they practical locally?".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Seed,
                source_url: None,
                priority: Some(60),
                notes: None,
            })
            .unwrap();
        assert!(!first.deduplicated);

        let dup = db
            .curiosity_add(AddCuriosityRequest {
                topic: "spiking neural networks".to_owned(),
                question: "Duplicate check".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Followup,
                source_url: None,
                priority: Some(90),
                notes: None,
            })
            .unwrap();
        assert!(dup.deduplicated);
        assert_eq!(dup.item.id, first.item.id);

        // Moving to exploring increments attempts and still deduplicates active items.
        let exp = db
            .curiosity_set_status(first.item.id, CuriosityStatus::Exploring, None)
            .unwrap();
        assert_eq!(exp.attempts, 1);
        assert!(exp.last_explored_at_ms.is_some());
        let dup_while_exploring = db
            .curiosity_add(AddCuriosityRequest {
                topic: "SPIKING NEURAL NETWORKS".to_owned(),
                question: "Still active?".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Followup,
                source_url: None,
                priority: Some(50),
                notes: None,
            })
            .unwrap();
        assert!(dup_while_exploring.deduplicated);

        // Once explored, re-queuing the same topic is allowed.
        db.curiosity_set_status(first.item.id, CuriosityStatus::Explored, Some("done".to_owned()))
            .unwrap();
        let requeued = db
            .curiosity_add(AddCuriosityRequest {
                topic: "spiking neural networks".to_owned(),
                question: "Follow up round 2".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(50),
                notes: None,
            })
            .unwrap();
        assert!(!requeued.deduplicated);
        assert_ne!(requeued.item.id, first.item.id);

        // Priority tie-breaking + FIFO ordering for pick_next.
        let high = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Top priority".to_owned(),
                question: "First?".to_owned(),
                domain: CuriosityDomain::Culture,
                source_kind: CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(85),
                notes: None,
            })
            .unwrap();
        let next = db.curiosity_pick_next().unwrap().unwrap();
        assert_eq!(next.id, high.item.id);

        // Fill up to MAX_QUEUED_CURIOSITIES (50) and verify 51st is rejected.
        let current_active = db.curiosity_count_by_status(CuriosityStatus::Queued).unwrap();
        for i in current_active..MAX_QUEUED_CURIOSITIES {
            db.curiosity_add(AddCuriosityRequest {
                topic: format!("Cap filler {i}"),
                question: "Q?".to_owned(),
                domain: CuriosityDomain::Serendipity,
                source_kind: CuriositySourceKind::Followup,
                source_url: None,
                priority: Some(20),
                notes: None,
            })
            .unwrap();
        }
        let overflow = db.curiosity_add(AddCuriosityRequest {
            topic: "Overflow item".to_owned(),
            question: "Should fail".to_owned(),
            domain: CuriosityDomain::Serendipity,
            source_kind: CuriositySourceKind::Followup,
            source_url: None,
            priority: Some(99),
            notes: None,
        });
        assert!(matches!(overflow, Err(DbError::ValidationError(_))));
    }

    #[test]
    fn exploration_run_lifecycle_and_validation() {
        let mut db = StateDb::open_in_memory().unwrap();
        let item = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Rust async runtimes".to_owned(),
                question: "Why Tokio dominates?".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(75),
                notes: None,
            })
            .unwrap()
            .item;

        let started = db
            .exploration_start(StartExplorationRequest {
                curiosity_id: Some(item.id),
                started_at_ms: Some(1_000),
            })
            .unwrap();
        assert_eq!(started.status, ExplorationRunStatus::Running);
        assert!(started.finished_at_ms.is_none());

        // Reject Running as finish status and out-of-range novelty score.
        assert!(db
            .exploration_finish(FinishExplorationRequest {
                id: started.id,
                status: ExplorationRunStatus::Running,
                finished_at_ms: Some(2_000),
                sources: vec![],
                journal_rel_path: None,
                belief_updated: false,
                followups_spawned: 0,
                novelty_score: Some(50),
                teaser: None,
                thought_summary: None,
                error_text: None,
            })
            .is_err());
        assert!(db
            .exploration_finish(FinishExplorationRequest {
                id: started.id,
                status: ExplorationRunStatus::Completed,
                finished_at_ms: Some(2_000),
                sources: vec![],
                journal_rel_path: None,
                belief_updated: false,
                followups_spawned: 0,
                novelty_score: Some(101),
                teaser: None,
                thought_summary: None,
                error_text: None,
            })
            .is_err());

        let finished = db
            .exploration_finish(FinishExplorationRequest {
                id: started.id,
                status: ExplorationRunStatus::Completed,
                finished_at_ms: Some(2_500),
                sources: vec![json!({ "kind": "memory", "ref": "notes/a.md" })],
                journal_rel_path: Some("explorations/2026-12-25-rust-async.md".to_owned()),
                belief_updated: true,
                followups_spawned: 2,
                novelty_score: Some(82),
                teaser: Some("Wait — found something wild about work-stealing queues.".to_owned()),
                thought_summary: Some("Analyzed Tokio scheduler trade-offs.".to_owned()),
                error_text: None,
            })
            .unwrap();
        assert_eq!(finished.status, ExplorationRunStatus::Completed);
        assert_eq!(finished.novelty_score, Some(82));
        assert!(finished.belief_updated);
        assert_eq!(finished.followups_spawned, 2);

        let listed = db.exploration_list(10).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(db.exploration_count().unwrap(), 1);
    }

    #[test]
    fn read_only_v1_and_write_floor_behave_safely() {
        let temp = TempDir::new().unwrap();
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
        let ro = StateDb::open_read_only_if_exists(&v1_path).unwrap().unwrap();
        assert!(ro.curiosity_list(ListCuriositiesFilter::default()).unwrap().is_empty());
        assert!(ro.curiosity_pick_next().unwrap().is_none());
        assert_eq!(ro.curiosity_count_by_status(CuriosityStatus::Queued).unwrap(), 0);
        assert!(ro.exploration_list(10).unwrap().is_empty());
        assert_eq!(ro.exploration_count().unwrap(), 0);
        assert!(matches!(
            ro.curiosity_get(1),
            Err(DbError::NotFound {
                entity: "curiosity_item",
                ..
            })
        ));
    }

    #[test]
    fn list_limits_clamp_usize_max_without_negative_wrap() {
        let mut db = StateDb::open_in_memory().unwrap();
        let item = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Clamp check".to_owned(),
                question: "No negative LIMIT?".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(50),
                notes: None,
            })
            .unwrap()
            .item;
        let run = db
            .exploration_start(StartExplorationRequest {
                curiosity_id: Some(item.id),
                started_at_ms: Some(1_000),
            })
            .unwrap();
        assert_eq!(run.status, ExplorationRunStatus::Running);
        let items = db
            .curiosity_list(ListCuriositiesFilter {
                status: None,
                limit: usize::MAX,
            })
            .unwrap();
        assert_eq!(items.len(), 1);
        let runs = db.exploration_list(usize::MAX).unwrap();
        assert_eq!(runs.len(), 1);
    }

    #[test]
    fn atomic_claim_prevents_double_claim_and_restores_prev_status() {
        let mut db = StateDb::open_in_memory().unwrap();
        let parked = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Parked topic".to_owned(),
                question: "Should stay parked on failure?".to_owned(),
                domain: CuriosityDomain::Philosophy,
                source_kind: CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(60),
                notes: None,
            })
            .unwrap()
            .item;
        db.curiosity_set_status(parked.id, CuriosityStatus::Parked, None)
            .unwrap();

        let claimed = db
            .curiosity_claim_and_start_exploration(ClaimCuriosityTarget::ById(parked.id), Some(1_000))
            .unwrap()
            .expect("claim parked item by id");
        assert_eq!(claimed.prev_status, CuriosityStatus::Parked);
        assert_eq!(claimed.curiosity.status, CuriosityStatus::Exploring);
        assert_eq!(claimed.curiosity.attempts, 1);

        // Double-claim on exploring item fails closed.
        let dup_err = db
            .curiosity_claim_and_start_exploration(ClaimCuriosityTarget::ById(parked.id), Some(1_100))
            .unwrap_err();
        assert!(matches!(dup_err, DbError::InvalidTransition { .. }));

        // NextQueued skips the currently exploring item.
        assert!(db
            .curiosity_claim_and_start_exploration(
                ClaimCuriosityTarget::NextQueued { fallback_seed: None },
                Some(1_200),
            )
            .unwrap()
            .is_none());

        // Restoring on failure preserves Parked instead of resetting to Queued.
        db.exploration_fail_and_restore_curiosity(
            claimed.run.id,
            parked.id,
            claimed.prev_status,
            "simulated failure",
            Some(1_300),
        )
        .unwrap();
        assert_eq!(db.curiosity_get(parked.id).unwrap().status, CuriosityStatus::Parked);
        assert_eq!(db.exploration_get(claimed.run.id).unwrap().status, ExplorationRunStatus::Failed);

        // Queued claim + atomic completion transaction.
        let queued = db
            .curiosity_add(AddCuriosityRequest {
                topic: "Queued topic".to_owned(),
                question: "Complete atomically?".to_owned(),
                domain: CuriosityDomain::AiTech,
                source_kind: CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(80),
                notes: None,
            })
            .unwrap()
            .item;
        let q_claim = db
            .curiosity_claim_and_start_exploration(
                ClaimCuriosityTarget::NextQueued { fallback_seed: None },
                Some(2_000),
            )
            .unwrap()
            .unwrap();
        assert_eq!(q_claim.curiosity.id, queued.id);
        assert_eq!(q_claim.prev_status, CuriosityStatus::Queued);

        let completed = db
            .exploration_complete_tx(CompleteExplorationRequest {
                run_id: q_claim.run.id,
                curiosity_id: queued.id,
                finished_at_ms: Some(2_500),
                sources: vec![json!({ "kind": "memory", "ref": "MEMORY.md" })],
                journal_rel_path: Some("explorations/2026-12-25-queued.md".to_owned()),
                belief_updated: true,
                novelty_score: Some(77),
                teaser: Some("Hook".to_owned()),
                thought_summary: Some("Done".to_owned()),
                curiosity_note: Some("journal saved".to_owned()),
                followups: vec![AddCuriosityRequest {
                    topic: "Follow-up one".to_owned(),
                    question: "Next?".to_owned(),
                    domain: CuriosityDomain::AiTech,
                    source_kind: CuriositySourceKind::Followup,
                    source_url: None,
                    priority: Some(60),
                    notes: None,
                }],
            })
            .unwrap();
        assert_eq!(completed.followups_spawned, 1);
        assert_eq!(completed.curiosity.status, CuriosityStatus::Explored);
        assert_eq!(completed.run.status, ExplorationRunStatus::Completed);
        assert_eq!(db.curiosity_count_by_status(CuriosityStatus::Queued).unwrap(), 1);
    }
}
