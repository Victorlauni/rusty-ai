use crate::db::StateDb;
use crate::error::DbError;
use rusqlite::{params, OptionalExtension, Row, Transaction, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    Planned,
    Working,
    Waiting,
    NeedsYou,
    Done,
    Canceled,
}

impl ItemStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Planned => "planned",
            Self::Working => "working",
            Self::Waiting => "waiting",
            Self::NeedsYou => "needs_you",
            Self::Done => "done",
            Self::Canceled => "canceled",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Canceled)
    }
}

impl fmt::Display for ItemStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ItemStatus {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "planned" => Ok(Self::Planned),
            "working" => Ok(Self::Working),
            "waiting" => Ok(Self::Waiting),
            "needs_you" => Ok(Self::NeedsYou),
            "done" => Ok(Self::Done),
            "canceled" => Ok(Self::Canceled),
            other => Err(DbError::InvalidStatus(other.to_owned())),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemQuestion {
    pub prompt: String,
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default)]
    pub recommended: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Item {
    pub id: i64,
    pub title: String,
    pub done_means: Option<String>,
    pub status: ItemStatus,
    pub version: i64,
    pub question: Option<ItemQuestion>,
    pub wait_note: Option<String>,
    pub close_note: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub closed_at_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemEvent {
    pub id: i64,
    pub item_id: i64,
    pub kind: String,
    pub actor: String,
    pub body: Option<String>,
    pub payload_json: Option<String>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemLink {
    pub id: i64,
    pub item_id: i64,
    pub kind: String,
    pub target_ref: String,
    pub label: Option<String>,
    pub active: bool,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemDetail {
    pub item: Item,
    pub events: Vec<ItemEvent>,
    pub links: Vec<ItemLink>,
}

#[derive(Debug, Clone)]
pub struct AddItemRequest {
    pub title: String,
    pub done_means: Option<String>,
    pub status: ItemStatus,
    pub actor: String,
}

#[derive(Debug, Clone, Default)]
pub struct ListItemsFilter {
    pub include_all: bool,
    pub status: Option<ItemStatus>,
}

#[derive(Debug, Clone)]
pub struct SetItemRequest {
    pub id: i64,
    pub status: ItemStatus,
    pub expected_version: Option<i64>,
    pub comment: Option<String>,
    pub question: Option<ItemQuestion>,
    pub wait_note: Option<String>,
    pub close_note: Option<String>,
    pub force: bool,
    pub reason: Option<String>,
    pub actor: String,
}

#[derive(Debug, Clone)]
pub struct LinkItemRequest {
    pub item_id: i64,
    pub kind: String,
    pub target_ref: String,
    pub label: Option<String>,
    pub active: bool,
    pub expected_version: Option<i64>,
    pub actor: String,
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

fn parse_question(raw: Option<String>) -> Result<Option<ItemQuestion>, DbError> {
    match raw {
        None => Ok(None),
        Some(s) => Ok(Some(serde_json::from_str(&s)?)),
    }
}

fn row_to_item(row: &Row<'_>) -> Result<Item, DbError> {
    let status_raw: String = row.get(3)?;
    let question_raw: Option<String> = row.get(5)?;
    Ok(Item {
        id: row.get(0)?,
        title: row.get(1)?,
        done_means: row.get(2)?,
        status: ItemStatus::from_str(&status_raw)?,
        version: row.get(4)?,
        question: parse_question(question_raw)?,
        wait_note: row.get(6)?,
        close_note: row.get(7)?,
        created_at_ms: row.get(8)?,
        updated_at_ms: row.get(9)?,
        closed_at_ms: row.get(10)?,
    })
}

fn fetch_item_tx(tx: &Transaction<'_>, id: i64) -> Result<Item, DbError> {
    let mut stmt = tx.prepare(
        "SELECT id, title, done_means, status, version, question_json, wait_note, close_note,
                created_at_ms, updated_at_ms, closed_at_ms
         FROM items WHERE id = ?1;",
    )?;
    let mut rows = stmt.query(params![id])?;
    let Some(row) = rows.next()? else {
        return Err(DbError::NotFound {
            entity: "item",
            id: id.to_string(),
        });
    };
    row_to_item(row)
}

fn check_expected_version(item: &Item, expected: Option<i64>) -> Result<(), DbError> {
    if let Some(exp) = expected {
        if item.version != exp {
            return Err(DbError::VersionConflict {
                item_id: item.id,
                expected: exp,
                actual: item.version,
            });
        }
    }
    Ok(())
}

fn validate_question(q: &ItemQuestion) -> Result<(), DbError> {
    if q.prompt.trim().is_empty() {
        return Err(DbError::ValidationError(
            "question prompt must not be empty".to_owned(),
        ));
    }
    if let Some(rec) = q.recommended {
        if q.options.is_empty() || rec >= q.options.len() {
            return Err(DbError::ValidationError(format!(
                "recommended option index {rec} is out of range for {} option(s)",
                q.options.len()
            )));
        }
    }
    Ok(())
}

fn insert_event(
    tx: &Transaction<'_>,
    item_id: i64,
    kind: &str,
    actor: &str,
    body: Option<&str>,
    payload: Option<&serde_json::Value>,
    ts: i64,
) -> Result<(), DbError> {
    let payload_str = payload.map(serde_json::to_string).transpose()?;
    tx.execute(
        "INSERT INTO item_events (item_id, kind, actor, body, payload_json, created_at_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6);",
        params![item_id, kind, actor, body, payload_str, ts],
    )?;
    Ok(())
}

impl StateDb {
    pub fn add_item(&mut self, req: AddItemRequest) -> Result<Item, DbError> {
        self.ensure_writable()?;
        let title = req.title.trim();
        if title.is_empty() {
            return Err(DbError::ValidationError(
                "item title must not be empty".to_owned(),
            ));
        }
        if !matches!(req.status, ItemStatus::Planned | ItemStatus::Working) {
            return Err(DbError::ValidationError(format!(
                "initial item status must be 'planned' or 'working', got '{}'",
                req.status
            )));
        }
        let done_means = non_empty_trimmed(req.done_means.as_deref());
        let ts = now_ms();

        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO items (title, done_means, status, version, created_at_ms, updated_at_ms)
             VALUES (?1, ?2, ?3, 1, ?4, ?4);",
            params![title, done_means, req.status.as_str(), ts],
        )?;
        let item_id = tx.last_insert_rowid();
        let payload = json!({
            "status": req.status.as_str(),
            "done_means": done_means,
        });
        insert_event(
            &tx,
            item_id,
            "created",
            &req.actor,
            Some(title),
            Some(&payload),
            ts,
        )?;
        let item = fetch_item_tx(&tx, item_id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(item)
    }

    pub fn list_items(&self, filter: ListItemsFilter) -> Result<Vec<Item>, DbError> {
        let mut items = Vec::new();
        if let Some(status) = filter.status {
            let mut stmt = self.conn().prepare(
                "SELECT id, title, done_means, status, version, question_json, wait_note, close_note,
                        created_at_ms, updated_at_ms, closed_at_ms
                 FROM items WHERE status = ?1 ORDER BY id ASC;",
            )?;
            let mut rows = stmt.query(params![status.as_str()])?;
            while let Some(row) = rows.next()? {
                items.push(row_to_item(row)?);
            }
        } else if filter.include_all {
            let mut stmt = self.conn().prepare(
                "SELECT id, title, done_means, status, version, question_json, wait_note, close_note,
                        created_at_ms, updated_at_ms, closed_at_ms
                 FROM items ORDER BY id ASC;",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                items.push(row_to_item(row)?);
            }
        } else {
            let mut stmt = self.conn().prepare(
                "SELECT id, title, done_means, status, version, question_json, wait_note, close_note,
                        created_at_ms, updated_at_ms, closed_at_ms
                 FROM items WHERE status NOT IN ('done', 'canceled') ORDER BY id ASC;",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                items.push(row_to_item(row)?);
            }
        }
        Ok(items)
    }

    pub fn get_item_detail(&self, id: i64) -> Result<ItemDetail, DbError> {
        let mut stmt = self.conn().prepare(
            "SELECT id, title, done_means, status, version, question_json, wait_note, close_note,
                    created_at_ms, updated_at_ms, closed_at_ms
             FROM items WHERE id = ?1;",
        )?;
        let item_opt = stmt.query(params![id])?.next()?.map(row_to_item).transpose()?;
        drop(stmt);
        let Some(item) = item_opt else {
            return Err(DbError::NotFound {
                entity: "item",
                id: id.to_string(),
            });
        };

        let mut ev_stmt = self.conn().prepare(
            "SELECT id, item_id, kind, actor, body, payload_json, created_at_ms
             FROM item_events WHERE item_id = ?1 ORDER BY id ASC;",
        )?;
        let events = ev_stmt
            .query_map(params![id], |r| {
                Ok(ItemEvent {
                    id: r.get(0)?,
                    item_id: r.get(1)?,
                    kind: r.get(2)?,
                    actor: r.get(3)?,
                    body: r.get(4)?,
                    payload_json: r.get(5)?,
                    created_at_ms: r.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut link_stmt = self.conn().prepare(
            "SELECT id, item_id, kind, target_ref, label, active, created_at_ms
             FROM item_links WHERE item_id = ?1 ORDER BY id ASC;",
        )?;
        let links = link_stmt
            .query_map(params![id], |r| {
                let active_int: i64 = r.get(5)?;
                Ok(ItemLink {
                    id: r.get(0)?,
                    item_id: r.get(1)?,
                    kind: r.get(2)?,
                    target_ref: r.get(3)?,
                    label: r.get(4)?,
                    active: active_int != 0,
                    created_at_ms: r.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(ItemDetail {
            item,
            events,
            links,
        })
    }

    pub fn set_item(&mut self, req: SetItemRequest) -> Result<Item, DbError> {
        self.ensure_writable()?;
        let ts = now_ms();
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = fetch_item_tx(&tx, req.id)?;
        check_expected_version(&current, req.expected_version)?;

        if current.status == ItemStatus::NeedsYou
            && current.question.is_some()
            && req.status == ItemStatus::Waiting
        {
            return Err(DbError::InvalidTransition {
                from: current.status.as_str().to_owned(),
                to: req.status.as_str().to_owned(),
                reason: "cannot downgrade needs_you with an open question directly to waiting"
                    .to_owned(),
            });
        }

        let wait_note = if req.status == ItemStatus::Waiting {
            let note = non_empty_trimmed(req.wait_note.as_deref()).ok_or_else(|| {
                DbError::ValidationError(
                    "transitioning to 'waiting' requires a non-empty wait_note".to_owned(),
                )
            })?;
            Some(note)
        } else {
            non_empty_trimmed(req.wait_note.as_deref())
        };

        if let Some(q) = &req.question {
            if req.status != ItemStatus::NeedsYou {
                return Err(DbError::ValidationError(
                    "question can only be attached when status is 'needs_you'".to_owned(),
                ));
            }
            validate_question(q)?;
        }

        let new_question = if req.status == ItemStatus::NeedsYou {
            match req.question {
                Some(q) => Some(q),
                None => current.question.clone(),
            }
        } else {
            None
        };
        let question_json = new_question
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;

        let reason = non_empty_trimmed(req.reason.as_deref());
        let mut close_note = current.close_note.clone();
        let closed_at_ms;
        let mut forced_close = false;

        if req.status.is_terminal() {
            let active_count: i64 = tx
                .query_row(
                    "SELECT COUNT(*) FROM item_links WHERE item_id = ?1 AND active = 1;",
                    params![req.id],
                    |r| r.get(0),
                )
                .optional()?
                .unwrap_or(0);
            if active_count > 0 {
                if !req.force {
                    return Err(DbError::ActiveLinksBlockClose {
                        item_id: req.id,
                        active_count,
                    });
                }
                if reason.is_none() {
                    return Err(DbError::ValidationError(
                        "forcing close with active links requires a non-empty reason".to_owned(),
                    ));
                }
                forced_close = true;
            }
            closed_at_ms = Some(ts);
            close_note = non_empty_trimmed(req.close_note.as_deref())
                .or_else(|| reason.clone())
                .or_else(|| non_empty_trimmed(req.comment.as_deref()))
                .or(close_note);
        } else {
            closed_at_ms = None;
            close_note = None;
        }

        let new_version = current.version + 1;
        tx.execute(
            "UPDATE items
             SET status = ?1,
                 version = ?2,
                 question_json = ?3,
                 wait_note = ?4,
                 close_note = ?5,
                 updated_at_ms = ?6,
                 closed_at_ms = ?7
             WHERE id = ?8;",
            params![
                req.status.as_str(),
                new_version,
                question_json,
                wait_note,
                close_note,
                ts,
                closed_at_ms,
                req.id,
            ],
        )?;

        let event_body = non_empty_trimmed(req.comment.as_deref())
            .or_else(|| reason.clone())
            .or_else(|| wait_note.clone())
            .or_else(|| new_question.as_ref().map(|q| q.prompt.clone()));
        let payload = json!({
            "from": current.status.as_str(),
            "to": req.status.as_str(),
            "forced": forced_close,
            "reason": reason,
            "wait_note": wait_note,
            "question": new_question,
            "close_note": close_note,
        });
        insert_event(
            &tx,
            req.id,
            "status_changed",
            &req.actor,
            event_body.as_deref(),
            Some(&payload),
            ts,
        )?;
        let updated = fetch_item_tx(&tx, req.id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(updated)
    }

    pub fn comment_item(
        &mut self,
        id: i64,
        text: &str,
        expected_version: Option<i64>,
        actor: &str,
    ) -> Result<Item, DbError> {
        self.ensure_writable()?;
        let body = text.trim();
        if body.is_empty() {
            return Err(DbError::ValidationError(
                "comment text must not be empty".to_owned(),
            ));
        }
        let ts = now_ms();
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = fetch_item_tx(&tx, id)?;
        check_expected_version(&current, expected_version)?;
        let new_version = current.version + 1;
        tx.execute(
            "UPDATE items SET version = ?1, updated_at_ms = ?2 WHERE id = ?3;",
            params![new_version, ts, id],
        )?;
        insert_event(&tx, id, "comment", actor, Some(body), None, ts)?;
        let updated = fetch_item_tx(&tx, id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(updated)
    }

    pub fn answer_item(
        &mut self,
        id: i64,
        text: &str,
        expected_version: Option<i64>,
        actor: &str,
    ) -> Result<Item, DbError> {
        self.ensure_writable()?;
        let answer_text = text.trim();
        if answer_text.is_empty() {
            return Err(DbError::ValidationError(
                "answer text must not be empty".to_owned(),
            ));
        }
        let ts = now_ms();
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = fetch_item_tx(&tx, id)?;
        check_expected_version(&current, expected_version)?;
        if current.status != ItemStatus::NeedsYou || current.question.is_none() {
            return Err(DbError::InvalidTransition {
                from: current.status.as_str().to_owned(),
                to: ItemStatus::Working.as_str().to_owned(),
                reason: "item does not have an open needs_you question to answer".to_owned(),
            });
        }
        let new_version = current.version + 1;
        tx.execute(
            "UPDATE items
             SET status = 'working',
                 version = ?1,
                 question_json = NULL,
                 updated_at_ms = ?2
             WHERE id = ?3;",
            params![new_version, ts, id],
        )?;
        let payload = json!({
            "question": current.question,
            "answer": answer_text,
            "from": current.status.as_str(),
            "to": ItemStatus::Working.as_str(),
        });
        insert_event(
            &tx,
            id,
            "answered",
            actor,
            Some(answer_text),
            Some(&payload),
            ts,
        )?;
        let updated = fetch_item_tx(&tx, id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(updated)
    }

    pub fn link_item(&mut self, req: LinkItemRequest) -> Result<(Item, ItemLink), DbError> {
        self.ensure_writable()?;
        let kind = req.kind.trim();
        let target_ref = req.target_ref.trim();
        if kind.is_empty() {
            return Err(DbError::ValidationError(
                "link kind must not be empty".to_owned(),
            ));
        }
        if target_ref.is_empty() {
            return Err(DbError::ValidationError(
                "link target must not be empty".to_owned(),
            ));
        }
        let label = non_empty_trimmed(req.label.as_deref());
        let ts = now_ms();

        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = fetch_item_tx(&tx, req.item_id)?;
        check_expected_version(&current, req.expected_version)?;

        tx.execute(
            "INSERT INTO item_links (item_id, kind, target_ref, label, active, created_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6);",
            params![
                req.item_id,
                kind,
                target_ref,
                label,
                if req.active { 1 } else { 0 },
                ts
            ],
        )?;
        let link_id = tx.last_insert_rowid();
        let new_version = current.version + 1;
        tx.execute(
            "UPDATE items SET version = ?1, updated_at_ms = ?2 WHERE id = ?3;",
            params![new_version, ts, req.item_id],
        )?;
        let payload = json!({
            "link_id": link_id,
            "kind": kind,
            "target_ref": target_ref,
            "label": label,
            "active": req.active,
        });
        insert_event(
            &tx,
            req.item_id,
            "linked",
            &req.actor,
            Some(&format!("{kind}:{target_ref}")),
            Some(&payload),
            ts,
        )?;
        let updated = fetch_item_tx(&tx, req.item_id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;

        let link = ItemLink {
            id: link_id,
            item_id: req.item_id,
            kind: kind.to_owned(),
            target_ref: target_ref.to_owned(),
            label,
            active: req.active,
            created_at_ms: ts,
        };
        Ok((updated, link))
    }

    pub fn done_item(
        &mut self,
        id: i64,
        note: Option<String>,
        force: bool,
        reason: Option<String>,
        expected_version: Option<i64>,
        actor: &str,
    ) -> Result<Item, DbError> {
        let close_note = note.or_else(|| reason.clone());
        self.set_item(SetItemRequest {
            id,
            status: ItemStatus::Done,
            expected_version,
            comment: close_note.clone(),
            question: None,
            wait_note: None,
            close_note,
            force,
            reason,
            actor: actor.to_owned(),
        })
    }

    pub fn cancel_item(
        &mut self,
        id: i64,
        reason: String,
        force: bool,
        expected_version: Option<i64>,
        actor: &str,
    ) -> Result<Item, DbError> {
        let trimmed = reason.trim().to_owned();
        if trimmed.is_empty() {
            return Err(DbError::ValidationError(
                "canceling an item requires a non-empty reason".to_owned(),
            ));
        }
        self.set_item(SetItemRequest {
            id,
            status: ItemStatus::Canceled,
            expected_version,
            comment: Some(trimmed.clone()),
            question: None,
            wait_note: None,
            close_note: Some(trimmed.clone()),
            force,
            reason: Some(trimmed),
            actor: actor.to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn items_lifecycle_cas_and_invariants() {
        let mut db = StateDb::open_in_memory().unwrap();

        let created = db
            .add_item(AddItemRequest {
                title: "Ship Slice 1".to_owned(),
                done_means: Some("Tests and clippy green".to_owned()),
                status: ItemStatus::Planned,
                actor: "tester".to_owned(),
            })
            .unwrap();
        assert_eq!(created.version, 1);
        assert_eq!(created.status, ItemStatus::Planned);

        // CAS mismatch fails.
        let cas_err = db
            .comment_item(created.id, "stale", Some(99), "tester")
            .unwrap_err();
        assert!(matches!(
            cas_err,
            DbError::VersionConflict {
                expected: 99,
                actual: 1,
                ..
            }
        ));

        // Transition to waiting requires non-empty wait_note.
        let wait_err = db
            .set_item(SetItemRequest {
                id: created.id,
                status: ItemStatus::Waiting,
                expected_version: Some(1),
                comment: None,
                question: None,
                wait_note: Some("   ".to_owned()),
                close_note: None,
                force: false,
                reason: None,
                actor: "tester".to_owned(),
            })
            .unwrap_err();
        assert!(matches!(wait_err, DbError::ValidationError(_)));

        // Move to needs_you with an open question.
        let needs_you = db
            .set_item(SetItemRequest {
                id: created.id,
                status: ItemStatus::NeedsYou,
                expected_version: Some(1),
                comment: None,
                question: Some(ItemQuestion {
                    prompt: "Proceed with WAL mode?".to_owned(),
                    options: vec!["Yes".to_owned(), "No".to_owned()],
                    recommended: Some(0),
                }),
                wait_note: None,
                close_note: None,
                force: false,
                reason: None,
                actor: "tester".to_owned(),
            })
            .unwrap();
        assert_eq!(needs_you.version, 2);
        assert_eq!(needs_you.status, ItemStatus::NeedsYou);
        assert!(needs_you.question.is_some());

        // Direct downgrade needs_you (with open question) -> waiting is rejected.
        let downgrade_err = db
            .set_item(SetItemRequest {
                id: created.id,
                status: ItemStatus::Waiting,
                expected_version: Some(2),
                comment: None,
                question: None,
                wait_note: Some("later".to_owned()),
                close_note: None,
                force: false,
                reason: None,
                actor: "tester".to_owned(),
            })
            .unwrap_err();
        assert!(matches!(downgrade_err, DbError::InvalidTransition { .. }));

        // Answering clears the open question and transitions to working.
        let answered = db
            .answer_item(created.id, "Yes, use WAL", Some(2), "human")
            .unwrap();
        assert_eq!(answered.version, 3);
        assert_eq!(answered.status, ItemStatus::Working);
        assert!(answered.question.is_none());

        // Attach an inactive link (should not block close).
        let (after_inactive, _) = db
            .link_item(LinkItemRequest {
                item_id: created.id,
                kind: "doc".to_owned(),
                target_ref: "notes.md".to_owned(),
                label: None,
                active: false,
                expected_version: Some(3),
                actor: "tester".to_owned(),
            })
            .unwrap();
        assert_eq!(after_inactive.version, 4);

        // Attach an active link (must block done/cancel without force + reason).
        let (after_active, _) = db
            .link_item(LinkItemRequest {
                item_id: created.id,
                kind: "pr".to_owned(),
                target_ref: "PR#42".to_owned(),
                label: Some("review pending".to_owned()),
                active: true,
                expected_version: Some(4),
                actor: "tester".to_owned(),
            })
            .unwrap();
        assert_eq!(after_active.version, 5);

        let blocked_done = db
            .done_item(created.id, Some("fin".to_owned()), false, None, Some(5), "tester")
            .unwrap_err();
        assert!(matches!(
            blocked_done,
            DbError::ActiveLinksBlockClose {
                active_count: 1,
                ..
            }
        ));

        let blocked_cancel = db
            .cancel_item(created.id, "changed mind".to_owned(), false, Some(5), "tester")
            .unwrap_err();
        assert!(matches!(
            blocked_cancel,
            DbError::ActiveLinksBlockClose {
                active_count: 1,
                ..
            }
        ));

        // Force without reason is rejected.
        let force_no_reason = db
            .done_item(created.id, None, true, Some("  ".to_owned()), Some(5), "tester")
            .unwrap_err();
        assert!(matches!(force_no_reason, DbError::ValidationError(_)));

        // Force WITH non-empty reason succeeds.
        let closed = db
            .done_item(
                created.id,
                Some("merged elsewhere".to_owned()),
                true,
                Some("superseding PR merged".to_owned()),
                Some(5),
                "human",
            )
            .unwrap();
        assert_eq!(closed.version, 6);
        assert_eq!(closed.status, ItemStatus::Done);
        assert!(closed.closed_at_ms.is_some());

        // Default list excludes terminal items; --all includes them.
        assert!(db.list_items(ListItemsFilter::default()).unwrap().is_empty());
        assert_eq!(
            db.list_items(ListItemsFilter {
                include_all: true,
                status: None
            })
            .unwrap()
            .len(),
            1
        );

        let detail = db.get_item_detail(created.id).unwrap();
        assert_eq!(detail.events.len(), 6);
        assert_eq!(detail.links.len(), 2);
        assert_eq!(detail.events[2].kind, "answered");
    }

    #[test]
    fn inactive_link_alone_allows_close_and_cancel_works() {
        let mut db = StateDb::open_in_memory().unwrap();
        let item = db
            .add_item(AddItemRequest {
                title: "Throwaway".to_owned(),
                done_means: None,
                status: ItemStatus::Working,
                actor: "tester".to_owned(),
            })
            .unwrap();
        db.link_item(LinkItemRequest {
            item_id: item.id,
            kind: "ref".to_owned(),
            target_ref: "old".to_owned(),
            label: None,
            active: false,
            expected_version: Some(1),
            actor: "tester".to_owned(),
        })
        .unwrap();
        let canceled = db
            .cancel_item(item.id, "no longer needed".to_owned(), false, Some(2), "tester")
            .unwrap();
        assert_eq!(canceled.status, ItemStatus::Canceled);
        assert_eq!(canceled.close_note.as_deref(), Some("no longer needed"));
    }
}
