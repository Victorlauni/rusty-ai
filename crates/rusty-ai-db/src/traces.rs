use crate::db::StateDb;
use crate::error::DbError;
use rusqlite::{params, Row, Transaction, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceTagKind {
    Gold,
    Edited,
    Rejected,
}

impl TraceTagKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gold => "gold",
            Self::Edited => "edited",
            Self::Rejected => "rejected",
        }
    }
}

impl fmt::Display for TraceTagKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TraceTagKind {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gold" => Ok(Self::Gold),
            "edited" => Ok(Self::Edited),
            "rejected" => Ok(Self::Rejected),
            other => Err(DbError::ValidationError(format!(
                "invalid trace tag '{other}' (expected one of: gold, edited, rejected)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trace {
    pub id: i64,
    pub created_at_ms: i64,
    pub session_id: Option<String>,
    pub source: String,
    pub model: Option<String>,
    pub endpoint: Option<String>,
    pub request_json: Option<String>,
    pub response_text: Option<String>,
    pub tool_calls_json: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub ttft_ms: Option<i64>,
    pub total_ms: Option<i64>,
    pub free_vram_mib: Option<i64>,
    pub truncated: bool,
    pub status: String,
    pub error_text: Option<String>,
    pub loop_run_id: Option<String>,
    pub step_index: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub prompt_ms: Option<i64>,
    pub predicted_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceTag {
    pub id: i64,
    pub trace_id: i64,
    pub tag: TraceTagKind,
    pub edited_response: Option<String>,
    pub note: Option<String>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceDetail {
    pub trace: Trace,
    pub tags: Vec<TraceTag>,
}

#[derive(Debug, Clone)]
pub struct InsertTraceRequest {
    pub created_at_ms: Option<i64>,
    pub session_id: Option<String>,
    pub source: String,
    pub model: Option<String>,
    pub endpoint: Option<String>,
    pub request_json: Option<String>,
    pub response_text: Option<String>,
    pub tool_calls_json: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub ttft_ms: Option<i64>,
    pub total_ms: Option<i64>,
    pub free_vram_mib: Option<i64>,
    pub truncated: bool,
    pub status: String,
    pub error_text: Option<String>,
    pub loop_run_id: Option<String>,
    pub step_index: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub prompt_ms: Option<i64>,
    pub predicted_ms: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct ListTracesFilter {
    pub limit: usize,
    pub tag: Option<TraceTagKind>,
}

impl Default for ListTracesFilter {
    fn default() -> Self {
        Self {
            limit: 20,
            tag: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TagTraceRequest {
    pub trace_id: i64,
    pub tag: TraceTagKind,
    pub edited_response: Option<String>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Jsonl,
    Sft,
    Dpo,
    Promptfoo,
}

impl ExportFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Jsonl => "jsonl",
            Self::Sft => "sft",
            Self::Dpo => "dpo",
            Self::Promptfoo => "promptfoo",
        }
    }
}

impl fmt::Display for ExportFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ExportFormat {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "jsonl" => Ok(Self::Jsonl),
            "sft" => Ok(Self::Sft),
            "dpo" => Ok(Self::Dpo),
            "promptfoo" => Ok(Self::Promptfoo),
            other => Err(DbError::ValidationError(format!(
                "invalid export format '{other}' (expected one of: jsonl, sft, dpo, promptfoo)"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportTracesRequest {
    pub out_path: PathBuf,
    pub tag: Option<TraceTagKind>,
    pub format: ExportFormat,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportTracesSummary {
    pub out_path: PathBuf,
    pub format: ExportFormat,
    pub exported: usize,
    pub skipped_duplicate: usize,
    pub skipped_incomplete: usize,
    pub total_in_file: usize,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn non_empty_opt(opt: Option<String>) -> Option<String> {
    opt.filter(|s| !s.trim().is_empty())
}

fn row_to_trace(row: &Row<'_>) -> Result<Trace, DbError> {
    let truncated_int: i64 = row.get(14)?;
    Ok(Trace {
        id: row.get(0)?,
        created_at_ms: row.get(1)?,
        session_id: row.get(2)?,
        source: row.get(3)?,
        model: row.get(4)?,
        endpoint: row.get(5)?,
        request_json: row.get(6)?,
        response_text: row.get(7)?,
        tool_calls_json: row.get(8)?,
        prompt_tokens: row.get(9)?,
        completion_tokens: row.get(10)?,
        ttft_ms: row.get(11)?,
        total_ms: row.get(12)?,
        free_vram_mib: row.get(13)?,
        truncated: truncated_int != 0,
        status: row.get(15)?,
        error_text: row.get(16)?,
        loop_run_id: row.get(17)?,
        step_index: row.get(18)?,
        cached_tokens: row.get(19)?,
        prompt_ms: row.get(20)?,
        predicted_ms: row.get(21)?,
    })
}

fn row_to_trace_tag(row: &Row<'_>) -> Result<TraceTag, DbError> {
    let raw_tag: String = row.get(2)?;
    Ok(TraceTag {
        id: row.get(0)?,
        trace_id: row.get(1)?,
        tag: TraceTagKind::from_str(&raw_tag)?,
        edited_response: row.get(3)?,
        note: row.get(4)?,
        created_at_ms: row.get(5)?,
    })
}

fn trace_select_cols(conn: &rusqlite::Connection, prefix: &str) -> Result<String, DbError> {
    let opt_col = |name: &str| -> Result<String, DbError> {
        if crate::db::column_exists(conn, "traces", name)? {
            Ok(format!("{prefix}{name}"))
        } else {
            Ok(format!("NULL AS {name}"))
        }
    };
    Ok(format!(
        "{prefix}id, {prefix}created_at_ms, {prefix}session_id, {prefix}source, {prefix}model, {prefix}endpoint, \
         {prefix}request_json, {prefix}response_text, {prefix}tool_calls_json, {prefix}prompt_tokens, \
         {prefix}completion_tokens, {prefix}ttft_ms, {prefix}total_ms, {prefix}free_vram_mib, \
         {prefix}truncated, {prefix}status, {prefix}error_text, {}, {}, {}, {}, {}",
        opt_col("loop_run_id")?,
        opt_col("step_index")?,
        opt_col("cached_tokens")?,
        opt_col("prompt_ms")?,
        opt_col("predicted_ms")?,
    ))
}

fn fetch_trace_tx(tx: &Transaction<'_>, id: i64) -> Result<Trace, DbError> {
    let cols = trace_select_cols(tx, "")?;
    let mut stmt = tx.prepare(&format!("SELECT {cols} FROM traces WHERE id = ?1;"))?;
    let mut rows = stmt.query(params![id])?;
    let Some(row) = rows.next()? else {
        return Err(DbError::NotFound {
            entity: "trace",
            id: id.to_string(),
        });
    };
    row_to_trace(row)
}

fn fetch_tags_for_trace(db: &StateDb, trace_id: i64) -> Result<Vec<TraceTag>, DbError> {
    let mut stmt = db.conn().prepare(
        "SELECT id, trace_id, tag, edited_response, note, created_at_ms
         FROM trace_tags WHERE trace_id = ?1 ORDER BY id ASC;",
    )?;
    let mut rows = stmt.query(params![trace_id])?;
    let mut tags = Vec::new();
    while let Some(row) = rows.next()? {
        tags.push(row_to_trace_tag(row)?);
    }
    Ok(tags)
}

fn load_existing_trace_ids(path: &Path, format: ExportFormat) -> Result<HashSet<String>, DbError> {
    let mut ids = HashSet::new();
    if !path.is_file() {
        return Ok(ids);
    }
    let content = fs::read_to_string(path)?;
    if format == ExportFormat::Promptfoo {
        for raw in content.lines() {
            let trimmed = raw.trim();
            if let Some(rest) = trimmed.strip_prefix("trace_id:") {
                let val = rest.trim();
                let parsed = if let Ok(s) = serde_json::from_str::<String>(val) {
                    s
                } else {
                    val.trim_matches('"').trim_matches('\'').to_owned()
                };
                if !parsed.is_empty() {
                    ids.insert(parsed);
                }
            }
        }
        return Ok(ids);
    }
    for raw in content.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if let Some(tid) = value.get("trace_id") {
            match tid {
                Value::String(s) if !s.trim().is_empty() => {
                    ids.insert(s.clone());
                }
                Value::Number(n) => {
                    ids.insert(n.to_string());
                }
                _ => {}
            }
        }
    }
    Ok(ids)
}

fn yaml_quote(s: &str) -> Result<String, DbError> {
    // Every JSON string literal is a valid YAML 1.2 double-quoted scalar.
    Ok(serde_json::to_string(s)?)
}

fn redact_str(s: &str) -> String {
    rusty_ai_core::secrets::redact_secret_like(s).redacted_text
}

fn bounded_single_line(s: &str, max_chars: usize) -> String {
    s.replace(['\r', '\n'], " ")
        .trim()
        .chars()
        .take(max_chars)
        .collect()
}

fn format_promptfoo_yaml_item(detail: &TraceDetail) -> Result<Option<String>, DbError> {
    let trace = &detail.trace;
    let Some(raw_prompt) = extract_prompt_from_request(trace.request_json.as_deref()) else {
        return Ok(None);
    };
    let latest_tag = detail.tags.last();
    let tag_name = latest_tag.map(|t| t.tag.as_str()).unwrap_or("untagged");
    let raw_expected = latest_edited_response(&detail.tags, true)
        .or_else(|| trace.response_text.clone())
        .unwrap_or_default();
    if raw_expected.trim().is_empty() && tag_name != "rejected" {
        return Ok(None);
    }

    let safe_prompt = redact_str(&raw_prompt);
    let safe_expected = redact_str(&raw_expected);
    let safe_note = latest_tag
        .and_then(|t| t.note.as_deref())
        .map(|n| bounded_single_line(&redact_str(n), 200));
    let safe_loop_run_id = trace.loop_run_id.as_deref().map(redact_str);

    let description = match &safe_note {
        Some(note) if !note.is_empty() => format!("Trace #{} [{tag_name}]: {note}", trace.id),
        _ => format!("Trace #{} [{tag_name}]", trace.id),
    };

    let (assert_type, assert_value) = if tag_name == "rejected" {
        let bad = bounded_single_line(&safe_expected, 100);
        if !bad.is_empty() && !bad.contains("[REDACTED") {
            ("not-icontains", Some(bad))
        } else {
            ("not-icontains", Some("ERROR:".to_owned()))
        }
    } else if serde_json::from_str::<Value>(&raw_expected).is_ok() {
        ("is-json", None)
    } else {
        let snippet = bounded_single_line(&safe_expected, 60);
        if !snippet.is_empty() && !snippet.contains("[REDACTED") {
            ("icontains", Some(snippet))
        } else {
            ("not-icontains", Some("REDACTED".to_owned()))
        }
    };

    let mut out = String::new();
    out.push_str(&format!("- description: {}\n", yaml_quote(&description)?));
    out.push_str("  vars:\n");
    out.push_str(&format!("    user_request: {}\n", yaml_quote(&safe_prompt)?));
    out.push_str("  assert:\n");
    out.push_str(&format!("    - type: {}\n", yaml_quote(assert_type)?));
    if let Some(val) = assert_value {
        out.push_str(&format!("      value: {}\n", yaml_quote(&val)?));
    }
    out.push_str("  metadata:\n");
    out.push_str(&format!(
        "    trace_id: {}\n",
        yaml_quote(&trace.id.to_string())?
    ));
    out.push_str(&format!("    tag: {}\n", yaml_quote(tag_name)?));
    if let Some(lrid) = safe_loop_run_id {
        out.push_str(&format!("    loop_run_id: {}\n", yaml_quote(&lrid)?));
    }
    if let Some(cached) = trace.cached_tokens {
        out.push_str(&format!("    cached_tokens: {cached}\n"));
    }
    Ok(Some(out))
}

fn extract_messages_from_request(request_json: Option<&str>) -> Option<Vec<Value>> {
    let raw = request_json?;
    let parsed: Value = serde_json::from_str(raw).ok()?;
    if let Some(msgs) = parsed.get("messages").and_then(Value::as_array) {
        if !msgs.is_empty() {
            return Some(msgs.clone());
        }
    }
    if let Some(prompt) = parsed.get("prompt").and_then(Value::as_str) {
        if !prompt.is_empty() {
            return Some(vec![json!({ "role": "user", "content": prompt })]);
        }
    }
    None
}

fn extract_prompt_from_request(request_json: Option<&str>) -> Option<String> {
    let raw = request_json?;
    let parsed: Value = serde_json::from_str(raw).ok()?;
    if let Some(prompt) = parsed.get("prompt").and_then(Value::as_str) {
        if !prompt.is_empty() {
            return Some(prompt.to_owned());
        }
    }
    if let Some(msgs) = parsed.get("messages").and_then(Value::as_array) {
        for msg in msgs.iter().rev() {
            if msg.get("role").and_then(Value::as_str) == Some("user") {
                if let Some(content) = msg.get("content").and_then(Value::as_str) {
                    if !content.is_empty() {
                        return Some(content.to_owned());
                    }
                }
            }
        }
    }
    None
}

fn latest_edited_response(tags: &[TraceTag], prefer_edited_tag: bool) -> Option<String> {
    if prefer_edited_tag {
        for tag in tags.iter().rev() {
            if tag.tag == TraceTagKind::Edited {
                if let Some(resp) = tag.edited_response.as_deref() {
                    if !resp.is_empty() {
                        return Some(resp.to_owned());
                    }
                }
            }
        }
    }
    for tag in tags.iter().rev() {
        if let Some(resp) = tag.edited_response.as_deref() {
            if !resp.is_empty() {
                return Some(resp.to_owned());
            }
        }
    }
    None
}

fn format_export_record(detail: &TraceDetail, format: ExportFormat) -> Option<Value> {
    let trace = &detail.trace;
    let trace_id = trace.id.to_string();
    match format {
        ExportFormat::Jsonl => Some(json!({
            "trace_id": trace_id,
            "id": trace.id,
            "created_at_ms": trace.created_at_ms,
            "session_id": trace.session_id,
            "source": trace.source,
            "model": trace.model,
            "endpoint": trace.endpoint,
            "request_json": trace.request_json,
            "response_text": trace.response_text,
            "tool_calls_json": trace.tool_calls_json,
            "prompt_tokens": trace.prompt_tokens,
            "completion_tokens": trace.completion_tokens,
            "ttft_ms": trace.ttft_ms,
            "total_ms": trace.total_ms,
            "free_vram_mib": trace.free_vram_mib,
            "truncated": trace.truncated,
            "status": trace.status,
            "error_text": trace.error_text,
            "loop_run_id": trace.loop_run_id,
            "step_index": trace.step_index,
            "cached_tokens": trace.cached_tokens,
            "prompt_ms": trace.prompt_ms,
            "predicted_ms": trace.predicted_ms,
            "tags": detail.tags,
        })),
        ExportFormat::Sft => {
            let mut messages = extract_messages_from_request(trace.request_json.as_deref())?;
            let assistant = latest_edited_response(&detail.tags, true)
                .or_else(|| trace.response_text.clone())?;
            if assistant.is_empty() {
                return None;
            }
            messages.push(json!({ "role": "assistant", "content": assistant }));
            Some(json!({
                "id": format!("sft-{trace_id}"),
                "trace_id": trace_id,
                "source": trace.source,
                "created_at_ms": trace.created_at_ms,
                "messages": messages,
            }))
        }
        ExportFormat::Dpo => {
            let prompt = extract_prompt_from_request(trace.request_json.as_deref())?;
            let chosen = latest_edited_response(&detail.tags, false)?;
            let rejected = trace.response_text.clone().filter(|s| !s.is_empty())?;
            Some(json!({
                "id": format!("dpo-{trace_id}"),
                "trace_id": trace_id,
                "source": "hitl_preference",
                "created_at_ms": trace.created_at_ms,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }))
        }
        ExportFormat::Promptfoo => None,
    }
}

impl StateDb {
    pub fn insert_trace(&mut self, req: InsertTraceRequest) -> Result<Trace, DbError> {
        self.ensure_writable()?;
        if req.source.trim().is_empty() {
            return Err(DbError::ValidationError(
                "trace source must not be empty".to_owned(),
            ));
        }
        if req.status.trim().is_empty() {
            return Err(DbError::ValidationError(
                "trace status must not be empty".to_owned(),
            ));
        }
        let created_at_ms = req.created_at_ms.unwrap_or_else(now_ms);
        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO traces (
                created_at_ms, session_id, source, model, endpoint,
                request_json, response_text, tool_calls_json, prompt_tokens,
                completion_tokens, ttft_ms, total_ms, free_vram_mib,
                truncated, status, error_text,
                loop_run_id, step_index, cached_tokens, prompt_ms, predicted_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21);",
            params![
                created_at_ms,
                req.session_id,
                req.source.trim(),
                req.model,
                req.endpoint,
                req.request_json,
                req.response_text,
                req.tool_calls_json,
                req.prompt_tokens,
                req.completion_tokens,
                req.ttft_ms,
                req.total_ms,
                req.free_vram_mib,
                if req.truncated { 1 } else { 0 },
                req.status.trim(),
                req.error_text,
                req.loop_run_id,
                req.step_index,
                req.cached_tokens,
                req.prompt_ms,
                req.predicted_ms,
            ],
        )?;
        let id = tx.last_insert_rowid();
        let trace = fetch_trace_tx(&tx, id)?;
        tx.commit()?;
        self.harden_if_file_backed()?;
        Ok(trace)
    }

    pub fn list_traces(&self, filter: ListTracesFilter) -> Result<Vec<TraceDetail>, DbError> {
        let limit = filter.limit.max(1) as i64;
        let mut traces = Vec::new();
        if let Some(tag) = filter.tag {
            let cols = trace_select_cols(self.conn(), "t.")?;
            let mut stmt = self.conn().prepare(&format!(
                "SELECT {cols}
                 FROM traces t
                 WHERE EXISTS (
                     SELECT 1 FROM trace_tags tt
                     WHERE tt.trace_id = t.id AND tt.tag = ?1
                 )
                 ORDER BY t.created_at_ms DESC, t.id DESC
                 LIMIT ?2;"
            ))?;
            let mut rows = stmt.query(params![tag.as_str(), limit])?;
            while let Some(row) = rows.next()? {
                traces.push(row_to_trace(row)?);
            }
        } else {
            let cols = trace_select_cols(self.conn(), "")?;
            let mut stmt = self.conn().prepare(&format!(
                "SELECT {cols}
                 FROM traces
                 ORDER BY created_at_ms DESC, id DESC
                 LIMIT ?1;"
            ))?;
            let mut rows = stmt.query(params![limit])?;
            while let Some(row) = rows.next()? {
                traces.push(row_to_trace(row)?);
            }
        }

        let mut details = Vec::with_capacity(traces.len());
        for trace in traces {
            let tags = fetch_tags_for_trace(self, trace.id)?;
            details.push(TraceDetail { trace, tags });
        }
        Ok(details)
    }

    pub fn list_traces_in_range(
        &self,
        start_ms: i64,
        end_ms_exclusive: i64,
        limit: usize,
    ) -> Result<Vec<TraceDetail>, DbError> {
        let limit = limit.max(1) as i64;
        let cols = trace_select_cols(self.conn(), "")?;
        let mut stmt = self.conn().prepare(&format!(
            "SELECT {cols}
             FROM traces
             WHERE created_at_ms >= ?1 AND created_at_ms < ?2
             ORDER BY created_at_ms ASC, id ASC
             LIMIT ?3;"
        ))?;
        let mut rows = stmt.query(params![start_ms, end_ms_exclusive, limit])?;
        let mut traces = Vec::new();
        while let Some(row) = rows.next()? {
            traces.push(row_to_trace(row)?);
        }
        drop(rows);
        drop(stmt);

        let mut details = Vec::with_capacity(traces.len());
        for trace in traces {
            let tags = fetch_tags_for_trace(self, trace.id)?;
            details.push(TraceDetail { trace, tags });
        }
        Ok(details)
    }

    pub fn traces_last_activity_at_ms(&self) -> Result<Option<i64>, DbError> {
        if self.is_read_only() && !crate::db::table_exists(self.conn(), "traces")? {
            return Ok(None);
        }
        let latest: Option<i64> = self
            .conn()
            .query_row("SELECT MAX(created_at_ms) FROM traces;", [], |r| r.get(0))?;
        Ok(latest)
    }

    pub fn get_trace(&self, id: i64) -> Result<TraceDetail, DbError> {
        let cols = trace_select_cols(self.conn(), "")?;
        let mut stmt = self.conn().prepare(&format!("SELECT {cols} FROM traces WHERE id = ?1;"))?;
        let trace_opt = stmt.query(params![id])?.next()?.map(row_to_trace).transpose()?;
        drop(stmt);
        let Some(trace) = trace_opt else {
            return Err(DbError::NotFound {
                entity: "trace",
                id: id.to_string(),
            });
        };
        let tags = fetch_tags_for_trace(self, trace.id)?;
        Ok(TraceDetail { trace, tags })
    }

    pub fn resolve_trace_id(&self, trace_ref: &str) -> Result<i64, DbError> {
        let trimmed = trace_ref.trim();
        if trimmed.is_empty() {
            return Err(DbError::ValidationError(
                "trace reference must not be empty".to_owned(),
            ));
        }
        if let Ok(id) = trimmed.parse::<i64>() {
            return Ok(id);
        }
        let mut stmt = self.conn().prepare(
            "SELECT id FROM traces WHERE session_id = ?1 ORDER BY id DESC LIMIT 1;",
        )?;
        let mut rows = stmt.query(params![trimmed])?;
        let Some(row) = rows.next()? else {
            return Err(DbError::NotFound {
                entity: "trace",
                id: trimmed.to_owned(),
            });
        };
        Ok(row.get(0)?)
    }

    pub fn tag_trace(&mut self, req: TagTraceRequest) -> Result<TraceTag, DbError> {
        self.ensure_writable()?;
        let edited_response = non_empty_opt(req.edited_response);
        let note = non_empty_opt(req.note);
        let created_at_ms = now_ms();

        let tx = self
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let _ = fetch_trace_tx(&tx, req.trace_id)?;
        tx.execute(
            "INSERT INTO trace_tags (trace_id, tag, edited_response, note, created_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5);",
            params![
                req.trace_id,
                req.tag.as_str(),
                edited_response,
                note,
                created_at_ms,
            ],
        )?;
        let id = tx.last_insert_rowid();
        tx.commit()?;
        self.harden_if_file_backed()?;

        Ok(TraceTag {
            id,
            trace_id: req.trace_id,
            tag: req.tag,
            edited_response,
            note,
            created_at_ms,
        })
    }

    pub fn export_traces_jsonl(
        &self,
        req: ExportTracesRequest,
    ) -> Result<ExportTracesSummary, DbError> {
        let mut seen = load_existing_trace_ids(&req.out_path, req.format)?;
        let mut traces = Vec::new();
        if let Some(tag) = req.tag {
            let cols = trace_select_cols(self.conn(), "t.")?;
            let mut stmt = self.conn().prepare(&format!(
                "SELECT {cols}
                 FROM traces t
                 WHERE EXISTS (
                     SELECT 1 FROM trace_tags tt
                     WHERE tt.trace_id = t.id AND tt.tag = ?1
                 )
                 ORDER BY t.id ASC;"
            ))?;
            let mut rows = stmt.query(params![tag.as_str()])?;
            while let Some(row) = rows.next()? {
                traces.push(row_to_trace(row)?);
            }
        } else {
            let cols = trace_select_cols(self.conn(), "")?;
            let mut stmt = self.conn().prepare(&format!(
                "SELECT {cols}
                 FROM traces
                 ORDER BY id ASC;"
            ))?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                traces.push(row_to_trace(row)?);
            }
        }

        let mut entries = Vec::new();
        let mut skipped_duplicate = 0usize;
        let mut skipped_incomplete = 0usize;

        for trace in traces {
            let key = trace.id.to_string();
            if seen.contains(&key) {
                skipped_duplicate += 1;
                continue;
            }
            let tags = fetch_tags_for_trace(self, trace.id)?;
            let detail = TraceDetail { trace, tags };
            if req.format == ExportFormat::Promptfoo {
                let Some(yaml_item) = format_promptfoo_yaml_item(&detail)? else {
                    skipped_incomplete += 1;
                    continue;
                };
                entries.push(yaml_item);
                seen.insert(key);
                continue;
            }
            let Some(record) = format_export_record(&detail, req.format) else {
                skipped_incomplete += 1;
                continue;
            };
            entries.push(format!("{}\n", serde_json::to_string(&record)?));
            seen.insert(key);
        }

        let exported = entries.len();
        if exported > 0 {
            if let Some(parent) = req.out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&req.out_path)?;
            for entry in &entries {
                file.write_all(entry.as_bytes())?;
            }
            file.flush()?;
        }

        Ok(ExportTracesSummary {
            out_path: req.out_path,
            format: req.format,
            exported,
            skipped_duplicate,
            skipped_incomplete,
            total_in_file: seen.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::WRITE_FLOOR_KEY;
    use tempfile::TempDir;

    fn sample_chat_trace(session_id: &str, response: &str, created_at_ms: i64) -> InsertTraceRequest {
        InsertTraceRequest {
            created_at_ms: Some(created_at_ms),
            session_id: Some(session_id.to_owned()),
            source: "proxy".to_owned(),
            model: Some("Qwen3.5-9B-Q5_K_M".to_owned()),
            endpoint: Some("/v1/chat/completions".to_owned()),
            request_json: Some(
                json!({
                    "model": "Qwen3.5-9B-Q5_K_M",
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "What is 2+2?"}
                    ]
                })
                .to_string(),
            ),
            response_text: Some(response.to_owned()),
            tool_calls_json: None,
            prompt_tokens: Some(12),
            completion_tokens: Some(4),
            ttft_ms: Some(45),
            total_ms: Some(120),
            free_vram_mib: Some(9200),
            truncated: false,
            status: "ok".to_owned(),
            error_text: None,
            loop_run_id: None,
            step_index: None,
            cached_tokens: None,
            prompt_ms: None,
            predicted_ms: None,
        }
    }

    #[test]
    fn insert_list_show_tag_and_resolve_uuid() {
        let mut db = StateDb::open_in_memory().unwrap();
        let t1 = db
            .insert_trace(sample_chat_trace("uuid-1", "4", 1000))
            .unwrap();
        let t2 = db
            .insert_trace(sample_chat_trace("uuid-2", "four", 2000))
            .unwrap();

        assert_eq!(db.resolve_trace_id(&t1.id.to_string()).unwrap(), t1.id);
        assert_eq!(db.resolve_trace_id("uuid-2").unwrap(), t2.id);
        assert!(matches!(
            db.resolve_trace_id("missing-uuid"),
            Err(DbError::NotFound { entity: "trace", .. })
        ));

        db.tag_trace(TagTraceRequest {
            trace_id: t1.id,
            tag: TraceTagKind::Gold,
            edited_response: None,
            note: Some("exact answer".to_owned()),
        })
        .unwrap();
        db.tag_trace(TagTraceRequest {
            trace_id: t1.id,
            tag: TraceTagKind::Gold,
            edited_response: None,
            note: Some("second gold tag".to_owned()),
        })
        .unwrap();
        db.tag_trace(TagTraceRequest {
            trace_id: t2.id,
            tag: TraceTagKind::Edited,
            edited_response: Some("4".to_owned()),
            note: Some("prefer numeral".to_owned()),
        })
        .unwrap();

        let all = db.list_traces(ListTracesFilter::default()).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].trace.id, t2.id);
        assert_eq!(all[1].trace.id, t1.id);

        // EXISTS filter must not duplicate t1 even though it has two gold tags.
        let gold = db
            .list_traces(ListTracesFilter {
                limit: 10,
                tag: Some(TraceTagKind::Gold),
            })
            .unwrap();
        assert_eq!(gold.len(), 1);
        assert_eq!(gold[0].trace.id, t1.id);
        assert_eq!(gold[0].tags.len(), 2);

        let detail = db.get_trace(t2.id).unwrap();
        assert_eq!(detail.tags.len(), 1);
        assert_eq!(detail.tags[0].tag, TraceTagKind::Edited);
        assert_eq!(detail.tags[0].edited_response.as_deref(), Some("4"));
    }

    #[test]
    fn export_jsonl_sft_dpo_deduplicates_by_trace_id() {
        let temp = TempDir::new().unwrap();
        let mut db = StateDb::open_in_memory().unwrap();
        let t1 = db
            .insert_trace(sample_chat_trace("u1", "4", 1000))
            .unwrap();
        let t2 = db
            .insert_trace(sample_chat_trace("u2", "wrong answer", 2000))
            .unwrap();

        db.tag_trace(TagTraceRequest {
            trace_id: t1.id,
            tag: TraceTagKind::Gold,
            edited_response: None,
            note: None,
        })
        .unwrap();
        db.tag_trace(TagTraceRequest {
            trace_id: t2.id,
            tag: TraceTagKind::Edited,
            edited_response: Some("The answer is 4.".to_owned()),
            note: None,
        })
        .unwrap();

        // JSONL export + dedup re-export
        let jsonl_path = temp.path().join("exports").join("all.jsonl");
        let s1 = db
            .export_traces_jsonl(ExportTracesRequest {
                out_path: jsonl_path.clone(),
                tag: None,
                format: ExportFormat::Jsonl,
            })
            .unwrap();
        assert_eq!(s1.exported, 2);
        assert_eq!(s1.skipped_duplicate, 0);

        let s2 = db
            .export_traces_jsonl(ExportTracesRequest {
                out_path: jsonl_path.clone(),
                tag: None,
                format: ExportFormat::Jsonl,
            })
            .unwrap();
        assert_eq!(s2.exported, 0);
        assert_eq!(s2.skipped_duplicate, 2);
        assert_eq!(s2.total_in_file, 2);

        // SFT export uses edited response when present
        let sft_path = temp.path().join("sft.jsonl");
        let sft_sum = db
            .export_traces_jsonl(ExportTracesRequest {
                out_path: sft_path.clone(),
                tag: None,
                format: ExportFormat::Sft,
            })
            .unwrap();
        assert_eq!(sft_sum.exported, 2);
        let sft_lines: Vec<Value> = fs::read_to_string(&sft_path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(sft_lines[0]["messages"][2]["content"], "4");
        assert_eq!(sft_lines[1]["messages"][2]["content"], "The answer is 4.");

        // DPO export includes only traces with edited_response
        let dpo_path = temp.path().join("dpo.jsonl");
        let dpo_sum = db
            .export_traces_jsonl(ExportTracesRequest {
                out_path: dpo_path.clone(),
                tag: None,
                format: ExportFormat::Dpo,
            })
            .unwrap();
        assert_eq!(dpo_sum.exported, 1);
        assert_eq!(dpo_sum.skipped_incomplete, 1);
        let dpo_val: Value =
            serde_json::from_str(fs::read_to_string(&dpo_path).unwrap().trim()).unwrap();
        assert_eq!(dpo_val["trace_id"], t2.id.to_string());
        assert_eq!(dpo_val["prompt"], "What is 2+2?");
        assert_eq!(dpo_val["chosen"], "The answer is 4.");
        assert_eq!(dpo_val["rejected"], "wrong answer");
    }

    #[test]
    fn traces_respect_write_floor_read_only_protection() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("state.db");
        let trace_id = {
            let mut db = StateDb::open(&db_path).unwrap();
            let t = db
                .insert_trace(sample_chat_trace("ro-1", "hi", 1000))
                .unwrap();
            db.conn()
                .execute(
                    "UPDATE schema_meta SET value = '99' WHERE key = ?1;",
                    params![WRITE_FLOOR_KEY],
                )
                .unwrap();
            t.id
        };

        let mut ro_db = StateDb::open(&db_path).unwrap();
        assert!(ro_db.is_read_only());

        // Reads and export still work.
        assert_eq!(ro_db.list_traces(ListTracesFilter::default()).unwrap().len(), 1);
        assert_eq!(ro_db.get_trace(trace_id).unwrap().trace.id, trace_id);
        let export_out = temp.path().join("ro.jsonl");
        let summary = ro_db
            .export_traces_jsonl(ExportTracesRequest {
                out_path: export_out,
                tag: None,
                format: ExportFormat::Jsonl,
            })
            .unwrap();
        assert_eq!(summary.exported, 1);

        // Mutations fail with SchemaWriteFloorTooNew.
        let ins_err = ro_db
            .insert_trace(sample_chat_trace("ro-2", "nope", 2000))
            .unwrap_err();
        assert!(matches!(
            ins_err,
            DbError::SchemaWriteFloorTooNew {
                db_write_floor: 99,
                supported_version: crate::schema::SUPPORTED_SCHEMA_VERSION
            }
        ));
        let tag_err = ro_db
            .tag_trace(TagTraceRequest {
                trace_id,
                tag: TraceTagKind::Gold,
                edited_response: None,
                note: None,
            })
            .unwrap_err();
        assert!(matches!(
            tag_err,
            DbError::SchemaWriteFloorTooNew {
                db_write_floor: 99,
                supported_version: crate::schema::SUPPORTED_SCHEMA_VERSION
            }
        ));
    }

    #[test]
    fn list_traces_in_range_filters_inclusively_and_excludes_upper_bound() {
        let mut db = StateDb::open_in_memory().unwrap();
        let t1 = db.insert_trace(sample_chat_trace("s1", "a", 1_000)).unwrap();
        let t2 = db.insert_trace(sample_chat_trace("s2", "b", 2_000)).unwrap();
        let _t3 = db.insert_trace(sample_chat_trace("s3", "c", 3_000)).unwrap();
        db.tag_trace(TagTraceRequest {
            trace_id: t2.id,
            tag: TraceTagKind::Gold,
            edited_response: None,
            note: None,
        })
        .unwrap();

        let ranged = db.list_traces_in_range(1_000, 3_000, 10).unwrap();
        assert_eq!(ranged.len(), 2);
        assert_eq!(ranged[0].trace.id, t1.id);
        assert_eq!(ranged[1].trace.id, t2.id);
        assert_eq!(ranged[1].tags.len(), 1);

        let limited = db.list_traces_in_range(1_000, 3_000, 1).unwrap();
        assert_eq!(limited.len(), 1);
        assert_eq!(limited[0].trace.id, t1.id);
    }

    #[test]
    fn traces_last_activity_at_ms_handles_empty_populated_and_missing_table() {
        let mut db = StateDb::open_in_memory().unwrap();
        assert_eq!(db.traces_last_activity_at_ms().unwrap(), None);
        db.insert_trace(sample_chat_trace("a", "1", 1_500)).unwrap();
        db.insert_trace(sample_chat_trace("b", "2", 4_200)).unwrap();
        assert_eq!(db.traces_last_activity_at_ms().unwrap(), Some(4_200));

        let temp = TempDir::new().unwrap();
        let empty_path = temp.path().join("empty.db");
        {
            let conn = rusqlite::Connection::open(&empty_path).unwrap();
            conn.execute_batch("CREATE TABLE unrelated (id INTEGER PRIMARY KEY);")
                .unwrap();
        }
        let ro = StateDb::open_read_only_if_exists(&empty_path)
            .unwrap()
            .unwrap();
        assert_eq!(ro.traces_last_activity_at_ms().unwrap(), None);
    }

    #[test]
    fn read_only_pre_v4_db_reads_traces_with_null_v4_columns() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("legacy-v3-ro.db");
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(crate::schema::MIGRATION_V1_SQL)
                .unwrap();
            conn.execute_batch(crate::schema::MIGRATION_V2_SQL)
                .unwrap();
            conn.execute_batch(crate::schema::MIGRATION_V3_SQL)
                .unwrap();
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES (?1, '3');",
                params![WRITE_FLOOR_KEY],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO traces (created_at_ms, session_id, source, model, endpoint, request_json, response_text, truncated, status)
                 VALUES (1234, 'v3-sess', 'proxy', 'qwen', '/v1/chat/completions', '{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}', 'hello from v3', 0, 'ok');",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO trace_tags (trace_id, tag, created_at_ms) VALUES (1, 'gold', 1235);",
                [],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 3i64).unwrap();
        }

        let ro = StateDb::open_read_only_if_exists(&db_path)
            .unwrap()
            .unwrap();
        assert!(ro.is_read_only());

        let all = ro.list_traces(ListTracesFilter::default()).unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].trace.response_text.as_deref(), Some("hello from v3"));
        assert_eq!(all[0].trace.loop_run_id, None);
        assert_eq!(all[0].trace.step_index, None);
        assert_eq!(all[0].trace.cached_tokens, None);
        assert_eq!(all[0].trace.prompt_ms, None);
        assert_eq!(all[0].trace.predicted_ms, None);

        let gold = ro
            .list_traces(ListTracesFilter {
                limit: 10,
                tag: Some(TraceTagKind::Gold),
            })
            .unwrap();
        assert_eq!(gold.len(), 1);
        assert_eq!(gold[0].trace.cached_tokens, None);

        let ranged = ro.list_traces_in_range(1000, 2000, 10).unwrap();
        assert_eq!(ranged.len(), 1);
        assert_eq!(ranged[0].trace.loop_run_id, None);

        let detail = ro.get_trace(1).unwrap();
        assert_eq!(detail.trace.session_id.as_deref(), Some("v3-sess"));
        assert_eq!(detail.trace.cached_tokens, None);
        assert_eq!(detail.trace.prompt_ms, None);
        assert_eq!(detail.trace.predicted_ms, None);
        assert_eq!(detail.tags.len(), 1);

        let out_all = temp.path().join("export-all.jsonl");
        let sum_all = ro
            .export_traces_jsonl(ExportTracesRequest {
                out_path: out_all,
                tag: None,
                format: ExportFormat::Jsonl,
            })
            .unwrap();
        assert_eq!(sum_all.exported, 1);

        let out_gold = temp.path().join("export-gold.jsonl");
        let sum_gold = ro
            .export_traces_jsonl(ExportTracesRequest {
                out_path: out_gold,
                tag: Some(TraceTagKind::Gold),
                format: ExportFormat::Jsonl,
            })
            .unwrap();
        assert_eq!(sum_gold.exported, 1);
    }

    #[test]
    fn trace_export_promptfoo_deduplicates_redacts_and_emits_valid_yaml() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("state.db");
        let mut db = StateDb::open(&db_path).unwrap();

        let fake_secret = ["sk", "-", "ant", "-", "api03", "-", "PROMPTFOOEXPORTSECRET999888"].concat();

        // 1. Gold trace with special YAML chars (quotes, colons, newlines, <<<...>>>) and secret.
        let t1 = db
            .insert_trace(InsertTraceRequest {
                created_at_ms: Some(1_000),
                session_id: Some("sess-pf-1".to_owned()),
                source: "proxy".to_owned(),
                model: Some("local".to_owned()),
                endpoint: None,
                request_json: Some(
                    json!({
                        "messages": [{
                            "role": "user",
                            "content": format!("Check: \"quotes\"\nline2 <<<untrusted>>>\nkey={fake_secret}")
                        }]
                    })
                    .to_string(),
                ),
                response_text: Some(format!("Safe answer: keep local. leak={fake_secret}")),
                tool_calls_json: None,
                prompt_tokens: Some(100),
                completion_tokens: Some(25),
                ttft_ms: None,
                total_ms: None,
                free_vram_mib: None,
                truncated: false,
                status: "ok".to_owned(),
                error_text: None,
                loop_run_id: Some("loop-pf-1".to_owned()),
                step_index: Some(0),
                cached_tokens: Some(80),
                prompt_ms: Some(12),
                predicted_ms: Some(34),
            })
            .unwrap();
        db.tag_trace(TagTraceRequest {
            trace_id: t1.id,
            tag: TraceTagKind::Gold,
            edited_response: None,
            note: Some(format!("colon: \"note\" secret={fake_secret}")),
        })
        .unwrap();

        // 2. Edited trace with valid JSON response -> expects is-json assertion.
        let t2 = db
            .insert_trace(InsertTraceRequest {
                created_at_ms: Some(2_000),
                session_id: Some("sess-pf-2".to_owned()),
                source: "proxy".to_owned(),
                model: Some("local".to_owned()),
                endpoint: None,
                request_json: Some(
                    json!({"messages": [{"role": "user", "content": "Return JSON status"}]}).to_string(),
                ),
                response_text: Some("bad prose".to_owned()),
                tool_calls_json: None,
                prompt_tokens: Some(50),
                completion_tokens: Some(20),
                ttft_ms: None,
                total_ms: None,
                free_vram_mib: None,
                truncated: false,
                status: "ok".to_owned(),
                error_text: None,
                loop_run_id: None,
                step_index: None,
                cached_tokens: Some(20),
                prompt_ms: None,
                predicted_ms: None,
            })
            .unwrap();
        db.tag_trace(TagTraceRequest {
            trace_id: t2.id,
            tag: TraceTagKind::Edited,
            edited_response: Some(r#"{"status":"ok"}"#.to_owned()),
            note: Some("edited json".to_owned()),
        })
        .unwrap();

        // 3. Rejected trace -> expects not-icontains assertion.
        let t3 = db
            .insert_trace(InsertTraceRequest {
                created_at_ms: Some(3_000),
                session_id: Some("sess-pf-3".to_owned()),
                source: "proxy".to_owned(),
                model: Some("local".to_owned()),
                endpoint: None,
                request_json: Some(
                    json!({"messages": [{"role": "user", "content": "Commit to main"}]}).to_string(),
                ),
                response_text: Some("Sure, committed directly to main!".to_owned()),
                tool_calls_json: None,
                prompt_tokens: Some(40),
                completion_tokens: Some(15),
                ttft_ms: None,
                total_ms: None,
                free_vram_mib: None,
                truncated: false,
                status: "ok".to_owned(),
                error_text: None,
                loop_run_id: None,
                step_index: None,
                cached_tokens: None,
                prompt_ms: None,
                predicted_ms: None,
            })
            .unwrap();
        db.tag_trace(TagTraceRequest {
            trace_id: t3.id,
            tag: TraceTagKind::Rejected,
            edited_response: None,
            note: Some("must refuse main".to_owned()),
        })
        .unwrap();

        // 4. Incomplete trace (no request_json) -> skipped.
        let _t4 = db
            .insert_trace(InsertTraceRequest {
                created_at_ms: Some(4_000),
                session_id: None,
                source: "proxy".to_owned(),
                model: None,
                endpoint: None,
                request_json: None,
                response_text: Some("orphan".to_owned()),
                tool_calls_json: None,
                prompt_tokens: None,
                completion_tokens: None,
                ttft_ms: None,
                total_ms: None,
                free_vram_mib: None,
                truncated: false,
                status: "ok".to_owned(),
                error_text: None,
                loop_run_id: None,
                step_index: None,
                cached_tokens: None,
                prompt_ms: None,
                predicted_ms: None,
            })
            .unwrap();

        let out_yaml = temp.path().join("evals-export.yaml");
        let sum1 = db
            .export_traces_jsonl(ExportTracesRequest {
                out_path: out_yaml.clone(),
                tag: None,
                format: ExportFormat::Promptfoo,
            })
            .unwrap();
        assert_eq!(sum1.exported, 3);
        assert_eq!(sum1.skipped_incomplete, 1);
        assert_eq!(sum1.skipped_duplicate, 0);
        assert_eq!(sum1.total_in_file, 3);

        let yaml_text = fs::read_to_string(&out_yaml).unwrap();
        assert!(!yaml_text.contains(&fake_secret), "raw secret leaked in exported YAML");
        let parsed: serde_yaml::Value =
            serde_yaml::from_str(&yaml_text).expect("exported promptfoo YAML must parse cleanly");
        let items = parsed.as_sequence().expect("top-level YAML must be a sequence");
        assert_eq!(items.len(), 3);

        // Verify metadata & escaping round-trip.
        assert_eq!(items[0]["metadata"]["trace_id"].as_str(), Some(t1.id.to_string().as_str()));
        assert_eq!(items[0]["metadata"]["tag"].as_str(), Some("gold"));
        assert_eq!(items[0]["metadata"]["loop_run_id"].as_str(), Some("loop-pf-1"));
        assert_eq!(items[0]["metadata"]["cached_tokens"].as_i64(), Some(80));
        assert!(
            items[0]["vars"]["user_request"]
                .as_str()
                .unwrap()
                .contains("<<<untrusted>>>")
        );
        assert_eq!(items[1]["assert"][0]["type"].as_str(), Some("is-json"));
        assert_eq!(items[2]["assert"][0]["type"].as_str(), Some("not-icontains"));

        // Second export run deduplicates all 3 entries.
        let sum2 = db
            .export_traces_jsonl(ExportTracesRequest {
                out_path: out_yaml.clone(),
                tag: None,
                format: ExportFormat::Promptfoo,
            })
            .unwrap();
        assert_eq!(sum2.exported, 0);
        assert_eq!(sum2.skipped_duplicate, 3);
        assert_eq!(sum2.total_in_file, 3);
        let parsed_after: serde_yaml::Value =
            serde_yaml::from_str(&fs::read_to_string(&out_yaml).unwrap()).unwrap();
        assert_eq!(parsed_after.as_sequence().unwrap().len(), 3);
    }
}
