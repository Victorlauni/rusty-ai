use crate::error::ApiError;
use crate::state::WebState;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use rusty_ai_core::secrets::{redact_secret_like, scan_text_strict};
use rusty_ai_core::text::floor_char_boundary;
use rusty_ai_db::{
    validate_http_url, AddCuriosityRequest, CuriosityDomain, CuriositySourceKind, CuriosityStatus,
    ListCuriositiesFilter, ListTracesFilter, OutboxStatus, StateDb, TagTraceRequest, TraceTagKind,
};
use rusty_ai_proactive::{
    run_explore, run_heartbeat, ExploreOptions, HeartbeatOptions, InitiativeOverrides,
    DEFAULT_FETCH_TIMEOUT, DEFAULT_MAX_SOURCES, DEFAULT_PRECHECK_TIMEOUT, HARD_CAP_MAX_SOURCES,
};
use serde::Deserialize;
use serde_json::json;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_JOURNAL_BYTES: usize = 256 * 1024;
const MAX_TRACE_PREVIEW_BYTES: usize = 500;

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn reject_secrets_and_nul(field: &str, value: &str) -> Result<(), ApiError> {
    if value.contains('\0') {
        return Err(ApiError::bad_request(
            "invalid_input",
            format!("{field} must not contain NUL bytes"),
        ));
    }
    let findings = scan_text_strict(value);
    if !findings.is_empty() {
        let rules: Vec<&str> = findings.iter().map(|f| f.rule_id.as_str()).collect();
        return Err(ApiError::bad_request(
            "secret_detected",
            format!(
                "{field} rejected because secret-like content was detected ({})",
                rules.join(", ")
            ),
        ));
    }
    Ok(())
}

fn open_existing_writable_db(path: &Path) -> Result<StateDb, ApiError> {
    if !path.is_file() {
        return Err(ApiError::not_found("db_missing", "state.db not found"));
    }
    StateDb::open(path).map_err(ApiError::from)
}

fn open_existing_readonly_db(path: &Path) -> Result<Option<StateDb>, ApiError> {
    StateDb::open_read_only_if_exists(path).map_err(ApiError::from)
}

// ---------------------------------------------------------------------------
// Outbox
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct OutboxListQuery {
    pub status: Option<String>,
    pub limit: Option<usize>,
}

pub async fn handle_outbox_list(
    State(state): State<WebState>,
    Query(query): Query<OutboxListQuery>,
) -> Result<impl IntoResponse, ApiError> {
    let status_filter = match query
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => None,
        Some(s) if s.eq_ignore_ascii_case("all") => None,
        Some(s) => Some(OutboxStatus::from_str(s).map_err(|e| {
            ApiError::bad_request("invalid_status", e.to_string())
        })?),
    };
    let limit = query.limit.unwrap_or(50).clamp(1, 200);
    let db_path = state.config.state_db.clone();
    let (db_present, messages) = tokio::task::spawn_blocking(move || {
        match open_existing_readonly_db(&db_path)? {
            Some(db) => Ok::<_, ApiError>((true, db.outbox_list(status_filter, limit)?)),
            None => Ok((false, Vec::new())),
        }
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;

    Ok(Json(json!({
        "db_present": db_present,
        "messages": messages,
    })))
}

async fn update_outbox_status(
    state: WebState,
    id: i64,
    status: OutboxStatus,
) -> Result<impl IntoResponse, ApiError> {
    let db_path = state.config.state_db.clone();
    let updated = tokio::task::spawn_blocking(move || {
        let mut db = open_existing_writable_db(&db_path)?;
        db.outbox_mark_status(id, status, now_ms())
            .map_err(ApiError::from)
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;
    Ok(Json(updated))
}

pub async fn handle_outbox_read(
    State(state): State<WebState>,
    AxumPath(id): AxumPath<i64>,
) -> Result<impl IntoResponse, ApiError> {
    update_outbox_status(state, id, OutboxStatus::Read).await
}

pub async fn handle_outbox_dismiss(
    State(state): State<WebState>,
    AxumPath(id): AxumPath<i64>,
) -> Result<impl IntoResponse, ApiError> {
    update_outbox_status(state, id, OutboxStatus::Dismissed).await
}

pub async fn handle_outbox_clear(
    State(state): State<WebState>,
) -> Result<impl IntoResponse, ApiError> {
    let db_path = state.config.state_db.clone();
    let dismissed = tokio::task::spawn_blocking(move || {
        let mut db = open_existing_writable_db(&db_path)?;
        db.outbox_dismiss_all_pending(now_ms())
            .map_err(ApiError::from)
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;
    Ok(Json(json!({ "dismissed": dismissed })))
}

// ---------------------------------------------------------------------------
// Curiosity Queue & Explorations
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct CuriosityListQuery {
    pub status: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct CuriosityAddBody {
    pub topic: String,
    pub question: String,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub priority: Option<i64>,
    #[serde(default)]
    pub source_url: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
}

pub async fn handle_curiosity_list(
    State(state): State<WebState>,
    Query(query): Query<CuriosityListQuery>,
) -> Result<impl IntoResponse, ApiError> {
    let status = match query
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => None,
        Some(s) if s.eq_ignore_ascii_case("all") => None,
        Some(s) => Some(CuriosityStatus::from_str(s).map_err(|e| {
            ApiError::bad_request("invalid_status", e.to_string())
        })?),
    };
    let limit = query.limit.unwrap_or(50).clamp(1, 200);
    let db_path = state.config.state_db.clone();
    let (db_present, items) = tokio::task::spawn_blocking(move || {
        match open_existing_readonly_db(&db_path)? {
            Some(db) => Ok::<_, ApiError>((
                true,
                db.curiosity_list(ListCuriositiesFilter { status, limit })?,
            )),
            None => Ok((false, Vec::new())),
        }
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;

    Ok(Json(json!({
        "db_present": db_present,
        "items": items,
    })))
}

pub async fn handle_curiosity_add(
    State(state): State<WebState>,
    Json(body): Json<CuriosityAddBody>,
) -> Result<impl IntoResponse, ApiError> {
    reject_secrets_and_nul("topic", &body.topic)?;
    reject_secrets_and_nul("question", &body.question)?;
    if let Some(notes) = body.notes.as_deref() {
        reject_secrets_and_nul("notes", notes)?;
    }
    if body.topic.trim().is_empty() {
        return Err(ApiError::bad_request(
            "invalid_topic",
            "topic must not be empty",
        ));
    }
    if body.question.trim().is_empty() {
        return Err(ApiError::bad_request(
            "invalid_question",
            "question must not be empty",
        ));
    }
    let domain = match body
        .domain
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => CuriosityDomain::from_str(raw)
            .map_err(|e| ApiError::bad_request("invalid_domain", e.to_string()))?,
        None => CuriosityDomain::OwnerNotes,
    };
    let source_url = match body
        .source_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => {
            reject_secrets_and_nul("source_url", raw)?;
            Some(validate_http_url(raw).map_err(|e| {
                ApiError::bad_request("invalid_url", e.to_string())
            })?)
        }
        None => None,
    };

    let db_path = state.config.state_db.clone();
    let res = tokio::task::spawn_blocking(move || {
        let mut db = StateDb::open(&db_path)?;
        db.curiosity_add(AddCuriosityRequest {
            topic: body.topic,
            question: body.question,
            domain,
            source_kind: CuriositySourceKind::Owner,
            source_url,
            priority: body.priority,
            notes: body.notes,
        })
        .map_err(ApiError::from)
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;

    let status = if res.deduplicated {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };
    Ok((status, Json(res)))
}

async fn update_curiosity_status(
    state: WebState,
    id: i64,
    status: CuriosityStatus,
) -> Result<impl IntoResponse, ApiError> {
    let db_path = state.config.state_db.clone();
    let item = tokio::task::spawn_blocking(move || {
        let mut db = open_existing_writable_db(&db_path)?;
        db.curiosity_set_status(id, status, None)
            .map_err(ApiError::from)
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;
    Ok(Json(item))
}

pub async fn handle_curiosity_park(
    State(state): State<WebState>,
    AxumPath(id): AxumPath<i64>,
) -> Result<impl IntoResponse, ApiError> {
    update_curiosity_status(state, id, CuriosityStatus::Parked).await
}

pub async fn handle_curiosity_drop(
    State(state): State<WebState>,
    AxumPath(id): AxumPath<i64>,
) -> Result<impl IntoResponse, ApiError> {
    update_curiosity_status(state, id, CuriosityStatus::Dropped).await
}

#[derive(Debug, Deserialize)]
pub struct ExplorationsListQuery {
    pub limit: Option<usize>,
}

pub async fn handle_explorations_list(
    State(state): State<WebState>,
    Query(query): Query<ExplorationsListQuery>,
) -> Result<impl IntoResponse, ApiError> {
    let limit = query.limit.unwrap_or(20).clamp(1, 200);
    let db_path = state.config.state_db.clone();
    let (db_present, runs) = tokio::task::spawn_blocking(move || {
        match open_existing_readonly_db(&db_path)? {
            Some(db) => {
                let mut list = db.exploration_list(limit)?;
                for run in &mut list {
                    if let Some(err) = run.error_text.as_deref() {
                        run.error_text = Some(redact_secret_like(err).redacted_text);
                    }
                    if let Some(summary) = run.thought_summary.as_deref() {
                        run.thought_summary = Some(redact_secret_like(summary).redacted_text);
                    }
                    if let Some(teaser) = run.teaser.as_deref() {
                        run.teaser = Some(redact_secret_like(teaser).redacted_text);
                    }
                }
                Ok::<_, ApiError>((true, list))
            }
            None => Ok((false, Vec::new())),
        }
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;

    Ok(Json(json!({
        "db_present": db_present,
        "runs": runs,
    })))
}

fn read_confined_exploration_journal(
    memory_dir: &Path,
    rel_path: &str,
) -> Result<(String, String, bool), ApiError> {
    let normalized = rel_path.trim().replace('\\', "/");
    if normalized.is_empty() || normalized.contains('\0') {
        return Err(ApiError::forbidden(
            "path_violation",
            "invalid exploration journal path",
        ));
    }
    if normalized.starts_with('/') {
        return Err(ApiError::forbidden(
            "path_violation",
            "absolute journal paths are not permitted",
        ));
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(ApiError::forbidden(
            "path_violation",
            "drive-qualified journal paths are not permitted",
        ));
    }

    let mut clean = PathBuf::new();
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::Normal(part) => {
                if part == ".git" {
                    return Err(ApiError::forbidden(
                        "path_violation",
                        "access to .git is forbidden",
                    ));
                }
                clean.push(part);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ApiError::forbidden(
                    "path_violation",
                    "path traversal blocked",
                ));
            }
        }
    }

    let posix = clean
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/");
    if !posix.starts_with("explorations/") || !posix.to_ascii_lowercase().ends_with(".md") {
        return Err(ApiError::forbidden(
            "path_violation",
            "journal path must stay under explorations/ and end in .md",
        ));
    }

    let canon_mem = memory_dir
        .canonicalize()
        .map_err(|_| ApiError::not_found("journal_not_found", "memory directory not found"))?;

    // Check every path component via symlink_metadata before canonicalizing.
    let mut cursor = canon_mem.clone();
    for comp in clean.components() {
        cursor.push(comp);
        match fs::symlink_metadata(&cursor) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(ApiError::forbidden(
                        "path_violation",
                        "symlink components are blocked for exploration journals",
                    ));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(ApiError::not_found(
                    "journal_not_found",
                    format!("journal file '{posix}' not found"),
                ));
            }
            Err(err) => {
                return Err(ApiError::internal(
                    "io_error",
                    format!("failed inspecting journal path: {err}"),
                ));
            }
        }
    }

    let exp_root = canon_mem.join("explorations");
    let canon_exp = exp_root
        .canonicalize()
        .map_err(|_| ApiError::not_found("journal_not_found", "explorations directory not found"))?;
    if !canon_exp.starts_with(&canon_mem) {
        return Err(ApiError::forbidden(
            "path_violation",
            "explorations directory escapes memory root",
        ));
    }

    let canon_file = canon_mem
        .join(&clean)
        .canonicalize()
        .map_err(|_| ApiError::not_found("journal_not_found", "journal file not found"))?;
    if !canon_file.starts_with(&canon_exp) {
        return Err(ApiError::forbidden(
            "path_violation",
            "journal file escapes explorations/ directory",
        ));
    }
    if !canon_file.is_file() {
        return Err(ApiError::not_found(
            "journal_not_found",
            "journal target is not a file",
        ));
    }

    // Bounded read strictly capped at MAX_JOURNAL_BYTES + 1 bytes on disk.
    let file = fs::File::open(&canon_file)
        .map_err(|err| ApiError::internal("io_error", format!("failed opening journal: {err}")))?;
    let mut buf = Vec::with_capacity(MAX_JOURNAL_BYTES.min(8192));
    file.take((MAX_JOURNAL_BYTES as u64) + 1)
        .read_to_end(&mut buf)
        .map_err(|err| ApiError::internal("io_error", format!("failed reading journal: {err}")))?;
    let was_truncated = buf.len() > MAX_JOURNAL_BYTES;
    if was_truncated {
        buf.truncate(MAX_JOURNAL_BYTES);
        // Trim any trailing incomplete multi-byte UTF-8 sequence cleanly.
        if let Err(err) = std::str::from_utf8(&buf) {
            if err.error_len().is_none() {
                buf.truncate(err.valid_up_to());
            }
        }
    }
    let raw_lossy = String::from_utf8_lossy(&buf);
    let redacted = redact_secret_like(&raw_lossy.replace("\r\n", "\n")).redacted_text;
    Ok((posix, redacted, was_truncated))
}

pub async fn handle_exploration_journal(
    State(state): State<WebState>,
    AxumPath(id): AxumPath<i64>,
) -> Result<impl IntoResponse, ApiError> {
    let db_path = state.config.state_db.clone();
    let memory_dir = state.config.memory_dir.clone();
    let result = tokio::task::spawn_blocking(move || {
        let Some(db) = open_existing_readonly_db(&db_path)? else {
            return Err(ApiError::not_found("db_missing", "state.db not found"));
        };
        let run = db.exploration_get(id)?;
        let Some(rel_path) = run.journal_rel_path.as_deref() else {
            return Err(ApiError::not_found(
                "journal_not_found",
                format!("exploration run #{id} has no journal file"),
            ));
        };
        let (safe_rel, content, truncated) = read_confined_exploration_journal(&memory_dir, rel_path)?;
        Ok(json!({
            "run_id": run.id,
            "journal_rel_path": safe_rel,
            "content": content,
            "truncated": truncated,
        }))
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;

    Ok(Json(result))
}

// ---------------------------------------------------------------------------
// Traces & Tagging
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct TracesListQuery {
    pub limit: Option<usize>,
    pub tag: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct TraceTagBody {
    pub tag: String,
    #[serde(default)]
    pub edited_response: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

pub async fn handle_traces_list(
    State(state): State<WebState>,
    Query(query): Query<TracesListQuery>,
) -> Result<impl IntoResponse, ApiError> {
    let limit = query.limit.unwrap_or(30).clamp(1, 200);
    let tag_filter = match query.tag.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => None,
        Some(raw) => Some(TraceTagKind::from_str(raw).map_err(|e| {
            ApiError::bad_request("invalid_tag", e.to_string())
        })?),
    };

    let db_path = state.config.state_db.clone();
    let (db_present, traces) = tokio::task::spawn_blocking(move || {
        let Some(db) = open_existing_readonly_db(&db_path)? else {
            return Ok::<_, ApiError>((false, Vec::new()));
        };
        let details = db.list_traces(ListTracesFilter {
            limit,
            tag: tag_filter,
        })?;
        let items: Vec<_> = details
            .into_iter()
            .map(|d| {
                let latest_tag = d.tags.last().map(|t| t.tag.as_str().to_owned());
                let (response_preview, preview_truncated) =
                    match d.trace.response_text.as_deref() {
                        Some(text) => {
                            let redacted = redact_secret_like(text).redacted_text;
                            if redacted.len() > MAX_TRACE_PREVIEW_BYTES {
                                let cut = floor_char_boundary(&redacted, MAX_TRACE_PREVIEW_BYTES);
                                (Some(redacted[..cut].to_owned()), true)
                            } else {
                                (Some(redacted), false)
                            }
                        }
                        None => (None, false),
                    };
                let safe_error_text = d
                    .trace
                    .error_text
                    .as_deref()
                    .map(|t| redact_secret_like(t).redacted_text);
                json!({
                    "id": d.trace.id,
                    "created_at_ms": d.trace.created_at_ms,
                    "session_id": d.trace.session_id,
                    "source": d.trace.source,
                    "model": d.trace.model,
                    "endpoint": d.trace.endpoint,
                    "prompt_tokens": d.trace.prompt_tokens,
                    "completion_tokens": d.trace.completion_tokens,
                    "ttft_ms": d.trace.ttft_ms,
                    "total_ms": d.trace.total_ms,
                    "free_vram_mib": d.trace.free_vram_mib,
                    "truncated": d.trace.truncated,
                    "status": d.trace.status,
                    "error_text": safe_error_text,
                    "response_preview": response_preview,
                    "preview_truncated": preview_truncated,
                    "latest_tag": latest_tag,
                    "tags": d.tags,
                })
            })
            .collect();
        Ok((true, items))
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;

    Ok(Json(json!({
        "db_present": db_present,
        "traces": traces,
    })))
}

pub async fn handle_trace_tag(
    State(state): State<WebState>,
    AxumPath(trace_ref): AxumPath<String>,
    Json(body): Json<TraceTagBody>,
) -> Result<impl IntoResponse, ApiError> {
    let tag = TraceTagKind::from_str(&body.tag)
        .map_err(|e| ApiError::bad_request("invalid_tag", e.to_string()))?;
    if let Some(edited) = body.edited_response.as_deref() {
        reject_secrets_and_nul("edited_response", edited)?;
    }
    if let Some(note) = body.note.as_deref() {
        reject_secrets_and_nul("note", note)?;
    }

    // The live proxy emits UUID trace ids (`x-rusty-ai-trace-id`), while direct/manual
    // callers may pass the numeric SQLite row id. Accept either as an opaque reference
    // and resolve it to the numeric id inside the traces DB. Validate the shape first so
    // malformed refs never reach the database.
    let trace_ref = trace_ref.trim().to_owned();
    if trace_ref.is_empty() || trace_ref.len() > 256 || trace_ref.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "invalid_trace_id",
            "trace reference must be a non-empty id no longer than 256 characters",
        ));
    }

    let db_path = state.config.state_db.clone();
    let created = tokio::task::spawn_blocking(move || -> Result<_, ApiError> {
        let mut db = open_existing_writable_db(&db_path)?;
        let trace_id = db.resolve_trace_id(&trace_ref).map_err(ApiError::from)?;
        db.tag_trace(TagTraceRequest {
            trace_id,
            tag,
            edited_response: body.edited_response,
            note: body.note,
        })
        .map_err(ApiError::from)
    })
    .await
    .map_err(|e| ApiError::internal("internal_error", format!("task failed: {e}")))??;

    Ok((StatusCode::CREATED, Json(created)))
}

// ---------------------------------------------------------------------------
// Action Triggers (Serialized with try_lock_owned -> 409 Conflict)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
pub struct ExploreTriggerBody {
    #[serde(default)]
    pub topic: Option<String>,
    #[serde(default)]
    pub curiosity_id: Option<i64>,
    #[serde(default)]
    pub no_web: bool,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub max_sources: Option<usize>,
}

pub async fn handle_explore_trigger(
    State(state): State<WebState>,
    body: Option<Json<ExploreTriggerBody>>,
) -> Result<impl IntoResponse, ApiError> {
    let req = body.map(|Json(b)| b).unwrap_or_default();
    if let Some(topic) = req.topic.as_deref() {
        reject_secrets_and_nul("topic", topic)?;
    }

    let guard = state.action_guard.clone().try_lock_owned().map_err(|_| {
        ApiError::conflict(
            "action_in_progress",
            "an explore or heartbeat action is already running",
        )
    })?;

    let opts = ExploreOptions {
        workspace_root: Some(state.config.workspace_root.clone()),
        memory_dir: state.config.memory_dir.clone(),
        state_db: state.config.state_db.clone(),
        memory_index_db: state.config.memory_index_db.clone(),
        endpoint: state.proxy_v1_url(),
        model: state.config.model_alias.clone(),
        api_key: state.config.api_key.clone(),
        send_chat_template_kwargs: state.config.send_chat_template_kwargs,
        curiosity_id: req.curiosity_id,
        topic: req.topic,
        dry_run: req.dry_run,
        no_web: req.no_web,
        max_sources: req
            .max_sources
            .unwrap_or(DEFAULT_MAX_SOURCES)
            .min(HARD_CAP_MAX_SOURCES),
        feed_urls: state.config.feed_urls.clone(),
        read_roots: state.config.read_roots.clone(),
        embedder: state.config.embedder_selection.clone(),
        http_timeout: Duration::from_secs(120),
        fetch_timeout: DEFAULT_FETCH_TIMEOUT,
        date_override: None,
    };

    // Offload explore (which performs blocking SQLite/git/embedder/file I/O) off async workers.
    // The owned guard is moved INTO the blocking closure so the concurrency slot stays held until
    // the work actually finishes, even if the HTTP client disconnects and this handler future is
    // dropped mid-request.
    let report = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|_| ApiError::internal("internal_error", "failed creating explore runtime"))?;
        rt.block_on(run_explore(opts)).map_err(|err| {
            let msg = redact_secret_like(&err.to_string()).redacted_text;
            ApiError::bad_gateway("explore_failed", format!("explore failed: {msg}"))
        })
    })
    .await
    .map_err(|_| ApiError::internal("internal_error", "explore task failed"))??;

    Ok(Json(report))
}

#[derive(Debug, Default, Deserialize)]
pub struct HeartbeatTriggerBody {
    #[serde(default)]
    pub explore: bool,
    #[serde(default)]
    pub no_web: bool,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub force: bool,
    #[serde(default)]
    pub ignore_quiet_hours: bool,
    #[serde(default)]
    pub max_sources: Option<usize>,
}

pub async fn handle_heartbeat_trigger(
    State(state): State<WebState>,
    body: Option<Json<HeartbeatTriggerBody>>,
) -> Result<impl IntoResponse, ApiError> {
    let req = body.map(|Json(b)| b).unwrap_or_default();

    let guard = state.action_guard.clone().try_lock_owned().map_err(|_| {
        ApiError::conflict(
            "action_in_progress",
            "an explore or heartbeat action is already running",
        )
    })?;

    let opts = HeartbeatOptions {
        workspace_root: state.config.workspace_root.clone(),
        memory_dir: state.config.memory_dir.clone(),
        state_db: state.config.state_db.clone(),
        memory_index_db: state.config.memory_index_db.clone(),
        precheck: None,
        precheck_timeout: DEFAULT_PRECHECK_TIMEOUT,
        explore: req.explore,
        no_web: req.no_web,
        max_sources: req
            .max_sources
            .unwrap_or(DEFAULT_MAX_SOURCES)
            .min(HARD_CAP_MAX_SOURCES),
        feed_urls: state.config.feed_urls.clone(),
        read_roots: state.config.read_roots.clone(),
        embedder: state.config.embedder_selection.clone(),
        dry_run: req.dry_run,
        force: req.force,
        ignore_quiet_hours: req.ignore_quiet_hours,
        no_mind_write: false,
        endpoint: state.proxy_v1_url(),
        model: state.config.model_alias.clone(),
        api_key: state.config.api_key.clone(),
        send_chat_template_kwargs: state.config.send_chat_template_kwargs,
        overrides: InitiativeOverrides::default(),
        http_timeout: Duration::from_secs(120),
        fetch_timeout: DEFAULT_FETCH_TIMEOUT,
        stale_dispatch_ms: rusty_ai_db::DEFAULT_STALE_DISPATCH_MS,
        now_ms: None,
        now_local_hm: None,
    };

    // Offload heartbeat (which performs blocking SQLite/git/embedder/precheck I/O) off async
    // workers. The owned guard is moved INTO the blocking closure so the concurrency slot stays
    // held until the work finishes, even if the HTTP client disconnects mid-request.
    let report = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|_| {
                ApiError::internal("internal_error", "failed creating heartbeat runtime")
            })?;
        rt.block_on(run_heartbeat(opts)).map_err(|err| {
            let msg = redact_secret_like(&err.to_string()).redacted_text;
            ApiError::bad_gateway("heartbeat_failed", format!("heartbeat failed: {msg}"))
        })
    })
    .await
    .map_err(|_| ApiError::internal("internal_error", "heartbeat task failed"))??;

    Ok(Json(report))
}
