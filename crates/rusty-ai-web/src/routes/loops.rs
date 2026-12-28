use crate::error::ApiError;
use crate::state::WebState;
use axum::extract::{Path as AxumPath, Query, State};
use axum::response::IntoResponse;
use axum::Json;
use rusty_ai_core::secrets::scan_text_strict;
use rusty_ai_db::loops::{ListLoopRunsFilter, LoopStatus, MAX_LOOP_LIST_LIMIT};
use rusty_ai_db::{DbError, StateDb};
use serde::Deserialize;
use serde_json::json;
use std::str::FromStr;

const MAX_LOOP_ID_BYTES: usize = 128;

fn validate_loop_identifier(raw: &str, field: &str) -> Result<String, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_LOOP_ID_BYTES {
        return Err(ApiError::bad_request(
            "invalid_loop_id",
            format!("{field} must be 1..={MAX_LOOP_ID_BYTES} bytes"),
        ));
    }
    if trimmed.contains("..") || !trimmed.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err(ApiError::bad_request(
            "invalid_loop_id",
            format!("{field} contains disallowed characters"),
        ));
    }
    if !scan_text_strict(trimmed).is_empty() {
        return Err(ApiError::bad_request(
            "secret_detected",
            format!("{field} rejected due to secret-like content"),
        ));
    }
    Ok(trimmed.to_owned())
}

#[derive(Debug, Deserialize)]
pub struct LoopsListQuery {
    pub limit: Option<usize>,
    pub session_id: Option<String>,
    pub status: Option<String>,
}

pub async fn handle_loops_list(
    State(state): State<WebState>,
    Query(query): Query<LoopsListQuery>,
) -> Result<impl IntoResponse, ApiError> {
    let limit = query.limit.unwrap_or(50).clamp(1, MAX_LOOP_LIST_LIMIT);
    let status = match query
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => None,
        Some(s) if s.eq_ignore_ascii_case("all") => None,
        Some(s) => Some(
            LoopStatus::from_str(s)
                .map_err(|e| ApiError::bad_request("invalid_status", e.to_string()))?,
        ),
    };
    let session_id = match query
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => None,
        Some(s) => Some(validate_loop_identifier(s, "session_id")?),
    };

    let db_path = state.config.state_db.clone();
    let runs = tokio::task::spawn_blocking(move || -> Result<_, ApiError> {
        let Some(db) = StateDb::open_read_only_if_exists(&db_path).map_err(ApiError::from)? else {
            return Ok(Vec::new());
        };
        db.list_loop_runs(ListLoopRunsFilter {
            status,
            session_id,
            limit,
        })
        .map_err(ApiError::from)
    })
    .await
    .map_err(|_| ApiError::internal("internal_error", "loops list task failed"))??;

    Ok(Json(json!({ "runs": runs })))
}

pub async fn handle_loop_detail(
    State(state): State<WebState>,
    AxumPath(run_id): AxumPath<String>,
) -> Result<impl IntoResponse, ApiError> {
    let safe_id = validate_loop_identifier(&run_id, "loop_id")?;
    let db_path = state.config.state_db.clone();

    let detail = tokio::task::spawn_blocking(move || -> Result<_, ApiError> {
        let Some(db) = StateDb::open_read_only_if_exists(&db_path).map_err(ApiError::from)? else {
            return Err(ApiError::not_found(
                "loop_not_found",
                format!("loop run '{safe_id}' not found"),
            ));
        };
        let run = db.get_loop_run(&safe_id).map_err(|err| match err {
            DbError::NotFound { .. } => {
                ApiError::not_found("loop_not_found", format!("loop run '{safe_id}' not found"))
            }
            other => ApiError::from(other),
        })?;
        let steps = db.list_loop_steps(&safe_id, None).map_err(ApiError::from)?;
        let artifacts = db.list_loop_artifacts(&safe_id).map_err(ApiError::from)?;
        Ok(json!({
            "run": run,
            "steps": steps,
            "artifacts": artifacts,
        }))
    })
    .await
    .map_err(|_| ApiError::internal("internal_error", "loop detail task failed"))??;

    Ok(Json(detail))
}
