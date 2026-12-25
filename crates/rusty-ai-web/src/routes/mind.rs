use crate::error::ApiError;
use crate::git_info::{list_identity_proposal_branches, read_memory_diffs};
use crate::state::WebState;
use axum::extract::{Query, State};
use axum::response::IntoResponse;
use axum::Json;
use rusty_ai_core::identity::IdentityBundle;
use rusty_ai_db::{CuriosityStatus, StateDb};
use rusty_ai_memory::{probe_embedder, utc_timestamp_from_ms};
use serde::Deserialize;
use serde_json::json;

#[derive(Debug, Deserialize)]
pub struct DiffsQuery {
    pub limit: Option<usize>,
}

pub async fn handle_mind(State(state): State<WebState>) -> Result<impl IntoResponse, ApiError> {
    let cfg = state.config.clone();
    let payload = tokio::task::spawn_blocking(move || {
        let memory_dir_present = cfg.memory_dir.is_dir();
        let bundle = IdentityBundle::load(&cfg.memory_dir);
        let proposal_branches = list_identity_proposal_branches(&cfg.memory_dir);
        let embedder = probe_embedder(Some(&cfg.workspace_root), &cfg.embedder_selection);

        let db_present = cfg.state_db.is_file();
        let (pending_pings, queued_curiosities, exploration_runs, db_last_ping_ms) =
            match StateDb::open_read_only_if_exists(&cfg.state_db) {
                Ok(Some(db)) => (
                    db.outbox_pending_count().unwrap_or(0),
                    db.curiosity_count_by_status(CuriosityStatus::Queued)
                        .unwrap_or(0),
                    db.exploration_count().unwrap_or(0),
                    db.outbox_last_ping_at_ms().unwrap_or(None),
                ),
                _ => (0, 0, 0, None),
            };

        let last_ping_at = db_last_ping_ms
            .map(utc_timestamp_from_ms)
            .or_else(|| bundle.mind_state.last_ping_at.clone());

        json!({
            "memory_dir_present": memory_dir_present,
            "db_present": db_present,
            "name": bundle.mind_state.name,
            "mood": bundle.mind_state.mood,
            "energy": bundle.mind_state.energy,
            "proactive_rhythm": bundle.mind_state.proactive_rhythm,
            "active_obsessions": bundle.mind_state.active_obsessions,
            "running_jokes": bundle.mind_state.running_jokes,
            "recent_callbacks": bundle.mind_state.recent_callbacks,
            "curiosity_domains": bundle.mind_state.curiosity_domains,
            "soul_present": bundle.soul_present,
            "soul_preview": bundle.soul,
            "values_present": bundle.values_present,
            "values_preview": bundle.values,
            "beliefs_present": bundle.beliefs_present,
            "beliefs_text": bundle.beliefs,
            "belief_count": bundle.belief_count,
            "mind_state_present": bundle.mind_state_present,
            "mind_state_error": bundle.mind_state_error,
            "mind_state": bundle.mind_state,
            "recent_episodes": bundle.recent_episodes,
            "episode_count": bundle.episode_count,
            "episode_files": bundle.episode_files,
            "identity_proposal_branches": proposal_branches,
            "pending_pings": pending_pings,
            "queued_curiosities": queued_curiosities,
            "exploration_runs": exploration_runs,
            "last_ping_at": last_ping_at,
            "active_embedder": embedder,
            "warnings": bundle.warnings,
            "truncated_sections": bundle.truncated_sections,
        })
    })
    .await
    .map_err(|_| ApiError::internal("internal_error", "mind inspection task failed"))?;

    Ok(Json(payload))
}

pub async fn handle_diffs(
    State(state): State<WebState>,
    Query(query): Query<DiffsQuery>,
) -> Result<impl IntoResponse, ApiError> {
    let memory_dir = state.config.memory_dir.clone();
    let limit = query.limit.unwrap_or(10).clamp(1, 50);
    let report = tokio::task::spawn_blocking(move || read_memory_diffs(&memory_dir, limit))
        .await
        .map_err(|_| ApiError::internal("internal_error", "git diffs task failed"))?;
    Ok(Json(report))
}
