use thiserror::Error;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error(
        "database write_floor ({db_write_floor}) is newer than supported schema version ({supported_version}); opened read-only"
    )]
    SchemaWriteFloorTooNew {
        db_write_floor: i64,
        supported_version: i64,
    },
    #[error("{entity} '{id}' not found")]
    NotFound { entity: &'static str, id: String },
    #[error("version conflict for item {item_id}: expected version {expected}, actual version {actual}")]
    VersionConflict {
        item_id: i64,
        expected: i64,
        actual: i64,
    },
    #[error("version conflict for loop run '{run_id}': expected version {expected}, actual version {actual}")]
    LoopVersionConflict {
        run_id: String,
        expected: i64,
        actual: i64,
    },
    #[error("invalid transition from '{from}' to '{to}': {reason}")]
    InvalidTransition {
        from: String,
        to: String,
        reason: String,
    },
    #[error("validation error: {0}")]
    ValidationError(String),
    #[error(
        "cannot close item {item_id}: {active_count} active link(s) remain (use --force --reason <text> to override)"
    )]
    ActiveLinksBlockClose { item_id: i64, active_count: i64 },
    #[error("invalid item status '{0}' (expected one of: planned, working, waiting, needs_you, done, canceled)")]
    InvalidStatus(String),
}
