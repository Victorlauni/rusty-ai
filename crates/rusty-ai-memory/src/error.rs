use rusty_ai_db::DbError;
use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("state database error: {0}")]
    Db(#[from] DbError),
    #[error(
        "memory index write_floor ({db_write_floor}) is newer than supported schema version ({supported_version}); refusing to mutate"
    )]
    SchemaWriteFloorTooNew {
        db_write_floor: i64,
        supported_version: i64,
    },
    #[error("path violation: {0}")]
    PathViolation(String),
    #[error(
        "protected core identity file '{path}' cannot be modified directly; use memory_propose_identity_edit to open a review branch"
    )]
    ProtectedIdentityFile { path: String },
    #[error("secret pattern detected ({rule_id}); refusing to store secrets in memory")]
    SecretDetected { rule_id: String },
    #[error("git branch blocked: {0}")]
    GitBranchBlocked(String),
    #[error("line is protected by owner-rule immunity ({reason}): {line} (pass force=true to override)")]
    ProtectedLine { reason: String, line: String },
    #[error("CAS conflict on '{path}': file changed concurrently (expected sha256 {expected}, actual {actual})")]
    CasConflict {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("not found: {0}")]
    NotFound(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("embedder error: {0}")]
    Embedder(String),
    #[error(
        "memory index embedder mismatch: indexed with '{indexed_name}' (dim={indexed_dim:?}), active embedder is '{active_name}' (dim={active_dim}); run reindex to rebuild cleanly"
    )]
    EmbedderMismatch {
        indexed_name: String,
        indexed_dim: Option<usize>,
        active_name: String,
        active_dim: usize,
    },
}
