use rusty_ai_core::policy::PolicyError;
use rusty_ai_db::DbError;
use rusty_ai_memory::MemoryError;
use rusty_ai_supervisor::SupervisorError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProactiveError {
    #[error("state database error: {0}")]
    Db(#[from] DbError),
    #[error("memory error: {0}")]
    Memory(#[from] MemoryError),
    #[error("precheck policy rejected command: {0}")]
    PrecheckPolicy(#[from] PolicyError),
    #[error("supervisor process error: {0}")]
    Supervisor(#[from] SupervisorError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid date '{0}' (expected YYYY-MM-DD)")]
    InvalidDate(String),
    #[error("reflection validation failed: {0}")]
    ReflectValidation(String),
    #[error("git error: {0}")]
    Git(String),
    #[error("sandbox fetch error: {0}")]
    SandboxFetch(#[from] crate::sandbox_fetch::SandboxFetchError),
    #[error("proactive execution error: {0}")]
    Execution(String),
}
