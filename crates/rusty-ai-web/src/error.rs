use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rusty_ai_db::DbError;
use serde_json::json;
use std::net::SocketAddr;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum WebError {
    #[error(
        "refusing to bind web server to non-loopback address '{0}' (pass --allow-remote-bind to override)"
    )]
    NonLoopbackBind(SocketAddr),
    #[error("invalid proxy URL '{0}'")]
    InvalidProxyUrl(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("database error: {0}")]
    Db(#[from] DbError),
    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),
}

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
}

impl ApiError {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    pub fn bad_request(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, code, message)
    }

    pub fn forbidden(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, code, message)
    }

    pub fn not_found(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, code, message)
    }

    pub fn conflict(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, code, message)
    }

    pub fn bad_gateway(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_GATEWAY, code, message)
    }

    pub fn internal(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, code, message)
    }
}

impl From<DbError> for ApiError {
    fn from(err: DbError) -> Self {
        match err {
            DbError::NotFound { entity, id } => {
                Self::not_found("not_found", format!("{entity} '{id}' not found"))
            }
            DbError::InvalidTransition { reason, .. } => {
                Self::conflict("invalid_transition", reason)
            }
            DbError::ValidationError(msg) => Self::bad_request("validation_error", msg),
            other => Self::internal("db_error", format!("database error: {other}")),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({
                "error": self.message,
                "code": self.code,
            })),
        )
            .into_response()
    }
}
