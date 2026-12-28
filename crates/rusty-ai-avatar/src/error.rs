//! Structured tool validation errors (returned as `CallToolResult.isError = true`).

use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolError {
    pub code: &'static str,
    pub message: String,
    pub field: Option<&'static str>,
    pub allowed: Option<Vec<&'static str>>,
}

impl ToolError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            field: None,
            allowed: None,
        }
    }

    pub fn with_field(mut self, field: &'static str) -> Self {
        self.field = Some(field);
        self
    }

    pub fn with_allowed(mut self, allowed: &[&'static str]) -> Self {
        self.allowed = Some(allowed.to_vec());
        self
    }

    /// Error envelope included in the tool result content (never contains rejected text).
    pub fn envelope(&self, tool: &str, call_id: &str) -> Value {
        let mut error = serde_json::Map::new();
        error.insert("code".into(), json!(self.code));
        error.insert("message".into(), json!(self.message));
        if let Some(field) = self.field {
            error.insert("field".into(), json!(field));
        }
        if let Some(allowed) = &self.allowed {
            error.insert("allowed".into(), json!(allowed));
        }
        json!({
            "ok": false,
            "call_id": call_id,
            "tool": tool,
            "error": Value::Object(error)
        })
    }
}
