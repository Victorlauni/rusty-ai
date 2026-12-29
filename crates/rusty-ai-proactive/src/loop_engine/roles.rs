use crate::error::ProactiveError;
use crate::reflect::normalize_chat_completions_url;
use rusty_ai_core::release::{InferenceRolesConfig, LoopRoleConfig};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmRole {
    Orchestrator,
    Worker,
}

impl LlmRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Orchestrator => "orchestrator",
            Self::Worker => "worker",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoleRequest {
    pub system_prompt: String,
    pub user_prompt: String,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub thinking_enabled: Option<bool>,
    pub loop_run_id: String,
    pub step_index: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoleResponse {
    pub content: String,
    pub reasoning_content: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub ttft_ms: Option<i64>,
    pub total_ms: Option<i64>,
    pub free_vram_mib: Option<i64>,
}

/// Pluggable role-aware LLM client seam.
///
/// Orchestrator and Worker are routed independently so Orchestrator can later
/// point to a larger local model or cloud fallback without changing the loop.
pub trait LlmRoleClient: Send + Sync {
    fn invoke<'a>(
        &'a self,
        role: LlmRole,
        req: &'a RoleRequest,
    ) -> BoxFuture<'a, Result<RoleResponse, ProactiveError>>;
}

/// Strip `<think>...</think>` blocks (case-insensitive) and any unclosed trailing
/// `<think>...` block so raw chain-of-thought never enters `WorkingMemory` or Step 3+.
pub fn strip_think_blocks(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut remaining = raw;
    let lower_open = "<think>";
    let lower_close = "</think>";

    loop {
        let rem_lower = remaining.to_ascii_lowercase();
        let Some(open_idx) = rem_lower.find(lower_open) else {
            out.push_str(remaining);
            break;
        };
        out.push_str(&remaining[..open_idx]);
        let after_open = &remaining[open_idx + lower_open.len()..];
        let after_lower = after_open.to_ascii_lowercase();
        let Some(close_rel) = after_lower.find(lower_close) else {
            // Unclosed <think> block: discard through EOF.
            break;
        };
        remaining = &after_open[close_rel + lower_close.len()..];
    }

    out.trim().to_owned()
}

/// Default OpenAI-compatible HTTP implementation of `LlmRoleClient`.
///
/// Sends `x-rusty-ai-loop-run-id` and `x-rusty-ai-step-index` headers so
/// `rusty-ai-proxy` links captured KV telemetry to `loop_runs`.
pub struct HttpRoleClient {
    client: reqwest::Client,
    roles: InferenceRolesConfig,
    orchestrator_api_key: Option<String>,
    worker_api_key: Option<String>,
    send_chat_template_kwargs: bool,
}

impl HttpRoleClient {
    pub fn new(roles: InferenceRolesConfig) -> Result<Self, ProactiveError> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()?;
        Ok(Self {
            client,
            roles,
            orchestrator_api_key: None,
            worker_api_key: None,
            send_chat_template_kwargs: true,
        })
    }

    pub fn with_orchestrator_api_key(mut self, key: Option<String>) -> Self {
        self.orchestrator_api_key = key.filter(|k| !k.trim().is_empty());
        self
    }

    pub fn with_worker_api_key(mut self, key: Option<String>) -> Self {
        self.worker_api_key = key.filter(|k| !k.trim().is_empty());
        self
    }

    pub fn with_send_chat_template_kwargs(mut self, enabled: bool) -> Self {
        self.send_chat_template_kwargs = enabled;
        self
    }

    fn role_config(&self, role: LlmRole) -> (&LoopRoleConfig, Option<&str>) {
        match role {
            LlmRole::Orchestrator => (
                &self.roles.orchestrator,
                self.orchestrator_api_key.as_deref(),
            ),
            LlmRole::Worker => (&self.roles.worker, self.worker_api_key.as_deref()),
        }
    }
}

impl LlmRoleClient for HttpRoleClient {
    fn invoke<'a>(
        &'a self,
        role: LlmRole,
        req: &'a RoleRequest,
    ) -> BoxFuture<'a, Result<RoleResponse, ProactiveError>> {
        Box::pin(async move {
            let (cfg, api_key) = self.role_config(role);
            let url = normalize_chat_completions_url(&cfg.base_url);
            let thinking = req.thinking_enabled.unwrap_or(cfg.thinking_enabled);
            let temperature = req.temperature.unwrap_or(cfg.temperature);
            let max_tokens = req.max_tokens.min(cfg.max_tokens).max(1);

            let mut body = json!({
                "model": cfg.model,
                "messages": [
                    { "role": "system", "content": req.system_prompt },
                    { "role": "user", "content": req.user_prompt }
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": false
            });
            if self.send_chat_template_kwargs {
                body["chat_template_kwargs"] = json!({ "enable_thinking": thinking });
            }

            let mut http_req = self
                .client
                .post(&url)
                .header("content-type", "application/json")
                .header("x-rusty-ai-loop-run-id", &req.loop_run_id)
                .header("x-rusty-ai-step-index", req.step_index.to_string())
                .json(&body);

            if let Some(key) = api_key {
                http_req = http_req.header("authorization", format!("Bearer {key}"));
            }

            let started = Instant::now();
            let resp = http_req.send().await?;
            let status = resp.status();
            let text = resp.text().await?;
            let total_ms = started.elapsed().as_millis() as i64;

            if !status.is_success() {
                return Err(ProactiveError::Execution(format!(
                    "{} LLM request failed with HTTP {}: {}",
                    role.as_str(),
                    status.as_u16(),
                    text.chars().take(240).collect::<String>()
                )));
            }

            let parsed: Value = serde_json::from_str(&text)?;
            let message = parsed
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(|c| c.get("message"));
            let content = message
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let reasoning_content = message
                .and_then(|m| m.get("reasoning_content"))
                .and_then(Value::as_str)
                .map(str::to_owned);

            let usage = parsed.get("usage");
            let timings = parsed.get("timings");
            let prompt_tokens = usage
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(Value::as_i64);
            let completion_tokens = usage
                .and_then(|u| u.get("completion_tokens"))
                .and_then(Value::as_i64);
            let cached_tokens = usage
                .and_then(|u| u.get("prompt_tokens_details"))
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_i64)
                .or_else(|| {
                    timings
                        .and_then(|t| t.get("cache_n"))
                        .and_then(Value::as_i64)
                });
            let prompt_ms = timings
                .and_then(|t| t.get("prompt_ms"))
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite() && *x >= 0.0)
                .map(|x| x.round() as i64);

            Ok(RoleResponse {
                content,
                reasoning_content,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                ttft_ms: prompt_ms,
                total_ms: Some(total_ms),
                free_vram_mib: None,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::State;
    use axum::http::HeaderMap;
    use axum::routing::post;
    use axum::{Json, Router};
    use rusty_ai_core::release::LoopRoleConfig;
    use std::sync::{Arc, Mutex};
    use tokio::net::TcpListener;

    #[test]
    fn strip_think_blocks_removes_closed_and_unclosed_blocks() {
        assert_eq!(
            strip_think_blocks("<think>hidden plan</think>\n{\"action\":\"finish\"}"),
            "{\"action\":\"finish\"}"
        );
        assert_eq!(
            strip_think_blocks("prefix <THINK>a</THINK> mid <think>b</think> end"),
            "prefix  mid  end"
        );
        assert_eq!(
            strip_think_blocks("{\"ok\":true}<think>unclosed tail"),
            "{\"ok\":true}"
        );
        assert_eq!(strip_think_blocks("plain text"), "plain text");
    }

    #[tokio::test]
    async fn http_role_client_routes_orchestrator_and_worker_independently() {
        type CapturedCall = (String, Option<String>, Option<String>, Value);

        #[derive(Clone, Default)]
        struct Capture(Arc<Mutex<Vec<CapturedCall>>>);

        async fn mock_handler(
            State(cap): State<Capture>,
            role_tag: &'static str,
            headers: HeaderMap,
            Json(body): Json<Value>,
        ) -> Json<Value> {
            let run_id = headers
                .get("x-rusty-ai-loop-run-id")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            let step = headers
                .get("x-rusty-ai-step-index")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            cap.0
                .lock()
                .unwrap()
                .push((role_tag.to_owned(), run_id, step, body));
            Json(json!({
                "choices": [{ "message": { "content": format!("{role_tag}-ok") } }],
                "usage": { "prompt_tokens": 20, "completion_tokens": 5 },
                "timings": { "cache_n": 15, "prompt_ms": 12.4 }
            }))
        }

        let orch_cap = Capture::default();
        let orch_state = orch_cap.clone();
        let orch_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let orch_addr = orch_listener.local_addr().unwrap();
        let orch_app = Router::new()
            .route(
                "/v1/chat/completions",
                post(move |s, h, b| mock_handler(s, "orch", h, b)),
            )
            .with_state(orch_state);
        let orch_srv = tokio::spawn(async move {
            let _ = axum::serve(orch_listener, orch_app).await;
        });

        let work_cap = Capture::default();
        let work_state = work_cap.clone();
        let work_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let work_addr = work_listener.local_addr().unwrap();
        let work_app = Router::new()
            .route(
                "/v1/chat/completions",
                post(move |s, h, b| mock_handler(s, "worker", h, b)),
            )
            .with_state(work_state);
        let work_srv = tokio::spawn(async move {
            let _ = axum::serve(work_listener, work_app).await;
        });

        let roles = InferenceRolesConfig {
            orchestrator: LoopRoleConfig {
                base_url: format!("http://{orch_addr}/v1"),
                model: "orch-model".to_owned(),
                thinking_enabled: true,
                temperature: 0.2,
                max_tokens: 768,
                active_step_token_cap: 16_384,
            },
            worker: LoopRoleConfig {
                base_url: format!("http://{work_addr}/v1"),
                model: "worker-model".to_owned(),
                thinking_enabled: false,
                temperature: 0.0,
                max_tokens: 512,
                active_step_token_cap: 8_192,
            },
        };
        let client = HttpRoleClient::new(roles).unwrap();

        let o_resp = client
            .invoke(
                LlmRole::Orchestrator,
                &RoleRequest {
                    system_prompt: "sys-o".to_owned(),
                    user_prompt: "usr-o".to_owned(),
                    max_tokens: 768,
                    temperature: None,
                    thinking_enabled: None,
                    loop_run_id: "run-route".to_owned(),
                    step_index: 2,
                },
            )
            .await
            .unwrap();
        assert_eq!(o_resp.content, "orch-ok");
        assert_eq!(o_resp.cached_tokens, Some(15));
        assert_eq!(o_resp.ttft_ms, Some(12));

        let w_resp = client
            .invoke(
                LlmRole::Worker,
                &RoleRequest {
                    system_prompt: "sys-w".to_owned(),
                    user_prompt: "usr-w".to_owned(),
                    max_tokens: 512,
                    temperature: None,
                    thinking_enabled: None,
                    loop_run_id: "run-route".to_owned(),
                    step_index: 2,
                },
            )
            .await
            .unwrap();
        assert_eq!(w_resp.content, "worker-ok");

        let o_logs = orch_cap.0.lock().unwrap();
        assert_eq!(o_logs.len(), 1);
        assert_eq!(o_logs[0].1.as_deref(), Some("run-route"));
        assert_eq!(o_logs[0].2.as_deref(), Some("2"));
        assert_eq!(o_logs[0].3["model"], "orch-model");
        assert_eq!(o_logs[0].3["chat_template_kwargs"]["enable_thinking"], true);

        let w_logs = work_cap.0.lock().unwrap();
        assert_eq!(w_logs.len(), 1);
        assert_eq!(w_logs[0].1.as_deref(), Some("run-route"));
        assert_eq!(w_logs[0].3["model"], "worker-model");
        assert_eq!(
            w_logs[0].3["chat_template_kwargs"]["enable_thinking"],
            false
        );

        orch_srv.abort();
        work_srv.abort();
    }

    #[tokio::test]
    async fn http_role_client_caps_max_tokens_and_respects_orchestrator_thinking_false() {
        #[derive(Clone, Default)]
        struct Capture(Arc<Mutex<Vec<Value>>>);

        async fn mock_handler(State(cap): State<Capture>, Json(body): Json<Value>) -> Json<Value> {
            cap.0.lock().unwrap().push(body);
            Json(json!({
                "choices": [{ "message": { "content": "ok" } }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 2 }
            }))
        }

        let cap = Capture::default();
        let state = cap.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/v1/chat/completions", post(mock_handler))
            .with_state(state);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let roles = InferenceRolesConfig {
            orchestrator: LoopRoleConfig {
                base_url: format!("http://{addr}/v1"),
                model: "orch-no-think".to_owned(),
                thinking_enabled: false,
                temperature: 0.1,
                max_tokens: 256,
                active_step_token_cap: 16_384,
            },
            worker: LoopRoleConfig {
                base_url: format!("http://{addr}/v1"),
                model: "worker".to_owned(),
                thinking_enabled: false,
                temperature: 0.0,
                max_tokens: 128,
                active_step_token_cap: 8_192,
            },
        };
        let client = HttpRoleClient::new(roles).unwrap();

        let _ = client
            .invoke(
                LlmRole::Orchestrator,
                &RoleRequest {
                    system_prompt: "sys".to_owned(),
                    user_prompt: "usr".to_owned(),
                    max_tokens: 1024,
                    temperature: None,
                    thinking_enabled: None,
                    loop_run_id: "run-cap".to_owned(),
                    step_index: 0,
                },
            )
            .await
            .unwrap();

        {
            let logs = cap.0.lock().unwrap();
            assert_eq!(logs.len(), 1);
            assert_eq!(logs[0]["max_tokens"], 256);
            assert_eq!(logs[0]["chat_template_kwargs"]["enable_thinking"], false);
        }

        // When send_chat_template_kwargs is false (strata/external), field is omitted.
        let no_kwargs_client = HttpRoleClient::new(InferenceRolesConfig {
            orchestrator: LoopRoleConfig {
                base_url: format!("http://{addr}/v1"),
                model: "strata-model".to_owned(),
                thinking_enabled: true,
                temperature: 0.2,
                max_tokens: 256,
                active_step_token_cap: 16_384,
            },
            worker: LoopRoleConfig {
                base_url: format!("http://{addr}/v1"),
                model: "strata-model".to_owned(),
                thinking_enabled: false,
                temperature: 0.0,
                max_tokens: 128,
                active_step_token_cap: 8_192,
            },
        })
        .unwrap()
        .with_send_chat_template_kwargs(false);
        let _ = no_kwargs_client
            .invoke(
                LlmRole::Orchestrator,
                &RoleRequest {
                    system_prompt: "sys".to_owned(),
                    user_prompt: "usr".to_owned(),
                    max_tokens: 256,
                    temperature: None,
                    thinking_enabled: None,
                    loop_run_id: "run-no-kwargs".to_owned(),
                    step_index: 0,
                },
            )
            .await
            .unwrap();
        let logs = cap.0.lock().unwrap();
        assert_eq!(logs.len(), 2);
        assert!(logs[1].get("chat_template_kwargs").is_none());

        srv.abort();
    }
}
