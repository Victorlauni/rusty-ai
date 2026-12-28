pub mod chat;
pub mod chat_loop;
pub mod loops;
pub mod mind;
pub mod ops;

use crate::error::ApiError;
use crate::security::{host_and_csrf_middleware, security_headers_middleware, SecurityPolicy};
use crate::state::{WebState, MAX_BODY_BYTES};
use crate::static_files;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request as AxumRequest, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{middleware, Extension};
use axum::{Json, Router};
use rusty_ai_memory::probe_embedder;
use serde_json::json;

const PLACEHOLDER_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>rusty-ai Localhost Web API</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f1115; color: #e8ecf2; max-width: 720px; margin: 48px auto; padding: 0 20px; line-height: 1.5; }
    code { background: #1c212b; padding: 2px 6px; border-radius: 4px; font-size: 0.92em; }
    .card { background: #161a22; border: 1px solid #262c38; border-radius: 10px; padding: 20px 24px; margin-top: 20px; }
    h1 { font-size: 1.5rem; margin: 0 0 8px; }
    .muted { color: #9aa4b2; }
    ul { padding-left: 20px; }
  </style>
</head>
<body>
  <h1>rusty-ai — Amadeus Console API</h1>
  <p class="muted">The localhost REST &amp; SSE backend is live, but the Amadeus Console frontend has not been built yet (no <code>web/dist/index.html</code> found).</p>
  <p>Build it with: <code>pnpm --dir web install &amp;&amp; pnpm --dir web build</code> (or pass <code>--web-dir &lt;path&gt;</code> to <code>rusty-ai web</code>).</p>
  <div class="card">
    <strong>Endpoints</strong>
    <ul>
      <li><code>GET /api/health</code> — proxy, embedder, DB, and memory status</li>
      <li><code>GET /api/mind</code> — sovereign identity, live mind state, counts, proposal branches</li>
      <li><code>POST /api/chat</code> — streaming SSE chat with hybrid memory recall</li>
      <li><code>GET /api/outbox</code>, <code>POST /api/outbox/:id/read</code>, <code>/dismiss</code>, <code>/clear</code></li>
      <li><code>GET/POST /api/curiosity</code>, <code>POST /api/curiosity/:id/park</code>, <code>/drop</code></li>
      <li><code>GET /api/explorations</code>, <code>GET /api/explorations/:id/journal</code></li>
      <li><code>GET /api/diffs</code> — read-only Git timeline of <code>memory/</code></li>
      <li><code>GET /api/traces</code>, <code>POST /api/traces/:id/tag</code></li>
      <li><code>POST /api/explore</code>, <code>POST /api/heartbeat</code></li>
    </ul>
  </div>
</body>
</html>
"#;

pub fn build_router(state: WebState) -> Router {
    let policy = SecurityPolicy::new(state.config.bind_addr, state.config.allow_remote_bind);

    let api = Router::new()
        .route("/health", get(handle_health))
        .route("/mind", get(mind::handle_mind))
        .route("/diffs", get(mind::handle_diffs))
        .route("/chat", post(chat::handle_chat))
        .route("/outbox", get(ops::handle_outbox_list))
        .route("/outbox/clear", post(ops::handle_outbox_clear))
        .route("/outbox/:id/read", post(ops::handle_outbox_read))
        .route("/outbox/:id/dismiss", post(ops::handle_outbox_dismiss))
        .route(
            "/curiosity",
            get(ops::handle_curiosity_list).post(ops::handle_curiosity_add),
        )
        .route("/curiosity/:id/park", post(ops::handle_curiosity_park))
        .route("/curiosity/:id/drop", post(ops::handle_curiosity_drop))
        .route("/explorations", get(ops::handle_explorations_list))
        .route(
            "/explorations/:id/journal",
            get(ops::handle_exploration_journal),
        )
        .route("/traces", get(ops::handle_traces_list))
        .route("/traces/:id/tag", post(ops::handle_trace_tag))
        .route("/loops", get(loops::handle_loops_list))
        .route("/loops/:id", get(loops::handle_loop_detail))
        .route("/explore", post(ops::handle_explore_trigger))
        .route("/heartbeat", post(ops::handle_heartbeat_trigger));

    let avatar_host = state.avatar.clone();
    let avatar_routes =
        rusty_ai_avatar::routes::avatar_router().layer(Extension(avatar_host.clone()));
    // rmcp performs its own loopback Host allow-list check in loopback mode; when remote bind
    // is explicitly enabled, `host_and_csrf_middleware` is the authoritative Host/Origin guard.
    let mcp_hosts = if state.config.allow_remote_bind {
        Vec::new()
    } else {
        let mut hosts = vec![
            "localhost".to_string(),
            "127.0.0.1".to_string(),
            "::1".to_string(),
        ];
        let ip = state.config.bind_addr.ip().to_string();
        if !hosts.contains(&ip) {
            hosts.push(ip);
        }
        hosts
    };
    let mcp_service = rusty_ai_avatar::mcp::http_service(avatar_host, mcp_hosts);
    // rmcp reads the HTTP body with BodyExt::collect(), which bypasses axum's DefaultBodyLimit;
    // enforce the same 256 KiB cap in a bounded middleware before rmcp sees the request.
    let mcp_router = Router::new()
        .nest_service("/mcp", mcp_service)
        .layer(middleware::from_fn(mcp_body_limit));

    Router::new()
        .route("/", get(handle_index))
        .route("/assets/*path", get(static_files::handle_asset))
        .route("/avatar/*path", get(static_files::handle_avatar_asset))
        .nest("/api", api)
        .fallback(static_files::handle_fallback)
        .with_state(state)
        .merge(avatar_routes)
        .merge(mcp_router)
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(middleware::from_fn_with_state(
            policy,
            host_and_csrf_middleware,
        ))
        .layer(middleware::from_fn(security_headers_middleware))
}

async fn mcp_body_limit(request: AxumRequest, next: Next) -> Response {
    if let Some(len) = request
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
    {
        if len > MAX_BODY_BYTES as u64 {
            return mcp_body_too_large();
        }
    }
    let (parts, body) = request.into_parts();
    let bytes = match axum::body::to_bytes(body, MAX_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => return mcp_body_too_large(),
    };
    next.run(AxumRequest::from_parts(parts, Body::from(bytes)))
        .await
}

fn mcp_body_too_large() -> Response {
    (
        StatusCode::PAYLOAD_TOO_LARGE,
        Json(json!({
            "error": format!("request body exceeds {MAX_BODY_BYTES} bytes"),
            "code": "body_too_large"
        })),
    )
        .into_response()
}

async fn handle_index(State(state): State<WebState>) -> Response {
    if let Some(resp) = static_files::serve_index(&state).await {
        return resp;
    }
    (
        [(header::CACHE_CONTROL, "no-store")],
        Html(PLACEHOLDER_HTML),
    )
        .into_response()
}

async fn handle_health(State(state): State<WebState>) -> Result<impl IntoResponse, ApiError> {
    let proxy_url = state.config.proxy_base_url.clone();
    let health_url = state.proxy_health_url();
    let proxy_reachable = match state.health_client.get(&health_url).send().await {
        Ok(resp) => resp.status().is_success(),
        Err(_) => false,
    };

    let cfg = state.config.clone();
    let (embedder_active, embedder_dim, db_present, memory_dir_present) =
        tokio::task::spawn_blocking(move || {
            let probe = probe_embedder(Some(&cfg.workspace_root), &cfg.embedder_selection);
            let db_present = cfg.state_db.is_file();
            let memory_dir_present = cfg.memory_dir.is_dir();
            (probe.active_name, probe.active_dim, db_present, memory_dir_present)
        })
        .await
        .map_err(|_| ApiError::internal("internal_error", "health check task failed"))?;

    let status = if proxy_reachable && memory_dir_present {
        "ok"
    } else {
        "degraded"
    };

    Ok(Json(json!({
        "status": status,
        "bind_addr": state.config.bind_addr.to_string(),
        "proxy_url": proxy_url,
        "proxy_reachable": proxy_reachable,
        "embedder_active": embedder_active,
        "embedder_dim": embedder_dim,
        "db_present": db_present,
        "memory_dir_present": memory_dir_present,
    })))
}
