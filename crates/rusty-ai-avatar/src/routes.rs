//! Axum routes for the avatar SSE bus, ack endpoint and capabilities JSON.
//!
//! Handlers use `Extension<Arc<AvatarHost>>` so the router has no state type and can be merged
//! into `rusty-ai-web` without changing its `WebState` router shape.

use crate::ack::max_ack_bytes;
use crate::bus;
use crate::host::AvatarHost;
use axum::body::Body;
use axum::extract::Extension;
use axum::http::header::{CACHE_CONTROL, CONNECTION, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::json;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{broadcast, mpsc};
use tokio_stream::wrappers::ReceiverStream;

pub const SSE_PING_INTERVAL: Duration = Duration::from_secs(15);

pub fn avatar_router() -> Router {
    Router::new()
        .route("/api/avatar/events", get(handle_events))
        .route("/api/avatar/ack", post(handle_ack))
        .route("/api/avatar/capabilities", get(handle_capabilities))
}

fn error_response(status: StatusCode, code: &'static str, message: &str) -> Response {
    (
        status,
        [(CACHE_CONTROL, "no-store")],
        Json(json!({ "error": message, "code": code })),
    )
        .into_response()
}

async fn handle_capabilities(Extension(host): Extension<Arc<AvatarHost>>) -> Response {
    ([(CACHE_CONTROL, "no-store")], Json(host.capabilities())).into_response()
}

/// Parse `Last-Event-ID` strictly: absent -> None; duplicate/empty/non-digit/negative/overflow ->
/// Err.
fn parse_last_event_id(headers: &HeaderMap) -> Result<Option<u64>, ()> {
    let mut values = headers.get_all("last-event-id").iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(());
    }
    let raw = first.to_str().map_err(|_| ())?.trim();
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    raw.parse::<u64>().map(Some).map_err(|_| ())
}

async fn handle_events(
    Extension(host): Extension<Arc<AvatarHost>>,
    headers: HeaderMap,
) -> Response {
    let last_event_id = match parse_last_event_id(&headers) {
        Ok(id) => id,
        Err(()) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_last_event_id",
                "Last-Event-ID must be a non-negative integer",
            )
        }
    };

    let bus = Arc::clone(host.bus());
    // Subscribe before reading the replay plan so no event is lost between plan and live loop.
    let mut bus_rx = bus.subscribe();
    let guard = bus.register_subscriber();
    let plan = bus.replay_plan(last_event_id);
    let initial_frames: Vec<String> = plan.replay.iter().map(|e| e.sse_frame()).collect();
    let snapshot = host.snapshot_frame(plan.head_seq, plan.gap);
    let mut last_sent_seq = plan.head_seq;

    let (tx, rx) = mpsc::channel::<String>(128);
    let host_task = Arc::clone(&host);
    tokio::spawn(async move {
        let _guard = guard;
        for frame in initial_frames {
            if tx.send(frame).await.is_err() {
                return;
            }
        }
        if tx.send(snapshot).await.is_err() {
            return;
        }
        let mut ticker = tokio::time::interval_at(
            tokio::time::Instant::now() + SSE_PING_INTERVAL,
            SSE_PING_INTERVAL,
        );
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                event = bus_rx.recv() => match event {
                    Ok(event) => {
                        if event.seq <= last_sent_seq {
                            continue;
                        }
                        last_sent_seq = event.seq;
                        if tx.send(event.sse_frame()).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        let head = host_task.bus().head_seq();
                        last_sent_seq = head;
                        let frame = host_task.snapshot_frame(head, true);
                        if tx.send(frame).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                },
                _ = ticker.tick() => {
                    let frame = bus::ping_frame(host_task.clock_now_ms());
                    if tx.send(frame).await.is_err() {
                        break;
                    }
                }
                _ = tx.closed() => break,
            }
        }
    });

    let stream = ReceiverStream::new(rx).map(|chunk| Ok::<_, Infallible>(Bytes::from(chunk)));
    let body = Body::from_stream(stream);
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "text/event-stream")
        .header(CACHE_CONTROL, "no-cache")
        .header(CONNECTION, "keep-alive")
        .header("X-Accel-Buffering", "no")
        .body(body)
        .expect("valid SSE response")
}

async fn handle_ack(
    Extension(host): Extension<Arc<AvatarHost>>,
    request: axum::extract::Request,
) -> Response {
    // Read at most 4096 bytes directly so oversized bodies of any size return our JSON 413
    // envelope instead of an extractor-level plain-text rejection.
    let body = match axum::body::to_bytes(request.into_body(), max_ack_bytes()).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return error_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                "body_too_large",
                "ack body exceeds 4096 bytes",
            )
        }
    };
    let raw: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(_) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_ack", "malformed ack JSON")
        }
    };
    match host.record_ack(raw) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(message) => error_response(StatusCode::BAD_REQUEST, "invalid_ack", &message),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn last_event_id_parser_is_strict() {
        let mut headers = HeaderMap::new();
        assert_eq!(parse_last_event_id(&headers), Ok(None));

        headers.insert("last-event-id", HeaderValue::from_static("42"));
        assert_eq!(parse_last_event_id(&headers), Ok(Some(42)));

        headers.insert("last-event-id", HeaderValue::from_static("0"));
        assert_eq!(parse_last_event_id(&headers), Ok(Some(0)));

        for bad in ["", "-1", "abc", "1.5", "+2", "999999999999999999999999999"] {
            headers.insert("last-event-id", HeaderValue::from_static(bad));
            assert_eq!(parse_last_event_id(&headers), Err(()), "{bad}");
        }

        headers.insert("last-event-id", HeaderValue::from_static("1"));
        headers.append("last-event-id", HeaderValue::from_static("2"));
        assert_eq!(parse_last_event_id(&headers), Err(()));
    }
}
