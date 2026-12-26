#![allow(dead_code)]

use bytes::Bytes;
use futures_util::StreamExt;
use rmcp::service::ServiceExt;
use rusty_ai_avatar::{AvatarHost, AvatarServer};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream, Lines};

pub const TEST_CLOCK: u64 = 1_767_225_600_000;

pub fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("reqwest client")
}

pub async fn spawn_router(app: axum::Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

pub fn avatar_router_for(host: Arc<AvatarHost>) -> axum::Router {
    use axum::Extension;
    rusty_ai_avatar::routes::avatar_router().layer(Extension(host))
}

pub fn mcp_router_for(host: Arc<AvatarHost>) -> axum::Router {
    let service = rusty_ai_avatar::mcp::http_service(
        host,
        vec!["127.0.0.1".into(), "localhost".into(), "::1".into()],
    );
    axum::Router::new().nest_service("/mcp", service)
}

#[derive(Debug, Clone, PartialEq)]
pub struct SseFrame {
    pub event: String,
    pub data: Value,
    pub id: Option<u64>,
    pub raw_id: Option<String>,
    pub raw: String,
}

pub struct SseReader {
    resp: reqwest::Response,
    buf: String,
}

impl SseReader {
    pub async fn next_frame(&mut self) -> Option<SseFrame> {
        loop {
            if let Some(frame) = self.try_parse() {
                return Some(frame);
            }
            match self.resp.chunk().await {
                Ok(Some(chunk)) => self.buf.push_str(&String::from_utf8_lossy(&chunk)),
                Ok(None) => return None,
                Err(e) => panic!("SSE read failed: {e}"),
            }
        }
    }

    pub async fn next_frame_timeout(&mut self) -> SseFrame {
        tokio::time::timeout(Duration::from_secs(3), self.next_frame())
            .await
            .expect("timed out waiting for SSE frame")
            .expect("SSE stream closed unexpectedly")
    }

    fn try_parse(&mut self) -> Option<SseFrame> {
        let idx = self.buf.find("\n\n")?;
        let raw = self.buf[..idx].to_string();
        self.buf.drain(..idx + 2);
        let mut event = "message".to_string();
        let mut data = String::new();
        let mut raw_id: Option<String> = None;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                event = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(rest.trim_start());
            } else if let Some(rest) = line.strip_prefix("id:") {
                raw_id = Some(rest.trim().to_string());
            }
        }
        let id = raw_id.as_ref().and_then(|s| s.parse::<u64>().ok());
        let data = serde_json::from_str(&data).unwrap_or(Value::Null);
        Some(SseFrame {
            event,
            data,
            id,
            raw_id,
            raw,
        })
    }
}

pub async fn connect_sse(
    client: &reqwest::Client,
    base: &str,
    last_event_id: Option<&str>,
) -> reqwest::Response {
    let mut req = client.get(format!("{base}/api/avatar/events"));
    if let Some(id) = last_event_id {
        req = req.header("last-event-id", id);
    }
    let resp = req.send().await.expect("SSE connect");
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    resp
}

pub fn sse_reader(resp: reqwest::Response) -> SseReader {
    SseReader {
        resp,
        buf: String::new(),
    }
}

pub async fn wait_subscriber_count(host: &AvatarHost, expected: usize) {
    for _ in 0..100 {
        if host.bus().subscriber_count() == expected {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        host.bus().subscriber_count(),
        expected,
        "subscriber count did not settle"
    );
}

pub fn valid_ack(seq: u64, call_id: &str) -> Value {
    json!({
        "v": 1,
        "type": "avatar_ack",
        "seq": seq,
        "call_id": call_id,
        "status": "applied",
        "reason": null,
        "applied_at_ms": 1_767_225_600_100u64,
        "audio": "muted_until_user_gesture",
        "render": { "mode": "vrm", "fps": 60 }
    })
}

/// Minimal in-memory stdio MCP client over tokio duplex pipes.
pub struct StdioMcpClient {
    writer: DuplexStream,
    reader: Lines<BufReader<DuplexStream>>,
    next_id: u64,
    task: tokio::task::JoinHandle<()>,
}

impl StdioMcpClient {
    pub fn spawn(host: Arc<AvatarHost>) -> Self {
        let (client_read, server_write) = tokio::io::duplex(128 * 1024);
        let (server_read, client_write) = tokio::io::duplex(128 * 1024);
        let task = tokio::spawn(async move {
            if let Ok(service) = AvatarServer::stdio(host)
                .serve((server_read, server_write))
                .await
            {
                let _ = service.waiting().await;
            }
        });
        Self {
            writer: client_write,
            reader: BufReader::new(client_read).lines(),
            next_id: 0,
            task,
        }
    }

    pub async fn send_raw(&mut self, value: &Value) {
        let line = serde_json::to_string(value).unwrap();
        self.writer.write_all(line.as_bytes()).await.unwrap();
        self.writer.write_all(b"\n").await.unwrap();
        self.writer.flush().await.unwrap();
    }

    pub async fn read_message(&mut self) -> Value {
        let line = tokio::time::timeout(Duration::from_secs(3), self.reader.next_line())
            .await
            .expect("timed out reading stdio MCP response")
            .expect("stdio read error")
            .expect("stdio MCP stream closed");
        serde_json::from_str(&line).expect("valid JSON-RPC line")
    }

    pub async fn request(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        self.send_raw(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        }))
        .await;
        self.read_message().await
    }

    pub async fn notify(&mut self, method: &str, params: Value) {
        self.send_raw(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        }))
        .await;
    }

    pub async fn initialize(&mut self, protocol_version: &str) -> Value {
        let response = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": protocol_version,
                    "capabilities": {},
                    "clientInfo": { "name": "avatar-s1-test", "version": "0.1.0" }
                }),
            )
            .await;
        self.notify("notifications/initialized", json!({})).await;
        response
    }

    pub fn shutdown(self) {
        self.task.abort();
    }
}

pub fn parse_tool_content(result: &Value) -> Value {
    let text = result["content"][0]["text"]
        .as_str()
        .expect("tool result has text content");
    serde_json::from_str(text).expect("tool result text is JSON")
}

/// Read all bytes from a reqwest response with a timeout (used for small JSON/error bodies).
pub async fn response_text(resp: reqwest::Response) -> String {
    resp.text().await.expect("response text")
}

pub fn chunk_to_string(chunk: Result<Bytes, reqwest::Error>) -> String {
    String::from_utf8_lossy(&chunk.expect("chunk")).to_string()
}

pub async fn no_more_frames_within(reader: &mut SseReader, timeout: Duration) -> bool {
    tokio::time::timeout(timeout, reader.next_frame())
        .await
        .is_err()
}

/// Drain the reqwest response body as a stream (for tests that just need server keepalive).
pub async fn drain_some(resp: reqwest::Response) -> Option<Bytes> {
    let mut stream = resp.bytes_stream();
    stream.next().await.and_then(|r| r.ok())
}

pub async fn send_ack(client: &reqwest::Client, base: &str, ack: &Value) -> reqwest::Response {
    client
        .post(format!("{base}/api/avatar/ack"))
        .header("content-type", "application/json")
        .body(serde_json::to_vec(ack).unwrap())
        .send()
        .await
        .expect("ack request")
}

pub async fn send_ack_bytes(
    client: &reqwest::Client,
    base: &str,
    body: Vec<u8>,
) -> reqwest::Response {
    client
        .post(format!("{base}/api/avatar/ack"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .expect("ack request")
}
