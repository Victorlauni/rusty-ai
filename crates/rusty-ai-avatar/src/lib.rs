//! Slice S1: MCP-controlled VRM avatar motion control plane.
//!
//! - Single-source catalog + `avatar://capabilities` resource.
//! - Pure validation (including real `rusty-ai-core` secret scanning) and injected-clock
//!   admission (cooldowns, rate limits, speech busy window).
//! - Versioned/sequenced 64-event SSE bus with ring replay, `Last-Event-ID`, snapshots/gap,
//!   browser acks and subscriber tracking.
//! - `rmcp` MCP server for stdio (`2024-11-05`) and Streamable HTTP (`2025-03-26`+).

pub mod ack;
pub mod admission;
pub mod bus;
pub mod catalog;
pub mod error;
pub mod host;
pub mod mcp;
pub mod routes;
pub mod timeline;
pub mod validate;

pub use admission::{Clock, FakeClock, SystemClock};
pub use host::{AvatarHost, ToolCallOutcome};
pub use mcp::{http_service, serve_stdio, AvatarServer, TransportKind};
