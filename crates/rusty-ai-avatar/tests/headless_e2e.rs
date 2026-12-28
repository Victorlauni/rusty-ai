mod common;

use common::*;
use rusty_ai_avatar::admission::FakeClock;
use rusty_ai_avatar::AvatarHost;
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;

#[tokio::test]
async fn ac8_headless_mcp_to_stub_client_without_gpu() {
    let host = AvatarHost::with_clock(Arc::new(FakeClock::new(TEST_CLOCK)));
    let addr = spawn_router(avatar_router_for(host.clone())).await;
    let base = format!("http://{addr}");
    let client = http_client();

    // Stub browser subscriber: plain HTTP SSE client, no GPU/browser.
    let resp = connect_sse(&client, &base, None).await;
    let mut stub = sse_reader(resp);
    wait_subscriber_count(&host, 1).await;
    let snapshot = stub.next_frame_timeout().await;
    assert_eq!(snapshot.event, "avatar_snapshot");
    assert_eq!(snapshot.data["payload"]["last_seq"], 0);

    // Headless stdio MCP client drives the same AvatarHost over in-memory pipes.
    let mut stdio = StdioMcpClient::spawn(host.clone());
    let init = stdio.initialize("2024-11-05").await;
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");

    let call = stdio
        .request(
            "tools/call",
            json!({
                "name": "express_emotion",
                "arguments": {"emotion": "happy", "intensity": 0.7, "hold_sec": 3}
            }),
        )
        .await;
    assert_eq!(call["result"]["isError"], false, "{call}");
    let parsed = parse_tool_content(&call["result"]);
    assert_eq!(parsed["accepted"], true);
    assert_eq!(parsed["delivered"]["subscribers"], 1);
    assert_eq!(parsed["delivered"]["bus_seq"], 1);
    let call_id = parsed["call_id"].as_str().unwrap().to_string();

    // Stub client receives the stored command and acks it over HTTP.
    let event = stub.next_frame_timeout().await;
    assert_eq!(event.event, "avatar_command");
    assert_eq!(event.id, Some(1));
    assert_eq!(event.data["call_id"], call_id);
    assert_eq!(event.data["payload"]["kind"], "motion.express");
    assert_eq!(event.data["payload"]["emotion"], "happy");

    let ack_resp = send_ack(&client, &base, &valid_ack(1, &call_id)).await;
    assert_eq!(ack_resp.status(), 204);
    assert_eq!(host.last_ack().unwrap()["call_id"], call_id);
    assert_eq!(
        host.last_ack().unwrap()["audio"],
        "muted_until_user_gesture"
    );

    // Invalid gesture over stdio is a tool-level error and emits no bus command.
    let bad = stdio
        .request(
            "tools/call",
            json!({"name": "play_gesture", "arguments": {"gesture": "backflip"}}),
        )
        .await;
    assert_eq!(bad["result"]["isError"], true);
    let bad_parsed = parse_tool_content(&bad["result"]);
    assert_eq!(bad_parsed["error"]["code"], "unsupported_gesture");
    assert_eq!(host.bus().head_seq(), 1);
    assert!(
        no_more_frames_within(&mut stub, Duration::from_millis(150)).await,
        "rejected call must not emit an SSE frame"
    );

    stdio.shutdown();
    drop(stub);
    wait_subscriber_count(&host, 0).await;
}
