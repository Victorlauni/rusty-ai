mod common;

use common::*;
use rusty_ai_avatar::admission::FakeClock;
use rusty_ai_avatar::{catalog, AvatarHost};
use serde_json::{json, Value};
use std::sync::Arc;

const CAPABILITIES_FIXTURE: &str = include_str!("fixtures/capabilities.json");

async fn http_rpc(
    client: &reqwest::Client,
    base: &str,
    method: &str,
    params: Option<Value>,
    id: u64,
    protocol_header: Option<&str>,
) -> reqwest::Response {
    let mut body = json!({"jsonrpc": "2.0", "id": id, "method": method});
    if let Some(params) = params {
        body["params"] = params;
    }
    let mut req = client
        .post(format!("{base}/mcp"))
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .json(&body);
    if let Some(version) = protocol_header {
        req = req.header("mcp-protocol-version", version);
    }
    req.send().await.expect("http rpc request")
}

async fn http_initialize(
    client: &reqwest::Client,
    base: &str,
    version: &str,
) -> (reqwest::StatusCode, Value) {
    let resp = http_rpc(
        client,
        base,
        "initialize",
        Some(json!({
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": { "name": "avatar-s1-test", "version": "0.1.0" }
        })),
        1,
        Some(version),
    )
    .await;
    let status = resp.status();
    let value: Value = resp.json().await.expect("json initialize response");
    (status, value)
}

async fn spawn_http(host: Arc<AvatarHost>) -> (reqwest::Client, String) {
    let addr = spawn_router(mcp_router_for(host)).await;
    (http_client(), format!("http://{addr}"))
}

#[tokio::test]
async fn ac1_tools_list_matches_catalog_and_schema() {
    let host = AvatarHost::with_clock(Arc::new(FakeClock::new(TEST_CLOCK)));
    let (client, base) = spawn_http(host).await;

    let resp = http_rpc(
        &client,
        &base,
        "tools/list",
        None,
        2,
        Some(catalog::MCP_PROTOCOL_HTTP),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let tools = body["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 5);
    assert_eq!(Value::Array(tools.clone()), catalog::tool_definitions());
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(names, catalog::TOOL_NAMES);

    for tool in tools {
        let schema = &tool["inputSchema"];
        assert_eq!(schema["type"], "object", "{tool}");
        assert_eq!(schema["additionalProperties"], false, "{tool}");
        assert!(schema["properties"].is_object(), "{tool}");
        assert!(schema["required"].is_array(), "{tool}");
    }

    // Spot-check exact schemas against the approved contract.
    let gesture_tool = tools.iter().find(|t| t["name"] == "play_gesture").unwrap();
    assert_eq!(
        gesture_tool["inputSchema"]["properties"]["gesture"]["enum"],
        json!(catalog::GESTURES)
    );
    assert_eq!(
        gesture_tool["inputSchema"]["properties"]["priority"]["maximum"],
        100
    );
    let speak_tool = tools.iter().find(|t| t["name"] == "speak").unwrap();
    assert_eq!(
        speak_tool["inputSchema"]["properties"]["utterance_id"]["pattern"],
        "^[A-Za-z0-9._:-]{1,64}$"
    );
    assert_eq!(
        speak_tool["inputSchema"]["properties"]["text"]["maxLength"],
        2000
    );
}

#[tokio::test]
async fn ac1_capabilities_resource_matches_tool_contract() {
    // Golden fixture must be byte-identical to the Rust catalog serialization.
    assert_eq!(catalog::capabilities_pretty(), CAPABILITIES_FIXTURE);
    let caps: Value = serde_json::from_str(CAPABILITIES_FIXTURE).expect("valid fixture JSON");
    assert_eq!(caps, catalog::capabilities());

    let host = AvatarHost::with_clock(Arc::new(FakeClock::new(TEST_CLOCK)));
    let (client, base) = spawn_http(host).await;

    let list_resp = http_rpc(
        &client,
        &base,
        "resources/list",
        None,
        3,
        Some(catalog::MCP_PROTOCOL_HTTP),
    )
    .await;
    assert_eq!(list_resp.status(), 200);
    let list_body: Value = list_resp.json().await.unwrap();
    let resources = list_body["result"]["resources"].as_array().unwrap();
    assert_eq!(resources.len(), 1);
    assert_eq!(resources[0]["uri"], "avatar://capabilities");
    assert_eq!(resources[0]["mimeType"], "application/json");

    let read_resp = http_rpc(
        &client,
        &base,
        "resources/read",
        Some(json!({"uri": "avatar://capabilities"})),
        4,
        Some(catalog::MCP_PROTOCOL_HTTP),
    )
    .await;
    assert_eq!(read_resp.status(), 200);
    let read_body: Value = read_resp.json().await.unwrap();
    let contents = read_body["result"]["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 1);
    assert_eq!(contents[0]["uri"], "avatar://capabilities");
    assert_eq!(contents[0]["mimeType"], "application/json");
    let text = contents[0]["text"].as_str().unwrap();
    assert_eq!(text, CAPABILITIES_FIXTURE);
    let resource_caps: Value = serde_json::from_str(text).unwrap();
    assert_eq!(resource_caps, caps);

    // Single-source checks: tool schema enums equal capabilities enums.
    let tools = catalog::tool_definitions();
    let tool = |name: &str| {
        tools
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == name)
            .unwrap()
            .clone()
    };
    assert_eq!(
        tool("express_emotion")["inputSchema"]["properties"]["emotion"]["enum"],
        caps["expressions"]["emotions"]
    );
    assert_eq!(
        tool("play_gesture")["inputSchema"]["properties"]["gesture"]["enum"],
        caps["gestures"]["clips"]
    );
    assert_eq!(
        tool("look_at")["inputSchema"]["properties"]["target"]["enum"],
        caps["look_at"]["targets"]
    );
    assert_eq!(
        tool("idle")["inputSchema"]["properties"]["mood_posture"]["enum"],
        caps["idle"]["mood_postures"]
    );
    assert_eq!(caps["protocol"]["stdio"], catalog::MCP_PROTOCOL_STDIO);
    assert_eq!(
        caps["protocol"]["http_streamable"],
        catalog::MCP_PROTOCOL_HTTP
    );
}

#[tokio::test]
async fn ac1_unknown_resource_and_unknown_tool_fail_cleanly() {
    let host = AvatarHost::with_clock(Arc::new(FakeClock::new(TEST_CLOCK)));
    let (client, base) = spawn_http(host.clone()).await;

    let bad_resource = http_rpc(
        &client,
        &base,
        "resources/read",
        Some(json!({"uri": "avatar://nope"})),
        5,
        Some(catalog::MCP_PROTOCOL_HTTP),
    )
    .await;
    assert_eq!(bad_resource.status(), 200);
    let bad_resource: Value = bad_resource.json().await.unwrap();
    assert!(bad_resource.get("result").is_none() || bad_resource["result"].is_null());
    assert!(
        bad_resource["error"].is_object(),
        "expected JSON-RPC error: {bad_resource}"
    );

    let bad_tool = http_rpc(
        &client,
        &base,
        "tools/call",
        Some(json!({"name": "not_a_tool", "arguments": {}})),
        6,
        Some(catalog::MCP_PROTOCOL_HTTP),
    )
    .await;
    assert_eq!(bad_tool.status(), 200);
    let bad_tool: Value = bad_tool.json().await.unwrap();
    assert_eq!(bad_tool["result"]["isError"], true);
    let parsed = parse_tool_content(&bad_tool["result"]);
    assert_eq!(parsed["ok"], false);
    assert_eq!(parsed["error"]["code"], "unknown_tool");
    assert_eq!(parsed["error"]["allowed"], json!(catalog::TOOL_NAMES));

    // Unknown tool must not emit any bus command.
    assert_eq!(host.bus().head_seq(), 0);

    // Malformed JSON-RPC body must yield an error response, never a 500.
    let malformed = client
        .post(format!("{base}/mcp"))
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .header("mcp-protocol-version", catalog::MCP_PROTOCOL_HTTP)
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert!(
        malformed.status().is_client_error() || malformed.status().is_success(),
        "unexpected status {}",
        malformed.status()
    );
    assert_ne!(malformed.status().as_u16(), 500);
}

#[tokio::test]
async fn ac1_stdio_and_http_catalog_parity() {
    let http_host = AvatarHost::with_clock(Arc::new(FakeClock::new(TEST_CLOCK)));
    let (client, base) = spawn_http(http_host).await;

    // Streamable HTTP: 2025-03-26 negotiated; 2024-11-05 rejected.
    let (status, init) = http_initialize(&client, &base, catalog::MCP_PROTOCOL_HTTP).await;
    assert_eq!(status, 200);
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(init["result"]["serverInfo"]["name"], "rusty-ai-avatar");
    assert!(init["result"]["capabilities"]["tools"].is_object());
    assert!(init["result"]["capabilities"]["resources"].is_object());

    let (status_old, init_old) = http_initialize(&client, &base, "2024-11-05").await;
    assert_eq!(status_old, 200);
    assert!(
        init_old["error"].is_object(),
        "HTTP must reject MCP 2024-11-05: {init_old}"
    );

    let http_tools_resp = http_rpc(
        &client,
        &base,
        "tools/list",
        None,
        7,
        Some(catalog::MCP_PROTOCOL_HTTP),
    )
    .await;
    let http_tools: Value = http_tools_resp.json().await.unwrap();
    let http_res_resp = http_rpc(
        &client,
        &base,
        "resources/read",
        Some(json!({"uri": "avatar://capabilities"})),
        8,
        Some(catalog::MCP_PROTOCOL_HTTP),
    )
    .await;
    let http_resource: Value = http_res_resp.json().await.unwrap();

    // stdio: 2024-11-05 fallback / negotiated version.
    let stdio_host = AvatarHost::with_clock(Arc::new(FakeClock::new(TEST_CLOCK)));
    let mut stdio = StdioMcpClient::spawn(stdio_host);
    let stdio_init = stdio.initialize(catalog::MCP_PROTOCOL_STDIO).await;
    assert_eq!(stdio_init["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(
        stdio_init["result"]["serverInfo"]["name"],
        "rusty-ai-avatar"
    );

    let stdio_tools = stdio.request("tools/list", json!({})).await;
    let stdio_resource = stdio
        .request("resources/read", json!({"uri": "avatar://capabilities"}))
        .await;
    assert_eq!(stdio_tools["result"], http_tools["result"]);
    assert_eq!(stdio_resource["result"], http_resource["result"]);

    // Unknown tool / resource behave identically on stdio.
    let stdio_bad_tool = stdio
        .request("tools/call", json!({"name": "not_a_tool", "arguments": {}}))
        .await;
    assert_eq!(stdio_bad_tool["result"]["isError"], true);
    assert_eq!(
        parse_tool_content(&stdio_bad_tool["result"])["error"]["code"],
        "unknown_tool"
    );
    let stdio_bad_resource = stdio
        .request("resources/read", json!({"uri": "avatar://nope"}))
        .await;
    assert!(stdio_bad_resource["error"].is_object());
    stdio.shutdown();
}

#[tokio::test]
async fn ac2_invalid_arguments_over_mcp_are_tool_errors_not_protocol_errors() {
    let host = AvatarHost::with_clock(Arc::new(FakeClock::new(TEST_CLOCK)));
    let (client, base) = spawn_http(host.clone()).await;

    // Invalid gesture -> CallToolResult with isError=true and unsupported_gesture.
    let bad_gesture = http_rpc(
        &client,
        &base,
        "tools/call",
        Some(json!({"name": "play_gesture", "arguments": {"gesture": "backflip"}})),
        10,
        Some(catalog::MCP_PROTOCOL_HTTP),
    )
    .await;
    assert_eq!(bad_gesture.status(), 200);
    let body: Value = bad_gesture.json().await.unwrap();
    assert_eq!(body["result"]["isError"], true);
    assert_eq!(
        parse_tool_content(&body["result"])["error"]["code"],
        "unsupported_gesture"
    );
    assert_eq!(host.bus().head_seq(), 0);

    // Non-object arguments must also be a tool result, not a protocol error.
    for args in [json!([]), json!("x")] {
        let resp = http_rpc(
            &client,
            &base,
            "tools/call",
            Some(json!({"name": "idle", "arguments": args})),
            11,
            Some(catalog::MCP_PROTOCOL_HTTP),
        )
        .await;
        assert_eq!(resp.status(), 200);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["result"]["isError"], true, "body={body}");
        assert_eq!(
            parse_tool_content(&body["result"])["error"]["code"],
            "invalid_params"
        );
    }
    assert_eq!(host.bus().head_seq(), 0);

    // Genuinely unknown methods stay JSON-RPC protocol errors.
    let unknown_method = http_rpc(
        &client,
        &base,
        "notifications/bogus",
        None,
        12,
        Some(catalog::MCP_PROTOCOL_HTTP),
    )
    .await;
    let unknown_method: Value = unknown_method.json().await.unwrap();
    assert!(unknown_method["error"].is_object(), "{unknown_method}");

    // Same non-object arguments behavior over stdio.
    let stdio_host = AvatarHost::with_clock(Arc::new(FakeClock::new(TEST_CLOCK)));
    let mut stdio = StdioMcpClient::spawn(stdio_host.clone());
    let init = stdio.initialize(catalog::MCP_PROTOCOL_STDIO).await;
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
    let bad_args = stdio
        .request("tools/call", json!({"name": "idle", "arguments": []}))
        .await;
    assert_eq!(bad_args["result"]["isError"], true, "{bad_args}");
    assert_eq!(
        parse_tool_content(&bad_args["result"])["error"]["code"],
        "invalid_params"
    );
    assert_eq!(stdio_host.bus().head_seq(), 0);
    stdio.shutdown();
}
