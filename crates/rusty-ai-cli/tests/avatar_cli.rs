use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn spawn_mcp_avatar() -> Child {
    Command::new(env!("CARGO_BIN_EXE_rusty-ai"))
        .arg("mcp-avatar")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rusty-ai mcp-avatar")
}

fn send(child: &mut Child, message: &Value) {
    let stdin = child.stdin.as_mut().expect("stdin");
    writeln!(stdin, "{}", serde_json::to_string(message).unwrap()).unwrap();
    stdin.flush().unwrap();
}

fn recv_line(rx: &mpsc::Receiver<String>) -> String {
    rx.recv_timeout(Duration::from_secs(5))
        .expect("timed out waiting for mcp-avatar stdout line")
}

#[test]
fn mcp_avatar_stdio_serves_catalog_and_tool_calls() {
    let mut child = spawn_mcp_avatar();
    let stdout = child.stdout.take().expect("stdout");
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            match line {
                Ok(line) => {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    // Initialize over stdio uses MCP 2024-11-05 for parity with mcp-memory.
    send(
        &mut child,
        &json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "cli-test", "version": "0.1.0"}
            }
        }),
    );
    let init: Value = serde_json::from_str(&recv_line(&rx)).unwrap();
    assert_eq!(init["id"], 1);
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(init["result"]["serverInfo"]["name"], "rusty-ai-avatar");

    // Notification produces no response line.
    send(
        &mut child,
        &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    );
    send(
        &mut child,
        &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    );
    let tools: Value = serde_json::from_str(&recv_line(&rx)).unwrap();
    assert_eq!(
        tools["id"], 2,
        "notification must not emit a JSON-RPC response"
    );
    let defs = tools["result"]["tools"].as_array().expect("tools");
    let names: Vec<&str> = defs.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(
        names,
        vec![
            "express_emotion",
            "play_gesture",
            "look_at",
            "speak",
            "idle"
        ]
    );

    // Valid tool call round-trips.
    send(
        &mut child,
        &json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "idle", "arguments": {"mood_posture": "curious"}}
        }),
    );
    let call: Value = serde_json::from_str(&recv_line(&rx)).unwrap();
    assert_eq!(call["id"], 3);
    assert_eq!(call["result"]["isError"], false);
    let parsed: Value =
        serde_json::from_str(call["result"]["content"][0]["text"].as_str().expect("text")).unwrap();
    assert_eq!(parsed["accepted"], true);
    assert_eq!(parsed["scheduled"]["mood_posture"], "curious");

    // Invalid gesture is a CallToolResult error, not a crash/protocol error.
    send(
        &mut child,
        &json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "play_gesture", "arguments": {"gesture": "backflip"}}
        }),
    );
    let bad: Value = serde_json::from_str(&recv_line(&rx)).unwrap();
    assert_eq!(bad["id"], 4);
    assert_eq!(bad["result"]["isError"], true);
    let bad_parsed: Value =
        serde_json::from_str(bad["result"]["content"][0]["text"].as_str().expect("text")).unwrap();
    assert_eq!(bad_parsed["error"]["code"], "unsupported_gesture");

    // Capabilities resource over stdio matches the catalog.
    send(
        &mut child,
        &json!({
            "jsonrpc": "2.0", "id": 5, "method": "resources/read",
            "params": {"uri": "avatar://capabilities"}
        }),
    );
    let res: Value = serde_json::from_str(&recv_line(&rx)).unwrap();
    let text = res["result"]["contents"][0]["text"].as_str().unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(text).unwrap(),
        rusty_ai_avatar::catalog::capabilities()
    );

    // Closing stdin ends the server cleanly (it must not hang).
    drop(child.stdin.take());
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait().expect("try_wait") {
            Some(status) => {
                assert!(status.success(), "mcp-avatar exited with {status}");
                break;
            }
            None if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            None => {
                let _ = child.kill();
                panic!("mcp-avatar did not exit after stdin closed");
            }
        }
    }
}
