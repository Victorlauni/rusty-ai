mod common;

use common::*;
use rusty_ai_avatar::admission::FakeClock;
use rusty_ai_avatar::{bus, AvatarHost};
use serde_json::{json, Value};
use std::sync::Arc;

async fn setup() -> (Arc<FakeClock>, Arc<AvatarHost>, reqwest::Client, String) {
    let clock = Arc::new(FakeClock::new(TEST_CLOCK));
    let host = AvatarHost::with_clock(clock.clone());
    let addr = spawn_router(avatar_router_for(host.clone())).await;
    let client = http_client();
    let base = format!("http://{addr}");
    (clock, host, client, base)
}

#[tokio::test]
async fn ac3_sse_envelope_is_versioned_and_ordered() {
    let (_clock, host, client, base) = setup().await;

    let resp = connect_sse(&client, &base, None).await;
    assert_eq!(
        resp.headers().get("content-type").unwrap(),
        "text/event-stream"
    );
    assert_eq!(resp.headers().get("cache-control").unwrap(), "no-cache");
    let mut reader = sse_reader(resp);
    wait_subscriber_count(&host, 1).await;

    let snapshot = reader.next_frame_timeout().await;
    assert_eq!(snapshot.event, "avatar_snapshot");
    assert!(snapshot.raw_id.is_none(), "snapshot must not carry id:");
    assert!(snapshot.data["seq"].is_null());
    assert!(snapshot.data["call_id"].is_null());
    assert_eq!(snapshot.data["v"], 1);
    assert_eq!(snapshot.data["payload"]["last_seq"], 0);
    assert_eq!(snapshot.data["payload"]["gap"], false);
    assert_eq!(snapshot.data["payload"]["subscribers"], 1);
    assert_eq!(
        snapshot.data["payload"]["desired"]["emotion"]["emotion"],
        "neutral"
    );

    let look = host.call_tool("look_at", &json!({"target": "left"}));
    assert_eq!(look.result["accepted"], true);
    let look_call_id = look.result["call_id"].as_str().unwrap().to_string();
    let frame1 = reader.next_frame_timeout().await;
    assert_eq!(frame1.event, "avatar_command");
    assert_eq!(frame1.raw_id.as_deref(), Some("1"));
    assert_eq!(frame1.id, Some(1));
    assert_eq!(frame1.data["v"], 1);
    assert_eq!(frame1.data["seq"], 1);
    assert_eq!(frame1.data["ts_ms"], TEST_CLOCK);
    assert_eq!(frame1.data["type"], "avatar_command");
    assert_eq!(frame1.data["call_id"], look_call_id);
    assert_eq!(frame1.data["payload"]["kind"], "motion.look_at");
    assert_eq!(frame1.data["payload"]["target"], "left");
    assert_eq!(frame1.data["payload"]["duration_ms"], 2000);
    assert_eq!(frame1.data["payload"]["effective_priority"], 20);
    assert_eq!(frame1.data["payload"]["expires_at_ms"], TEST_CLOCK + 2000);

    // Rejected calls never emit a command; the next valid call gets the next contiguous seq.
    let bad = host.call_tool("play_gesture", &json!({"gesture": "backflip"}));
    assert!(bad.is_error);
    let idle = host.call_tool("idle", &json!({"mood_posture": "curious"}));
    assert_eq!(idle.result["accepted"], true);
    let frame2 = reader.next_frame_timeout().await;
    assert_eq!(frame2.id, Some(2));
    assert_eq!(frame2.data["seq"], 2);
    assert_eq!(frame2.data["payload"]["kind"], "motion.idle");
    assert_eq!(frame2.data["payload"]["mood_posture"], "curious");
    assert_eq!(frame2.data["call_id"], idle.result["call_id"]);

    // Disconnect drops the subscriber guard promptly.
    drop(reader);
    wait_subscriber_count(&host, 0).await;
}

#[tokio::test]
async fn ac3_snapshot_replay_and_ack_roundtrip() {
    let (_clock, host, client, base) = setup().await;

    // Three stored events: seq 1 look_at, seq 2 express_emotion, seq 3 play_gesture.
    let look = host.call_tool("look_at", &json!({"target": "left"}));
    assert_eq!(look.result["accepted"], true);
    let emotion = host.call_tool("express_emotion", &json!({"emotion": "happy"}));
    assert_eq!(emotion.result["accepted"], true);
    let gesture = host.call_tool("play_gesture", &json!({"gesture": "wave"}));
    assert_eq!(gesture.result["accepted"], true);
    assert_eq!(host.bus().head_seq(), 3);

    // Fresh connect: snapshot only, with desired state and active cooldowns.
    let resp = connect_sse(&client, &base, None).await;
    let mut fresh = sse_reader(resp);
    wait_subscriber_count(&host, 1).await;
    let snap = fresh.next_frame_timeout().await;
    assert_eq!(snap.event, "avatar_snapshot");
    assert!(snap.raw_id.is_none());
    assert_eq!(snap.data["payload"]["last_seq"], 3);
    assert_eq!(snap.data["payload"]["gap"], false);
    let desired = &snap.data["payload"]["desired"];
    assert_eq!(desired["emotion"]["emotion"], "happy");
    assert_eq!(desired["emotion"]["intensity"], 0.7);
    assert_eq!(desired["emotion"]["hold_sec"], 3.0);
    assert_eq!(desired["look_at"]["target"], "left");
    assert_eq!(desired["look_at"]["duration_sec"], 2.0);
    assert_eq!(
        snap.data["payload"]["cooldowns"]["emotions"]["happy"],
        TEST_CLOCK + 800
    );
    assert_eq!(
        snap.data["payload"]["cooldowns"]["gestures"]["wave"],
        TEST_CLOCK + 4000
    );
    drop(fresh);
    wait_subscriber_count(&host, 0).await;

    // Reconnect with Last-Event-ID: 1 -> replay seq 2,3 then snapshot, then live seq 4.
    let resp = connect_sse(&client, &base, Some("1")).await;
    let mut replay = sse_reader(resp);
    wait_subscriber_count(&host, 1).await;
    let r2 = replay.next_frame_timeout().await;
    let r3 = replay.next_frame_timeout().await;
    assert_eq!(
        (r2.event.as_str(), r2.id, r2.data["seq"].as_u64()),
        ("avatar_command", Some(2), Some(2))
    );
    assert_eq!(r2.data["payload"]["kind"], "motion.express");
    assert_eq!(r2.data["payload"]["emotion"], "happy");
    assert_eq!(
        (r3.event.as_str(), r3.id, r3.data["seq"].as_u64()),
        ("avatar_command", Some(3), Some(3))
    );
    assert_eq!(r3.data["payload"]["kind"], "motion.gesture");
    assert_eq!(r3.data["call_id"], gesture.result["call_id"]);

    let r_snap = replay.next_frame_timeout().await;
    assert_eq!(r_snap.event, "avatar_snapshot");
    assert!(r_snap.raw_id.is_none());
    assert_eq!(r_snap.data["payload"]["last_seq"], 3);
    assert_eq!(r_snap.data["payload"]["gap"], false);

    let live = host.call_tool("look_at", &json!({"target": "right"}));
    assert_eq!(live.result["accepted"], true);
    assert_eq!(live.result["delivered"]["bus_seq"], 4);
    let r4 = replay.next_frame_timeout().await;
    assert_eq!(
        (r4.event.as_str(), r4.id, r4.data["seq"].as_u64()),
        ("avatar_command", Some(4), Some(4))
    );
    assert_eq!(r4.data["payload"]["target"], "right");

    // Ack roundtrip for seq 2: monotonic guard prevents older seqs from overwriting.
    let call2 = emotion.result["call_id"].as_str().unwrap();
    let ack_resp = send_ack(&client, &base, &valid_ack(2, call2)).await;
    assert_eq!(ack_resp.status(), 204);
    assert_eq!(host.ack_for_call(call2).unwrap()["seq"], 2);
    assert_eq!(host.last_ack().unwrap()["seq"], 2);

    let mut stale_ack = valid_ack(1, call2);
    stale_ack["status"] = json!("suppressed");
    stale_ack["reason"] = json!("lower_priority");
    let stale_resp = send_ack(&client, &base, &stale_ack).await;
    assert_eq!(stale_resp.status(), 204);
    assert_eq!(
        host.ack_for_call(call2).unwrap()["seq"],
        2,
        "older ack must not overwrite per-call state"
    );
    assert_eq!(host.last_ack().unwrap()["seq"], 2);
    drop(replay);
    wait_subscriber_count(&host, 0).await;

    // Push the bus past the 64-event ring: generate 70 more look_at events (rate-limit safe by
    // advancing the fake clock 50 ms per call; refill = 1 token).
    for _ in 0..70 {
        _clock.advance(50);
        let out = host.call_tool("look_at", &json!({"target": "camera"}));
        assert_eq!(out.result["accepted"], true, "{}", out.result);
    }
    let head = host.bus().head_seq();
    assert_eq!(head, 74);
    assert_eq!(host.bus().ring_len(), 64);

    // Reconnect from 0: 64 replay frames (seq 11..74) then snapshot with gap: true.
    let resp = connect_sse(&client, &base, Some("0")).await;
    let mut stale = sse_reader(resp);
    wait_subscriber_count(&host, 1).await;
    let mut replay_seqs = Vec::new();
    for _ in 0..64 {
        let frame = stale.next_frame_timeout().await;
        assert_eq!(frame.event, "avatar_command");
        assert_eq!(frame.id, frame.data["seq"].as_u64());
        replay_seqs.push(frame.id.unwrap());
    }
    assert_eq!(replay_seqs.first(), Some(&11));
    assert_eq!(replay_seqs.last(), Some(&74));
    let gap_snap = stale.next_frame_timeout().await;
    assert_eq!(gap_snap.event, "avatar_snapshot");
    assert!(gap_snap.raw_id.is_none());
    assert_eq!(gap_snap.data["payload"]["last_seq"], 74);
    assert_eq!(gap_snap.data["payload"]["gap"], true);
    drop(stale);
    wait_subscriber_count(&host, 0).await;

    // Last-Event-ID ahead of the server (fresh/restarted bus): snapshot-only gap.
    let resp = connect_sse(&client, &base, Some("99999")).await;
    let mut ahead = sse_reader(resp);
    let ahead_snap = ahead.next_frame_timeout().await;
    assert_eq!(ahead_snap.event, "avatar_snapshot");
    assert!(ahead_snap.raw_id.is_none());
    assert_eq!(ahead_snap.data["payload"]["last_seq"], 74);
    assert_eq!(ahead_snap.data["payload"]["gap"], true);
    drop(ahead);
    wait_subscriber_count(&host, 0).await;
}

#[tokio::test]
async fn ac3_pings_and_snapshots_do_not_advance_seq_or_evict_ring() {
    let (_clock, host, _client, _base) = setup().await;
    let bus = host.bus();

    for i in 1..=64u64 {
        bus.emit(
            "avatar_command",
            Some(format!("call-{i}")),
            json!({"kind": "motion.look_at", "target": "camera"}),
            TEST_CLOCK + i,
        );
    }
    assert_eq!(bus.head_seq(), 64);
    assert_eq!(bus.ring_len(), 64);

    // Ping/snapshot frames never carry an id and never advance seq/ring.
    for i in 0..5 {
        let frame = bus::ping_frame(TEST_CLOCK + 100 + i);
        assert!(frame.starts_with("event: avatar_ping\n"));
        assert!(
            !frame.contains("\nid:"),
            "ping must not include id: {frame}"
        );
        let envelope = bus::ping_envelope(TEST_CLOCK + 100 + i);
        assert!(envelope["seq"].is_null());
        assert!(envelope["call_id"].is_null());
    }
    for _ in 0..10 {
        let envelope = host.snapshot_envelope(64, false);
        assert!(envelope["seq"].is_null());
        assert_eq!(envelope["type"], "avatar_snapshot");
        let frame = host.snapshot_frame(64, false);
        assert!(!frame.contains("\nid:"));
    }
    assert_eq!(bus.head_seq(), 64);
    assert_eq!(bus.ring_len(), 64);

    let plan = bus.replay_plan(Some(0));
    assert!(!plan.gap);
    assert_eq!(plan.replay.len(), 64);
    assert_eq!(plan.replay.first().unwrap().seq, 1);
    assert_eq!(plan.replay.last().unwrap().seq, 64);

    // One more stored event evicts seq 1; stale readers now see gap = true.
    let ev = bus.emit(
        "avatar_command",
        Some("call-65".into()),
        json!({}),
        TEST_CLOCK + 200,
    );
    assert_eq!(ev.seq, 65);
    assert_eq!(bus.ring_len(), 64);
    let stale = bus.replay_plan(Some(0));
    assert!(stale.gap);
    assert_eq!(stale.replay.first().unwrap().seq, 2);
    let prev = bus.replay_plan(Some(1));
    assert!(!prev.gap);
    assert_eq!(prev.replay.first().unwrap().seq, 2);
}

#[tokio::test]
async fn ac3_rejects_bad_ack_and_bad_last_event_id() {
    let (_clock, host, client, base) = setup().await;

    // Invalid Last-Event-ID values return 400 JSON, never a stream.
    for bad in ["abc", "-1", "", "1.5", "999999999999999999999999999999"] {
        let resp = client
            .get(format!("{base}/api/avatar/events"))
            .header("last-event-id", bad)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 400, "Last-Event-ID {bad:?}");
        assert_eq!(
            resp.headers().get("content-type").unwrap(),
            "application/json"
        );
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["code"], "invalid_last_event_id");
    }

    // Malformed JSON ack.
    let malformed = send_ack_bytes(&client, &base, b"{bad".to_vec()).await;
    assert_eq!(malformed.status(), 400);
    let body: Value = malformed.json().await.unwrap();
    assert_eq!(body["code"], "invalid_ack");

    // Non-object and unknown-field acks.
    for body in [
        json!([]),
        json!({"v": 1, "type": "avatar_ack", "seq": 1, "call_id": "c1", "status": "applied", "reason": null, "applied_at_ms": 1, "extra": true}),
        json!({"v": 1, "type": "avatar_ack", "seq": 0, "call_id": "c1", "status": "applied", "reason": null, "applied_at_ms": 1}),
        json!({"v": 1, "type": "avatar_ack", "seq": 1, "call_id": "c1", "status": "bogus", "reason": null, "applied_at_ms": 1}),
        json!({"v": 1, "type": "avatar_ack", "seq": 1, "call_id": "c1", "status": "applied", "reason": "because", "applied_at_ms": 1}),
        json!({"v": 1, "type": "avatar_ack", "seq": 1, "call_id": "c1", "status": "applied", "reason": null, "applied_at_ms": 1, "audio": "loud"}),
        json!({"v": 1, "type": "avatar_ack", "seq": 1, "call_id": "c1", "status": "applied", "reason": null, "applied_at_ms": 1, "render": {"mode": "canvas-2d-mockup", "fps": 60}}),
        json!({"v": 1, "type": "avatar_ack", "seq": 1, "call_id": "c1", "status": "applied", "reason": null, "applied_at_ms": 1, "render": {"mode": "vrm", "fps": 999}}),
    ] {
        let resp = send_ack(&client, &base, &body).await;
        assert_eq!(resp.status(), 400, "body: {body}");
        let err: Value = resp.json().await.unwrap();
        assert_eq!(err["code"], "invalid_ack");
    }
    assert!(
        host.last_ack().is_none(),
        "rejected acks must not mutate state"
    );

    // Oversized ack body (> 4096 bytes) -> 413.
    let oversized = vec![b' '; 4097];
    let resp = send_ack_bytes(&client, &base, oversized).await;
    assert_eq!(resp.status(), 413);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["code"], "body_too_large");
    assert!(host.last_ack().is_none());

    // A valid ack after failures is accepted.
    let ok = send_ack(&client, &base, &valid_ack(9, "call-abc")).await;
    assert_eq!(ok.status(), 204);
    assert_eq!(host.last_ack().unwrap()["seq"], 9);
}

#[tokio::test]
async fn ac3_sse_lag_recovers_with_gap_snapshot() {
    let (_clock, host, client, base) = setup().await;
    let resp = connect_sse(&client, &base, None).await;
    let mut reader = sse_reader(resp);
    wait_subscriber_count(&host, 1).await;
    let snap = reader.next_frame_timeout().await;
    assert_eq!(snap.event, "avatar_snapshot");
    assert_eq!(snap.data["payload"]["gap"], false);

    // Overflow both the per-subscriber channel (128) and broadcast buffer (256) while the
    // client is not reading; the task must recover by emitting a gap snapshot.
    for i in 1..=500u64 {
        host.bus().emit(
            "avatar_command",
            Some(format!("lag-{i}")),
            json!({"kind": "motion.look_at", "target": "camera"}),
            TEST_CLOCK + i,
        );
    }
    let mut frames = 0usize;
    let gap_snapshot = loop {
        let frame = reader.next_frame_timeout().await;
        frames += 1;
        if frame.event == "avatar_snapshot" && frame.data["payload"]["gap"] == true {
            break frame;
        }
        assert_eq!(
            frame.event, "avatar_command",
            "unexpected frame: {}",
            frame.raw
        );
        assert!(frames < 600, "gap snapshot did not arrive");
    };
    let _ = frames;
    assert_eq!(gap_snapshot.data["payload"]["last_seq"], 500);
    assert!(gap_snapshot.raw_id.is_none());
    assert_eq!(host.bus().subscriber_count(), 1);

    drop(reader);
    wait_subscriber_count(&host, 0).await;
}
