mod common;

use common::TEST_CLOCK;
use rusty_ai_avatar::admission::FakeClock;
use rusty_ai_avatar::{AvatarHost, ToolCallOutcome};
use serde_json::{json, Value};
use std::sync::Arc;

fn host_at(clock_ms: u64) -> (Arc<FakeClock>, Arc<AvatarHost>) {
    let clock = Arc::new(FakeClock::new(clock_ms));
    let host = AvatarHost::with_clock(clock.clone());
    (clock, host)
}

fn call(host: &AvatarHost, tool: &str, args: Value) -> ToolCallOutcome {
    host.call_tool(tool, &args)
}

fn assert_error(outcome: &ToolCallOutcome, code: &str) {
    assert!(
        outcome.is_error,
        "expected tool error {code}, got {}",
        outcome.result
    );
    assert_eq!(outcome.result["ok"], false);
    assert_eq!(outcome.result["error"]["code"], code, "{}", outcome.result);
    assert!(outcome.result["call_id"].as_str().is_some());
    assert!(outcome.result["tool"].as_str().is_some());
}

fn synthetic_generic_secret_value() -> String {
    ["Zx9", "Qw8", "Er7", "Ty6", "Ui5", "Op4", "As3", "Df2"].concat()
}

fn synthetic_sk_suffix(n: usize) -> String {
    "a".repeat(n)
}

#[test]
fn ac2_valid_calls_are_accepted_and_normalized() {
    let (_clock, host) = host_at(TEST_CLOCK);

    let emotion = call(&host, "express_emotion", json!({"emotion": "happy"}));
    assert!(!emotion.is_error);
    assert_eq!(emotion.result["ok"], true);
    assert_eq!(emotion.result["accepted"], true);
    assert_eq!(emotion.result["tool"], "express_emotion");
    let scheduled = &emotion.result["scheduled"];
    assert_eq!(scheduled["emotion"], "happy");
    assert_eq!(scheduled["intensity"], 0.7);
    assert_eq!(scheduled["hold_sec"], 3.0);
    assert_eq!(scheduled["priority"], 30);
    assert_eq!(scheduled["cooldown_ms"], 800);
    assert_eq!(emotion.result["cooldown"]["until_ms"], TEST_CLOCK + 800);
    assert_eq!(emotion.result["cooldown"]["remaining_ms"], 0);
    assert_eq!(emotion.result["delivered"]["bus_seq"], 1);
    assert_eq!(emotion.result["delivered"]["bus_seqs"], json!([1]));
    assert_eq!(emotion.result["delivered"]["subscribers"], 0);

    let gesture = call(&host, "play_gesture", json!({"gesture": "wave"}));
    assert!(!gesture.is_error);
    assert_eq!(gesture.result["accepted"], true);
    assert_eq!(gesture.result["scheduled"]["priority"], 50);
    assert_eq!(gesture.result["scheduled"]["variant_count"], 2);
    assert_eq!(gesture.result["scheduled"]["cooldown_ms"], 4000);
    assert_eq!(gesture.result["delivered"]["bus_seq"], 2);

    let look = call(&host, "look_at", json!({"target": "left"}));
    assert!(!look.is_error);
    assert_eq!(look.result["scheduled"]["target"], "left");
    assert_eq!(look.result["scheduled"]["duration_sec"], 2.0);
    assert_eq!(look.result["scheduled"]["priority"], 20);
    assert_eq!(look.result["delivered"]["bus_seq"], 3);

    let speak = call(
        &host,
        "speak",
        json!({"utterance_id": "utt-1", "text": "Hello Victor, I am online."}),
    );
    assert!(!speak.is_error, "{}", speak.result);
    assert_eq!(speak.result["accepted"], true);
    assert_eq!(speak.result["scheduled"]["utterance_id"], "utt-1");
    assert_eq!(speak.result["scheduled"]["text_bytes"], 26);
    assert_eq!(speak.result["scheduled"]["interrupt"], false);
    assert_eq!(speak.result["scheduled"]["priority"], 40);
    assert!(speak.result["scheduled"]["viseme_count"].as_u64().unwrap() > 0);
    let estimated = speak.result["scheduled"]["estimated_ms"].as_u64().unwrap();
    assert!((420..=8000).contains(&estimated));
    assert_eq!(
        speak.result["audio"],
        json!({"requires_user_gesture": true, "mode": "unknown"})
    );
    assert_eq!(speak.result["delivered"]["bus_seq"], 4);

    let idle = call(&host, "idle", json!({"mood_posture": "curious"}));
    assert!(!idle.is_error);
    assert_eq!(idle.result["scheduled"]["mood_posture"], "curious");
    assert_eq!(idle.result["scheduled"]["priority"], 10);
    assert_eq!(idle.result["delivered"]["bus_seq"], 5);

    // Every call gets a UUID v4-style call_id.
    for outcome in [emotion, gesture, look, speak, idle] {
        let id = outcome.result["call_id"].as_str().unwrap();
        assert_eq!(id.len(), 36, "call_id should be a UUID: {id}");
        assert_eq!(id.matches('-').count(), 4);
    }

    // Snapshot reflects non-transient desired state only.
    let snapshot = host.snapshot_envelope(5, false);
    assert!(snapshot["seq"].is_null());
    assert!(snapshot["call_id"].is_null());
    assert_eq!(snapshot["payload"]["last_seq"], 5);
    assert_eq!(snapshot["payload"]["gap"], false);
    assert_eq!(
        snapshot["payload"]["desired"]["idle"]["mood_posture"],
        "curious"
    );
    assert_eq!(
        snapshot["payload"]["desired"]["emotion"]["emotion"],
        "neutral"
    );
    assert_eq!(
        snapshot["payload"]["desired"]["look_at"]["target"],
        "camera"
    );
    assert!(snapshot["payload"]["desired"].get("gesture").is_none());
    assert!(snapshot["payload"]["desired"].get("speak").is_none());
}

#[test]
fn ac2_invalid_gesture_returns_call_tool_result_error() {
    let (_clock, host) = host_at(TEST_CLOCK);
    let outcome = call(
        &host,
        "play_gesture",
        json!({"gesture": "backflip", "priority": 50}),
    );
    assert_error(&outcome, "unsupported_gesture");
    assert_eq!(outcome.result["error"]["field"], "gesture");
    assert_eq!(
        outcome.result["error"]["allowed"],
        json!(rusty_ai_avatar::catalog::GESTURES)
    );
    assert_eq!(
        host.bus().head_seq(),
        0,
        "rejected call must not emit a command"
    );

    // The same result shape appears over MCP: isError true with JSON content.
    let status_ok = !outcome.is_error;
    assert!(!status_ok);
}

#[test]
fn ac2_invalid_bounds_and_fields_rejected() {
    let (_clock, host) = host_at(TEST_CLOCK);

    // Unknown enum values.
    assert_error(
        &call(&host, "express_emotion", json!({"emotion": "ecstatic"})),
        "unsupported_emotion",
    );
    assert_error(
        &call(&host, "play_gesture", json!({"gesture": "backflip"})),
        "unsupported_gesture",
    );
    assert_error(
        &call(&host, "look_at", json!({"target": "ceiling"})),
        "unsupported_look_target",
    );
    assert_error(
        &call(&host, "idle", json!({"mood_posture": "furious"})),
        "unsupported_mood_posture",
    );
    assert_error(
        &call(
            &host,
            "speak",
            json!({"utterance_id": "u1", "text": "hi", "emotion_hint": "smug"}),
        ),
        "unsupported_emotion",
    );

    // Bounds.
    assert_error(
        &call(
            &host,
            "express_emotion",
            json!({"emotion": "happy", "intensity": 1.5}),
        ),
        "intensity_out_of_range",
    );
    assert_error(
        &call(
            &host,
            "express_emotion",
            json!({"emotion": "happy", "intensity": -0.1}),
        ),
        "intensity_out_of_range",
    );
    assert_error(
        &call(
            &host,
            "express_emotion",
            json!({"emotion": "happy", "hold_sec": 0.1}),
        ),
        "duration_out_of_range",
    );
    assert_error(
        &call(
            &host,
            "express_emotion",
            json!({"emotion": "happy", "hold_sec": 30.1}),
        ),
        "duration_out_of_range",
    );
    assert_error(
        &call(
            &host,
            "look_at",
            json!({"target": "left", "duration_sec": 0.1}),
        ),
        "duration_out_of_range",
    );
    assert_error(
        &call(
            &host,
            "look_at",
            json!({"target": "left", "duration_sec": 31}),
        ),
        "duration_out_of_range",
    );
    for bad_priority in [json!(0), json!(101), json!(-1), json!(50.5)] {
        assert_error(
            &call(
                &host,
                "play_gesture",
                json!({"gesture": "wave", "priority": bad_priority}),
            ),
            "priority_out_of_range",
        );
    }

    // Wrong types and missing fields.
    assert_error(&call(&host, "express_emotion", json!({})), "invalid_params");
    assert_error(
        &call(
            &host,
            "express_emotion",
            json!({"emotion": "happy", "intensity": "0.7"}),
        ),
        "invalid_params",
    );
    assert_error(
        &call(
            &host,
            "play_gesture",
            json!({"gesture": "wave", "priority": "50"}),
        ),
        "invalid_params",
    );
    assert_error(
        &call(
            &host,
            "speak",
            json!({"utterance_id": "u1", "text": "hi", "interrupt": "yes"}),
        ),
        "invalid_params",
    );
    assert_error(
        &call(&host, "speak", json!({"utterance_id": "u1"})),
        "invalid_params",
    );
    assert_error(
        &call(&host, "idle", json!({"mood_posture": 7})),
        "invalid_params",
    );

    // Extra / unknown fields.
    assert_error(
        &call(
            &host,
            "express_emotion",
            json!({"emotion": "happy", "surprise": true}),
        ),
        "invalid_params",
    );
    assert_error(
        &call(
            &host,
            "play_gesture",
            json!({"gesture": "wave", "extra": 1}),
        ),
        "invalid_params",
    );
    assert_error(
        &call(&host, "idle", json!({"mood_posture": "neutral", "x": 1})),
        "invalid_params",
    );

    // Non-object arguments and unknown tool.
    assert_error(&call(&host, "idle", json!([])), "invalid_params");
    assert_error(&call(&host, "idle", json!("neutral")), "invalid_params");
    assert_error(&call(&host, "does_not_exist", json!({})), "unknown_tool");

    // utterance_id and text validation.
    assert_error(
        &call(&host, "speak", json!({"utterance_id": "", "text": "hi"})),
        "invalid_utterance_id",
    );
    assert_error(
        &call(
            &host,
            "speak",
            json!({"utterance_id": "has space", "text": "hi"}),
        ),
        "invalid_utterance_id",
    );
    let long_id = "a".repeat(65);
    assert_error(
        &call(
            &host,
            "speak",
            json!({"utterance_id": long_id, "text": "hi"}),
        ),
        "invalid_utterance_id",
    );
    assert_error(
        &call(&host, "speak", json!({"utterance_id": "u1", "text": "   "})),
        "empty_text",
    );
    assert_error(
        &call(
            &host,
            "speak",
            json!({"utterance_id": "u1", "text": "line\nbreak"}),
        ),
        "invalid_params",
    );

    // Secret scanning runs after type/enum checks: secret-like text with a bad interrupt type
    // reports invalid_params, not secret_detected (spec §5.3 validation order).
    let synthetic = format!("api_key = {}", synthetic_generic_secret_value());
    assert_error(
        &call(
            &host,
            "speak",
            json!({"utterance_id": "u1", "text": synthetic, "interrupt": "yes"}),
        ),
        "invalid_params",
    );

    // Control characters in text produce a tool error, not a panic; nothing emitted.
    assert_eq!(host.bus().head_seq(), 0);
}

#[test]
fn ac2_priority_integral_float_is_accepted() {
    let (_clock, host) = host_at(TEST_CLOCK);
    let out = call(
        &host,
        "play_gesture",
        json!({"gesture": "shrug", "priority": 50.0}),
    );
    assert!(!out.is_error, "{}", out.result);
    assert_eq!(out.result["accepted"], true, "{}", out.result);
    assert_eq!(out.result["scheduled"]["priority"], 50);
}

#[test]
fn ac2_speak_rejects_oversize_and_secret_like_text() {
    let (clock, host) = host_at(TEST_CLOCK);

    // 2000 UTF-8 bytes accepted; 2001 bytes rejected. Let the speech window expire between
    // accepted speaks so only the validation/secret boundary is under test.
    let ok_2000 = call(
        &host,
        "speak",
        json!({"utterance_id": "u-2000", "text": "a".repeat(2000)}),
    );
    assert!(!ok_2000.is_error, "{}", ok_2000.result);
    assert_eq!(ok_2000.result["accepted"], true, "{}", ok_2000.result);
    assert_eq!(ok_2000.result["scheduled"]["text_bytes"], 2000);
    clock.advance(
        ok_2000.result["scheduled"]["estimated_ms"]
            .as_u64()
            .unwrap()
            + 200,
    );

    let too_long = call(
        &host,
        "speak",
        json!({"utterance_id": "u-2001", "text": "a".repeat(2001)}),
    );
    assert_error(&too_long, "text_too_long");
    assert_eq!(too_long.result["error"]["field"], "text");

    // Multibyte boundary: 1000 x 'é' = 2000 bytes accepted; 1001 = 2002 bytes rejected.
    let ok_multibyte = call(
        &host,
        "speak",
        json!({"utterance_id": "u-utf8-ok", "text": "é".repeat(1000)}),
    );
    assert!(!ok_multibyte.is_error, "{}", ok_multibyte.result);
    assert_eq!(
        ok_multibyte.result["accepted"], true,
        "{}",
        ok_multibyte.result
    );
    assert_eq!(ok_multibyte.result["scheduled"]["text_bytes"], 2000);
    clock.advance(
        ok_multibyte.result["scheduled"]["estimated_ms"]
            .as_u64()
            .unwrap()
            + 200,
    );
    let bad_multibyte = call(
        &host,
        "speak",
        json!({"utterance_id": "u-utf8-bad", "text": "é".repeat(1001)}),
    );
    assert_error(&bad_multibyte, "text_too_long");

    // Real core scanner rules (synthetic non-credential fixtures, never real secrets).
    let generic_value = synthetic_generic_secret_value();
    assert_eq!(generic_value.len(), 24);
    let secret_generic = format!("api_key = {generic_value}");
    let rejected = call(
        &host,
        "speak",
        json!({"utterance_id": "u-secret", "text": secret_generic}),
    );
    assert_error(&rejected, "secret_detected");
    let message = rejected.result["error"]["message"].as_str().unwrap();
    assert!(!message.contains(&generic_value));
    assert!(!message.contains("api_key"));

    // 23-char generic value does not trip the 24-char rule.
    let short_value = "Zx9Qw8Er7Ty6Ui5Op4As3Df"; // 23 chars
    assert_eq!(short_value.len(), 23);
    let short_ok = call(
        &host,
        "speak",
        json!({"utterance_id": "u-short-generic", "text": format!("api_key = {short_value}")}),
    );
    assert!(!short_ok.is_error, "{}", short_ok.result);
    assert_eq!(short_ok.result["accepted"], true, "{}", short_ok.result);
    clock.advance(
        short_ok.result["scheduled"]["estimated_ms"]
            .as_u64()
            .unwrap()
            + 200,
    );

    // sk- boundary: 19 suffix chars accepted, 20 rejected.
    let sk_19 = format!("sk-{}", synthetic_sk_suffix(19));
    let sk_19_ok = call(
        &host,
        "speak",
        json!({"utterance_id": "u-sk19", "text": sk_19}),
    );
    assert!(!sk_19_ok.is_error, "{}", sk_19_ok.result);
    assert_eq!(sk_19_ok.result["accepted"], true, "{}", sk_19_ok.result);
    clock.advance(
        sk_19_ok.result["scheduled"]["estimated_ms"]
            .as_u64()
            .unwrap()
            + 200,
    );
    let sk_20 = format!("sk-{}", synthetic_sk_suffix(20));
    let sk_20_bad = call(
        &host,
        "speak",
        json!({"utterance_id": "u-sk20", "text": sk_20}),
    );
    assert_error(&sk_20_bad, "secret_detected");

    // Private-key header fixture.
    let key_header = format!("-----BEGIN {}PRIVATE KEY-----", "");
    let key_bad = call(
        &host,
        "speak",
        json!({"utterance_id": "u-key", "text": key_header}),
    );
    assert_error(&key_bad, "secret_detected");

    // Scanner also checks utterance_id.
    let id_bad = call(
        &host,
        "speak",
        json!({"utterance_id": sk_20, "text": "hello"}),
    );
    assert_error(&id_bad, "secret_detected");
    assert_eq!(id_bad.result["error"]["field"], "utterance_id");

    // Only the four valid speaks emitted bus events; rejected calls emitted none.
    assert_eq!(host.bus().head_seq(), 4);
}

#[test]
fn ac2_cooldown_and_rate_limit_are_deterministic() {
    // --- Cooldowns under an injected clock ---
    let (clock, host) = host_at(1_000_000);
    let first = call(&host, "express_emotion", json!({"emotion": "happy"}));
    assert_eq!(first.result["accepted"], true);
    assert_eq!(host.bus().head_seq(), 1);

    let cooling = call(&host, "express_emotion", json!({"emotion": "happy"}));
    assert!(!cooling.is_error);
    assert_eq!(cooling.result["accepted"], false);
    assert_eq!(cooling.result["reason"], "cooldown_active");
    assert_eq!(cooling.result["retry_after_ms"], 800);
    assert_eq!(cooling.result["cooldown"]["until_ms"], 1_000_800);
    assert_eq!(cooling.result["cooldown"]["remaining_ms"], 800);
    assert_eq!(host.bus().head_seq(), 1);

    clock.advance(300);
    let still_cooling = call(&host, "express_emotion", json!({"emotion": "happy"}));
    assert_eq!(still_cooling.result["reason"], "cooldown_active");
    assert_eq!(still_cooling.result["retry_after_ms"], 500);

    clock.advance(500);
    let again = call(&host, "express_emotion", json!({"emotion": "happy"}));
    assert_eq!(again.result["accepted"], true);
    assert_eq!(host.bus().head_seq(), 2);

    let wave = call(&host, "play_gesture", json!({"gesture": "wave"}));
    assert_eq!(wave.result["accepted"], true);
    let wave_cool = call(&host, "play_gesture", json!({"gesture": "wave"}));
    assert_eq!(wave_cool.result["reason"], "cooldown_active");
    assert_eq!(wave_cool.result["retry_after_ms"], 4000);
    clock.advance(4000);
    let wave_again = call(&host, "play_gesture", json!({"gesture": "wave"}));
    assert_eq!(wave_again.result["accepted"], true);
    assert_eq!(host.bus().head_seq(), 4);

    // look_at has no cooldown.
    assert_eq!(
        call(&host, "look_at", json!({"target": "left"})).result["accepted"],
        true
    );
    assert_eq!(
        call(&host, "look_at", json!({"target": "right"})).result["accepted"],
        true
    );

    // --- Rate limit: 20 calls/sec burst, refill 20/sec ---
    let (rate_clock, rate_host) = host_at(2_000_000);
    for i in 0..20 {
        let out = call(&rate_host, "look_at", json!({"target": "camera"}));
        assert_eq!(out.result["accepted"], true, "call {i}: {}", out.result);
    }
    assert_eq!(rate_host.bus().head_seq(), 20);
    let limited = call(&rate_host, "look_at", json!({"target": "camera"}));
    assert!(!limited.is_error);
    assert_eq!(limited.result["accepted"], false);
    assert_eq!(limited.result["reason"], "rate_limited");
    assert_eq!(limited.result["retry_after_ms"], 50);
    assert_eq!(rate_host.bus().head_seq(), 20);

    rate_clock.advance(49);
    let still_limited = call(&rate_host, "look_at", json!({"target": "camera"}));
    assert_eq!(still_limited.result["reason"], "rate_limited");
    assert_eq!(still_limited.result["retry_after_ms"], 1);

    rate_clock.advance(1);
    let refilled = call(&rate_host, "look_at", json!({"target": "camera"}));
    assert_eq!(refilled.result["accepted"], true);
    assert_eq!(rate_host.bus().head_seq(), 21);

    // --- Speech busy window, +150 ms grace, interrupt cancel events ---
    let (speech_clock, speech_host) = host_at(3_000_000);
    let first_speak = call(
        &speech_host,
        "speak",
        json!({"utterance_id": "utt-1", "text": "Hello Victor, I am online."}),
    );
    assert_eq!(first_speak.result["accepted"], true);
    let estimated = first_speak.result["scheduled"]["estimated_ms"]
        .as_u64()
        .unwrap();
    assert_eq!(speech_host.bus().head_seq(), 1);

    let busy = call(
        &speech_host,
        "speak",
        json!({"utterance_id": "utt-2", "text": "Second utterance."}),
    );
    assert!(!busy.is_error);
    assert_eq!(busy.result["accepted"], false);
    assert_eq!(busy.result["reason"], "utterance_active");
    assert_eq!(busy.result["active_utterance_id"], "utt-1");
    assert!(busy.result["retry_after_ms"].as_u64().unwrap() > 0);
    assert_eq!(speech_host.bus().head_seq(), 1);

    // Still busy inside the +150 ms grace after estimated_ms.
    speech_clock.advance(estimated + 100);
    let grace_busy = call(
        &speech_host,
        "speak",
        json!({"utterance_id": "utt-2", "text": "Second utterance."}),
    );
    assert_eq!(grace_busy.result["reason"], "utterance_active");
    speech_clock.advance(50);
    let after_grace = call(
        &speech_host,
        "speak",
        json!({"utterance_id": "utt-2", "text": "Second utterance."}),
    );
    assert_eq!(
        after_grace.result["accepted"], true,
        "{}",
        after_grace.result
    );
    assert_eq!(speech_host.bus().head_seq(), 2);

    let interrupting = call(
        &speech_host,
        "speak",
        json!({"utterance_id": "utt-3", "text": "Interrupting now.", "interrupt": true}),
    );
    assert_eq!(interrupting.result["accepted"], true);
    assert_eq!(interrupting.result["scheduled"]["priority"], 90);
    assert_eq!(interrupting.result["delivered"]["bus_seq"], 4);
    assert_eq!(interrupting.result["delivered"]["bus_seqs"], json!([3, 4]));
    assert_eq!(speech_host.bus().head_seq(), 4);

    // Idle must not cancel interrupting speech (priority 90).
    let idle = call(&speech_host, "idle", json!({"mood_posture": "relaxed"}));
    assert_eq!(idle.result["accepted"], true);
    let still_busy = call(
        &speech_host,
        "speak",
        json!({"utterance_id": "utt-4", "text": "Another one."}),
    );
    assert_eq!(still_busy.result["reason"], "utterance_active");
    assert_eq!(still_busy.result["active_utterance_id"], "utt-3");

    // Idle clears non-interrupt speech; the next speak is accepted.
    let (idle_clock, idle_host) = host_at(4_000_000);
    let s1 = call(
        &idle_host,
        "speak",
        json!({"utterance_id": "s1", "text": "Normal speech."}),
    );
    assert_eq!(s1.result["accepted"], true);
    let idle2 = call(&idle_host, "idle", json!({"mood_posture": "neutral"}));
    assert_eq!(idle2.result["accepted"], true);
    let s2 = call(
        &idle_host,
        "speak",
        json!({"utterance_id": "s2", "text": "After idle."}),
    );
    assert_eq!(s2.result["accepted"], true, "{}", s2.result);
    let _ = idle_clock;

    // interrupt:true with no active utterance emits only speech.speak.
    let (fresh_clock, fresh_host) = host_at(5_000_000);
    let only = call(
        &fresh_host,
        "speak",
        json!({"utterance_id": "only", "text": "No prior speech.", "interrupt": true}),
    );
    assert_eq!(only.result["accepted"], true);
    assert_eq!(only.result["delivered"]["bus_seqs"], json!([1]));
    assert_eq!(only.result["scheduled"]["priority"], 90);
    let _ = fresh_clock;
}
