//! AvatarHost: admission, cooldowns, desired state, bus emission and tool results.

use crate::ack::{validate_ack, AckStore};
use crate::admission::{Clock, SystemClock, TokenBucket};
use crate::bus::AvatarBus;
use crate::catalog::{
    capabilities, CATALOG_VERSION, DEFAULT_DURATION_SEC, EMOTION_PRIORITY,
    GESTURE_VARIANTS_PER_CLIP, IDLE_PRIORITY, LOOK_AT_PRIORITY, SPEAK_BUSY_GRACE_MS,
    SPEAK_INTERRUPT_PRIORITY, SPEAK_PRIORITY, TOOL_CALLS_PER_SEC,
};
use crate::error::ToolError;
use crate::timeline::build_viseme_timeline;
use crate::validate::{validate_tool, Intent};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ToolCallOutcome {
    pub result: Value,
    pub is_error: bool,
}

#[derive(Debug, Clone)]
struct DesiredState {
    idle_posture: &'static str,
    emotion: &'static str,
    intensity: f64,
    hold_sec: f64,
    look_target: &'static str,
    look_duration_sec: f64,
}

impl Default for DesiredState {
    fn default() -> Self {
        Self {
            idle_posture: "neutral",
            emotion: "neutral",
            intensity: 0.0,
            hold_sec: 0.0,
            look_target: "camera",
            look_duration_sec: DEFAULT_DURATION_SEC,
        }
    }
}

#[derive(Debug, Clone)]
struct ActiveSpeech {
    utterance_id: String,
    end_ms: u64,
    effective_priority: u8,
}

struct EngineState {
    rate: TokenBucket,
    cooldown_emotions: HashMap<&'static str, u64>,
    cooldown_gestures: HashMap<&'static str, u64>,
    desired: DesiredState,
    active_speech: Option<ActiveSpeech>,
    acks: AckStore,
}

pub struct AvatarHost {
    clock: Arc<dyn Clock>,
    bus: Arc<AvatarBus>,
    state: Mutex<EngineState>,
}

impl std::fmt::Debug for AvatarHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AvatarHost")
            .field("bus", &self.bus)
            .finish()
    }
}

impl AvatarHost {
    pub fn new() -> Arc<Self> {
        Self::with_clock(Arc::new(SystemClock))
    }

    pub fn with_clock(clock: Arc<dyn Clock>) -> Arc<Self> {
        let now = clock.now_ms();
        Arc::new(Self {
            clock,
            bus: Arc::new(AvatarBus::new()),
            state: Mutex::new(EngineState {
                rate: TokenBucket::new(now, TOOL_CALLS_PER_SEC as f64),
                cooldown_emotions: HashMap::new(),
                cooldown_gestures: HashMap::new(),
                desired: DesiredState::default(),
                active_speech: None,
                acks: AckStore::new(),
            }),
        })
    }

    pub fn bus(&self) -> &Arc<AvatarBus> {
        &self.bus
    }

    pub fn capabilities(&self) -> Value {
        capabilities()
    }

    pub fn clock_now_ms(&self) -> u64 {
        self.clock.now_ms()
    }

    /// Validate and execute a tool call (or return a structured tool error).
    pub fn call_tool(&self, tool: &str, args: &Value) -> ToolCallOutcome {
        let call_id = Uuid::new_v4().to_string();
        let intent = match validate_tool(tool, args) {
            Ok(intent) => intent,
            Err(err) => return error_outcome(tool, &call_id, &err),
        };
        let now = self.clock.now_ms();
        let mut guard = self.state.lock().expect("avatar state mutex poisoned");

        // Rate limit (after validation, before cooldown admission).
        if let Err(retry_after_ms) =
            guard
                .rate
                .try_consume(now, TOOL_CALLS_PER_SEC as f64, TOOL_CALLS_PER_SEC as f64)
        {
            let result = refused_result(
                tool,
                &call_id,
                "rate_limited",
                retry_after_ms,
                None,
                self.bus.subscriber_count(),
            );
            return ToolCallOutcome {
                result,
                is_error: false,
            };
        }

        match intent {
            Intent::ExpressEmotion {
                emotion,
                intensity,
                hold_sec,
            } => {
                let cooldown_ms = crate::catalog::emotion_cooldown_ms(emotion).unwrap_or(0);
                if let Some(until) = guard.cooldown_emotions.get(emotion).copied() {
                    if until > now {
                        let remaining = until - now;
                        let result = refused_result(
                            tool,
                            &call_id,
                            "cooldown_active",
                            remaining,
                            Some(json!({ "until_ms": until, "remaining_ms": remaining })),
                            self.bus.subscriber_count(),
                        );
                        return ToolCallOutcome {
                            result,
                            is_error: false,
                        };
                    }
                }
                let until = now.saturating_add(cooldown_ms);
                guard.cooldown_emotions.insert(emotion, until);
                guard.desired.emotion = emotion;
                guard.desired.intensity = intensity;
                guard.desired.hold_sec = hold_sec;

                let hold_ms = (hold_sec * 1000.0).round() as u64;
                let event = self.bus.emit(
                    "avatar_command",
                    Some(call_id.clone()),
                    json!({
                        "kind": "motion.express",
                        "effective_priority": EMOTION_PRIORITY,
                        "emotion": emotion,
                        "intensity": intensity,
                        "hold_ms": hold_ms,
                        "cooldown_ms": cooldown_ms,
                        "expires_at_ms": now.saturating_add(hold_ms)
                    }),
                    now,
                );
                let result = accepted_result(
                    tool,
                    &call_id,
                    json!({
                        "emotion": emotion,
                        "intensity": intensity,
                        "hold_sec": hold_sec,
                        "priority": EMOTION_PRIORITY,
                        "cooldown_ms": cooldown_ms
                    }),
                    Some(json!({ "until_ms": until, "remaining_ms": 0 })),
                    None,
                    &[event.seq],
                    self.bus.subscriber_count(),
                );
                ToolCallOutcome {
                    result,
                    is_error: false,
                }
            }
            Intent::PlayGesture { gesture, priority } => {
                let cooldown_ms = crate::catalog::gesture_cooldown_ms(gesture).unwrap_or(0);
                if let Some(until) = guard.cooldown_gestures.get(gesture).copied() {
                    if until > now {
                        let remaining = until - now;
                        let result = refused_result(
                            tool,
                            &call_id,
                            "cooldown_active",
                            remaining,
                            Some(json!({ "until_ms": until, "remaining_ms": remaining })),
                            self.bus.subscriber_count(),
                        );
                        return ToolCallOutcome {
                            result,
                            is_error: false,
                        };
                    }
                }
                let until = now.saturating_add(cooldown_ms);
                guard.cooldown_gestures.insert(gesture, until);
                let duration_ms = crate::catalog::gesture_duration_ms(gesture).unwrap_or(1500);
                let event = self.bus.emit(
                    "avatar_command",
                    Some(call_id.clone()),
                    json!({
                        "kind": "motion.gesture",
                        "gesture": gesture,
                        "priority": priority,
                        "effective_priority": priority,
                        "cooldown_ms": cooldown_ms,
                        "variant_count": GESTURE_VARIANTS_PER_CLIP,
                        "expires_at_ms": now.saturating_add(duration_ms)
                    }),
                    now,
                );
                let result = accepted_result(
                    tool,
                    &call_id,
                    json!({
                        "gesture": gesture,
                        "priority": priority,
                        "variant_count": GESTURE_VARIANTS_PER_CLIP,
                        "cooldown_ms": cooldown_ms
                    }),
                    Some(json!({ "until_ms": until, "remaining_ms": 0 })),
                    None,
                    &[event.seq],
                    self.bus.subscriber_count(),
                );
                ToolCallOutcome {
                    result,
                    is_error: false,
                }
            }
            Intent::LookAt {
                target,
                duration_sec,
            } => {
                guard.desired.look_target = target;
                guard.desired.look_duration_sec = duration_sec;
                let duration_ms = (duration_sec * 1000.0).round() as u64;
                let event = self.bus.emit(
                    "avatar_command",
                    Some(call_id.clone()),
                    json!({
                        "kind": "motion.look_at",
                        "target": target,
                        "duration_ms": duration_ms,
                        "effective_priority": LOOK_AT_PRIORITY,
                        "expires_at_ms": now.saturating_add(duration_ms)
                    }),
                    now,
                );
                let result = accepted_result(
                    tool,
                    &call_id,
                    json!({
                        "target": target,
                        "duration_sec": duration_sec,
                        "priority": LOOK_AT_PRIORITY
                    }),
                    None,
                    None,
                    &[event.seq],
                    self.bus.subscriber_count(),
                );
                ToolCallOutcome {
                    result,
                    is_error: false,
                }
            }
            Intent::Speak {
                utterance_id,
                text,
                interrupt,
                emotion_hint,
            } => {
                // Clear an expired active utterance (window + grace).
                if let Some(active) = &guard.active_speech {
                    if now >= active.end_ms.saturating_add(SPEAK_BUSY_GRACE_MS) {
                        guard.active_speech = None;
                    }
                }
                if let Some(active) = &guard.active_speech {
                    if !interrupt {
                        let retry_after_ms = active
                            .end_ms
                            .saturating_add(SPEAK_BUSY_GRACE_MS)
                            .saturating_sub(now)
                            .max(1);
                        let active_id = active.utterance_id.clone();
                        let mut map = Map::new();
                        map.insert("ok".into(), json!(true));
                        map.insert("accepted".into(), json!(false));
                        map.insert("reason".into(), json!("utterance_active"));
                        map.insert("call_id".into(), json!(call_id));
                        map.insert("tool".into(), json!(tool));
                        map.insert("active_utterance_id".into(), json!(active_id));
                        map.insert("retry_after_ms".into(), json!(retry_after_ms));
                        map.insert(
                            "delivered".into(),
                            json!({
                                "subscribers": self.bus.subscriber_count(),
                                "bus_seq": Value::Null,
                                "bus_seqs": []
                            }),
                        );
                        return ToolCallOutcome {
                            result: Value::Object(map),
                            is_error: false,
                        };
                    }
                }

                let effective_priority = if interrupt {
                    SPEAK_INTERRUPT_PRIORITY
                } else {
                    SPEAK_PRIORITY
                };
                let timeline = build_viseme_timeline(&text);
                let text_bytes = text.len();
                let mut seqs = Vec::new();

                // Only emit speech.cancel when an utterance is actually active.
                if interrupt {
                    if let Some(active) = guard.active_speech.take() {
                        let cancel = self.bus.emit(
                            "avatar_command",
                            Some(call_id.clone()),
                            json!({
                                "kind": "speech.cancel",
                                "utterance_id": active.utterance_id,
                                "reason": "interrupt"
                            }),
                            now,
                        );
                        seqs.push(cancel.seq);
                    }
                }

                let event = self.bus.emit(
                    "avatar_command",
                    Some(call_id.clone()),
                    json!({
                        "kind": "speech.speak",
                        "utterance_id": utterance_id,
                        "text": text,
                        "text_bytes": text_bytes,
                        "interrupt": interrupt,
                        "emotion_hint": emotion_hint,
                        "visemes": timeline.visemes_json(),
                        "estimated_ms": timeline.estimated_ms,
                        "effective_priority": effective_priority
                    }),
                    now,
                );
                seqs.push(event.seq);
                guard.active_speech = Some(ActiveSpeech {
                    utterance_id: utterance_id.clone(),
                    end_ms: now.saturating_add(timeline.estimated_ms),
                    effective_priority,
                });

                let result = accepted_result(
                    tool,
                    &call_id,
                    json!({
                        "utterance_id": utterance_id,
                        "text_bytes": text_bytes,
                        "interrupt": interrupt,
                        "emotion_hint": emotion_hint,
                        "viseme_count": timeline.viseme_count(),
                        "estimated_ms": timeline.estimated_ms,
                        "priority": effective_priority
                    }),
                    None,
                    Some(json!({ "requires_user_gesture": true, "mode": "unknown" })),
                    &seqs,
                    self.bus.subscriber_count(),
                );
                ToolCallOutcome {
                    result,
                    is_error: false,
                }
            }
            Intent::Idle { mood_posture } => {
                guard.desired.idle_posture = mood_posture;
                guard.desired.emotion = "neutral";
                guard.desired.intensity = 0.0;
                guard.desired.hold_sec = 0.0;
                guard.desired.look_target = "camera";
                guard.desired.look_duration_sec = DEFAULT_DURATION_SEC;
                // S1 emits only `motion.idle` (one event per accepted non-interrupting call);
                // the S2 client must treat `motion.idle` as cancelling non-interrupt speech.
                if let Some(active) = &guard.active_speech {
                    if active.effective_priority < SPEAK_INTERRUPT_PRIORITY {
                        guard.active_speech = None;
                    }
                }
                let event = self.bus.emit(
                    "avatar_command",
                    Some(call_id.clone()),
                    json!({
                        "kind": "motion.idle",
                        "mood_posture": mood_posture,
                        "effective_priority": IDLE_PRIORITY
                    }),
                    now,
                );
                let result = accepted_result(
                    tool,
                    &call_id,
                    json!({ "mood_posture": mood_posture, "priority": IDLE_PRIORITY }),
                    None,
                    None,
                    &[event.seq],
                    self.bus.subscriber_count(),
                );
                ToolCallOutcome {
                    result,
                    is_error: false,
                }
            }
        }
    }

    /// Build the `avatar_snapshot` envelope (seq null, no id). Reads current desired state and
    /// still-active cooldowns; transient gestures/speech are intentionally absent.
    pub fn snapshot_envelope(&self, last_seq: u64, gap: bool) -> Value {
        let now = self.clock.now_ms();
        let guard = self.state.lock().expect("avatar state mutex poisoned");
        let mut emotions = Map::new();
        for (name, until) in &guard.cooldown_emotions {
            if *until > now {
                emotions.insert((*name).to_owned(), json!(until));
            }
        }
        let mut gestures = Map::new();
        for (name, until) in &guard.cooldown_gestures {
            if *until > now {
                gestures.insert((*name).to_owned(), json!(until));
            }
        }
        let payload = json!({
            "schema_version": 1,
            "catalog_version": CATALOG_VERSION,
            "last_seq": last_seq,
            "gap": gap,
            "subscribers": self.bus.subscriber_count(),
            "desired": {
                "idle": { "mood_posture": guard.desired.idle_posture },
                "emotion": {
                    "emotion": guard.desired.emotion,
                    "intensity": guard.desired.intensity,
                    "hold_sec": guard.desired.hold_sec
                },
                "look_at": {
                    "target": guard.desired.look_target,
                    "duration_sec": guard.desired.look_duration_sec
                }
            },
            "cooldowns": { "emotions": emotions, "gestures": gestures }
        });
        json!({
            "v": 1,
            "seq": Value::Null,
            "ts_ms": now,
            "type": "avatar_snapshot",
            "call_id": Value::Null,
            "payload": payload
        })
    }

    pub fn snapshot_frame(&self, last_seq: u64, gap: bool) -> String {
        crate::bus::snapshot_frame(&self.snapshot_envelope(last_seq, gap))
    }

    /// Validate and record a browser ack (monotonic per-call guard; never mutates on error).
    pub fn record_ack(&self, raw: Value) -> Result<(), String> {
        let ack = validate_ack(&raw)?;
        let mut guard = self.state.lock().expect("avatar state mutex poisoned");
        guard.acks.record(ack);
        Ok(())
    }

    pub fn last_ack(&self) -> Option<Value> {
        let guard = self.state.lock().expect("avatar state mutex poisoned");
        guard.acks.last_global_value()
    }

    pub fn ack_for_call(&self, call_id: &str) -> Option<Value> {
        let guard = self.state.lock().expect("avatar state mutex poisoned");
        guard.acks.for_call(call_id).map(|a| a.raw.clone())
    }
}

fn error_outcome(tool: &str, call_id: &str, err: &ToolError) -> ToolCallOutcome {
    ToolCallOutcome {
        result: err.envelope(tool, call_id),
        is_error: true,
    }
}

fn refused_result(
    tool: &str,
    call_id: &str,
    reason: &str,
    retry_after_ms: u64,
    cooldown: Option<Value>,
    subscribers: usize,
) -> Value {
    let mut map = Map::new();
    map.insert("ok".into(), json!(true));
    map.insert("accepted".into(), json!(false));
    map.insert("reason".into(), json!(reason));
    map.insert("call_id".into(), json!(call_id));
    map.insert("tool".into(), json!(tool));
    map.insert("retry_after_ms".into(), json!(retry_after_ms));
    if let Some(cooldown) = cooldown {
        map.insert("cooldown".into(), cooldown);
    }
    map.insert(
        "delivered".into(),
        json!({ "subscribers": subscribers, "bus_seq": Value::Null, "bus_seqs": [] }),
    );
    Value::Object(map)
}

fn accepted_result(
    tool: &str,
    call_id: &str,
    scheduled: Value,
    cooldown: Option<Value>,
    audio: Option<Value>,
    seqs: &[u64],
    subscribers: usize,
) -> Value {
    let mut map = Map::new();
    map.insert("ok".into(), json!(true));
    map.insert("accepted".into(), json!(true));
    map.insert("call_id".into(), json!(call_id));
    map.insert("tool".into(), json!(tool));
    map.insert("scheduled".into(), scheduled);
    if let Some(cooldown) = cooldown {
        map.insert("cooldown".into(), cooldown);
    }
    if let Some(audio) = audio {
        map.insert("audio".into(), audio);
    }
    map.insert(
        "delivered".into(),
        json!({
            "subscribers": subscribers,
            "bus_seq": seqs.last().copied(),
            "bus_seqs": seqs
        }),
    );
    Value::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::FakeClock;

    #[test]
    fn snapshot_has_no_transient_state() {
        let clock = Arc::new(FakeClock::new(1_000_000));
        let host = AvatarHost::with_clock(clock);
        let out = host.call_tool("play_gesture", &json!({"gesture": "wave"}));
        assert!(!out.is_error);
        assert_eq!(out.result["accepted"], true);
        let snap = host.snapshot_envelope(1, false);
        assert!(snap["seq"].is_null());
        assert!(snap["payload"]["desired"].get("gesture").is_none());
        assert!(snap["payload"]["desired"].get("speak").is_none());
        assert_eq!(snap["payload"]["desired"]["emotion"]["emotion"], "neutral");
    }

    #[test]
    fn ack_roundtrip_and_validation() {
        let host = AvatarHost::new();
        assert!(host.last_ack().is_none());
        let ack = json!({
            "v": 1, "type": "avatar_ack", "seq": 1, "call_id": "call-1",
            "status": "applied", "reason": null, "applied_at_ms": 10
        });
        assert!(host.record_ack(ack).is_ok());
        assert_eq!(host.last_ack().unwrap()["seq"], 1);
        assert!(host.record_ack(json!({"bad": true})).is_err());
        assert_eq!(host.last_ack().unwrap()["seq"], 1);
    }
}
