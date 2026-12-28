//! Browser ack validation and bounded ack telemetry store (spec §6.3).

use crate::catalog::MAX_ACK_BYTES;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};

const MAX_CALL_ACKS: usize = 256;
const CALL_ID_PATTERN_MAX: usize = 64;
const REASON_MAX: usize = 120;
const REASONS: &[&str] = &[
    "lower_priority",
    "cooldown_active",
    "duplicate_seq",
    "unsupported_kind",
    "asset_unavailable",
    "webgl_unavailable",
];
const AUDIO_MODES: &[&str] = &[
    "locked",
    "muted_until_user_gesture",
    "playing",
    "unavailable",
];
const STATUSES: &[&str] = &["applied", "suppressed", "rejected", "expired", "ignored"];

#[derive(Debug, Clone, PartialEq)]
pub struct StoredAck {
    pub seq: u64,
    pub call_id: String,
    pub raw: Value,
}

fn is_valid_call_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= CALL_ID_PATTERN_MAX
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
}

fn check_keys(obj: &serde_json::Map<String, Value>, allowed: &[&str]) -> Result<(), String> {
    if obj.keys().any(|k| !allowed.contains(&k.as_str())) {
        return Err("unknown field in ack".into());
    }
    Ok(())
}

fn required_u64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<u64, String> {
    match obj.get(key) {
        Some(Value::Number(n)) => n
            .as_u64()
            .ok_or_else(|| format!("{key} must be a non-negative integer")),
        _ => Err(format!("{key} is required and must be an integer")),
    }
}

/// Strict ack validation. Returns a generic error string (safe to send to clients).
pub fn validate_ack(raw: &Value) -> Result<StoredAck, String> {
    let Value::Object(obj) = raw else {
        return Err("ack body must be a JSON object".into());
    };
    check_keys(
        obj,
        &[
            "v",
            "type",
            "seq",
            "call_id",
            "status",
            "reason",
            "applied_at_ms",
            "audio",
            "render",
        ],
    )?;
    if required_u64(obj, "v")? != 1 {
        return Err("unsupported ack version".into());
    }
    if obj.get("type").and_then(Value::as_str) != Some("avatar_ack") {
        return Err("type must be avatar_ack".into());
    }
    let seq = required_u64(obj, "seq")?;
    if seq == 0 {
        return Err("seq must be >= 1".into());
    }
    let call_id = obj
        .get("call_id")
        .and_then(Value::as_str)
        .ok_or_else(|| "call_id is required and must be a string".to_string())?;
    if !is_valid_call_id(call_id) {
        return Err("call_id has invalid characters or length".into());
    }
    let status = obj
        .get("status")
        .and_then(Value::as_str)
        .ok_or_else(|| "status is required and must be a string".to_string())?;
    if !STATUSES.contains(&status) {
        return Err("unsupported ack status".into());
    }
    match obj.get("reason") {
        None | Some(Value::Null) => {}
        Some(Value::String(r)) => {
            if r.len() > REASON_MAX || !REASONS.contains(&r.as_str()) {
                return Err("unsupported ack reason".into());
            }
        }
        Some(_) => return Err("reason must be a string or null".into()),
    }
    required_u64(obj, "applied_at_ms")?;
    match obj.get("audio") {
        None => {}
        Some(Value::String(a)) => {
            if !AUDIO_MODES.contains(&a.as_str()) {
                return Err("unsupported ack audio mode".into());
            }
        }
        Some(_) => return Err("audio must be a string".into()),
    }
    if let Some(render) = obj.get("render") {
        let Value::Object(render_obj) = render else {
            return Err("render must be an object".into());
        };
        check_keys(render_obj, &["mode", "fps"])?;
        match render_obj.get("mode").and_then(Value::as_str) {
            Some("vrm") | Some("svg-2d") => {}
            _ => return Err("render.mode must be vrm or svg-2d".into()),
        }
        match render_obj.get("fps") {
            Some(Value::Number(n)) => {
                let fps = n.as_f64().unwrap_or(f64::NAN);
                if !(0.0..=240.0).contains(&fps) || !fps.is_finite() {
                    return Err("render.fps must be within 0..=240".into());
                }
            }
            _ => return Err("render.fps is required and must be a number".into()),
        }
    }
    Ok(StoredAck {
        seq,
        call_id: call_id.to_owned(),
        raw: raw.clone(),
    })
}

#[derive(Debug, Default)]
pub struct AckStore {
    by_call: HashMap<String, StoredAck>,
    order: VecDeque<String>,
    last: Option<StoredAck>,
}

impl AckStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Store an ack with monotonic per-call guard; returns true when the stored state changed.
    pub fn record(&mut self, ack: StoredAck) -> bool {
        if let Some(existing) = self.by_call.get(&ack.call_id) {
            if ack.seq < existing.seq {
                return false;
            }
        } else {
            self.order.push_back(ack.call_id.clone());
            while self.order.len() > MAX_CALL_ACKS {
                if let Some(old) = self.order.pop_front() {
                    self.by_call.remove(&old);
                }
            }
        }
        let should_set_last = self.last.as_ref().is_none_or(|last| ack.seq >= last.seq);
        if should_set_last {
            self.last = Some(ack.clone());
        }
        self.by_call.insert(ack.call_id.clone(), ack);
        true
    }

    pub fn last(&self) -> Option<&StoredAck> {
        self.last.as_ref()
    }

    pub fn last_global_value(&self) -> Option<Value> {
        self.last.as_ref().map(|a| a.raw.clone())
    }

    pub fn for_call(&self, call_id: &str) -> Option<&StoredAck> {
        self.by_call.get(call_id)
    }
}

pub fn ack_validation_error(code: &'static str, message: &str) -> Value {
    json!({ "error": message, "code": code })
}

pub fn max_ack_bytes() -> usize {
    MAX_ACK_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_ack() -> Value {
        json!({
            "v": 1,
            "type": "avatar_ack",
            "seq": 3,
            "call_id": "f6f0b3a0-4e1a-4d3e-9b0a-9f8e7d6c5b4a",
            "status": "applied",
            "reason": null,
            "applied_at_ms": 1767225600180u64,
            "audio": "muted_until_user_gesture",
            "render": { "mode": "vrm", "fps": 60 }
        })
    }

    #[test]
    fn accepts_valid_ack_and_rejects_bad_ones() {
        assert!(validate_ack(&valid_ack()).is_ok());

        let mut extra = valid_ack();
        extra["extra"] = json!(true);
        assert!(validate_ack(&extra).is_err());

        let mut bad_reason = valid_ack();
        bad_reason["reason"] = json!("because");
        assert!(validate_ack(&bad_reason).is_err());

        let mut bad_audio = valid_ack();
        bad_audio["audio"] = json!("loud");
        assert!(validate_ack(&bad_audio).is_err());

        let mut bad_render = valid_ack();
        bad_render["render"]["mode"] = json!("canvas-2d-mockup");
        assert!(validate_ack(&bad_render).is_err());

        let mut zero_seq = valid_ack();
        zero_seq["seq"] = json!(0);
        assert!(validate_ack(&zero_seq).is_err());
    }

    #[test]
    fn ack_store_is_bounded_and_monotonic_per_call() {
        let mut store = AckStore::new();
        let first = validate_ack(&valid_ack()).unwrap();
        assert!(store.record(first));
        let mut older = valid_ack();
        older["seq"] = json!(2);
        older["status"] = json!("superseded");
        assert!(validate_ack(&older).is_err());
        let mut older_valid = valid_ack();
        older_valid["seq"] = json!(2);
        older_valid["status"] = json!("suppressed");
        older_valid["reason"] = json!("lower_priority");
        let older = validate_ack(&older_valid).unwrap();
        assert!(!store.record(older));
        assert_eq!(
            store
                .for_call("f6f0b3a0-4e1a-4d3e-9b0a-9f8e7d6c5b4a")
                .unwrap()
                .seq,
            3
        );
        assert_eq!(store.last_global_value().unwrap()["status"], "applied");
    }
}
