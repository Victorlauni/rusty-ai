//! Single-source avatar catalog, tool schemas, and `avatar://capabilities` payload.

use serde_json::{json, Value};

pub const CATALOG_VERSION: &str = "2026-12-26.1";
pub const CAPABILITIES_URI: &str = "avatar://capabilities";
pub const MCP_PROTOCOL_STDIO: &str = "2024-11-05";
pub const MCP_PROTOCOL_HTTP: &str = "2025-03-26";

pub const EMOTIONS: &[&str] = &["neutral", "happy", "angry", "sad", "relaxed", "surprised"];
pub const GESTURES: &[&str] = &[
    "nod",
    "shake_head",
    "wave",
    "shrug",
    "think",
    "present",
    "thumbs_up",
    "celebrate",
];
pub const LOOK_TARGETS: &[&str] = &["camera", "left", "right", "up", "down"];
pub const MOOD_POSTURES: &[&str] = &[
    "neutral",
    "relaxed",
    "attentive",
    "curious",
    "tired",
    "playful",
];
pub const VISEMES: &[&str] = &["aa", "ih", "ou", "ee", "oh"];

pub const TOOL_NAMES: &[&str] = &[
    "express_emotion",
    "play_gesture",
    "look_at",
    "speak",
    "idle",
];

pub const DEFAULT_INTENSITY: f64 = 0.7;
pub const DEFAULT_HOLD_SEC: f64 = 3.0;
pub const DEFAULT_DURATION_SEC: f64 = 2.0;
pub const DEFAULT_GESTURE_PRIORITY: u8 = 50;

pub const EMOTION_PRIORITY: u8 = 30;
pub const LOOK_AT_PRIORITY: u8 = 20;
pub const SPEAK_PRIORITY: u8 = 40;
pub const SPEAK_INTERRUPT_PRIORITY: u8 = 90;
pub const IDLE_PRIORITY: u8 = 10;

pub const GESTURE_VARIANTS_PER_CLIP: u32 = 2;
pub const MAX_UTTERANCE_ID_BYTES: usize = 64;
pub const MAX_TEXT_BYTES: usize = 2000;
pub const MAX_ACK_BYTES: usize = 4096;
pub const RING_CAPACITY: usize = 64;
pub const TOOL_CALLS_PER_SEC: u32 = 20;
pub const MAX_STATIC_MODEL_BYTES: u64 = 16 * 1024 * 1024;
pub const SPEAK_BUSY_GRACE_MS: u64 = 150;

pub fn emotion_cooldown_ms(emotion: &str) -> Option<u64> {
    Some(match emotion {
        "neutral" => 500,
        "happy" => 800,
        "surprised" => 800,
        "relaxed" => 800,
        "sad" => 1000,
        "angry" => 1000,
        _ => return None,
    })
}

pub fn gesture_cooldown_ms(gesture: &str) -> Option<u64> {
    Some(match gesture {
        "nod" => 2000,
        "shake_head" => 2000,
        "shrug" => 2500,
        "think" => 3000,
        "present" => 2500,
        "thumbs_up" => 2500,
        "wave" => 4000,
        "celebrate" => 4000,
        _ => return None,
    })
}

/// Client-side clip durations advertised to the bus as `expires_at_ms` offsets.
pub fn gesture_duration_ms(gesture: &str) -> Option<u64> {
    Some(match gesture {
        "nod" => 1100,
        "shake_head" => 1200,
        "wave" => 1700,
        "shrug" => 1400,
        "think" => 2000,
        "present" => 1600,
        "thumbs_up" => 1500,
        "celebrate" => 1900,
        _ => return None,
    })
}

pub fn look_target_degrees(target: &str) -> Option<(i32, i32)> {
    Some(match target {
        "camera" => (0, 0),
        "left" => (-28, 0),
        "right" => (28, 0),
        "up" => (0, 18),
        "down" => (0, -18),
        _ => return None,
    })
}

/// Canonical `avatar://capabilities` resource payload (spec §5.4).
pub fn capabilities() -> Value {
    json!({
        "schema_version": 1,
        "catalog_version": CATALOG_VERSION,
        "protocol": {
            "stdio": MCP_PROTOCOL_STDIO,
            "http_streamable": MCP_PROTOCOL_HTTP,
            "bus": "sse-v1",
            "envelope_version": 1
        },
        "model": {
            "format": "vrm",
            "spec": "1.0",
            "rig": ["humanoid"],
            "default_asset": "/avatar/placeholder.vrm",
            "fallback": "svg-2d",
            "local_only": true,
            "allowed_asset_prefix": "/avatar/"
        },
        "expressions": {
            "emotions": EMOTIONS,
            "default_intensity": DEFAULT_INTENSITY,
            "intensity_range": [0.0, 1.0],
            "hold_sec_range": [0.2, 30.0],
            "default_hold_sec": DEFAULT_HOLD_SEC,
            "priority": EMOTION_PRIORITY,
            "attack_k": 8.0,
            "release_k": 5.0,
            "cooldown_ms": {
                "neutral": 500,
                "happy": 800,
                "surprised": 800,
                "relaxed": 800,
                "sad": 1000,
                "angry": 1000
            },
            "override_flags": {
                "happy": "none",
                "angry": "none",
                "sad": "none",
                "relaxed": "none",
                "surprised": "block_blink"
            }
        },
        "gestures": {
            "clips": GESTURES,
            "variants_per_clip": GESTURE_VARIANTS_PER_CLIP,
            "priority_range": [1, 100],
            "default_priority": DEFAULT_GESTURE_PRIORITY,
            "cooldown_ms": {
                "nod": 2000,
                "shake_head": 2000,
                "shrug": 2500,
                "think": 3000,
                "present": 2500,
                "thumbs_up": 2500,
                "wave": 4000,
                "celebrate": 4000
            }
        },
        "look_at": {
            "targets": LOOK_TARGETS,
            "default_target": "camera",
            "duration_sec_range": [0.2, 30.0],
            "default_duration_sec": DEFAULT_DURATION_SEC,
            "target_degrees": {
                "camera": { "yaw": 0, "pitch": 0 },
                "left": { "yaw": -28, "pitch": 0 },
                "right": { "yaw": 28, "pitch": 0 },
                "up": { "yaw": 0, "pitch": 18 },
                "down": { "yaw": 0, "pitch": -18 }
            },
            "yaw_limit_deg": 35,
            "pitch_limit_deg": 20,
            "priority": LOOK_AT_PRIORITY
        },
        "speak": {
            "visemes": VISEMES,
            "max_utterance_id_bytes": MAX_UTTERANCE_ID_BYTES,
            "max_text_bytes": MAX_TEXT_BYTES,
            "priority": SPEAK_PRIORITY,
            "interrupt_priority": SPEAK_INTERRUPT_PRIORITY,
            "audio_requires_user_gesture": true,
            "lipsync_modes": ["tts_phoneme_timeline", "three-vrm-lip-sync"],
            "default_lipsync_mode": "three-vrm-lip-sync"
        },
        "idle": {
            "mood_postures": MOOD_POSTURES,
            "priority": IDLE_PRIORITY,
            "blink_per_min_range": [8, 20],
            "breath_hz": 0.18,
            "saccade_rate_per_sec": [0.3, 1.2]
        },
        "brain": {
            "emotion_default_intensity": DEFAULT_INTENSITY,
            "preferred_emotions_for_speech": ["happy", "relaxed", "neutral"]
        },
        "limits": {
            "tool_calls_per_sec": TOOL_CALLS_PER_SEC,
            "bus_ring_events": RING_CAPACITY,
            "max_ack_bytes": MAX_ACK_BYTES,
            "max_static_model_bytes": MAX_STATIC_MODEL_BYTES
        },
        "defaults": {
            "idle_mood_posture": "neutral",
            "look_at_target": "camera",
            "emotion": "neutral"
        }
    })
}

pub fn capabilities_pretty() -> String {
    serde_json::to_string_pretty(&capabilities()).expect("capabilities JSON serializes")
}

/// Exact MCP tool definitions (spec §5.2).
pub fn tool_definitions() -> Value {
    json!([
        {
            "name": "express_emotion",
            "description": "Set the avatar's facial emotion with a target intensity and hold time. Semantic intent only; the client blends, damps and enforces override flags.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["emotion"],
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": EMOTIONS,
                        "description": "VRM 1.0 standard expression emotion."
                    },
                    "intensity": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": DEFAULT_INTENSITY,
                        "description": "Target expression intensity; default 0.7. Values outside 0.0..=1.0 are validation errors."
                    },
                    "hold_sec": {
                        "type": "number",
                        "minimum": 0.2,
                        "maximum": 30.0,
                        "default": DEFAULT_HOLD_SEC,
                        "description": "How long to hold the target before releasing toward baseline."
                    }
                }
            }
        },
        {
            "name": "play_gesture",
            "description": "Play a semantic body gesture clip. The client picks a non-repeating variant, blends it over idle, and enforces priority and cooldown.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["gesture"],
                "properties": {
                    "gesture": {
                        "type": "string",
                        "enum": GESTURES,
                        "description": "Gesture clip family from avatar://capabilities."
                    },
                    "priority": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": DEFAULT_GESTURE_PRIORITY,
                        "description": "Requested gesture priority; higher preempts lower. Browser arbiter resolves conflicts."
                    }
                }
            }
        },
        {
            "name": "look_at",
            "description": "Direct gaze toward a semantic target for a duration, then return to the default camera.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["target"],
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": LOOK_TARGETS,
                        "description": "Semantic target relative to the viewer: camera (default straight ahead), left/right/up/down."
                    },
                    "duration_sec": {
                        "type": "number",
                        "minimum": 0.2,
                        "maximum": 30.0,
                        "default": DEFAULT_DURATION_SEC,
                        "description": "Hold duration before easing back to camera."
                    }
                }
            }
        },
        {
            "name": "speak",
            "description": "Make the avatar speak a short utterance (viseme/lip-sync timeline and optional local audio). Never starts audio before a browser user gesture.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["utterance_id", "text"],
                "properties": {
                    "utterance_id": {
                        "type": "string",
                        "pattern": "^[A-Za-z0-9._:-]{1,64}$",
                        "description": "Caller-supplied id for dedupe/correlation (1-64 chars, letters, digits, . _ : -)."
                    },
                    "text": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 2000,
                        "description": "Utterance text. Schema maxLength 2000 code points is a coarse guard; the server authoritatively enforces <= 2000 UTF-8 bytes and rejects NUL/control characters."
                    },
                    "interrupt": {
                        "type": "boolean",
                        "default": false,
                        "description": "If true, cancel active speech and lower-priority gestures before starting."
                    },
                    "emotion_hint": {
                        "type": "string",
                        "enum": EMOTIONS,
                        "description": "Optional temporary facial emotion while speaking."
                    }
                }
            }
        },
        {
            "name": "idle",
            "description": "Set the baseline idle mood posture and clear transient gestures/expressions and look-at overrides.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["mood_posture"],
                "properties": {
                    "mood_posture": {
                        "type": "string",
                        "enum": MOOD_POSTURES,
                        "description": "Baseline body/face posture for idle life."
                    }
                }
            }
        }
    ])
}

pub fn tool_by_name(name: &str) -> Option<Value> {
    tool_definitions()
        .as_array()
        .and_then(|tools| tools.iter().find(|t| t["name"] == name).cloned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_lists_all_tools_and_known_values() {
        let defs = tool_definitions();
        let arr = defs.as_array().expect("array");
        assert_eq!(arr.len(), 5);
        let names: Vec<&str> = arr.iter().filter_map(|t| t["name"].as_str()).collect();
        assert_eq!(names, TOOL_NAMES);
        let caps = capabilities();
        assert_eq!(caps["catalog_version"], CATALOG_VERSION);
        assert_eq!(caps["expressions"]["emotions"], json!(EMOTIONS));
        assert_eq!(caps["gestures"]["clips"], json!(GESTURES));
        assert_eq!(caps["speak"]["visemes"], json!(VISEMES));
        assert_eq!(caps["idle"]["mood_postures"], json!(MOOD_POSTURES));
        assert_eq!(caps["look_at"]["targets"], json!(LOOK_TARGETS));
    }
}
