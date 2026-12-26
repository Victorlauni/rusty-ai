//! Pure semantic intent validation for the five avatar MCP tools (spec §5.2/§5.3).

use crate::catalog::{
    emotion_cooldown_ms, gesture_cooldown_ms, EMOTIONS, GESTURES, LOOK_TARGETS, MAX_TEXT_BYTES,
    MAX_UTTERANCE_ID_BYTES, MOOD_POSTURES, TOOL_NAMES,
};
use crate::error::ToolError;
use rusty_ai_core::secrets::scan_text_strict;
use serde_json::{Map, Value};

#[derive(Debug, Clone, PartialEq)]
pub enum Intent {
    ExpressEmotion {
        emotion: &'static str,
        intensity: f64,
        hold_sec: f64,
    },
    PlayGesture {
        gesture: &'static str,
        priority: u8,
    },
    LookAt {
        target: &'static str,
        duration_sec: f64,
    },
    Speak {
        utterance_id: String,
        text: String,
        interrupt: bool,
        emotion_hint: Option<&'static str>,
    },
    Idle {
        mood_posture: &'static str,
    },
}

impl Intent {
    pub fn cooldown_ms(&self) -> Option<u64> {
        match self {
            Intent::ExpressEmotion { emotion, .. } => emotion_cooldown_ms(emotion),
            Intent::PlayGesture { gesture, .. } => gesture_cooldown_ms(gesture),
            _ => None,
        }
    }
}

fn invalid_params(message: impl Into<String>) -> ToolError {
    ToolError::new("invalid_params", message)
}

fn enum_field(
    value: &str,
    field: &'static str,
    allowed: &[&'static str],
    code: &'static str,
) -> Result<&'static str, ToolError> {
    allowed
        .iter()
        .copied()
        .find(|candidate| *candidate == value)
        .ok_or_else(|| {
            ToolError::new(code, format!("unsupported {field} '{value}'"))
                .with_field(field)
                .with_allowed(allowed)
        })
}

fn check_keys(args: &Map<String, Value>, allowed: &[&'static str]) -> Result<(), ToolError> {
    if let Some(extra) = args.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(
            invalid_params("unknown field in arguments").with_field(static_field_name(extra))
        );
    }
    Ok(())
}

/// Field names come from the static schema below; unknown keys are only reported when they match
/// a known schema field, otherwise we keep the static `arguments` field label.
fn static_field_name(s: &str) -> &'static str {
    match s {
        "emotion" => "emotion",
        "gesture" => "gesture",
        "priority" => "priority",
        "target" => "target",
        "duration_sec" => "duration_sec",
        "intensity" => "intensity",
        "hold_sec" => "hold_sec",
        "utterance_id" => "utterance_id",
        "text" => "text",
        "interrupt" => "interrupt",
        "emotion_hint" => "emotion_hint",
        "mood_posture" => "mood_posture",
        _ => "arguments",
    }
}

fn required_str<'a>(
    args: &'a Map<String, Value>,
    field: &'static str,
) -> Result<&'a str, ToolError> {
    match args.get(field) {
        None => Err(invalid_params(format!("{field} is required")).with_field(field)),
        Some(Value::String(s)) => Ok(s),
        Some(_) => Err(invalid_params(format!("{field} must be a string")).with_field(field)),
    }
}

fn optional_number(
    args: &Map<String, Value>,
    field: &'static str,
    default: f64,
) -> Result<f64, ToolError> {
    match args.get(field) {
        None => Ok(default),
        Some(Value::Number(n)) => n.as_f64().filter(|v| v.is_finite()).ok_or_else(|| {
            invalid_params(format!("{field} must be a finite number")).with_field(field)
        }),
        Some(_) => Err(invalid_params(format!("{field} must be a number")).with_field(field)),
    }
}

fn bounded_number(
    args: &Map<String, Value>,
    field: &'static str,
    default: f64,
    min: f64,
    max: f64,
    range_code: &'static str,
) -> Result<f64, ToolError> {
    let value = optional_number(args, field, default)?;
    if value < min || value > max {
        return Err(
            ToolError::new(range_code, format!("{field} must be within {min}..={max}"))
                .with_field(field),
        );
    }
    Ok(value)
}

fn optional_priority(args: &Map<String, Value>, default: u8) -> Result<u8, ToolError> {
    match args.get("priority") {
        None => Ok(default),
        Some(Value::Number(n)) => {
            // JSON Schema `type: integer` accepts integral floats such as 50.0.
            let valid = n
                .as_f64()
                .filter(|v| v.is_finite() && v.fract() == 0.0 && (1.0..=100.0).contains(v));
            match valid {
                Some(v) => Ok(v as u8),
                None => Err(ToolError::new(
                    "priority_out_of_range",
                    "priority must be an integer within 1..=100",
                )
                .with_field("priority")),
            }
        }
        Some(_) => Err(invalid_params("priority must be a number").with_field("priority")),
    }
}

fn valid_utterance_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_UTTERANCE_ID_BYTES
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
}

fn check_secret_scan(field: &'static str, text: &str) -> Result<(), ToolError> {
    let findings = scan_text_strict(text);
    if let Some(first) = findings.first() {
        // Never echo the rejected text or masked preview; only the rule id is safe.
        return Err(ToolError::new(
            "secret_detected",
            format!("secret-like content detected (rule: {})", first.rule_id),
        )
        .with_field(field));
    }
    Ok(())
}

/// Validate raw JSON arguments for a tool name. Pure and side-effect free.
pub fn validate_tool(tool: &str, args: &Value) -> Result<Intent, ToolError> {
    if !TOOL_NAMES.contains(&tool) {
        return Err(
            ToolError::new("unknown_tool", format!("unknown tool '{tool}'"))
                .with_field("name")
                .with_allowed(TOOL_NAMES),
        );
    }
    let Value::Object(args) = args else {
        return Err(invalid_params("arguments must be a JSON object"));
    };

    match tool {
        "express_emotion" => {
            check_keys(args, &["emotion", "intensity", "hold_sec"])?;
            let emotion_raw = required_str(args, "emotion")?;
            let emotion = enum_field(emotion_raw, "emotion", EMOTIONS, "unsupported_emotion")?;
            let intensity = bounded_number(
                args,
                "intensity",
                crate::catalog::DEFAULT_INTENSITY,
                0.0,
                1.0,
                "intensity_out_of_range",
            )?;
            let hold_sec = bounded_number(
                args,
                "hold_sec",
                crate::catalog::DEFAULT_HOLD_SEC,
                0.2,
                30.0,
                "duration_out_of_range",
            )?;
            Ok(Intent::ExpressEmotion {
                emotion,
                intensity,
                hold_sec,
            })
        }
        "play_gesture" => {
            check_keys(args, &["gesture", "priority"])?;
            let gesture_raw = required_str(args, "gesture")?;
            let gesture = enum_field(gesture_raw, "gesture", GESTURES, "unsupported_gesture")?;
            let priority = optional_priority(args, crate::catalog::DEFAULT_GESTURE_PRIORITY)?;
            Ok(Intent::PlayGesture { gesture, priority })
        }
        "look_at" => {
            check_keys(args, &["target", "duration_sec"])?;
            let target_raw = required_str(args, "target")?;
            let target = enum_field(
                target_raw,
                "target",
                LOOK_TARGETS,
                "unsupported_look_target",
            )?;
            let duration_sec = bounded_number(
                args,
                "duration_sec",
                crate::catalog::DEFAULT_DURATION_SEC,
                0.2,
                30.0,
                "duration_out_of_range",
            )?;
            Ok(Intent::LookAt {
                target,
                duration_sec,
            })
        }
        "speak" => {
            check_keys(args, &["utterance_id", "text", "interrupt", "emotion_hint"])?;
            let utterance_id = required_str(args, "utterance_id")?.to_owned();
            if !valid_utterance_id(&utterance_id) {
                return Err(ToolError::new(
                    "invalid_utterance_id",
                    "utterance_id must match ^[A-Za-z0-9._:-]{1,64}$",
                )
                .with_field("utterance_id"));
            }
            let text = required_str(args, "text")?.to_owned();
            if text.trim().is_empty() {
                return Err(
                    ToolError::new("empty_text", "text must not be empty after trim")
                        .with_field("text"),
                );
            }
            if text.len() > MAX_TEXT_BYTES {
                return Err(ToolError::new(
                    "text_too_long",
                    format!("text exceeds {MAX_TEXT_BYTES} UTF-8 bytes"),
                )
                .with_field("text"));
            }
            if text.chars().any(char::is_control) {
                return Err(
                    invalid_params("text must not contain control characters").with_field("text")
                );
            }
            let interrupt = match args.get("interrupt") {
                None => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => {
                    return Err(
                        invalid_params("interrupt must be a boolean").with_field("interrupt")
                    )
                }
            };
            let emotion_hint = match args.get("emotion_hint") {
                None => None,
                Some(Value::String(raw)) => Some(enum_field(
                    raw,
                    "emotion_hint",
                    EMOTIONS,
                    "unsupported_emotion",
                )?),
                Some(_) => {
                    return Err(
                        invalid_params("emotion_hint must be a string").with_field("emotion_hint")
                    )
                }
            };
            // Secret scan runs after type/enum/string checks (spec §5.3 validation order).
            check_secret_scan("utterance_id", &utterance_id)?;
            check_secret_scan("text", &text)?;
            Ok(Intent::Speak {
                utterance_id,
                text,
                interrupt,
                emotion_hint,
            })
        }
        "idle" => {
            check_keys(args, &["mood_posture"])?;
            let posture_raw = required_str(args, "mood_posture")?;
            let mood_posture = enum_field(
                posture_raw,
                "mood_posture",
                MOOD_POSTURES,
                "unsupported_mood_posture",
            )?;
            Ok(Intent::Idle { mood_posture })
        }
        _ => unreachable!("tool names were checked above"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_are_applied() {
        let intent = validate_tool("express_emotion", &json!({"emotion": "happy"})).unwrap();
        assert_eq!(
            intent,
            Intent::ExpressEmotion {
                emotion: "happy",
                intensity: 0.7,
                hold_sec: 3.0
            }
        );
        let intent = validate_tool("play_gesture", &json!({"gesture": "wave"})).unwrap();
        assert_eq!(
            intent,
            Intent::PlayGesture {
                gesture: "wave",
                priority: 50
            }
        );
    }

    #[test]
    fn rejects_non_object_and_extra_fields() {
        let err = validate_tool("idle", &json!([])).unwrap_err();
        assert_eq!(err.code, "invalid_params");
        let err = validate_tool("idle", &json!({"mood_posture": "neutral", "x": 1})).unwrap_err();
        assert_eq!(err.code, "invalid_params");
    }

    #[test]
    fn synthetic_secret_fixture_is_rejected_without_echo() {
        let synthetic = format!(
            "api_key = {}",
            ["Zx9", "Qw8", "Er7", "Ty6", "Ui5", "Op4", "As3", "Df2"].concat()
        );
        let err =
            validate_tool("speak", &json!({"utterance_id": "u1", "text": synthetic})).unwrap_err();
        assert_eq!(err.code, "secret_detected");
        assert!(!err.message.contains("api_key"));
        assert!(!err.message.contains("Zx9"));
    }
}
