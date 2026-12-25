use crate::error::SupervisorError;
use crate::identity::atomic_write_private_json;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;
use uuid::Uuid;

pub const CRASH_WINDOW_MS: i64 = 15 * 60 * 1_000;
pub const MAX_FAILURES_IN_WINDOW: usize = 6;
pub const BASE_BACKOFF_MS: u64 = 1_000;
pub const MAX_BACKOFF_MS: u64 = 30_000;
pub const JITTER_FRACTION: f64 = 0.20;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrashBrakeState {
    pub fingerprint: String,
    #[serde(default)]
    pub failure_timestamps_ms: Vec<i64>,
    #[serde(default)]
    pub tripped: bool,
    #[serde(default)]
    pub tripped_at_ms: Option<i64>,
    #[serde(default)]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrakeCheck {
    Allow { reset_reason: Option<&'static str> },
    Tripped { failures_in_window: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailureOutcome {
    pub failures_in_window: usize,
    pub tripped: bool,
    pub backoff_ms: u64,
}

pub fn compute_release_fingerprint(
    release_id: &str,
    base_model_sha256: &str,
    adapter_sha256: Option<&str>,
    llama_bin: Option<&Path>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(release_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(base_model_sha256.to_ascii_lowercase().as_bytes());
    hasher.update(b"\0");
    if let Some(a) = adapter_sha256 {
        hasher.update(a.to_ascii_lowercase().as_bytes());
    }
    hasher.update(b"\0");
    if let Some(bin) = llama_bin {
        hasher.update(bin.to_string_lossy().as_bytes());
        if let Ok(meta) = fs::metadata(bin) {
            hasher.update(meta.len().to_le_bytes());
            if let Ok(modified) = meta.modified() {
                if let Ok(dur) = modified.duration_since(UNIX_EPOCH) {
                    hasher.update(dur.as_secs().to_le_bytes());
                }
            }
        }
    }
    hex::encode(hasher.finalize())
}

impl CrashBrakeState {
    pub fn new(fingerprint: String) -> Self {
        Self {
            fingerprint,
            failure_timestamps_ms: Vec::new(),
            tripped: false,
            tripped_at_ms: None,
            last_error: None,
        }
    }

    pub fn load(path: &Path) -> Result<Option<Self>, SupervisorError> {
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(path)?;
        if raw.trim().is_empty() {
            return Ok(None);
        }
        Ok(Some(serde_json::from_str(&raw)?))
    }

    pub fn save(&self, path: &Path) -> Result<(), SupervisorError> {
        atomic_write_private_json(path, self)
    }

    pub fn prune_window(&mut self, now_ms: i64) {
        let cutoff = now_ms.saturating_sub(CRASH_WINDOW_MS);
        self.failure_timestamps_ms.retain(|&ts| ts >= cutoff);
    }

    pub fn check(&mut self, current_fingerprint: &str, now_ms: i64, force: bool) -> BrakeCheck {
        if self.fingerprint != current_fingerprint {
            self.fingerprint = current_fingerprint.to_owned();
            self.failure_timestamps_ms.clear();
            self.tripped = false;
            self.tripped_at_ms = None;
            self.last_error = None;
            return BrakeCheck::Allow {
                reset_reason: Some("fingerprint_changed"),
            };
        }
        if force {
            self.failure_timestamps_ms.clear();
            self.tripped = false;
            self.tripped_at_ms = None;
            self.last_error = None;
            return BrakeCheck::Allow {
                reset_reason: Some("force_override"),
            };
        }
        self.prune_window(now_ms);
        if self.tripped {
            return BrakeCheck::Tripped {
                failures_in_window: self.failure_timestamps_ms.len(),
            };
        }
        BrakeCheck::Allow { reset_reason: None }
    }

    /// Record a failure with deterministic jitter in `[-1.0, 1.0]` for testing.
    pub fn record_failure_with_jitter(
        &mut self,
        now_ms: i64,
        error: Option<String>,
        jitter_unit: f64,
    ) -> FailureOutcome {
        self.prune_window(now_ms);
        self.failure_timestamps_ms.push(now_ms);
        self.last_error = error;
        let failures_in_window = self.failure_timestamps_ms.len();
        if failures_in_window >= MAX_FAILURES_IN_WINDOW {
            self.tripped = true;
            self.tripped_at_ms = Some(now_ms);
            return FailureOutcome {
                failures_in_window,
                tripped: true,
                backoff_ms: MAX_BACKOFF_MS,
            };
        }
        let exp = (failures_in_window.saturating_sub(1)).min(10) as u32;
        let base = BASE_BACKOFF_MS
            .saturating_mul(1u64 << exp)
            .min(MAX_BACKOFF_MS);
        let clamped = jitter_unit.clamp(-1.0, 1.0);
        let factor = 1.0 + clamped * JITTER_FRACTION;
        let backoff_ms = ((base as f64) * factor).round().max(0.0) as u64;
        FailureOutcome {
            failures_in_window,
            tripped: false,
            backoff_ms: backoff_ms.min((MAX_BACKOFF_MS as f64 * (1.0 + JITTER_FRACTION)) as u64),
        }
    }

    pub fn record_failure(&mut self, now_ms: i64, error: Option<String>) -> FailureOutcome {
        let bytes = Uuid::new_v4().into_bytes();
        let raw = u16::from_le_bytes([bytes[0], bytes[1]]) as f64;
        let jitter_unit = (raw / (u16::MAX as f64)) * 2.0 - 1.0;
        self.record_failure_with_jitter(now_ms, error, jitter_unit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn backoff_jitter_window_expiry_and_six_failure_trip() {
        let mut state = CrashBrakeState::new("fp-a".to_owned());
        let t0 = 1_000_000;

        let f1 = state.record_failure_with_jitter(t0, Some("err1".to_owned()), 0.0);
        assert_eq!(f1.backoff_ms, 1_000);
        assert!(!f1.tripped);

        let f2 = state.record_failure_with_jitter(t0 + 1_000, None, -1.0);
        assert_eq!(f2.backoff_ms, 1_600); // 2000 * 0.8

        let f3 = state.record_failure_with_jitter(t0 + 2_000, None, 1.0);
        assert_eq!(f3.backoff_ms, 4_800); // 4000 * 1.2

        let f4 = state.record_failure_with_jitter(t0 + 3_000, None, 0.0);
        assert_eq!(f4.backoff_ms, 8_000);

        let f5 = state.record_failure_with_jitter(t0 + 4_000, None, 0.0);
        assert_eq!(f5.backoff_ms, 16_000);
        assert!(!f5.tripped);

        let f6 = state.record_failure_with_jitter(t0 + 5_000, Some("fatal".to_owned()), 0.0);
        assert_eq!(f6.failures_in_window, 6);
        assert!(f6.tripped);

        // Stays tripped even after window expires until fingerprint changes or --force.
        assert!(matches!(
            state.check("fp-a", t0 + CRASH_WINDOW_MS + 60_000, false),
            BrakeCheck::Tripped { .. }
        ));

        // --force resets.
        assert_eq!(
            state.check("fp-a", t0 + 10_000, true),
            BrakeCheck::Allow {
                reset_reason: Some("force_override")
            }
        );
        assert!(!state.tripped);
        assert!(state.failure_timestamps_ms.is_empty());

        // Old failures expire out of 15-minute window.
        state.record_failure_with_jitter(t0, None, 0.0);
        assert_eq!(state.failure_timestamps_ms.len(), 1);
        state.prune_window(t0 + CRASH_WINDOW_MS + 1);
        assert!(state.failure_timestamps_ms.is_empty());

        // Trip again, then fingerprint change resets.
        for i in 0..MAX_FAILURES_IN_WINDOW {
            state.record_failure_with_jitter(t0 + i as i64 * 1000, None, 0.0);
        }
        assert!(state.tripped);
        assert_eq!(
            state.check("fp-b", t0 + 10_000, false),
            BrakeCheck::Allow {
                reset_reason: Some("fingerprint_changed")
            }
        );
        assert!(!state.tripped);
    }

    #[test]
    fn persists_and_loads_state_json() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("data").join("crash-brake.json");
        let mut state = CrashBrakeState::new("fp-persist".to_owned());
        state.record_failure_with_jitter(5_000, Some("boom".to_owned()), 0.5);
        state.save(&path).unwrap();

        let loaded = CrashBrakeState::load(&path).unwrap().unwrap();
        assert_eq!(loaded, state);
    }
}
