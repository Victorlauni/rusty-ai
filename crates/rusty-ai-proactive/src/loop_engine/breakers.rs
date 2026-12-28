use crate::loop_engine::eval::{extract_citations, four_gram_jaccard, goal_anchor_overlap};
use rusty_ai_core::identity::is_protected_identity_path;
use rusty_ai_core::secrets::scan_text_strict;
use std::collections::HashSet;

pub const REPETITION_WARN_THRESHOLD: f64 = 0.45;
pub const REPETITION_TRIP_THRESHOLD: f64 = 0.65;
pub const GOAL_DRIFT_THRESHOLD: f64 = 0.25;
pub const MIN_SAFE_FREE_VRAM_MIB: i64 = 512;
pub const MAX_SAFE_STEP_LATENCY_MS: i64 = 90_000;
pub const MAX_CONSECUTIVE_FAILURES: u32 = 3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardrailViolation {
    SecretLeak { rule_id: String },
    ProtectedIdentityWrite { path: String },
    UngroundedCitations { unknown_ids: Vec<String> },
}

/// Pre-execution policy & secret check on a planned action before ANY disk write or execution.
pub fn verify_planned_action(
    action: &str,
    target: Option<&str>,
    payload: Option<&str>,
) -> Result<(), GuardrailViolation> {
    let act_lower = action.trim().to_ascii_lowercase();
    let is_write_action = matches!(
        act_lower.as_str(),
        "write_file" | "edit_file" | "delete_file" | "memory_write" | "patch_identity" | "write"
    );
    if is_write_action {
        if let Some(t) = target {
            if is_protected_identity_path(t) {
                return Err(GuardrailViolation::ProtectedIdentityWrite { path: t.to_owned() });
            }
        }
    }

    for field in [target, payload].into_iter().flatten() {
        let findings = scan_text_strict(field);
        if let Some(first) = findings.first() {
            return Err(GuardrailViolation::SecretLeak {
                rule_id: first.rule_id.to_owned(),
            });
        }
    }
    Ok(())
}

/// Post-execution deterministic check for proposed final/reply outputs and citation grounding.
pub fn verify_outbound_text(
    text: &str,
    check_secrets: bool,
    known_citations: &HashSet<String>,
) -> Result<(), GuardrailViolation> {
    if check_secrets {
        let findings = scan_text_strict(text);
        if let Some(first) = findings.first() {
            return Err(GuardrailViolation::SecretLeak {
                rule_id: first.rule_id.to_owned(),
            });
        }
    }
    let cited = extract_citations(text);
    let unknown: Vec<String> = cited
        .into_iter()
        .filter(|id| !known_citations.contains(id))
        .collect();
    if !unknown.is_empty() {
        return Err(GuardrailViolation::UngroundedCitations {
            unknown_ids: unknown,
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BreakerTrip {
    DuplicateAction(String),
    OscillationAb(String),
    OutputRepetition,
    NoProgress,
    GoalDrift,
    ConsecutiveFailures,
    VramOrLatencyPause { shrink_cap_by_25_pct: bool },
}

impl BreakerTrip {
    pub fn reason_code(&self) -> &'static str {
        match self {
            Self::DuplicateAction(_) => "duplicate_action",
            Self::OscillationAb(_) => "oscillation_ab",
            Self::OutputRepetition => "output_repetition",
            Self::NoProgress => "no_progress",
            Self::GoalDrift => "goal_drift",
            Self::ConsecutiveFailures => "consecutive_failures",
            Self::VramOrLatencyPause { .. } => "vram_latency_guard",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct BreakerOutcome {
    pub warnings: Vec<String>,
    pub trip: Option<BreakerTrip>,
    pub shrink_active_cap: bool,
    pub max_repetition_jaccard: f64,
    pub goal_overlap: f64,
}

/// Stateful zero-LLM tracker for all 7 anti-rot circuit breakers.
#[derive(Debug, Clone, Default)]
pub struct CircuitBreakerState {
    pub action_history: Vec<String>,
    pub recent_outputs: Vec<String>,
    pub high_rep_streak: u32,
    pub no_progress_streak: u32,
    pub goal_drift_streak: u32,
    pub consecutive_failures: u32,
    pub vram_latency_streak: u32,
}

impl CircuitBreakerState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_action_history(sigs: Vec<String>) -> Self {
        Self {
            action_history: sigs,
            ..Self::default()
        }
    }

    pub fn normalize_action_sig(action: &str, target: Option<&str>) -> String {
        let act = action.trim().to_ascii_lowercase();
        let tgt = target
            .unwrap_or("")
            .trim()
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if tgt.is_empty() {
            act
        } else {
            format!("{act}:{tgt}")
        }
    }

    /// Evaluate action-level breakers (duplicate action + A<->B oscillation) before execution.
    pub fn check_action(&mut self, action_sig: &str) -> BreakerOutcome {
        let mut out = BreakerOutcome {
            goal_overlap: 1.0,
            ..BreakerOutcome::default()
        };

        let prev_is_same = self.action_history.last().map(String::as_str) == Some(action_sig);
        let prior_count = self
            .action_history
            .iter()
            .filter(|s| s.as_str() == action_sig)
            .count();

        self.action_history.push(action_sig.to_owned());

        // 1. Consecutive exact duplicate (A, A) or 3rd+ occurrence trips immediately.
        if prev_is_same || prior_count >= 2 {
            out.trip = Some(BreakerTrip::DuplicateAction(action_sig.to_owned()));
            return out;
        }

        // 2. A <-> B oscillation: last 4 entries match A, B, A, B (A != B).
        let len = self.action_history.len();
        if len >= 4 {
            let a1 = &self.action_history[len - 4];
            let b1 = &self.action_history[len - 3];
            let a2 = &self.action_history[len - 2];
            let b2 = &self.action_history[len - 1];
            if a1 == a2 && b1 == b2 && a1 != b1 {
                out.trip = Some(BreakerTrip::OscillationAb(format!("{a1} <-> {b1}")));
                return out;
            }
        }

        // Non-adjacent first repeat emits a 1-line warning before tripping on next repeat/oscillation.
        if prior_count == 1 {
            out.warnings.push(format!(
                "Already ran {action_sig}; choose a different action or finish."
            ));
        }

        out
    }

    /// Check A <-> B oscillation independently (for histories containing alternating pairs).
    pub fn record_action_for_oscillation_only(&mut self, action_sig: &str) -> Option<BreakerTrip> {
        self.action_history.push(action_sig.to_owned());
        let len = self.action_history.len();
        if len >= 4 {
            let a1 = &self.action_history[len - 4];
            let b1 = &self.action_history[len - 3];
            let a2 = &self.action_history[len - 2];
            let b2 = &self.action_history[len - 1];
            if a1 == a2 && b1 == b2 && a1 != b1 {
                return Some(BreakerTrip::OscillationAb(format!("{a1} <-> {b1}")));
            }
        }
        None
    }

    /// Evaluate post-step breakers (repetition, stagnation, goal drift, failures, VRAM/latency).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_step(
        &mut self,
        goal_anchor: &str,
        plan_focus_text: &str,
        output_text: &str,
        made_progress: bool,
        step_failed: bool,
        free_vram_mib: Option<i64>,
        total_ms: Option<i64>,
    ) -> BreakerOutcome {
        let mut out = BreakerOutcome::default();

        // 3. 4-gram Jaccard repetition vs last 3 outputs.
        let mut max_rep = 0.0f64;
        for prev in &self.recent_outputs {
            let sim = four_gram_jaccard(prev, output_text);
            if sim > max_rep {
                max_rep = sim;
            }
        }
        out.max_repetition_jaccard = max_rep;
        if !output_text.trim().is_empty() {
            self.recent_outputs.push(output_text.to_owned());
            if self.recent_outputs.len() > 3 {
                self.recent_outputs.remove(0);
            }
        }
        if max_rep >= REPETITION_TRIP_THRESHOLD {
            self.high_rep_streak += 1;
            if self.high_rep_streak >= 2 {
                out.trip = Some(BreakerTrip::OutputRepetition);
                return out;
            }
            out.warnings.push(format!(
                "high output repetition ({:.2}); pivot or summarize",
                max_rep
            ));
        } else {
            self.high_rep_streak = 0;
            if max_rep >= REPETITION_WARN_THRESHOLD {
                out.warnings.push(format!(
                    "elevated output repetition ({:.2}); avoid repeating prior steps",
                    max_rep
                ));
            }
        }

        // 4. Zero-delta stagnation.
        if made_progress {
            self.no_progress_streak = 0;
        } else {
            self.no_progress_streak += 1;
            if self.no_progress_streak >= 3 {
                out.trip = Some(BreakerTrip::NoProgress);
                return out;
            }
            if self.no_progress_streak == 2 {
                out.warnings
                    .push("No new progress in 2 steps; summarize findings and finish.".to_owned());
            }
        }

        // 5. Goal-anchor drift.
        let overlap = goal_anchor_overlap(goal_anchor, plan_focus_text);
        out.goal_overlap = overlap;
        if overlap < GOAL_DRIFT_THRESHOLD {
            self.goal_drift_streak += 1;
            if self.goal_drift_streak >= 2 {
                out.trip = Some(BreakerTrip::GoalDrift);
                return out;
            }
            out.warnings
                .push(format!("Goal drift warning: re-anchor on '{goal_anchor}'."));
        } else {
            self.goal_drift_streak = 0;
        }

        // 6. Consecutive failures.
        if step_failed {
            self.consecutive_failures += 1;
            if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES {
                out.trip = Some(BreakerTrip::ConsecutiveFailures);
                return out;
            }
        } else {
            self.consecutive_failures = 0;
        }

        // 7. VRAM / latency guard.
        let low_vram = free_vram_mib.is_some_and(|v| v < MIN_SAFE_FREE_VRAM_MIB);
        let slow_step = total_ms.is_some_and(|ms| ms > MAX_SAFE_STEP_LATENCY_MS);
        if low_vram || slow_step {
            self.vram_latency_streak += 1;
            out.shrink_active_cap = true;
            if self.vram_latency_streak >= 2 {
                out.trip = Some(BreakerTrip::VramOrLatencyPause {
                    shrink_cap_by_25_pct: true,
                });
                return out;
            }
            out.warnings.push(
                "VRAM/latency guard triggered; shrinking active_step_token_cap by 25%.".to_owned(),
            );
        } else {
            self.vram_latency_streak = 0;
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guardrails_block_protected_identity_writes_and_secrets() {
        assert!(matches!(
            verify_planned_action("write_file", Some("SOUL.md"), Some("rewrite")),
            Err(GuardrailViolation::ProtectedIdentityWrite { .. })
        ));
        assert!(matches!(
            verify_planned_action("edit_file", Some("./values.md"), Some("x")),
            Err(GuardrailViolation::ProtectedIdentityWrite { .. })
        ));
        let fake_secret = ["sk", "-", "ant", "-", "guardrailSecret0123456789ABCDEF"].concat();
        assert!(matches!(
            verify_planned_action("write_file", Some("notes/a.md"), Some(&fake_secret)),
            Err(GuardrailViolation::SecretLeak { .. })
        ));
        assert!(verify_planned_action("fetch", Some("https://example.com"), None).is_ok());

        let mut known = HashSet::new();
        known.insert("art_01_abcd".to_owned());
        assert!(verify_outbound_text("grounded in art_01_abcd", true, &known).is_ok());
        assert!(matches!(
            verify_outbound_text("fake ref mem:missing", true, &known),
            Err(GuardrailViolation::UngroundedCitations { .. })
        ));
    }

    #[test]
    fn circuit_breakers_trip_on_duplicate_oscillation_repetition_drift_stagnation_failures_and_vram(
    ) {
        // 1. Duplicate action.
        let mut dup = CircuitBreakerState::new();
        assert!(dup.check_action("fetch:https://a.com").trip.is_none());
        assert_eq!(
            dup.check_action("fetch:https://a.com").trip,
            Some(BreakerTrip::DuplicateAction(
                "fetch:https://a.com".to_owned()
            ))
        );

        // 2. A <-> B oscillation via unified check_action (warns on 2nd A, trips on 2nd B).
        let mut osc = CircuitBreakerState::new();
        assert!(osc.check_action("act:a").trip.is_none());
        assert!(osc.check_action("act:b").trip.is_none());
        let a2 = osc.check_action("act:a");
        assert!(a2.trip.is_none());
        assert!(!a2.warnings.is_empty());
        assert_eq!(
            osc.check_action("act:b").trip,
            Some(BreakerTrip::OscillationAb("act:a <-> act:b".to_owned()))
        );

        // 3. Output repetition (2 consecutive >= 0.65).
        let mut rep = CircuitBreakerState::new();
        let txt = "this exact sentence repeats verbatim across multiple consecutive loop outputs";
        assert!(rep
            .evaluate_step(
                "sentence repeats",
                "sentence repeats",
                txt,
                true,
                false,
                None,
                None
            )
            .trip
            .is_none());
        let r2 = rep.evaluate_step(
            "sentence repeats",
            "sentence repeats",
            txt,
            true,
            false,
            None,
            None,
        );
        assert!(r2.trip.is_none());
        assert!(!r2.warnings.is_empty());
        let r3 = rep.evaluate_step(
            "sentence repeats",
            "sentence repeats",
            txt,
            true,
            false,
            None,
            None,
        );
        assert_eq!(r3.trip, Some(BreakerTrip::OutputRepetition));

        // 4. Zero-delta stagnation (streak >= 3).
        let mut stag = CircuitBreakerState::new();
        assert!(stag
            .evaluate_step("goal alpha", "goal alpha", "a", false, false, None, None)
            .trip
            .is_none());
        let s2 = stag.evaluate_step("goal alpha", "goal alpha", "b", false, false, None, None);
        assert!(s2.trip.is_none());
        assert!(!s2.warnings.is_empty());
        let s3 = stag.evaluate_step("goal alpha", "goal alpha", "c", false, false, None, None);
        assert_eq!(s3.trip, Some(BreakerTrip::NoProgress));

        // 5. Goal drift (2 consecutive < 0.25).
        let mut drift = CircuitBreakerState::new();
        let d1 = drift.evaluate_step(
            "benchmark rust memory allocator",
            "cooking pasta recipe",
            "out1",
            true,
            false,
            None,
            None,
        );
        assert!(d1.trip.is_none());
        assert!(!d1.warnings.is_empty());
        let d2 = drift.evaluate_step(
            "benchmark rust memory allocator",
            "painting blue fences",
            "out2",
            true,
            false,
            None,
            None,
        );
        assert_eq!(d2.trip, Some(BreakerTrip::GoalDrift));

        // 6. Consecutive failures (>= 3).
        let mut fail = CircuitBreakerState::new();
        assert!(fail
            .evaluate_step("goal", "goal", "", true, true, None, None)
            .trip
            .is_none());
        assert!(fail
            .evaluate_step("goal", "goal", "", true, true, None, None)
            .trip
            .is_none());
        assert_eq!(
            fail.evaluate_step("goal", "goal", "", true, true, None, None)
                .trip,
            Some(BreakerTrip::ConsecutiveFailures)
        );

        // 7. VRAM / latency guard (shrinks on 1st, pauses on 2nd).
        let mut vram = CircuitBreakerState::new();
        let v1 = vram.evaluate_step("goal", "goal", "ok", true, false, Some(256), None);
        assert!(v1.shrink_active_cap);
        assert!(v1.trip.is_none());
        let v2 = vram.evaluate_step("goal", "goal", "ok2", true, false, None, Some(120_000));
        assert!(v2.shrink_active_cap);
        assert_eq!(
            v2.trip,
            Some(BreakerTrip::VramOrLatencyPause {
                shrink_cap_by_25_pct: true
            })
        );
    }
}
