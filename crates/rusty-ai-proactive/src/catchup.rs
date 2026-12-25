use crate::error::ProactiveError;
use rusty_ai_db::{CatchUpDecision, CatchUpRequest, StateDb};

/// Default single-slot catch-up grace window (6 hours).
pub const DEFAULT_GRACE_WINDOW_MS: i64 = 6 * 3_600_000;

/// Perform single-slot crash/sleep recovery and claim at most one newest pending slot.
pub fn recover_and_claim(
    db: &mut StateDb,
    job_name: &str,
    now_ms: i64,
    grace_window_ms: i64,
    owed_slots_ms: Vec<i64>,
) -> Result<CatchUpDecision, ProactiveError> {
    Ok(db.recover_and_claim_slot(CatchUpRequest {
        job_name: job_name.to_owned(),
        now_ms,
        grace_window_ms,
        owed_slots_ms,
    })?)
}

/// Compute hourly/daily owed slot timestamps within `(last_seen_ms, now_ms]` given an interval.
pub fn compute_owed_slots(last_seen_ms: i64, now_ms: i64, interval_ms: i64) -> Vec<i64> {
    if interval_ms <= 0 || now_ms <= last_seen_ms {
        return Vec::new();
    }
    let mut slots = Vec::new();
    let mut next = ((last_seen_ms / interval_ms) + 1) * interval_ms;
    while next <= now_ms {
        slots.push(next);
        next = next.saturating_add(interval_ms);
        if slots.len() >= 100 {
            break;
        }
    }
    slots
}

pub fn format_catchup_note(decision: &CatchUpDecision) -> Option<String> {
    let mut parts = Vec::new();
    if !decision.stranded_dispatching_ids.is_empty() {
        parts.push(format!(
            "marked {} dispatching run(s) stranded: {:?}",
            decision.stranded_dispatching_ids.len(),
            decision.stranded_dispatching_ids
        ));
    }
    if !decision.collapsed_pending_ids.is_empty() {
        parts.push(format!(
            "collapsed {} older pending run(s)",
            decision.collapsed_pending_ids.len()
        ));
    }
    if !decision.expired_pending_ids.is_empty() {
        parts.push(format!(
            "expired {} stale pending run(s)",
            decision.expired_pending_ids.len()
        ));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("; "))
    }
}
