use rusty_ai_db::loops::{LoopMode, LoopRun, LoopStatus};
use serde::{Deserialize, Serialize};

pub const MAX_GOAL_ANCHOR_CHARS: usize = 300;
pub const MAX_LOCKED_CONSTRAINTS: usize = 8;
pub const MAX_VERIFIED_FACTS: usize = 16;
pub const MAX_OPEN_QUESTIONS: usize = 6;
pub const MAX_COMPLETED_DIGESTS: usize = 8;
pub const MAX_PROMPT_ARTIFACTS: usize = 12;
pub const MAX_DIGEST_TAKEAWAY_CHARS: usize = 240;
pub const MAX_ARTIFACT_SUMMARY_CHARS: usize = 200;

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_owned();
    }
    trimmed.chars().take(max_chars).collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactPointer {
    pub artifact_id: String,
    pub step_index: u32,
    pub kind: String,
    pub rel_path: String,
    pub sha256_8: String,
    pub total_bytes: usize,
    pub total_lines: usize,
    pub summary_1line: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepDigest {
    pub step_index: u32,
    pub action_sig: String,
    pub outcome: String,
    pub takeaway: String,
    #[serde(default)]
    pub artifact_ids: Vec<String>,
}

/// Strictly bounded working memory serialized into Step 1's DynamicSuffix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkingMemory {
    pub goal_anchor: String,
    #[serde(default)]
    pub locked_constraints: Vec<String>,
    #[serde(default)]
    pub verified_facts: Vec<String>,
    #[serde(default)]
    pub open_questions: Vec<String>,
    #[serde(default)]
    pub completed_digests: Vec<StepDigest>,
    #[serde(default)]
    pub artifacts: Vec<ArtifactPointer>,
    #[serde(default)]
    pub rolling_chat_summary: Option<String>,
    #[serde(default)]
    pub compacted_through_turn: u32,
}

impl WorkingMemory {
    pub fn new(goal_anchor: &str) -> Self {
        Self {
            goal_anchor: truncate_chars(goal_anchor, MAX_GOAL_ANCHOR_CHARS),
            locked_constraints: Vec::new(),
            verified_facts: Vec::new(),
            open_questions: Vec::new(),
            completed_digests: Vec::new(),
            artifacts: Vec::new(),
            rolling_chat_summary: None,
            compacted_through_turn: 0,
        }
    }

    pub fn add_locked_constraint(&mut self, constraint: &str) {
        let val = constraint.trim();
        if val.is_empty() || self.locked_constraints.iter().any(|c| c == val) {
            return;
        }
        if self.locked_constraints.len() < MAX_LOCKED_CONSTRAINTS {
            self.locked_constraints.push(val.to_owned());
        }
    }

    pub fn add_verified_fact(&mut self, fact: &str) -> bool {
        let val = fact.trim();
        if val.is_empty() || self.verified_facts.iter().any(|f| f == val) {
            return false;
        }
        self.verified_facts.push(val.to_owned());
        while self.verified_facts.len() > MAX_VERIFIED_FACTS {
            self.verified_facts.remove(0);
        }
        true
    }

    pub fn add_open_question(&mut self, question: &str) {
        let val = question.trim();
        if val.is_empty() || self.open_questions.iter().any(|q| q == val) {
            return;
        }
        self.open_questions.push(val.to_owned());
        while self.open_questions.len() > MAX_OPEN_QUESTIONS {
            self.open_questions.remove(0);
        }
    }

    pub fn push_digest(&mut self, mut digest: StepDigest) {
        digest.takeaway = truncate_chars(&digest.takeaway, MAX_DIGEST_TAKEAWAY_CHARS);
        self.completed_digests.push(digest);
        while self.completed_digests.len() > MAX_COMPLETED_DIGESTS {
            self.completed_digests.remove(0);
        }
    }

    pub fn push_artifact(&mut self, mut pointer: ArtifactPointer) {
        pointer.summary_1line = truncate_chars(&pointer.summary_1line, MAX_ARTIFACT_SUMMARY_CHARS);
        self.artifacts
            .retain(|a| a.artifact_id != pointer.artifact_id);
        self.artifacts.push(pointer);
        while self.artifacts.len() > MAX_PROMPT_ARTIFACTS {
            self.artifacts.remove(0);
        }
    }

    pub fn enforce_bounds(&mut self) {
        self.goal_anchor = truncate_chars(&self.goal_anchor, MAX_GOAL_ANCHOR_CHARS);
        self.locked_constraints.truncate(MAX_LOCKED_CONSTRAINTS);
        if self.verified_facts.len() > MAX_VERIFIED_FACTS {
            let drop_n = self.verified_facts.len() - MAX_VERIFIED_FACTS;
            self.verified_facts.drain(0..drop_n);
        }
        if self.open_questions.len() > MAX_OPEN_QUESTIONS {
            let drop_n = self.open_questions.len() - MAX_OPEN_QUESTIONS;
            self.open_questions.drain(0..drop_n);
        }
        if self.completed_digests.len() > MAX_COMPLETED_DIGESTS {
            let drop_n = self.completed_digests.len() - MAX_COMPLETED_DIGESTS;
            self.completed_digests.drain(0..drop_n);
        }
        for d in &mut self.completed_digests {
            d.takeaway = truncate_chars(&d.takeaway, MAX_DIGEST_TAKEAWAY_CHARS);
        }
        if self.artifacts.len() > MAX_PROMPT_ARTIFACTS {
            let drop_n = self.artifacts.len() - MAX_PROMPT_ARTIFACTS;
            self.artifacts.drain(0..drop_n);
        }
        for a in &mut self.artifacts {
            a.summary_1line = truncate_chars(&a.summary_1line, MAX_ARTIFACT_SUMMARY_CHARS);
        }
    }

    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(raw: &str) -> Result<Self, serde_json::Error> {
        let mut wm: Self = serde_json::from_str(raw)?;
        wm.enforce_bounds();
        Ok(wm)
    }

    /// Render a compact, deterministic text snapshot for Step 1's DynamicSuffix.
    pub fn render_snapshot(&self, version: u32) -> String {
        let mut lines = vec![
            format!("=== WORKING MEMORY (LoopState v{version}) ==="),
            format!("Goal anchor: {}", self.goal_anchor),
        ];
        if !self.locked_constraints.is_empty() {
            lines.push("Locked constraints:".to_owned());
            for c in &self.locked_constraints {
                lines.push(format!("- {c}"));
            }
        }
        if !self.verified_facts.is_empty() {
            lines.push("Verified facts:".to_owned());
            for f in &self.verified_facts {
                lines.push(format!("- {f}"));
            }
        }
        if !self.open_questions.is_empty() {
            lines.push("Open questions:".to_owned());
            for q in &self.open_questions {
                lines.push(format!("- {q}"));
            }
        }
        if let Some(ref summary) = self.rolling_chat_summary {
            if !summary.trim().is_empty() {
                lines.push(format!(
                    "Rolling summary (through turn {}): {}",
                    self.compacted_through_turn,
                    summary.trim()
                ));
            }
        }
        if !self.artifacts.is_empty() {
            lines.push("=== ARTIFACT POINTERS ===".to_owned());
            for a in &self.artifacts {
                lines.push(format!(
                    "- {} (step {}, {}, {} B, {} lines): {}",
                    a.artifact_id,
                    a.step_index,
                    a.kind,
                    a.total_bytes,
                    a.total_lines,
                    a.summary_1line
                ));
            }
        }
        lines.join("\n")
    }

    pub fn render_digest_lines(&self) -> Vec<String> {
        self.completed_digests
            .iter()
            .map(|d| {
                if d.artifact_ids.is_empty() {
                    format!(
                        "[step {} | {} | {}] {}",
                        d.step_index, d.action_sig, d.outcome, d.takeaway
                    )
                } else {
                    format!(
                        "[step {} | {} | {} | {}] {}",
                        d.step_index,
                        d.action_sig,
                        d.outcome,
                        d.artifact_ids.join(","),
                        d.takeaway
                    )
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopState {
    pub run_id: String,
    pub session_id: Option<String>,
    pub mode: LoopMode,
    pub status: LoopStatus,
    pub version: u32,
    pub step_index: u32,
    pub max_steps: u32,
    pub active_step_token_cap: u32,
    pub static_prefix_sha256: String,
    pub consecutive_failures: u32,
    pub total_spillovers: u32,
    pub total_retries: u32,
    pub working: WorkingMemory,
    pub updated_at_ms: i64,
}

impl LoopState {
    pub fn from_db_run(run: &LoopRun) -> Result<Self, serde_json::Error> {
        let working = WorkingMemory::from_json(&run.working_memory_json)?;
        Ok(Self {
            run_id: run.run_id.clone(),
            session_id: run.session_id.clone(),
            mode: run.mode,
            status: run.status,
            version: run.version.max(1) as u32,
            step_index: run.step_index.max(0) as u32,
            max_steps: run.max_steps.max(1) as u32,
            active_step_token_cap: run.active_step_token_cap.max(1) as u32,
            static_prefix_sha256: run.static_prefix_sha256.clone(),
            consecutive_failures: 0,
            total_spillovers: run.total_spillovers.max(0) as u32,
            total_retries: run.total_retries.max(0) as u32,
            working,
            updated_at_ms: run.updated_at_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn working_memory_enforces_bounds_and_round_trips_json() {
        let long_goal = "g".repeat(500);
        let mut wm = WorkingMemory::new(&long_goal);
        assert_eq!(wm.goal_anchor.chars().count(), MAX_GOAL_ANCHOR_CHARS);

        for i in 0..12 {
            wm.add_locked_constraint(&format!("c-{i}"));
        }
        assert_eq!(wm.locked_constraints.len(), MAX_LOCKED_CONSTRAINTS);

        for i in 0..20 {
            wm.add_verified_fact(&format!("fact-{i}"));
        }
        assert_eq!(wm.verified_facts.len(), MAX_VERIFIED_FACTS);
        assert_eq!(wm.verified_facts[0], "fact-4");

        for i in 0..10 {
            wm.add_open_question(&format!("q-{i}"));
        }
        assert_eq!(wm.open_questions.len(), MAX_OPEN_QUESTIONS);

        for i in 0..12 {
            wm.push_digest(StepDigest {
                step_index: i,
                action_sig: format!("act:{i}"),
                outcome: "ok".to_owned(),
                takeaway: "x".repeat(400),
                artifact_ids: vec![],
            });
        }
        assert_eq!(wm.completed_digests.len(), MAX_COMPLETED_DIGESTS);
        assert_eq!(wm.completed_digests[0].step_index, 4);
        assert_eq!(
            wm.completed_digests[0].takeaway.chars().count(),
            MAX_DIGEST_TAKEAWAY_CHARS
        );

        let raw = wm.to_json().unwrap();
        let back = WorkingMemory::from_json(&raw).unwrap();
        assert_eq!(back, wm);
    }
}
