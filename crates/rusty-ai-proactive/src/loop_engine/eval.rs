use std::collections::HashSet;

pub const DEFAULT_GOAL_RETENTION_THRESHOLD_BPS: i64 = 2_500; // 25%

/// Tokenize text into lowercase alphanumeric words (>= 2 chars).
pub fn tokenize_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if cur.len() >= 2 {
                words.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 {
        words.push(cur);
    }
    words
}

/// 4-gram Jaccard similarity in `[0.0, 1.0]`.
/// Falls back to word-level Jaccard when either input has fewer than 4 words.
pub fn four_gram_jaccard(a: &str, b: &str) -> f64 {
    let wa = tokenize_words(a);
    let wb = tokenize_words(b);
    if wa.is_empty() && wb.is_empty() {
        return 0.0;
    }
    if wa.len() < 4 || wb.len() < 4 {
        let sa: HashSet<&str> = wa.iter().map(String::as_str).collect();
        let sb: HashSet<&str> = wb.iter().map(String::as_str).collect();
        let union = sa.union(&sb).count();
        if union == 0 {
            return 0.0;
        }
        return sa.intersection(&sb).count() as f64 / union as f64;
    }
    let ga: HashSet<String> = wa.windows(4).map(|w| w.join(" ")).collect();
    let gb: HashSet<String> = wb.windows(4).map(|w| w.join(" ")).collect();
    let union = ga.union(&gb).count();
    if union == 0 {
        return 0.0;
    }
    ga.intersection(&gb).count() as f64 / union as f64
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "into"
            | "your"
            | "have"
            | "will"
            | "are"
            | "not"
            | "but"
            | "you"
            | "our"
            | "can"
            | "about"
            | "what"
            | "when"
            | "where"
            | "how"
    )
}

/// Keyword overlap ratio in `[0.0, 1.0]` between immutable `goal_anchor` and `candidate_text`.
pub fn goal_anchor_overlap(goal_anchor: &str, candidate_text: &str) -> f64 {
    let anchor_words: HashSet<String> = tokenize_words(goal_anchor)
        .into_iter()
        .filter(|w| w.len() >= 3 && !is_stopword(w))
        .collect();
    if anchor_words.is_empty() {
        return 1.0;
    }
    let cand_words: HashSet<String> = tokenize_words(candidate_text).into_iter().collect();
    let matched = anchor_words
        .iter()
        .filter(|w| cand_words.contains(*w))
        .count();
    matched as f64 / anchor_words.len() as f64
}

/// Extract `mem:<id>` and `art:<id>` / `art_<id>` citations from text.
pub fn extract_citations(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_tok in text.split(|c: char| {
        c.is_whitespace() || matches!(c, ',' | ';' | ')' | '(' | ']' | '[' | '"' | '\'' | '`')
    }) {
        let tok = raw_tok.trim_end_matches('.');
        if let Some(id) = tok.strip_prefix("mem:") {
            if !id.is_empty() {
                out.push(format!("mem:{id}"));
            }
        } else if let Some(id) = tok.strip_prefix("art:") {
            if !id.is_empty() {
                out.push(format!("art:{id}"));
            }
        } else if tok.starts_with("art_") && tok.len() > 4 {
            out.push(tok.to_owned());
        }
    }
    out
}

pub fn ratio_to_bps(ratio: f64) -> i64 {
    if !ratio.is_finite() {
        return 0;
    }
    (ratio.clamp(0.0, 1.0) * 10_000.0).round() as i64
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepEvalMetrics {
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub kv_hit_rate_bps: Option<i64>,
    pub prefix_stable: bool,
    pub context_fill_bps: Option<i64>,
    pub ttft_ms: Option<i64>,
    pub total_ms: Option<i64>,
    pub free_vram_mib: Option<i64>,
    pub spillover_count: i64,
    pub truncated_bytes: i64,
    pub repetition_bps: Option<i64>,
    pub goal_retention_bps: Option<i64>,
    pub grounding_ok: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_step_eval(
    prompt_tokens: Option<i64>,
    completion_tokens: Option<i64>,
    cached_tokens: Option<i64>,
    active_step_token_cap: u32,
    prefix_stable: bool,
    ttft_ms: Option<i64>,
    total_ms: Option<i64>,
    free_vram_mib: Option<i64>,
    spillover_count: usize,
    truncated_bytes: usize,
    max_repetition_jaccard: f64,
    goal_overlap_ratio: f64,
    grounding_ok: bool,
) -> StepEvalMetrics {
    let kv_hit_rate_bps = match (prompt_tokens, cached_tokens) {
        (Some(p), Some(c)) if p > 0 => Some(ratio_to_bps(c.max(0) as f64 / p as f64)),
        _ => None,
    };
    let context_fill_bps = match (prompt_tokens, active_step_token_cap) {
        (Some(p), cap) if cap > 0 => Some(ratio_to_bps(p.max(0) as f64 / cap as f64)),
        _ => None,
    };
    StepEvalMetrics {
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        kv_hit_rate_bps,
        prefix_stable,
        context_fill_bps,
        ttft_ms,
        total_ms,
        free_vram_mib,
        spillover_count: spillover_count as i64,
        truncated_bytes: truncated_bytes as i64,
        repetition_bps: Some(ratio_to_bps(max_repetition_jaccard)),
        goal_retention_bps: Some(ratio_to_bps(goal_overlap_ratio)),
        grounding_ok,
    }
}

/// Terminal run rot score in `0..=100` (0 = completely clean, 100 = severe rot).
pub fn compute_rot_score_0_100(
    steps: &[StepEvalMetrics],
    halted_by_breaker: bool,
    total_retries: u32,
) -> i64 {
    if steps.is_empty() {
        return if halted_by_breaker { 40 } else { 0 };
    }
    let mut score: i64 = 0;

    if halted_by_breaker {
        score += 35;
    }
    score += (total_retries as i64).saturating_mul(6).min(18);

    let unstable_prefix = steps.iter().filter(|s| !s.prefix_stable).count() as i64;
    score += unstable_prefix.saturating_mul(10).min(20);

    let ungrounded = steps.iter().filter(|s| !s.grounding_ok).count() as i64;
    score += ungrounded.saturating_mul(10).min(20);

    let avg_rep_bps =
        steps.iter().filter_map(|s| s.repetition_bps).sum::<i64>() / steps.len().max(1) as i64;
    if avg_rep_bps >= 4_500 {
        score += 15;
    } else if avg_rep_bps >= 3_000 {
        score += 7;
    }

    let min_goal_bps = steps
        .iter()
        .filter_map(|s| s.goal_retention_bps)
        .min()
        .unwrap_or(10_000);
    if min_goal_bps < 2_500 {
        score += 15;
    } else if min_goal_bps < 5_000 {
        score += 7;
    }

    let max_fill_bps = steps
        .iter()
        .filter_map(|s| s.context_fill_bps)
        .max()
        .unwrap_or(0);
    if max_fill_bps > 9_000 {
        score += 10;
    } else if max_fill_bps > 7_500 {
        score += 5;
    }

    score.clamp(0, 100)
}

pub fn compute_avg_kv_hit_rate_bps(steps: &[StepEvalMetrics]) -> Option<i64> {
    let vals: Vec<i64> = steps.iter().filter_map(|s| s.kv_hit_rate_bps).collect();
    if vals.is_empty() {
        return None;
    }
    Some(vals.iter().sum::<i64>() / vals.len() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jaccard_goal_overlap_citations_and_rot_score_work() {
        let same = four_gram_jaccard(
            "the quick brown fox jumps over the lazy dog",
            "the quick brown fox jumps over the lazy dog",
        );
        assert!((same - 1.0).abs() < 1e-6);

        let diff = four_gram_jaccard("alpha beta gamma delta epsilon", "one two three four five");
        assert_eq!(diff, 0.0);

        let overlap = goal_anchor_overlap(
            "Summarize Rust KV cache anti-rot telemetry",
            "Evaluating Rust telemetry and cache behavior",
        );
        assert!(overlap >= 0.5);

        let cits = extract_citations("See [mem:fact-1] and (art_01_deadbeef) plus art:art_02.");
        assert_eq!(cits, vec!["mem:fact-1", "art_01_deadbeef", "art:art_02"]);

        let clean = compute_step_eval(
            Some(4000),
            Some(200),
            Some(3200),
            16_384,
            true,
            Some(120),
            Some(500),
            Some(9200),
            0,
            0,
            0.1,
            0.9,
            true,
        );
        assert_eq!(clean.kv_hit_rate_bps, Some(8_000));
        assert_eq!(compute_rot_score_0_100(&[clean], false, 0), 0);

        let rotten = compute_step_eval(
            Some(15_500),
            Some(200),
            Some(100),
            16_384,
            false,
            Some(2000),
            Some(5000),
            Some(800),
            2,
            8000,
            0.7,
            0.1,
            false,
        );
        assert!(compute_rot_score_0_100(&[rotten], true, 2) >= 75);
    }
}
