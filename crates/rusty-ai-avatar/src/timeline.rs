//! Deterministic text -> VRM viseme timeline heuristic (spec §5.2 `speak`, §7.2).

use crate::catalog::VISEMES;
use serde_json::{json, Value};

pub const MAX_TIMELINE_MS: u64 = 8000;
pub const MAX_VISEME_ENTRIES: usize = 512;

#[derive(Debug, Clone, PartialEq)]
pub struct VisemeEntry {
    pub t_ms: u64,
    pub viseme: &'static str,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisemeTimeline {
    pub visemes: Vec<VisemeEntry>,
    pub estimated_ms: u64,
}

impl VisemeTimeline {
    pub fn viseme_count(&self) -> usize {
        self.visemes.len()
    }

    pub fn visemes_json(&self) -> Value {
        Value::Array(
            self.visemes
                .iter()
                .map(|v| {
                    json!({
                        "t_ms": v.t_ms,
                        "viseme": v.viseme,
                        "weight": v.weight
                    })
                })
                .collect(),
        )
    }
}

fn vowel_to_viseme(ch: char) -> Option<&'static str> {
    Some(match ch {
        'a' => "aa",
        'e' => "ee",
        'i' => "ih",
        'o' => "oh",
        'u' => "ou",
        'y' => "ih",
        _ => return None,
    })
}

/// Build a deterministic viseme timeline from utterance text.
/// Matches the approved mockup heuristic: vowels map to `aa/ee/ih/oh/ou`, consonant-only words
/// emit a short `ih`, segments are 105-165 ms with small gaps, capped at 512 entries / 8000 ms.
pub fn build_viseme_timeline(text: &str) -> VisemeTimeline {
    let mut words = Vec::new();
    for raw in text.split_whitespace() {
        let word: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if !word.is_empty() {
            words.push(word);
        }
    }

    let mut visemes: Vec<VisemeEntry> = Vec::new();
    let mut t: u64 = 0;

    fn push_segment(
        visemes: &mut Vec<VisemeEntry>,
        t: &mut u64,
        viseme: &'static str,
        weight: f64,
        duration: u64,
    ) -> bool {
        if visemes.len() >= MAX_VISEME_ENTRIES || *t >= MAX_TIMELINE_MS.saturating_sub(40) {
            return false;
        }
        let dur = duration.min(MAX_TIMELINE_MS - *t);
        visemes.push(VisemeEntry {
            t_ms: *t,
            viseme,
            weight,
        });
        *t += dur;
        true
    }

    for word in &words {
        let vowels: Vec<&'static str> = word.chars().filter_map(vowel_to_viseme).collect();
        if vowels.is_empty() {
            push_segment(&mut visemes, &mut t, "ih", 0.55, 110);
            t = (t + 45).min(MAX_TIMELINE_MS);
            continue;
        }
        for (i, v) in vowels.iter().enumerate() {
            let dur = 105 + ((word.len() + i) as u64 % 3) * 30;
            let weight = if i % 2 == 0 { 0.72 } else { 0.88 };
            if !push_segment(&mut visemes, &mut t, v, weight, dur) {
                break;
            }
            t = (t + 38).min(MAX_TIMELINE_MS);
        }
        t = (t + 34).min(MAX_TIMELINE_MS);
    }

    if visemes.is_empty() {
        visemes.push(VisemeEntry {
            t_ms: 0,
            viseme: "ih",
            weight: 0.5,
        });
        t = 320;
    }

    let estimated_ms = (t + 90).clamp(420, MAX_TIMELINE_MS);
    VisemeTimeline {
        visemes,
        estimated_ms,
    }
}

pub fn is_known_viseme(v: &str) -> bool {
    VISEMES.contains(&v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_is_bounded_and_ordered() {
        let text = "Hello Victor, I am online and ready. ".repeat(80);
        let tl = build_viseme_timeline(&text);
        assert!(!tl.visemes.is_empty());
        assert!(tl.visemes.len() <= MAX_VISEME_ENTRIES);
        assert!((420..=MAX_TIMELINE_MS).contains(&tl.estimated_ms));
        let mut last = 0;
        for v in &tl.visemes {
            assert!(v.t_ms >= last);
            assert!(v.t_ms < MAX_TIMELINE_MS);
            assert!(is_known_viseme(v.viseme));
            assert!((0.0..=1.0).contains(&v.weight));
            last = v.t_ms;
        }
        assert!(tl.visemes.last().unwrap().t_ms < tl.estimated_ms);
    }

    #[test]
    fn unknown_chars_fall_back_to_minimal_timeline() {
        let tl = build_viseme_timeline("...");
        assert_eq!(tl.visemes.len(), 1);
        assert_eq!(tl.visemes[0].viseme, "ih");
        assert_eq!(tl.estimated_ms, 420);
    }
}
