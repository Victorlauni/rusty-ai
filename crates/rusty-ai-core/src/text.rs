use serde::{Deserialize, Serialize};

/// Non-backtracking O(n) check for quiet `NO_REPLY` assistant outputs.
///
/// Tolerates Markdown wrappers (e.g. `**NO_REPLY**`, `` `NO_REPLY` ``, `> NO_REPLY`)
/// and stacked quiet lines, while ignoring `NO_REPLY` inside fenced or indented
/// code blocks and rejecting any output containing non-quiet prose.
pub fn is_quiet_no_reply(text: &str) -> bool {
    let mut in_fence: Option<(char, usize)> = None;
    let mut quiet_count: usize = 0;
    let mut non_quiet_content = false;

    for raw_line in text.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);

        if let Some((fence_char, fence_len)) = in_fence {
            if is_closing_fence(line, fence_char, fence_len) {
                in_fence = None;
            }
            continue;
        }

        if line.trim().is_empty() {
            continue;
        }

        if line.starts_with('\t') || line.starts_with("    ") {
            non_quiet_content = true;
            continue;
        }

        if let Some((ch, len)) = parse_opening_fence(line) {
            in_fence = Some((ch, len));
            non_quiet_content = true;
            continue;
        }

        let stripped = strip_markdown_wrappers(line);
        if stripped == "NO_REPLY" {
            quiet_count += 1;
        } else {
            non_quiet_content = true;
        }
    }

    quiet_count > 0 && !non_quiet_content
}

fn leading_spaces_up_to_3(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() && bytes[idx] == b' ' {
        idx += 1;
    }
    if idx <= 3 {
        Some(&line[idx..])
    } else {
        None
    }
}

fn parse_opening_fence(line: &str) -> Option<(char, usize)> {
    let rest = leading_spaces_up_to_3(line)?;
    let first = rest.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = rest.chars().take_while(|&c| c == first).count();
    if count < 3 {
        return None;
    }
    let info = &rest[count..];
    if first == '`' && info.contains('`') {
        return None;
    }
    Some((first, count))
}

fn is_closing_fence(line: &str, fence_char: char, min_len: usize) -> bool {
    let Some(rest) = leading_spaces_up_to_3(line) else {
        return false;
    };
    let count = rest.chars().take_while(|&c| c == fence_char).count();
    count >= min_len && rest[count..].trim().is_empty()
}

fn strip_markdown_wrappers(input: &str) -> &str {
    let mut s = input.trim();
    for _ in 0..8 {
        let prev = s;
        s = s.trim();
        while let Some(after_quote) = s.strip_prefix('>') {
            s = after_quote.trim_start();
        }
        for pair in ["**", "__", "~~"] {
            if let Some(inner) = s.strip_prefix(pair).and_then(|v| v.strip_suffix(pair)) {
                s = inner.trim();
            }
        }
        for ch in ['*', '_', '`', '"', '\''] {
            if let Some(inner) = s.strip_prefix(ch).and_then(|v| v.strip_suffix(ch)) {
                s = inner.trim();
            }
        }
        if s == prev {
            break;
        }
    }
    s
}

/// UTF-8-safe bounded floor char boundary helper (stable on rustc 1.84).
pub fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FencedContent {
    pub content: String,
    pub truncated: bool,
    pub original_bytes: usize,
    pub kept_bytes: usize,
}

/// Repeatedly escapes `<<<` and `>>>` markers until none remain, preventing
/// nested breakout sequences such as `>>>>>` or `<<<<<`.
pub fn escape_fence_markers(s: &str) -> String {
    let mut out = s.to_owned();
    while out.contains("<<<") || out.contains(">>>") {
        out = out.replace("<<<", "< < <").replace(">>>", "> > >");
    }
    out
}

/// Wraps untrusted external or tool output in `<<< ... >>>` delimiters with
/// UTF-8-safe truncation and breakout escaping.
pub fn fence_untrusted(text: &str, max_bytes: usize) -> FencedContent {
    let original_bytes = text.len();
    let kept_bytes = floor_char_boundary(text, max_bytes);
    let truncated = kept_bytes < original_bytes;
    let slice = &text[..kept_bytes];
    let escaped = escape_fence_markers(slice);
    let content = if truncated {
        format!("<<<\n{escaped}\n[truncated]\n>>>")
    } else {
        format!("<<<\n{escaped}\n>>>")
    };
    FencedContent {
        content,
        truncated,
        original_bytes,
        kept_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_no_reply_handles_wrappers_and_stacked_lines() {
        assert!(is_quiet_no_reply("NO_REPLY"));
        assert!(is_quiet_no_reply("  **NO_REPLY**  "));
        assert!(is_quiet_no_reply("`NO_REPLY`"));
        assert!(is_quiet_no_reply("__NO_REPLY__"));
        assert!(is_quiet_no_reply("> **NO_REPLY**"));
        assert!(is_quiet_no_reply("NO_REPLY\n\n`NO_REPLY`\r\n**NO_REPLY**"));
        assert!(is_quiet_no_reply("`NO_REPLY`"));
    }

    #[test]
    fn quiet_no_reply_rejects_code_blocks_and_prose() {
        assert!(!is_quiet_no_reply(""));
        assert!(!is_quiet_no_reply("   \n  "));
        assert!(!is_quiet_no_reply("```\nNO_REPLY\n```"));
        assert!(!is_quiet_no_reply("~~~text\nNO_REPLY\n~~~"));
        assert!(!is_quiet_no_reply("    NO_REPLY"));
        assert!(!is_quiet_no_reply("\tNO_REPLY"));
        assert!(!is_quiet_no_reply("Done.\nNO_REPLY"));
        assert!(!is_quiet_no_reply("NO_REPLY\n```\nNO_REPLY\n```"));
        assert!(!is_quiet_no_reply("NO_REPLY because nothing happened"));
    }

    #[test]
    fn fence_untrusted_escapes_and_truncates_utf8_safely() {
        let normal = fence_untrusted("hello <<<break>>> world", 100);
        assert!(!normal.truncated);
        assert_eq!(normal.kept_bytes, normal.original_bytes);
        assert_eq!(normal.content, "<<<\nhello < < <break> > > world\n>>>");

        let utf8 = "aé🚀b"; // 1 + 2 + 4 + 1 = 8 bytes
        let cut = fence_untrusted(utf8, 5);
        assert!(cut.truncated);
        assert_eq!(cut.original_bytes, 8);
        assert_eq!(cut.kept_bytes, 3); // stops before 4-byte emoji
        assert_eq!(cut.content, "<<<\naé\n[truncated]\n>>>");
    }

    #[test]
    fn escape_fence_markers_handles_long_runs_without_residual_markers() {
        for sample in [
            ">>>>>",
            "<<<<<",
            ">>>>>>>>",
            "<<<<<<<<",
            "<<<>>>><<<>>>>><<<<<",
            "prefix >>>>>> middle <<<<<<< suffix",
        ] {
            let escaped = escape_fence_markers(sample);
            assert!(
                !escaped.contains("<<<") && !escaped.contains(">>>"),
                "residual fence marker in {escaped:?} (from {sample:?})"
            );
            let fenced = fence_untrusted(sample, 256);
            assert!(fenced.content.starts_with("<<<\n"));
            assert!(fenced.content.ends_with("\n>>>"));
            let inner = fenced
                .content
                .strip_prefix("<<<\n")
                .unwrap()
                .strip_suffix("\n>>>")
                .unwrap();
            assert!(
                !inner.contains("<<<") && !inner.contains(">>>"),
                "fenced inner broke out for {sample:?}: {inner:?}"
            );
        }
    }
}
