use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::OnceLock;

pub const ALLOW_OPT_OUT_MARKERS: [&str; 2] = [
    "# rusty-ai:allow-secret-example",
    "# suiai:allow-secret-example",
];

struct SecretRule {
    id: &'static str,
    regex: Regex,
    secret_group: usize,
    filter_placeholders: bool,
}

fn secret_rules() -> &'static [SecretRule] {
    static RULES: OnceLock<Vec<SecretRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            SecretRule {
                id: "anthropic_api_key",
                regex: Regex::new(r"sk-ant-[A-Za-z0-9_-]{20,}").unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "openai_api_key",
                regex: Regex::new(r"sk-[A-Za-z0-9_-]{20,}").unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "github_pat_classic",
                regex: Regex::new(r"ghp_[A-Za-z0-9]{30,}").unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "github_pat_fine_grained",
                regex: Regex::new(r"github_pat_[A-Za-z0-9_]{20,}").unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "github_token",
                regex: Regex::new(r"gh[ousr]_[A-Za-z0-9]{30,}").unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "huggingface_token",
                regex: Regex::new(r"hf_[A-Za-z0-9]{20,}").unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "aws_access_key_id",
                regex: Regex::new(r"(?:AKIA|ASIA)[0-9A-Z]{16}").unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "slack_token",
                regex: Regex::new(r"xox[baprs]-[A-Za-z0-9-]{10,}").unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "private_key_block",
                regex: Regex::new(
                    r"(?s)-----BEGIN (?:(?:RSA |EC |OPENSSH |DSA |PGP |ENCRYPTED )?PRIVATE KEY)-----.*?-----END (?:(?:RSA |EC |OPENSSH |DSA |PGP |ENCRYPTED )?PRIVATE KEY)-----",
                )
                .unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "private_key_header",
                regex: Regex::new(
                    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP |ENCRYPTED )?PRIVATE KEY-----(?:(?:\r?\n[A-Za-z0-9-]+:[ \t][^\r\n]+)+(?:\r?\n)?(?:\r?\n[A-Za-z0-9+/=]+[ \t]*)+|(?:\r?\n[A-Za-z0-9-]+:[ \t][^\r\n]+)+|(?:\r?\n[A-Za-z0-9+/=]+[ \t]*)*)",
                )
                .unwrap(),
                secret_group: 0,
                filter_placeholders: false,
            },
            SecretRule {
                id: "url_credentials",
                regex: Regex::new(
                    r#"(?i)\b[A-Za-z][A-Za-z0-9+.-]{1,20}://[^/\s:@"'<>?#]*:([^/\s@"'<>?#]+)@[A-Za-z0-9._\-\[\]:]+"#,
                )
                .unwrap(),
                secret_group: 1,
                filter_placeholders: false,
            },
            SecretRule {
                id: "generic_high_signal_secret",
                regex: Regex::new(
                    r#"(?i)\b[A-Za-z0-9_-]*(?:aws_(?:secret_)?access_key(?:_id)?|access[_-]?key(?:_id)?|api[_-]?key|api_?key|secret[_-]?key|(?:access|auth|refresh|session|private|bearer)[_-]?token|client[_-]?secret|credential(?:s)?|signing[_-]?key|encryption[_-]?key)\s*[:=]\s*["']?([A-Za-z0-9/+=_-]{20,})["']?"#,
                )
                .unwrap(),
                secret_group: 1,
                filter_placeholders: true,
            },
        ]
    })
}

/// Returns a human-readable reason if a staged file path is blocked by secret policy.
pub fn is_blocked_filename(path: &str) -> Option<&'static str> {
    let base = path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .to_ascii_lowercase();
    if base == ".env.example" {
        return None;
    }
    if base == ".env" || base.starts_with(".env.") {
        return Some("secret/environment file");
    }
    if base.ends_with(".pem")
        || base.ends_with(".key")
        || base.ends_with(".p12")
        || base.ends_with(".pfx")
    {
        return Some("key/certificate file");
    }
    if base == "id_rsa" || base == "id_ed25519" {
        return Some("SSH private key file");
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddedLine {
    pub file: Option<String>,
    pub line_number: usize,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretFinding {
    pub file: Option<String>,
    pub line_number: usize,
    pub rule_id: String,
    pub masked_preview: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionResult {
    pub redacted_text: String,
    pub redaction_count: usize,
    pub rule_ids: Vec<String>,
}

struct MatchSpan {
    start: usize,
    end: usize,
    rule_id: &'static str,
}

fn line_has_opt_out(line: &str) -> bool {
    ALLOW_OPT_OUT_MARKERS.iter().any(|m| line.contains(m))
}

fn looks_like_placeholder(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    for needle in ["example", "placeholder", "dummy", "your_", "changeme"] {
        if lower.contains(needle) {
            return true;
        }
    }
    let distinct: HashSet<char> = value.chars().collect();
    distinct.len() < 4
}

fn mask_secret(value: &str) -> String {
    let chars: Vec<char> = value.chars().collect();
    if chars.len() <= 8 {
        return "***".to_owned();
    }
    let prefix: String = chars[..4].iter().collect();
    let suffix: String = chars[chars.len() - 2..].iter().collect();
    format!("{prefix}...{suffix}")
}

fn find_non_overlapping_matches(text: &str) -> Vec<MatchSpan> {
    let mut selected: Vec<MatchSpan> = Vec::new();
    for rule in secret_rules() {
        for caps in rule.regex.captures_iter(text) {
            let Some(m) = caps.get(rule.secret_group) else {
                continue;
            };
            if rule.filter_placeholders && looks_like_placeholder(m.as_str()) {
                continue;
            }
            let start = m.start();
            let end = m.end();
            // Earlier rules are more specific (e.g., anthropic_api_key before openai_api_key).
            let overlaps = selected.iter().any(|s| start < s.end && end > s.start);
            if !overlaps {
                selected.push(MatchSpan {
                    start,
                    end,
                    rule_id: rule.id,
                });
            }
        }
    }
    selected.sort_by_key(|s| (s.start, s.end));
    selected
}

/// Scans added lines (e.g. from `git diff --cached --unified=0`) for secret patterns.
/// Honors opt-out fixture markers strictly for git pre-commit hook checks.
pub fn scan_added_lines(lines: &[AddedLine]) -> Vec<SecretFinding> {
    let mut findings = Vec::new();
    for line in lines {
        if line_has_opt_out(&line.content) {
            continue;
        }
        for span in find_non_overlapping_matches(&line.content) {
            let raw = &line.content[span.start..span.end];
            findings.push(SecretFinding {
                file: line.file.clone(),
                line_number: line.line_number,
                rule_id: span.rule_id.to_owned(),
                masked_preview: mask_secret(raw),
            });
        }
    }
    findings
}

/// Strict full-text secret scan that NEVER honors opt-out fixture comments.
/// Use on all untrusted LLM, MCP tool, and reflection write paths.
pub fn scan_text_strict(text: &str) -> Vec<SecretFinding> {
    find_non_overlapping_matches(text)
        .into_iter()
        .map(|span| {
            let raw = &text[span.start..span.end];
            let line_number = text.as_bytes()[..span.start]
                .iter()
                .filter(|&&b| b == b'\n')
                .count()
                + 1;
            SecretFinding {
                file: None,
                line_number,
                rule_id: span.rule_id.to_owned(),
                masked_preview: mask_secret(raw),
            }
        })
        .collect()
}

/// Redacts all detected secret-like substrings, returning the redacted text and counts.
pub fn redact_secret_like(text: &str) -> RedactionResult {
    let spans = find_non_overlapping_matches(text);
    if spans.is_empty() {
        return RedactionResult {
            redacted_text: text.to_owned(),
            redaction_count: 0,
            rule_ids: Vec::new(),
        };
    }

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let mut rule_ids = Vec::with_capacity(spans.len());
    for span in &spans {
        out.push_str(&text[cursor..span.start]);
        out.push_str("[REDACTED:");
        out.push_str(span.rule_id);
        out.push(']');
        cursor = span.end;
        rule_ids.push(span.rule_id.to_owned());
    }
    out.push_str(&text[cursor..]);

    RedactionResult {
        redacted_text: out,
        redaction_count: spans.len(),
        rule_ids,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_openai() -> String {
        ["sk", "-", "1234567890abcdefghijklmnop"].concat()
    }

    fn fake_anthropic() -> String {
        ["sk", "-", "ant", "-", "api03_ABCDEFGHIJKLMNOPQRSTUV"].concat()
    }

    fn fake_ghp() -> String {
        ["ghp", "_", "0123456789abcdefghijklmnopqrstuvwxyz"].concat()
    }

    fn fake_gh_pat() -> String {
        ["github", "_pat_", "11ABCDEFG0123456789abcdefghij"].concat()
    }

    fn fake_gh_oauth() -> String {
        ["gho", "_", "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"].concat()
    }

    fn fake_hf() -> String {
        ["hf", "_", "abcdefghijklmnopqrstuvwxyz1234"].concat()
    }

    fn fake_aws() -> String {
        ["AK", "IA", "IOSFODNN7EXAMPLE"].concat()
    }

    fn fake_slack() -> String {
        ["xox", "b-", "1234567890-abcdef"].concat()
    }

    fn fake_pem_header() -> String {
        ["-----BEGIN ", "RSA ", "PRIVATE KEY-----"].concat()
    }

    fn fake_generic_line() -> String {
        let val = ["9a8b7c6d5e4f3g2h1i0j", "KLMNOPQR"].concat();
        format!("api_key = \"{val}\"")
    }

    #[test]
    fn detects_all_secret_patterns_and_masks_previews() {
        let cases = [
            (fake_anthropic(), "anthropic_api_key"),
            (fake_openai(), "openai_api_key"),
            (fake_ghp(), "github_pat_classic"),
            (fake_gh_pat(), "github_pat_fine_grained"),
            (fake_gh_oauth(), "github_token"),
            (fake_hf(), "huggingface_token"),
            (fake_aws(), "aws_access_key_id"),
            (fake_slack(), "slack_token"),
            (fake_pem_header(), "private_key_header"),
            (fake_generic_line(), "generic_high_signal_secret"),
        ];
        for (idx, (sample, expected_rule)) in cases.iter().enumerate() {
            let findings = scan_added_lines(&[AddedLine {
                file: Some("src/example.rs".to_owned()),
                line_number: idx + 1,
                content: sample.clone(),
            }]);
            assert_eq!(
                findings.len(),
                1,
                "unexpected findings for {expected_rule}: {findings:?}"
            );
            assert_eq!(findings[0].rule_id, *expected_rule);
            assert!(!findings[0].masked_preview.contains(sample));
        }
    }

    #[test]
    fn detects_credential_like_key_suffixes_without_prefix_patterns() {
        let findings = scan_text_strict("AWS_ACCESS_KEY_ID = \"ABCDEFGHIJKLMNOPQRST\"");
        assert_eq!(findings.len(), 1, "findings: {findings:?}");
        assert_eq!(findings[0].rule_id, "generic_high_signal_secret");

        let creds = scan_text_strict("GCP_SERVICE_ACCOUNT_CREDENTIALS=abcdefghijklmnopqrst");
        assert_eq!(creds.len(), 1, "findings: {creds:?}");
        assert_eq!(creds[0].rule_id, "generic_high_signal_secret");
    }

    #[test]
    fn honors_both_opt_out_markers() {
        let token = fake_openai();
        let lines = vec![
            AddedLine {
                file: Some("a.rs".to_owned()),
                line_number: 1,
                content: format!("{token} # rusty-ai:allow-secret-example"),
            },
            AddedLine {
                file: Some("b.rs".to_owned()),
                line_number: 2,
                content: format!("{token} # suiai:allow-secret-example"),
            },
        ];
        assert!(scan_added_lines(&lines).is_empty());
    }

    #[test]
    fn blocks_sensitive_filenames_and_allows_env_example() {
        assert!(is_blocked_filename(".env").is_some());
        assert!(is_blocked_filename("agent/.env.local").is_some());
        assert!(is_blocked_filename(r"C:\repo\.env.production").is_some());
        assert!(is_blocked_filename(".env.example").is_none());
        assert!(is_blocked_filename("agent/.env.example").is_none());
        assert!(is_blocked_filename("certs/server.pem").is_some());
        assert!(is_blocked_filename("priv.key").is_some());
        assert!(is_blocked_filename("store.p12").is_some());
        assert!(is_blocked_filename("store.pfx").is_some());
        assert!(is_blocked_filename("ssh/id_rsa").is_some());
        assert!(is_blocked_filename("ssh/id_ed25519").is_some());
        assert!(is_blocked_filename("src/main.rs").is_none());
    }

    #[test]
    fn redact_replaces_secrets_and_skips_placeholders() {
        let ant = fake_anthropic();
        let hf = fake_hf();
        let gen_line = fake_generic_line();
        let input =
            format!("a={ant} b={hf} {gen_line} api_key=your_example_placeholder_value_12345");
        let res = redact_secret_like(&input);
        assert_eq!(res.redaction_count, 3);
        assert!(!res.redacted_text.contains(&ant));
        assert!(!res.redacted_text.contains(&hf));
        assert!(res.redacted_text.contains("[REDACTED:anthropic_api_key]"));
        assert!(res.redacted_text.contains("[REDACTED:huggingface_token]"));
        assert!(res
            .redacted_text
            .contains("api_key = \"[REDACTED:generic_high_signal_secret]\""));
        assert!(res
            .redacted_text
            .contains("your_example_placeholder_value_12345"));
    }

    #[test]
    fn scan_text_strict_ignores_opt_out_markers() {
        let token = fake_openai();
        let text = format!(
            "line 1 ok\n{token} # suiai:allow-secret-example\n{token} # rusty-ai:allow-secret-example\n"
        );
        let findings = scan_text_strict(&text);
        assert_eq!(findings.len(), 2);
        assert_eq!(findings[0].line_number, 2);
        assert_eq!(findings[0].rule_id, "openai_api_key");
        assert_eq!(findings[1].line_number, 3);
        assert_eq!(findings[1].rule_id, "openai_api_key");
    }

    #[test]
    fn multiline_pem_blocks_are_fully_detected_and_redacted() {
        let rsa_begin = ["-----BEGIN ", "RSA ", "PRIVATE KEY-----"].concat();
        let rsa_end = ["-----END ", "RSA ", "PRIVATE KEY-----"].concat();
        let enc_begin = ["-----BEGIN ", "ENCRYPTED ", "PRIVATE KEY-----"].concat();
        let enc_end = ["-----END ", "ENCRYPTED ", "PRIVATE KEY-----"].concat();
        let fake_b64_a = "MIIEowIBAAKCAQEAtestbase64bodylineONE";
        let fake_b64_b = "MIIFDjBABgkqhkiG9w0BBQ0wMzAbtestTWO";
        let payload = format!(
            "before\n{rsa_begin}\n{fake_b64_a}\n{rsa_end}\nmiddle\n{enc_begin}\n{fake_b64_b}\n{enc_end}\nafter"
        );

        let strict = scan_text_strict(&payload);
        assert_eq!(strict.len(), 2);
        assert_eq!(strict[0].rule_id, "private_key_block");
        assert_eq!(strict[0].line_number, 2);
        assert_eq!(strict[1].rule_id, "private_key_block");
        assert_eq!(strict[1].line_number, 6);

        let red = redact_secret_like(&payload);
        assert_eq!(red.redaction_count, 2);
        assert!(!red.redacted_text.contains(fake_b64_a));
        assert!(!red.redacted_text.contains(fake_b64_b));
        assert!(!red.redacted_text.contains(&rsa_begin));
        assert!(!red.redacted_text.contains(&enc_begin));
        assert_eq!(
            red.redacted_text,
            "before\n[REDACTED:private_key_block]\nmiddle\n[REDACTED:private_key_block]\nafter"
        );
    }

    #[test]
    fn detects_and_redacts_url_credentials_without_false_positives() {
        let pg = ["postgres://", "user", ":", "pass", "@host/db"].concat();
        let redis = ["redis://", ":", "mysecret99", "@127.0.0.1:6379/0"].concat();
        let https = [
            "https://",
            "alice",
            ":",
            "tok12345secret",
            "@github.com/org/repo.git",
        ]
        .concat();
        let mongo = [
            "mongodb+srv://",
            "admin",
            ":",
            "s3cr3t!",
            "@cluster0.example.net/app",
        ]
        .concat();

        for sample in [&pg, &redis, &https, &mongo] {
            let findings = scan_text_strict(sample);
            assert_eq!(
                findings.len(),
                1,
                "expected 1 finding for {sample:?}, got {findings:?}"
            );
            assert_eq!(findings[0].rule_id, "url_credentials");
        }

        let red = redact_secret_like(&format!("DATABASE_URL={pg}"));
        assert_eq!(red.redaction_count, 1);
        assert_eq!(
            red.redacted_text,
            "DATABASE_URL=postgres://user:[REDACTED:url_credentials]@host/db"
        );

        for safe in [
            "postgres://localhost:5432/mydb",
            "https://example.com:8080/users/a@b.com",
            "https://example.com:8080?email=a@b.com",
            "https://example.com:8080#a@b.com",
            "ssh://git@github.com/org/repo.git",
            "mailto:user@example.com",
        ] {
            let findings = scan_text_strict(safe);
            assert!(
                findings.is_empty(),
                "unexpected finding for safe URL {safe:?}: {findings:?}"
            );
        }
    }

    #[test]
    fn truncated_pem_private_keys_redact_contiguous_body_and_headers() {
        let rsa_begin = ["-----BEGIN ", "RSA ", "PRIVATE KEY-----"].concat();
        let openssh_begin = ["-----BEGIN ", "OPENSSH ", "PRIVATE KEY-----"].concat();
        let body_a = "MIIEowIBAAKCAQEAtestbase64bodylineONE";
        let body_b = "MIIFDjBABgkqhkiG9w0BBQ0wMzAbtestTWO";
        let frag = "MI";

        // Truncated right at EOF with a short trailing fragment (e.g. output cap cutoff).
        let truncated_eof = format!("before\n{rsa_begin}\n{body_a}\n{body_b}\n{frag}");
        let red_eof = redact_secret_like(&truncated_eof);
        assert_eq!(red_eof.redaction_count, 1);
        assert_eq!(red_eof.rule_ids, vec!["private_key_header"]);
        assert!(!red_eof.redacted_text.contains(body_a));
        assert!(!red_eof.redacted_text.contains(body_b));
        assert_eq!(
            red_eof.redacted_text,
            "before\n[REDACTED:private_key_header]"
        );

        // Truncated before a blank line + trailing normal log text.
        let truncated_blank = format!("lead\n{openssh_begin}\n{body_a}\n\nafter normal log line");
        let red_blank = redact_secret_like(&truncated_blank);
        assert_eq!(red_blank.redaction_count, 1);
        assert!(!red_blank.redacted_text.contains(body_a));
        assert_eq!(
            red_blank.redacted_text,
            "lead\n[REDACTED:private_key_header]\n\nafter normal log line"
        );

        // Truncated encrypted PEM with Proc-Type / DEK-Info headers + blank line + base64 body.
        let dek = "DEK-Info: AES-128-CBC,0123456789ABCDEF";
        let truncated_enc = format!(
            "hdr\n{rsa_begin}\nProc-Type: 4,ENCRYPTED\n{dek}\n\n{body_a}\n{body_b}\n\ntail"
        );
        let red_enc = redact_secret_like(&truncated_enc);
        assert_eq!(red_enc.redaction_count, 1);
        assert!(!red_enc.redacted_text.contains(dek));
        assert!(!red_enc.redacted_text.contains(body_a));
        assert!(!red_enc.redacted_text.contains(body_b));
        assert_eq!(
            red_enc.redacted_text,
            "hdr\n[REDACTED:private_key_header]\n\ntail"
        );
    }
}
