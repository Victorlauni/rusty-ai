use reqwest::header::{ACCEPT, CONTENT_TYPE, LOCATION};
use reqwest::redirect::Policy;
use reqwest::{Client, Url};
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_core::text::{escape_fence_markers, fence_untrusted};
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::Duration;
use thiserror::Error;
use tokio::time::{timeout_at, Instant};

pub const DEFAULT_FETCH_TIMEOUT: Duration = Duration::from_secs(15);
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 256 * 1024;
pub const MAX_REDIRECT_HOPS: usize = 3;
pub const EXPLORER_USER_AGENT: &str = "rusty-ai-explorer/0.2";
pub const DEFAULT_MAX_FENCED_BYTES: usize = 8 * 1024;
const MAX_FEED_ITEMS: usize = 20;

#[derive(Debug, Error)]
pub enum SandboxFetchError {
    #[error("invalid URL '{0}'")]
    InvalidUrl(String),
    #[error("disallowed URL scheme '{0}' (only http and https are permitted)")]
    DisallowedScheme(String),
    #[error("embedded URL userinfo (user:pass@host) is not allowed")]
    UserinfoNotAllowed,
    #[error("blocked IP {ip} for host '{host}': {reason}")]
    BlockedIp {
        host: String,
        ip: IpAddr,
        reason: &'static str,
    },
    #[error("DNS resolution failed for '{0}'")]
    DnsResolutionFailed(String),
    #[error("too many redirects (exceeded max {0})")]
    TooManyRedirects(usize),
    #[error("unsupported content type '{0}'")]
    UnsupportedContentType(String),
    #[error("HTTP {status} fetching '{url}'")]
    HttpStatus { url: String, status: u16 },
    #[error("fetch timed out: {0}")]
    Timeout(String),
    #[error("HTTP transport error: {0}")]
    Http(#[from] reqwest::Error),
}

#[derive(Debug, Clone)]
pub struct FetchConfig {
    pub timeout: Duration,
    pub max_bytes: usize,
    pub max_redirects: usize,
    pub user_agent: String,
    pub max_fenced_bytes: usize,
    #[cfg(test)]
    pub(crate) allow_loopback_for_tests: bool,
}

impl Default for FetchConfig {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_FETCH_TIMEOUT,
            max_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            max_redirects: MAX_REDIRECT_HOPS,
            user_agent: EXPLORER_USER_AGENT.to_owned(),
            max_fenced_bytes: DEFAULT_MAX_FENCED_BYTES,
            #[cfg(test)]
            allow_loopback_for_tests: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedItem {
    pub title: String,
    pub link: Option<String>,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchedDocument {
    pub requested_url: String,
    pub final_url: String,
    pub content_type: String,
    pub kind: String,
    pub title: Option<String>,
    pub plain_text: String,
    pub fenced_text: String,
    pub bytes_read: usize,
    pub truncated: bool,
    pub redirects_followed: usize,
    pub redacted_secrets: usize,
}

/// Strictly validate a candidate public URL:
/// - `http://` or `https://` only
/// - no embedded userinfo (`user:pass@host`)
/// - no control characters
/// - valid host and port
pub fn validate_public_url(raw: &str) -> Result<Url, SandboxFetchError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return Err(SandboxFetchError::InvalidUrl(raw.to_owned()));
    }
    let parsed =
        Url::parse(trimmed).map_err(|e| SandboxFetchError::InvalidUrl(format!("{trimmed}: {e}")))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => return Err(SandboxFetchError::DisallowedScheme(other.to_owned())),
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(SandboxFetchError::UserinfoNotAllowed);
    }
    if parsed.host_str().is_none_or(|h| h.trim().is_empty()) {
        return Err(SandboxFetchError::InvalidUrl(format!(
            "{trimmed}: missing host"
        )));
    }
    if parsed.port_or_known_default().is_none() {
        return Err(SandboxFetchError::InvalidUrl(format!(
            "{trimmed}: missing port"
        )));
    }
    Ok(parsed)
}

fn check_ipv4_blocked(ip: Ipv4Addr) -> Option<&'static str> {
    let o = ip.octets();
    if o[0] == 0 {
        return Some("unspecified/this-network (0.0.0.0/8)");
    }
    if o[0] == 10 {
        return Some("RFC1918 private (10.0.0.0/8)");
    }
    if o[0] == 100 && (64..=127).contains(&o[1]) {
        return Some("CGNAT / Tailscale shared space (100.64.0.0/10)");
    }
    if o[0] == 127 {
        return Some("loopback (127.0.0.0/8)");
    }
    if o[0] == 169 && o[1] == 254 {
        return Some("link-local / cloud metadata (169.254.0.0/16)");
    }
    if o[0] == 172 && (16..=31).contains(&o[1]) {
        return Some("RFC1918 private (172.16.0.0/12)");
    }
    if o[0] == 192 && o[1] == 0 && o[2] == 0 {
        return Some("IETF protocol assignments (192.0.0.0/24)");
    }
    if o[0] == 192 && o[1] == 0 && o[2] == 2 {
        return Some("TEST-NET-1 documentation (192.0.2.0/24)");
    }
    if o[0] == 192 && o[1] == 168 {
        return Some("RFC1918 private (192.168.0.0/16)");
    }
    if o[0] == 198 && (18..=19).contains(&o[1]) {
        return Some("benchmarking (198.18.0.0/15)");
    }
    if o[0] == 198 && o[1] == 51 && o[2] == 100 {
        return Some("TEST-NET-2 documentation (198.51.100.0/24)");
    }
    if o[0] == 203 && o[1] == 0 && o[2] == 113 {
        return Some("TEST-NET-3 documentation (203.0.113.0/24)");
    }
    if (224..=239).contains(&o[0]) {
        return Some("multicast (224.0.0.0/4)");
    }
    if o[0] >= 240 {
        return Some("reserved/broadcast (240.0.0.0/4)");
    }
    None
}

/// Returns a block reason if `ip` belongs to any loopback, private, link-local,
/// CGNAT/Tailscale, cloud-metadata, multicast, unspecified, ULA, reserved, or
/// IPv4-mapped/compatible/NAT64 equivalent range.
pub fn is_blocked_ip(ip: IpAddr) -> Option<&'static str> {
    match ip {
        IpAddr::V4(v4) => check_ipv4_blocked(v4),
        IpAddr::V6(v6) => {
            if v6.is_unspecified() {
                return Some("IPv6 unspecified (::)");
            }
            if v6.is_loopback() {
                return Some("IPv6 loopback (::1)");
            }
            let seg = v6.segments();
            // IPv4-mapped IPv6 (::ffff:0:0/96)
            if seg[0] == 0
                && seg[1] == 0
                && seg[2] == 0
                && seg[3] == 0
                && seg[4] == 0
                && seg[5] == 0xffff
            {
                let v4 = Ipv4Addr::from(((seg[6] as u32) << 16) | (seg[7] as u32));
                return check_ipv4_blocked(v4).or(Some("IPv4-mapped IPv6 address"));
            }
            // Deprecated IPv4-compatible IPv6 (::/96)
            if seg[0] == 0 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 && seg[4] == 0 && seg[5] == 0
            {
                let v4 = Ipv4Addr::from(((seg[6] as u32) << 16) | (seg[7] as u32));
                return check_ipv4_blocked(v4);
            }
            // NAT64 well-known prefix (64:ff9b::/96)
            if seg[0] == 0x0064
                && seg[1] == 0xff9b
                && seg[2] == 0
                && seg[3] == 0
                && seg[4] == 0
                && seg[5] == 0
            {
                let v4 = Ipv4Addr::from(((seg[6] as u32) << 16) | (seg[7] as u32));
                return check_ipv4_blocked(v4);
            }
            // RFC 8215 local-use NAT64 (64:ff9b:1::/48)
            if seg[0] == 0x0064 && seg[1] == 0xff9b && seg[2] == 0x0001 {
                return Some("IPv6 local-use NAT64 (64:ff9b:1::/48)");
            }
            // RFC 6666 discard-only (100::/64)
            if seg[0] == 0x0100 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 {
                return Some("IPv6 discard-only (100::/64)");
            }
            // 6to4 (2002::/16)
            if seg[0] == 0x2002 {
                return Some("IPv6 6to4 (2002::/16)");
            }
            if (seg[0] & 0xfe00) == 0xfc00 {
                return Some("IPv6 unique local (fc00::/7)");
            }
            if (seg[0] & 0xffc0) == 0xfe80 {
                return Some("IPv6 link-local (fe80::/10)");
            }
            if (seg[0] & 0xffc0) == 0xfec0 {
                return Some("IPv6 site-local (fec0::/10)");
            }
            if (seg[0] & 0xff00) == 0xff00 {
                return Some("IPv6 multicast (ff00::/8)");
            }
            if seg[0] == 0x2001 && seg[1] == 0x0db8 {
                return Some("IPv6 documentation (2001:db8::/32)");
            }
            None
        }
    }
}

fn ip_allowed_by_cfg(ip: IpAddr, host: &str, cfg: &FetchConfig) -> Result<(), SandboxFetchError> {
    if let Some(reason) = is_blocked_ip(ip) {
        #[cfg(test)]
        if cfg.allow_loopback_for_tests && ip.is_loopback() {
            return Ok(());
        }
        let _ = cfg;
        return Err(SandboxFetchError::BlockedIp {
            host: host.to_owned(),
            ip,
            reason,
        });
    }
    Ok(())
}

async fn resolve_and_validate_host(
    url: &Url,
    deadline: Instant,
    cfg: &FetchConfig,
) -> Result<(String, bool, Vec<SocketAddr>), SandboxFetchError> {
    let raw_host = url
        .host_str()
        .ok_or_else(|| SandboxFetchError::InvalidUrl(url.as_str().to_owned()))?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| SandboxFetchError::InvalidUrl(url.as_str().to_owned()))?;
    let trimmed_host = raw_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw_host);

    if let Ok(ip) = trimmed_host.parse::<IpAddr>() {
        ip_allowed_by_cfg(ip, trimmed_host, cfg)?;
        return Ok((trimmed_host.to_owned(), true, vec![SocketAddr::new(ip, port)]));
    }

    let lookup_res = timeout_at(deadline, tokio::net::lookup_host((trimmed_host, port)))
        .await
        .map_err(|_| SandboxFetchError::Timeout(format!("DNS lookup for '{trimmed_host}'")))?
        .map_err(|e| SandboxFetchError::DnsResolutionFailed(format!("{trimmed_host}: {e}")))?;

    let addrs: Vec<SocketAddr> = lookup_res.collect();
    if addrs.is_empty() {
        return Err(SandboxFetchError::DnsResolutionFailed(format!(
            "{trimmed_host}: no addresses returned"
        )));
    }
    // Validate EVERY resolved address before pinning to prevent mixed public/private DNS replies.
    for addr in &addrs {
        ip_allowed_by_cfg(addr.ip(), trimmed_host, cfg)?;
    }
    Ok((trimmed_host.to_owned(), false, addrs))
}

fn is_disallowed_content_type(ct: &str) -> bool {
    let media = ct
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    media.starts_with("image/")
        || media.starts_with("video/")
        || media.starts_with("audio/")
        || media.starts_with("font/")
        || matches!(
            media.as_str(),
            "application/octet-stream"
                | "application/pdf"
                | "application/zip"
                | "application/gzip"
                | "application/x-tar"
                | "application/x-gzip"
                | "application/wasm"
        )
}

/// Fetch a public web page or RSS/Atom feed with strict SSRF protection:
/// - scheme allowlist (`http://`, `https://`), no userinfo
/// - DNS resolved and validated against all blocked ranges BEFORE connecting
/// - exact validated `SocketAddr`s pinned per hop (prevents DNS-rebinding TOCTOU)
/// - environment proxies disabled (`.no_proxy()`)
/// - manual redirect handling (re-validated every hop, capped at `max_redirects` <= 3)
/// - hard total deadline timeout and streaming byte cap (256 KiB default)
/// - secret-redacted and wrapped in balanced `<<< ... >>>` untrusted fences
pub async fn fetch_public_url(
    raw_url: &str,
    cfg: &FetchConfig,
) -> Result<FetchedDocument, SandboxFetchError> {
    let deadline = Instant::now() + cfg.timeout;
    let max_hops = cfg.max_redirects.min(MAX_REDIRECT_HOPS);
    let mut current_url = validate_public_url(raw_url)?;
    let requested_url = current_url.as_str().to_owned();

    for hop in 0..=max_hops {
        let now = Instant::now();
        if now >= deadline {
            return Err(SandboxFetchError::Timeout(current_url.as_str().to_owned()));
        }
        let remaining = deadline.saturating_duration_since(now);

        let (host, is_ip_literal, validated_addrs) =
            resolve_and_validate_host(&current_url, deadline, cfg).await?;

        let mut builder = Client::builder()
            .timeout(remaining)
            .connect_timeout(remaining.min(Duration::from_secs(10)))
            .redirect(Policy::none())
            .no_proxy()
            .user_agent(&cfg.user_agent);

        if !is_ip_literal {
            builder = builder.resolve_to_addrs(&host, &validated_addrs);
        }

        let client = builder.build()?;
        let send_res = timeout_at(
            deadline,
            client
                .get(current_url.clone())
                .header(
                    ACCEPT,
                    "text/html, application/rss+xml, application/atom+xml, application/xml, text/plain;q=0.9",
                )
                .send(),
        )
        .await
        .map_err(|_| SandboxFetchError::Timeout(current_url.as_str().to_owned()))?;
        let mut resp = send_res?;

        if resp.status().is_redirection() {
            if hop >= max_hops {
                return Err(SandboxFetchError::TooManyRedirects(max_hops));
            }
            let Some(loc_hdr) = resp.headers().get(LOCATION) else {
                return Err(SandboxFetchError::HttpStatus {
                    url: current_url.as_str().to_owned(),
                    status: resp.status().as_u16(),
                });
            };
            let loc_str = loc_hdr
                .to_str()
                .map_err(|_| SandboxFetchError::InvalidUrl("non-ASCII redirect Location".to_owned()))?;
            let next_url = current_url
                .join(loc_str.trim())
                .map_err(|e| SandboxFetchError::InvalidUrl(format!("bad redirect '{loc_str}': {e}")))?;
            current_url = validate_public_url(next_url.as_str())?;
            continue;
        }

        if !resp.status().is_success() {
            return Err(SandboxFetchError::HttpStatus {
                url: current_url.as_str().to_owned(),
                status: resp.status().as_u16(),
            });
        }

        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("text/plain")
            .to_owned();
        if is_disallowed_content_type(&content_type) {
            return Err(SandboxFetchError::UnsupportedContentType(content_type));
        }

        let max_bytes = cfg.max_bytes.max(1);
        let mut buf: Vec<u8> = Vec::with_capacity(max_bytes.min(64 * 1024));
        let mut truncated = false;
        while let Some(chunk) = timeout_at(deadline, resp.chunk())
            .await
            .map_err(|_| SandboxFetchError::Timeout(current_url.as_str().to_owned()))??
        {
            if chunk.is_empty() {
                continue;
            }
            let remaining_cap = max_bytes.saturating_sub(buf.len());
            if remaining_cap == 0 {
                truncated = true;
                break;
            }
            if chunk.len() > remaining_cap {
                buf.extend_from_slice(&chunk[..remaining_cap]);
                truncated = true;
                break;
            }
            buf.extend_from_slice(&chunk);
        }
        drop(resp);

        let bytes_read = buf.len();
        let raw_text = String::from_utf8_lossy(&buf).into_owned();
        let lower_ct = content_type.to_ascii_lowercase();
        let looks_like_feed = lower_ct.contains("rss")
            || lower_ct.contains("atom")
            || lower_ct.contains("xml")
            || is_feed_markup(&raw_text);
        let looks_like_html = lower_ct.contains("html")
            || (!looks_like_feed && raw_text.to_ascii_lowercase().contains("<html"));

        let (kind, title, extracted) = if looks_like_feed {
            let items = parse_feed(&raw_text);
            if !items.is_empty() {
                let feed_title = extract_first_tag_inner(&raw_text, "title")
                    .map(|t| collapse_whitespace(&decode_html_entities(&strip_cdata(t))))
                    .filter(|t| !t.is_empty());
                let formatted = format_feed_items(&items);
                ("feed".to_owned(), feed_title, formatted)
            } else {
                ("xml".to_owned(), None, extract_html_text(&raw_text).1)
            }
        } else if looks_like_html {
            let (t, text) = extract_html_text(&raw_text);
            ("html".to_owned(), t, text)
        } else {
            ("text".to_owned(), None, collapse_blank_lines(&raw_text))
        };

        let red = redact_secret_like(&extracted);
        let mut redacted_secrets = red.redaction_count;
        let safe_title = title.map(|raw_t| {
            let red_t = redact_secret_like(&raw_t);
            redacted_secrets += red_t.redaction_count;
            escape_fence_markers(&red_t.redacted_text)
        });
        let fenced = fence_untrusted(&red.redacted_text, cfg.max_fenced_bytes);

        return Ok(FetchedDocument {
            requested_url,
            final_url: current_url.as_str().to_owned(),
            content_type,
            kind,
            title: safe_title,
            plain_text: red.redacted_text,
            fenced_text: fenced.content,
            bytes_read,
            truncated,
            redirects_followed: hop,
            redacted_secrets,
        });
    }

    Err(SandboxFetchError::TooManyRedirects(max_hops))
}

fn is_feed_markup(raw: &str) -> bool {
    let head_end = raw.floor_boundary_compat(1024);
    let lower = raw[..head_end].to_ascii_lowercase();
    lower.contains("<rss") || lower.contains("<feed") || lower.contains("<rdf:rdf")
}

trait FloorBoundaryCompat {
    fn floor_boundary_compat(&self, max_bytes: usize) -> usize;
}

impl FloorBoundaryCompat for str {
    fn floor_boundary_compat(&self, max_bytes: usize) -> usize {
        rusty_ai_core::text::floor_char_boundary(self, max_bytes)
    }
}

/// Extract clean readable text and optional `<title>` from HTML using a single-pass
/// linear scanner (strips comments, `<script>`, `<style>`, `<noscript>`, `<svg>`, `<template>`).
pub fn extract_html_text(html: &str) -> (Option<String>, String) {
    let bytes = html.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut out = String::with_capacity(len.min(8192));
    let mut title_text: Option<String> = None;

    while i < len {
        if bytes[i] == b'<' {
            // HTML comment <!-- ... -->
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                }
                break;
            }
            // CDATA section
            if html[i..].starts_with("<![CDATA[") {
                if let Some(end) = html[i + 9..].find("]]>") {
                    out.push_str(&html[i + 9..i + 9 + end]);
                    i += 9 + end + 3;
                    continue;
                }
                out.push_str(&html[i + 9..]);
                break;
            }
            // Find closing '>'
            let Some(gt_rel) = html[i + 1..].find('>') else {
                break;
            };
            let tag_raw = &html[i + 1..i + 1 + gt_rel];
            let next_i = i + 1 + gt_rel + 1;

            let trimmed = tag_raw.trim();
            let is_closing = trimmed.starts_with('/');
            let name_start = if is_closing {
                trimmed[1..].trim_start()
            } else {
                trimmed
            };
            let tag_name: String = name_start
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == ':' || *c == '-')
                .collect::<String>()
                .to_ascii_lowercase();
            let self_closing = trimmed.ends_with('/');

            if !is_closing && !self_closing {
                if tag_name == "title" && title_text.is_none() {
                    if let Some((inner, end_pos)) = find_closing_tag_ci(html, next_i, "title") {
                        let decoded = collapse_whitespace(&decode_html_entities(inner));
                        if !decoded.is_empty() {
                            title_text = Some(decoded);
                        }
                        i = end_pos;
                        continue;
                    }
                }
                if matches!(
                    tag_name.as_str(),
                    "script" | "style" | "noscript" | "svg" | "template"
                ) {
                    if let Some((_, end_pos)) = find_closing_tag_ci(html, next_i, &tag_name) {
                        i = end_pos;
                        continue;
                    }
                    // Unclosed skip block: drop remainder safely.
                    break;
                }
            }

            if matches!(
                tag_name.as_str(),
                "p" | "div"
                    | "br"
                    | "li"
                    | "tr"
                    | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "article"
                    | "section"
                    | "header"
                    | "footer"
                    | "blockquote"
                    | "pre"
                    | "hr"
            ) {
                if !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                }
            } else if !out.ends_with([' ', '\n', '\t']) && !out.is_empty() {
                out.push(' ');
            }

            i = next_i;
            continue;
        }

        let ch_start = i;
        while i < len && bytes[i] != b'<' {
            i += 1;
        }
        out.push_str(&html[ch_start..i]);
    }

    let decoded = decode_html_entities(&out);
    (title_text, collapse_blank_lines(&decoded))
}

fn find_closing_tag_ci<'a>(
    input: &'a str,
    start: usize,
    tag_name: &str,
) -> Option<(&'a str, usize)> {
    let lower = input[start..].to_ascii_lowercase();
    let needle = format!("</{tag_name}");
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(&needle) {
        let abs_in_lower = search_from + rel;
        let after_name = abs_in_lower + needle.len();
        if after_name >= lower.len() {
            break;
        }
        let next_b = lower.as_bytes()[after_name];
        if next_b == b'>' || next_b.is_ascii_whitespace() {
            if let Some(gt_rel) = lower[after_name..].find('>') {
                let end_abs = start + after_name + gt_rel + 1;
                return Some((&input[start..start + abs_in_lower], end_abs));
            }
            return None;
        }
        search_from = after_name;
    }
    None
}

fn strip_cdata(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(after) = s.strip_prefix("<![CDATA[") {
        s = after.strip_suffix("]]>").unwrap_or(after);
    }
    s.to_owned()
}

fn extract_first_tag_inner<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let lower = xml.to_ascii_lowercase();
    let open = format!("<{tag}");
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find(&open) {
        let abs = pos + rel;
        let after = abs + open.len();
        let &next_b = lower.as_bytes().get(after)?;
        if next_b != b'>' && next_b != b'/' && !next_b.is_ascii_whitespace() {
            pos = after;
            continue;
        }
        let gt_rel = lower[after..].find('>')?;
        let open_end = after + gt_rel;
        if lower[after..open_end].trim_end().ends_with('/') {
            pos = open_end + 1;
            continue;
        }
        let inner_start = open_end + 1;
        let (inner, _) = find_closing_tag_ci(xml, inner_start, tag)?;
        return Some(inner);
    }
    None
}

fn extract_atom_link(block: &str) -> Option<String> {
    let lower = block.to_ascii_lowercase();
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("<link") {
        let abs = pos + rel;
        let after = abs + 5;
        let Some(&next_b) = lower.as_bytes().get(after) else {
            break;
        };
        if next_b != b'>' && next_b != b'/' && !next_b.is_ascii_whitespace() {
            pos = after;
            continue;
        }
        let Some(gt_rel) = block[after..].find('>') else {
            break;
        };
        let attrs = &block[after..after + gt_rel];
        if let Some(href) = extract_attr_value(attrs, "href") {
            let trimmed = decode_html_entities(&href).trim().to_owned();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
        pos = after + gt_rel + 1;
    }
    None
}

fn extract_attr_value(attrs: &str, attr_name: &str) -> Option<String> {
    let lower = attrs.to_ascii_lowercase();
    let needle = format!("{attr_name}=");
    let pos = lower.find(&needle)?;
    let rest = attrs[pos + needle.len()..].trim_start();
    let (quote, after_q) = if let Some(s) = rest.strip_prefix('"') {
        ('"', s)
    } else if let Some(s) = rest.strip_prefix('\'') {
        ('\'', s)
    } else {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        return Some(rest[..end].to_owned());
    };
    let end = after_q.find(quote)?;
    Some(after_q[..end].to_owned())
}

fn collect_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let lower = xml.to_ascii_lowercase();
    let open = format!("<{tag}");
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while blocks.len() < MAX_FEED_ITEMS {
        let Some(rel) = lower[pos..].find(&open) else {
            break;
        };
        let abs = pos + rel;
        let after = abs + open.len();
        let Some(&next_b) = lower.as_bytes().get(after) else {
            break;
        };
        if next_b != b'>' && !next_b.is_ascii_whitespace() {
            pos = after;
            continue;
        }
        let Some(gt_rel) = lower[after..].find('>') else {
            break;
        };
        let inner_start = after + gt_rel + 1;
        let Some((inner, end_pos)) = find_closing_tag_ci(xml, inner_start, tag) else {
            break;
        };
        blocks.push(inner);
        pos = end_pos;
    }
    blocks
}

/// Parse RSS 2.0 (`<item>`) or Atom (`<entry>`) feeds without external XML crates.
pub fn parse_feed(xml: &str) -> Vec<FeedItem> {
    let mut blocks = collect_blocks(xml, "item");
    let is_atom = blocks.is_empty();
    if is_atom {
        blocks = collect_blocks(xml, "entry");
    }

    let mut items = Vec::with_capacity(blocks.len());
    for block in blocks {
        let title = extract_first_tag_inner(block, "title")
            .map(|t| collapse_whitespace(&extract_html_text(&strip_cdata(t)).1))
            .unwrap_or_default();

        let link = extract_first_tag_inner(block, "link")
            .map(|l| decode_html_entities(&strip_cdata(l)).trim().to_owned())
            .filter(|l| !l.is_empty())
            .or_else(|| extract_atom_link(block));

        let raw_summary = extract_first_tag_inner(block, "summary")
            .or_else(|| extract_first_tag_inner(block, "description"))
            .or_else(|| extract_first_tag_inner(block, "content:encoded"))
            .or_else(|| extract_first_tag_inner(block, "content"))
            .unwrap_or("");
        let summary = collapse_whitespace(&extract_html_text(&strip_cdata(raw_summary)).1);

        if title.is_empty() && summary.is_empty() {
            continue;
        }
        items.push(FeedItem {
            title,
            link,
            summary,
        });
    }
    items
}

fn format_feed_items(items: &[FeedItem]) -> String {
    items
        .iter()
        .map(|it| {
            let mut line = if it.title.is_empty() {
                "- (untitled)".to_owned()
            } else {
                format!("- {}", it.title)
            };
            if let Some(link) = &it.link {
                line.push_str(&format!(" ({link})"));
            }
            if !it.summary.is_empty() {
                line.push_str(&format!(": {}", it.summary));
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Single-pass HTML entity decoder covering common named, decimal, and hex entities.
pub fn decode_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after_amp = &rest[amp + 1..];
        let Some(semi) = after_amp.find(';') else {
            out.push('&');
            rest = after_amp;
            continue;
        };
        if semi == 0 || semi > 12 {
            out.push('&');
            rest = after_amp;
            continue;
        }
        let ent = &after_amp[..semi];
        let decoded = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            "mdash" => Some('\u{2014}'),
            "ndash" => Some('\u{2013}'),
            "hellip" => Some('\u{2026}'),
            "lsquo" => Some('\u{2018}'),
            "rsquo" => Some('\u{2019}'),
            "ldquo" => Some('\u{201C}'),
            "rdquo" => Some('\u{201D}'),
            _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
            }
            _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
            _ => None,
        };
        if let Some(ch) = decoded {
            out.push(ch);
            rest = &after_amp[semi + 1..];
        } else {
            out.push('&');
            rest = after_amp;
        }
    }
    out.push_str(rest);
    out
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn collapse_blank_lines(s: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut prev_blank = true;
    for raw in s.replace("\r\n", "\n").lines() {
        let collapsed = collapse_whitespace(raw);
        if collapsed.is_empty() {
            if !prev_blank {
                lines.push(String::new());
                prev_blank = true;
            }
        } else {
            lines.push(collapsed);
            prev_blank = false;
        }
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        http::{header, HeaderValue, StatusCode},
        response::IntoResponse,
        routing::get,
        Router,
    };
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use tokio::net::TcpListener;

    #[test]
    fn ip_blocklist_blocks_all_private_cgnat_metadata_and_mapped_ranges() {
        let blocked = [
            "127.0.0.1",
            "127.255.255.254",
            "10.0.0.1",
            "172.16.0.1",
            "172.31.255.254",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "100.99.88.48",
            "100.127.255.254",
            "0.0.0.0",
            "192.0.0.1",
            "192.0.2.1",
            "198.18.0.1",
            "198.51.100.42",
            "203.0.113.7",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "::1",
            "::",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "fec0::1",
            "ff02::1",
            "100::1",
            "2001:db8::1",
            "2002:7f00:1::",
            "64:ff9b:1::1",
            "::ffff:127.0.0.1",
            "::ffff:100.99.88.48",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.1",
            "::ffff:192.168.1.5",
            "64:ff9b::127.0.0.1",
            "64:ff9b::169.254.169.254",
        ];
        for raw in blocked {
            let ip: IpAddr = raw.parse().unwrap();
            assert!(is_blocked_ip(ip).is_some(), "expected {raw} to be blocked");
        }

        let allowed = [
            "1.1.1.1",
            "8.8.8.8",
            "93.184.216.34",
            "100.63.255.255",
            "100.128.0.1",
            "172.15.255.255",
            "172.32.0.1",
            "2606:2800:220:1:248:1893:25c8:1946",
        ];
        for raw in allowed {
            let ip: IpAddr = raw.parse().unwrap();
            assert!(is_blocked_ip(ip).is_none(), "expected {raw} to be allowed");
        }
    }

    #[test]
    fn url_validation_rejects_bad_schemes_and_userinfo() {
        assert!(validate_public_url("https://example.com/path").is_ok());
        assert!(validate_public_url("http://example.com").is_ok());
        assert!(matches!(
            validate_public_url("file:///etc/passwd"),
            Err(SandboxFetchError::DisallowedScheme(_))
        ));
        assert!(matches!(
            validate_public_url("ftp://example.com/a"),
            Err(SandboxFetchError::DisallowedScheme(_))
        ));
        assert!(matches!(
            validate_public_url("data:text/plain,hello"),
            Err(SandboxFetchError::DisallowedScheme(_))
        ));
        assert!(matches!(
            validate_public_url("http://user:pass@example.com/"),
            Err(SandboxFetchError::UserinfoNotAllowed)
        ));
    }

    #[test]
    fn html_and_feed_extraction_strip_active_tags_and_decode_entities() {
        let html = r#"
        <html><head><title>Rust &amp; Friends</title>
        <style>body { color: red; }</style>
        <script>alert('evil');</script></head>
        <body><!-- secret comment --><noscript>enable js</noscript>
        <h1>Hello &lt;World&gt;</h1>
        <p>First &#x2014; paragraph &nbsp; here.</p>
        <p>Second >>> breakout attempt <<<</p></body></html>"#;
        let (title, text) = extract_html_text(html);
        assert_eq!(title.as_deref(), Some("Rust & Friends"));
        assert!(text.contains("Hello <World>"));
        assert!(text.contains("First \u{2014} paragraph here."));
        assert!(!text.contains("alert("));
        assert!(!text.contains("color: red"));
        assert!(!text.contains("enable js"));
        assert!(!text.contains("secret comment"));

        let rss = r#"<?xml version="1.0"?>
        <rss version="2.0"><channel><title>Lab Feed</title>
        <item><title><![CDATA[Item One &amp; Two]]></title>
        <link>https://example.com/1</link>
        <description><![CDATA[<p>Summary <b>bold</b></p>]]></description></item>
        </channel></rss>"#;
        let rss_items = parse_feed(rss);
        assert_eq!(rss_items.len(), 1);
        assert_eq!(rss_items[0].title, "Item One & Two");
        assert_eq!(rss_items[0].link.as_deref(), Some("https://example.com/1"));
        assert_eq!(rss_items[0].summary, "Summary bold");

        let atom = r#"<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom"><title>Atom Feed</title>
        <entry><title>Atom Entry</title>
        <link rel="alternate" href="https://example.com/atom-1" />
        <summary>Hello &amp; welcome.</summary></entry></feed>"#;
        let atom_items = parse_feed(atom);
        assert_eq!(atom_items.len(), 1);
        assert_eq!(atom_items[0].title, "Atom Entry");
        assert_eq!(
            atom_items[0].link.as_deref(),
            Some("https://example.com/atom-1")
        );
        assert_eq!(atom_items[0].summary, "Hello & welcome.");
    }

    #[tokio::test]
    async fn production_default_blocks_loopback_with_zero_hits() {
        let hits = Arc::new(AtomicUsize::new(0));
        let h = hits.clone();
        let app = Router::new().route(
            "/",
            get(move || {
                h.fetch_add(1, Ordering::SeqCst);
                async { "should never reach" }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let err = fetch_public_url(&format!("http://{addr}/"), &FetchConfig::default())
            .await
            .unwrap_err();
        task.abort();
        assert!(matches!(err, SandboxFetchError::BlockedIp { .. }));
        assert_eq!(hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn redirect_ssrf_hop_limit_byte_cap_and_redaction() {
        let fake_tok = ["sk", "-", "ant", "-", "fetchSecretABCDEFGHIJKLMNOP"].concat();
        let html_body = format!(
            "<html><head><title>Safe Page >>>>> &lt;&lt;&lt;&lt;&lt; {fake_tok}</title></head><body><script>bad()</script><p>Useful note >>>>> &lt;&lt;&lt;&lt;&lt; breakout {fake_tok}</p></body></html>"
        );
        let big_body = "A".repeat(DEFAULT_MAX_RESPONSE_BYTES + 10_000);
        let exact_body = "B".repeat(DEFAULT_MAX_RESPONSE_BYTES);

        let app = Router::new()
            .route(
                "/redir-meta",
                get(|| async {
                    (
                        StatusCode::FOUND,
                        [(LOCATION, HeaderValue::from_static("http://169.254.169.254/latest/meta-data/"))],
                    )
                        .into_response()
                }),
            )
            .route(
                "/redir-tailscale",
                get(|| async {
                    (
                        StatusCode::FOUND,
                        [(LOCATION, HeaderValue::from_static("http://100.99.88.48/"))],
                    )
                        .into_response()
                }),
            )
            .route(
                "/redir-file",
                get(|| async {
                    (
                        StatusCode::FOUND,
                        [(LOCATION, HeaderValue::from_static("file:///etc/passwd"))],
                    )
                        .into_response()
                }),
            )
            .route(
                "/loop/0",
                get(|| async {
                    (StatusCode::FOUND, [(LOCATION, HeaderValue::from_static("/loop/1"))]).into_response()
                }),
            )
            .route(
                "/loop/1",
                get(|| async {
                    (StatusCode::FOUND, [(LOCATION, HeaderValue::from_static("/loop/2"))]).into_response()
                }),
            )
            .route(
                "/loop/2",
                get(|| async {
                    (StatusCode::FOUND, [(LOCATION, HeaderValue::from_static("/loop/3"))]).into_response()
                }),
            )
            .route(
                "/loop/3",
                get(|| async {
                    (StatusCode::FOUND, [(LOCATION, HeaderValue::from_static("/loop/4"))]).into_response()
                }),
            )
            .route("/loop/4", get(|| async { "too far" }))
            .route(
                "/big",
                get(move || {
                    let b = big_body.clone();
                    async move {
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "text/plain")],
                            b,
                        )
                    }
                }),
            )
            .route(
                "/exact",
                get(move || {
                    let b = exact_body.clone();
                    async move {
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "text/plain")],
                            b,
                        )
                    }
                }),
            )
            .route(
                "/page",
                get(move || {
                    let h = html_body.clone();
                    async move {
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
                            h,
                        )
                    }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let cfg = FetchConfig {
            allow_loopback_for_tests: true,
            ..FetchConfig::default()
        };

        assert!(matches!(
            fetch_public_url(&format!("http://{addr}/redir-meta"), &cfg).await,
            Err(SandboxFetchError::BlockedIp { .. })
        ));
        assert!(matches!(
            fetch_public_url(&format!("http://{addr}/redir-tailscale"), &cfg).await,
            Err(SandboxFetchError::BlockedIp { .. })
        ));
        assert!(matches!(
            fetch_public_url(&format!("http://{addr}/redir-file"), &cfg).await,
            Err(SandboxFetchError::DisallowedScheme(_))
        ));
        assert!(matches!(
            fetch_public_url(&format!("http://{addr}/loop/0"), &cfg).await,
            Err(SandboxFetchError::TooManyRedirects(MAX_REDIRECT_HOPS))
        ));

        let big = fetch_public_url(&format!("http://{addr}/big"), &cfg)
            .await
            .unwrap();
        assert!(big.truncated);
        assert_eq!(big.bytes_read, DEFAULT_MAX_RESPONSE_BYTES);

        let exact = fetch_public_url(&format!("http://{addr}/exact"), &cfg)
            .await
            .unwrap();
        assert!(!exact.truncated, "exact max_bytes body must not be falsely truncated");
        assert_eq!(exact.bytes_read, DEFAULT_MAX_RESPONSE_BYTES);

        let doc = fetch_public_url(&format!("http://{addr}/page"), &cfg)
            .await
            .unwrap();
        task.abort();

        assert_eq!(doc.kind, "html");
        let title_val = doc.title.as_deref().unwrap();
        assert!(title_val.contains("Safe Page"));
        assert!(!title_val.contains(">>>") && !title_val.contains("<<<"));
        assert!(!title_val.contains(&fake_tok));
        assert!(!doc.plain_text.contains(&fake_tok));
        assert!(!doc.fenced_text.contains(&fake_tok));
        assert!(doc.redacted_secrets >= 2);
        assert!(doc.fenced_text.starts_with("<<<\n"));
        assert!(doc.fenced_text.ends_with("\n>>>"));
        let inner_fenced = doc
            .fenced_text
            .strip_prefix("<<<\n")
            .unwrap()
            .strip_suffix("\n>>>")
            .unwrap();
        assert!(!inner_fenced.contains(">>>") && !inner_fenced.contains("<<<"));
    }
}
