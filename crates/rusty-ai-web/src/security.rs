use crate::error::{ApiError, WebError};
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, Method, Request};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::net::{IpAddr, SocketAddr};
use std::str::FromStr;

pub const CSP_POLICY: &str = "default-src 'self'; connect-src 'self' blob:; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self'";

#[derive(Debug, Clone)]
pub struct SecurityPolicy {
    pub bind_addr: SocketAddr,
    pub allow_remote_bind: bool,
}

impl SecurityPolicy {
    pub fn new(bind_addr: SocketAddr, allow_remote_bind: bool) -> Self {
        Self {
            bind_addr,
            allow_remote_bind,
        }
    }
}

pub fn validate_bind_addr(addr: SocketAddr, allow_remote_bind: bool) -> Result<(), WebError> {
    if !allow_remote_bind && !addr.ip().is_loopback() {
        return Err(WebError::NonLoopbackBind(addr));
    }
    Ok(())
}

/// Apply defensive response headers to every HTTP response (including errors).
pub async fn security_headers_middleware(request: Request<Body>, next: Next) -> Response {
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(CSP_POLICY),
    );
    response
}

fn single_header_str<'a>(
    headers: &'a HeaderMap,
    name: &'static str,
    dup_error: ApiError,
    invalid_error: ApiError,
) -> Result<Option<&'a str>, ApiError> {
    let mut iter = headers.get_all(name).iter();
    let Some(first) = iter.next() else {
        return Ok(None);
    };
    if iter.next().is_some() {
        return Err(dup_error);
    }
    let text = first.to_str().map_err(|_| invalid_error)?;
    Ok(Some(text))
}

/// Enforce strict single-header, Host (anti-DNS-rebinding), Sec-Fetch-Site, and Origin CSRF checks.
pub async fn host_and_csrf_middleware(
    State(policy): State<SecurityPolicy>,
    request: Request<Body>,
    next: Next,
) -> Response {
    let headers = request.headers();

    // 1. Validate single Host header on EVERY request to prevent DNS rebinding and request smuggling.
    let host_raw = match single_header_str(
        headers,
        header::HOST.as_str(),
        ApiError::bad_request("duplicate_header", "multiple Host headers are not permitted"),
        ApiError::forbidden("invalid_host", "invalid Host header encoding"),
    ) {
        Ok(v) => v,
        Err(err) => return err.into_response(),
    };
    let (request_host, request_port) =
        match validate_host_header(host_raw, policy.bind_addr, policy.allow_remote_bind) {
            Ok(parsed) => parsed,
            Err(err) => return err.into_response(),
        };

    // 2. Enforce CSRF checks on mutating HTTP methods (also rejecting duplicate CSRF headers).
    if is_mutating_method(request.method()) {
        let sfs_opt = match single_header_str(
            headers,
            "sec-fetch-site",
            ApiError::forbidden(
                "csrf_rejected",
                "multiple Sec-Fetch-Site headers are not permitted",
            ),
            ApiError::forbidden("csrf_rejected", "invalid Sec-Fetch-Site header"),
        ) {
            Ok(v) => v,
            Err(err) => return err.into_response(),
        };
        if let Some(sfs) = sfs_opt {
            let normalized = sfs.trim().to_ascii_lowercase();
            if !matches!(normalized.as_str(), "same-origin" | "none") {
                return ApiError::forbidden(
                    "csrf_rejected",
                    format!("cross-site request rejected (Sec-Fetch-Site: {normalized})"),
                )
                .into_response();
            }
        }

        let origin_opt = match single_header_str(
            headers,
            header::ORIGIN.as_str(),
            ApiError::forbidden("csrf_rejected", "multiple Origin headers are not permitted"),
            ApiError::forbidden("csrf_rejected", "invalid Origin header"),
        ) {
            Ok(v) => v,
            Err(err) => return err.into_response(),
        };
        if let Some(origin) = origin_opt {
            if let Err(err) = validate_origin_for_request(
                origin,
                &request_host,
                request_port,
                policy.bind_addr,
                policy.allow_remote_bind,
            ) {
                return err.into_response();
            }
        }
    }

    next.run(request).await
}

fn is_mutating_method(method: &Method) -> bool {
    matches!(
        *method,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    )
}

fn is_valid_hostname_literal(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 || host.starts_with('.') || host.ends_with('.') {
        return false;
    }
    for label in host.split('.') {
        if label.is_empty() || label.len() > 63 {
            return false;
        }
        if label.starts_with('-') || label.ends_with('-') {
            return false;
        }
        if !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return false;
        }
    }
    true
}

fn parse_host_and_port(authority: &str) -> Result<(String, Option<u16>), &'static str> {
    let trimmed = authority.trim();
    if trimmed.is_empty() {
        return Err("empty host");
    }
    if trimmed.contains(['/', '?', '#', '@', '\\'])
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err("invalid characters in host authority");
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return Err("unclosed IPv6 bracket");
        };
        let ip_str = &rest[..end];
        let ip = IpAddr::from_str(ip_str).map_err(|_| "invalid IPv6 literal")?;
        if !ip.is_ipv6() {
            return Err("expected IPv6 literal inside brackets");
        }
        let tail = &rest[end + 1..];
        let port = if tail.is_empty() {
            None
        } else if let Some(p_str) = tail.strip_prefix(':') {
            Some(parse_port(p_str)?)
        } else {
            return Err("unexpected trailing authority after IPv6 literal");
        };
        Ok((ip.to_string(), port))
    } else {
        if trimmed.contains('[') || trimmed.contains(']') {
            return Err("unexpected bracket in host");
        }
        match trimmed.split_once(':') {
            Some((host, port_str)) => {
                if port_str.contains(':') || host.is_empty() {
                    return Err("invalid host:port format");
                }
                let port = parse_port(port_str)?;
                let lower = host.to_ascii_lowercase();
                if let Ok(ip) = IpAddr::from_str(&lower) {
                    if !ip.is_ipv4() {
                        return Err("IPv6 literal must be bracketed");
                    }
                    Ok((ip.to_string(), Some(port)))
                } else if is_valid_hostname_literal(&lower) {
                    Ok((lower, Some(port)))
                } else {
                    Err("invalid hostname literal")
                }
            }
            None => {
                let lower = trimmed.to_ascii_lowercase();
                if let Ok(ip) = IpAddr::from_str(&lower) {
                    if !ip.is_ipv4() {
                        return Err("IPv6 literal must be bracketed");
                    }
                    Ok((ip.to_string(), None))
                } else if is_valid_hostname_literal(&lower) {
                    Ok((lower, None))
                } else {
                    Err("invalid hostname literal")
                }
            }
        }
    }
}

fn parse_port(raw: &str) -> Result<u16, &'static str> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid port");
    }
    let port: u16 = raw.parse().map_err(|_| "port out of range")?;
    if port == 0 {
        return Err("port must be 1..=65535");
    }
    Ok(port)
}

fn is_loopback_host(host: &str) -> bool {
    if host == "127.0.0.1" || host == "localhost" || host == "::1" {
        return true;
    }
    IpAddr::from_str(host).is_ok_and(|ip| ip.is_loopback())
}

fn is_allowed_host(host: &str, bind_addr: SocketAddr, allow_remote_bind: bool) -> bool {
    let bind_ip_str = bind_addr.ip().to_string();
    if is_loopback_host(host) {
        return true;
    }
    if host == bind_ip_str && !bind_addr.ip().is_unspecified() {
        return true;
    }
    if allow_remote_bind && bind_addr.ip().is_unspecified() {
        // Never treat unspecified IPs (`0.0.0.0`/`::`) as unrestricted wildcards:
        // reject unspecified literals in Host and require syntactically valid host/IP.
        if let Ok(ip) = IpAddr::from_str(host) {
            return !ip.is_unspecified();
        }
        return is_valid_hostname_literal(host);
    }
    false
}

fn port_matches(port: Option<u16>, bind_port: u16) -> bool {
    if bind_port == 0 {
        return true;
    }
    match port {
        Some(p) => p == bind_port,
        None => bind_port == 80,
    }
}

pub fn validate_host_header(
    host_raw: Option<&str>,
    bind_addr: SocketAddr,
    allow_remote_bind: bool,
) -> Result<(String, Option<u16>), ApiError> {
    let Some(raw) = host_raw else {
        return Err(ApiError::forbidden(
            "invalid_host",
            "missing Host header",
        ));
    };
    let (host, port) = parse_host_and_port(raw)
        .map_err(|msg| ApiError::forbidden("invalid_host", format!("invalid Host header: {msg}")))?;
    if !is_allowed_host(&host, bind_addr, allow_remote_bind) {
        return Err(ApiError::forbidden(
            "invalid_host",
            format!("Host '{raw}' is not permitted (loopback/bound host required)"),
        ));
    }
    if !port_matches(port, bind_addr.port()) {
        return Err(ApiError::forbidden(
            "invalid_host",
            format!(
                "Host port in '{raw}' does not match bound port {}",
                bind_addr.port()
            ),
        ));
    }
    Ok((host, port))
}

pub fn validate_origin_header(
    origin_raw: &str,
    bind_addr: SocketAddr,
    allow_remote_bind: bool,
) -> Result<(), ApiError> {
    let default_host = if bind_addr.ip().is_unspecified() {
        return Err(ApiError::forbidden(
            "csrf_rejected",
            "Origin validation for unspecified bind address requires the request Host header",
        ));
    } else {
        bind_addr.ip().to_string()
    };
    let default_port = (bind_addr.port() != 0).then_some(bind_addr.port());
    validate_origin_for_request(
        origin_raw,
        &default_host,
        default_port,
        bind_addr,
        allow_remote_bind,
    )
}

pub fn validate_origin_for_request(
    origin_raw: &str,
    request_host: &str,
    request_port: Option<u16>,
    bind_addr: SocketAddr,
    allow_remote_bind: bool,
) -> Result<(), ApiError> {
    let trimmed = origin_raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("null") {
        return Err(ApiError::forbidden(
            "csrf_rejected",
            "null or empty Origin header is not permitted",
        ));
    }
    let Some((scheme, authority)) = trimmed.split_once("://") else {
        return Err(ApiError::forbidden(
            "csrf_rejected",
            "Origin header must include http:// scheme",
        ));
    };
    if !scheme.eq_ignore_ascii_case("http") {
        return Err(ApiError::forbidden(
            "csrf_rejected",
            format!("disallowed Origin scheme '{scheme}' (expected http)"),
        ));
    }
    let (origin_host, origin_port) = parse_host_and_port(authority).map_err(|msg| {
        ApiError::forbidden("csrf_rejected", format!("invalid Origin authority: {msg}"))
    })?;
    if !port_matches(origin_port, bind_addr.port()) {
        return Err(ApiError::forbidden(
            "csrf_rejected",
            format!(
                "Origin port in '{trimmed}' does not match bound port {}",
                bind_addr.port()
            ),
        ));
    }

    if allow_remote_bind {
        // When remote bind is enabled (especially on 0.0.0.0 / ::), strictly require
        // Origin host:port to match the request's validated Host header (same-origin).
        let req_port_norm = request_port.unwrap_or(80);
        let origin_port_norm = origin_port.unwrap_or(80);
        if origin_host != request_host || origin_port_norm != req_port_norm {
            return Err(ApiError::forbidden(
                "csrf_rejected",
                format!(
                    "cross-origin request rejected (Origin '{trimmed}' does not match Host '{request_host}')"
                ),
            ));
        }
        return Ok(());
    }

    // Loopback-only mode: accept loopback origins (`127.0.0.1`, `localhost`, `[::1]`) matching bound port.
    if !is_loopback_host(&origin_host) {
        return Err(ApiError::forbidden(
            "csrf_rejected",
            format!("cross-origin request rejected (Origin: {trimmed})"),
        ));
    }
    Ok(())
}
