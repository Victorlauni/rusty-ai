use crate::error::{ApiError, WebError};
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, Method, Request};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::net::{IpAddr, SocketAddr};
use std::str::FromStr;

pub const CSP_POLICY: &str = "default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'";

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

/// Enforce strict Host (anti-DNS-rebinding), Sec-Fetch-Site, and Origin CSRF checks.
pub async fn host_and_csrf_middleware(
    State(policy): State<SecurityPolicy>,
    request: Request<Body>,
    next: Next,
) -> Response {
    // 1. Validate Host header on EVERY request to prevent DNS rebinding against localhost.
    let host_raw = request
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok());
    if let Err(err) = validate_host_header(host_raw, policy.bind_addr, policy.allow_remote_bind) {
        return err.into_response();
    }

    // 2. Enforce CSRF checks on mutating HTTP methods.
    if is_mutating_method(request.method()) {
        if let Some(sfs_val) = request.headers().get("sec-fetch-site") {
            let Ok(sfs) = sfs_val.to_str() else {
                return ApiError::forbidden("csrf_rejected", "invalid Sec-Fetch-Site header")
                    .into_response();
            };
            let normalized = sfs.trim().to_ascii_lowercase();
            if !matches!(normalized.as_str(), "same-origin" | "none") {
                return ApiError::forbidden(
                    "csrf_rejected",
                    format!("cross-site request rejected (Sec-Fetch-Site: {normalized})"),
                )
                .into_response();
            }
        }

        if let Some(origin_val) = request.headers().get(header::ORIGIN) {
            let Ok(origin) = origin_val.to_str() else {
                return ApiError::forbidden("csrf_rejected", "invalid Origin header")
                    .into_response();
            };
            if let Err(err) =
                validate_origin_header(origin, policy.bind_addr, policy.allow_remote_bind)
            {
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
                Ok((host.to_ascii_lowercase(), Some(port)))
            }
            None => Ok((trimmed.to_ascii_lowercase(), None)),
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

fn is_allowed_host(host: &str, bind_addr: SocketAddr, allow_remote_bind: bool) -> bool {
    let bind_ip_str = bind_addr.ip().to_string();
    if host == "127.0.0.1" || host == "localhost" || host == "::1" || host == bind_ip_str {
        return true;
    }
    if let Ok(ip) = IpAddr::from_str(host) {
        if ip.is_loopback() {
            return true;
        }
        if allow_remote_bind && bind_addr.ip().is_unspecified() {
            return true;
        }
    } else if allow_remote_bind && bind_addr.ip().is_unspecified() {
        return !host.is_empty();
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
) -> Result<(), ApiError> {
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
            format!("Host port in '{raw}' does not match bound port {}", bind_addr.port()),
        ));
    }
    Ok(())
}

pub fn validate_origin_header(
    origin_raw: &str,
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
    let (host, port) = parse_host_and_port(authority).map_err(|msg| {
        ApiError::forbidden("csrf_rejected", format!("invalid Origin authority: {msg}"))
    })?;
    if !is_allowed_host(&host, bind_addr, allow_remote_bind) {
        return Err(ApiError::forbidden(
            "csrf_rejected",
            format!("cross-origin request rejected (Origin: {trimmed})"),
        ));
    }
    if !port_matches(port, bind_addr.port()) {
        return Err(ApiError::forbidden(
            "csrf_rejected",
            format!(
                "Origin port in '{trimmed}' does not match bound port {}",
                bind_addr.port()
            ),
        ));
    }
    Ok(())
}
