use rusty_ai_core::net_policy::{is_blocked_host_suffix, is_blocked_ip};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use tokio::time::timeout;

pub const DEFAULT_ALLOWED_PORTS: [u16; 2] = [80, 443];
pub const DEFAULT_MAX_CONCURRENT_CONNS: usize = 16;
pub const DEFAULT_MAX_BYTES_PER_CONN: usize = 2 * 1024 * 1024;
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_REQUEST_HEADER_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone)]
pub struct EgressPolicy {
    pub allow_hosts: Vec<String>,
    pub allowed_ports: Vec<u16>,
    pub max_concurrent_conns: usize,
    pub max_bytes_per_conn: usize,
    pub idle_timeout: Duration,
    #[cfg(test)]
    pub(crate) allow_loopback_for_tests: bool,
}

impl EgressPolicy {
    pub fn new(allow_hosts: Vec<String>) -> Self {
        Self {
            allow_hosts: allow_hosts
                .into_iter()
                .map(|h| h.trim().trim_end_matches('.').to_ascii_lowercase())
                .collect(),
            allowed_ports: DEFAULT_ALLOWED_PORTS.to_vec(),
            max_concurrent_conns: DEFAULT_MAX_CONCURRENT_CONNS,
            max_bytes_per_conn: DEFAULT_MAX_BYTES_PER_CONN,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            #[cfg(test)]
            allow_loopback_for_tests: false,
        }
    }

    /// Checks whether `host` matches an exact allowlist entry or a strict
    /// `*.domain` subdomain entry, while always rejecting reserved suffixes.
    pub fn host_allowed(&self, host: &str) -> bool {
        let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
        if h.is_empty() || h.parse::<IpAddr>().is_ok() {
            return false;
        }
        if is_blocked_host_suffix(&h) {
            return false;
        }
        for pattern in &self.allow_hosts {
            if let Some(suffix) = pattern.strip_prefix("*.") {
                if !suffix.contains('.') || is_blocked_host_suffix(suffix) {
                    continue;
                }
                let dotted = format!(".{suffix}");
                if h.ends_with(&dotted) && h.len() > dotted.len() {
                    return true;
                }
            } else if h == *pattern {
                return true;
            }
        }
        false
    }

    pub fn port_allowed(&self, port: u16) -> bool {
        self.allowed_ports.contains(&port)
    }

    fn ip_allowed(&self, ip: IpAddr) -> Result<(), &'static str> {
        if let Some(reason) = is_blocked_ip(ip) {
            #[cfg(test)]
            if self.allow_loopback_for_tests && ip.is_loopback() {
                return Ok(());
            }
            return Err(reason);
        }
        Ok(())
    }
}

pub struct EgressProxy;

impl EgressProxy {
    /// Serve the SSRF-hardened egress proxy over a TCP listener (primarily for
    /// loopback tests and cross-platform verification).
    pub async fn serve_listener(
        listener: TcpListener,
        policy: EgressPolicy,
    ) -> std::io::Result<()> {
        let policy = Arc::new(policy);
        let sem = Arc::new(Semaphore::new(policy.max_concurrent_conns.max(1)));
        loop {
            let (stream, _) = listener.accept().await?;
            let Ok(permit) = sem.clone().try_acquire_owned() else {
                let mut s = stream;
                let _ = write_error_response(&mut s, 503, "egress proxy busy").await;
                continue;
            };
            let pol = Arc::clone(&policy);
            tokio::spawn(async move {
                let _permit = permit;
                let _ = handle_client(stream, pol).await;
            });
        }
    }

    /// Serve the SSRF-hardened egress proxy over a Unix domain socket created
    /// with mode `0600`.
    #[cfg(unix)]
    pub async fn serve_unix_socket(
        socket_path: &std::path::Path,
        policy: EgressPolicy,
    ) -> std::io::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        if socket_path.exists() {
            let _ = std::fs::remove_file(socket_path);
        }
        let listener = tokio::net::UnixListener::bind(socket_path)?;
        std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o600))?;
        let policy = Arc::new(policy);
        let sem = Arc::new(Semaphore::new(policy.max_concurrent_conns.max(1)));
        loop {
            let (stream, _) = listener.accept().await?;
            let Ok(permit) = sem.clone().try_acquire_owned() else {
                let mut s = stream;
                let _ = write_error_response(&mut s, 503, "egress proxy busy").await;
                continue;
            };
            let pol = Arc::clone(&policy);
            tokio::spawn(async move {
                let _permit = permit;
                let _ = handle_client(stream, pol).await;
            });
        }
    }
}

async fn write_error_response<W: AsyncWrite + Unpin>(
    stream: &mut W,
    status: u16,
    reason: &str,
) -> std::io::Result<()> {
    let status_text = match status {
        400 => "Bad Request",
        403 => "Forbidden",
        405 => "Method Not Allowed",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    };
    let body = format!("{reason}\n");
    let resp = format!(
        "HTTP/1.1 {status} {status_text}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes()).await?;
    stream.flush().await
}

async fn read_request_head<R: AsyncRead + Unpin>(
    stream: &mut R,
    idle_timeout: Duration,
) -> Result<(Vec<u8>, Vec<u8>), &'static str> {
    let mut buf = Vec::with_capacity(1024);
    let mut tmp = [0u8; 2048];
    loop {
        if let Some(pos) = find_header_end(&buf) {
            let head = buf[..pos].to_vec();
            let rest = buf[pos..].to_vec();
            return Ok((head, rest));
        }
        if buf.len() >= MAX_REQUEST_HEADER_BYTES {
            return Err("request headers too large");
        }
        let n = match timeout(idle_timeout, stream.read(&mut tmp)).await {
            Ok(Ok(n)) => n,
            Ok(Err(_)) => return Err("read error"),
            Err(_) => return Err("idle timeout reading request"),
        };
        if n == 0 {
            return Err("client closed before headers completed");
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| p + 4)
}

fn parse_authority(authority: &str, default_port: u16) -> Result<(String, u16), &'static str> {
    let a = authority.trim();
    if a.is_empty() || a.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("invalid authority");
    }
    if let Some(rest) = a.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return Err("unclosed IPv6 bracket");
        };
        let host = &rest[..end];
        let after = &rest[end + 1..];
        let port = if after.is_empty() {
            default_port
        } else if let Some(p) = after.strip_prefix(':') {
            p.parse::<u16>().map_err(|_| "invalid port")?
        } else {
            return Err("invalid IPv6 authority");
        };
        return Ok((host.to_ascii_lowercase(), port));
    }
    if let Some((h, p)) = a.rsplit_once(':') {
        let port = p.parse::<u16>().map_err(|_| "invalid port")?;
        return Ok((h.to_ascii_lowercase(), port));
    }
    Ok((a.to_ascii_lowercase(), default_port))
}

async fn resolve_and_pin(
    host: &str,
    port: u16,
    policy: &EgressPolicy,
) -> Result<Vec<SocketAddr>, (u16, String)> {
    // Reject IP literals directly if blocked (and allowlist already blocks IPs).
    if let Ok(ip) = host.parse::<IpAddr>() {
        if let Err(reason) = policy.ip_allowed(ip) {
            return Err((403, format!("blocked IP {ip}: {reason}")));
        }
        return Ok(vec![SocketAddr::new(ip, port)]);
    }

    let lookup = timeout(policy.idle_timeout, tokio::net::lookup_host((host, port)))
        .await
        .map_err(|_| (504, format!("DNS lookup timed out for '{host}'")))?
        .map_err(|e| (502, format!("DNS lookup failed for '{host}': {e}")))?;

    let addrs: Vec<SocketAddr> = lookup.collect();
    if addrs.is_empty() {
        return Err((502, format!("DNS returned no addresses for '{host}'")));
    }
    for addr in &addrs {
        if let Err(reason) = policy.ip_allowed(addr.ip()) {
            return Err((
                403,
                format!("blocked IP {} for host '{host}': {reason}", addr.ip()),
            ));
        }
    }
    Ok(addrs)
}

async fn connect_pinned(addrs: &[SocketAddr], idle_timeout: Duration) -> Result<TcpStream, String> {
    let mut last_err = "no addresses".to_owned();
    for addr in addrs {
        match timeout(idle_timeout, TcpStream::connect(addr)).await {
            Ok(Ok(stream)) => return Ok(stream),
            Ok(Err(e)) => last_err = e.to_string(),
            Err(_) => last_err = "connect timed out".to_owned(),
        }
    }
    Err(last_err)
}

fn check_target_policy(host: &str, port: u16, policy: &EgressPolicy) -> Result<(), (u16, String)> {
    if !policy.port_allowed(port) {
        return Err((403, format!("port {port} is not allowed")));
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        if let Err(reason) = policy.ip_allowed(ip) {
            return Err((403, format!("blocked IP {ip}: {reason}")));
        }
        return Err((403, "direct IP literals are not allowed".to_owned()));
    }
    if !policy.host_allowed(host) {
        return Err((403, format!("host '{host}' is not in egress allowlist")));
    }
    Ok(())
}

async fn handle_client<S>(mut client: S, policy: Arc<EgressPolicy>) -> std::io::Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let (head_bytes, leftover) = match read_request_head(&mut client, policy.idle_timeout).await {
        Ok(v) => v,
        Err(msg) => {
            let _ = write_error_response(&mut client, 400, msg).await;
            return Ok(());
        }
    };

    let head_str = match std::str::from_utf8(&head_bytes) {
        Ok(s) => s,
        Err(_) => {
            let _ = write_error_response(&mut client, 400, "non-UTF8 request headers").await;
            return Ok(());
        }
    };

    let mut lines = head_str.split("\r\n");
    let Some(req_line) = lines.next() else {
        let _ = write_error_response(&mut client, 400, "missing request line").await;
        return Ok(());
    };
    let mut parts = req_line.split_whitespace();
    let (Some(method), Some(target), Some(version)) = (parts.next(), parts.next(), parts.next())
    else {
        let _ = write_error_response(&mut client, 400, "malformed request line").await;
        return Ok(());
    };
    if !version.starts_with("HTTP/1.") {
        let _ = write_error_response(&mut client, 400, "unsupported HTTP version").await;
        return Ok(());
    }

    if method.eq_ignore_ascii_case("CONNECT") {
        let (host, port) = match parse_authority(target, 443) {
            Ok(v) => v,
            Err(msg) => {
                let _ = write_error_response(&mut client, 400, msg).await;
                return Ok(());
            }
        };
        if let Err((code, msg)) = check_target_policy(&host, port, &policy) {
            let _ = write_error_response(&mut client, code, &msg).await;
            return Ok(());
        }
        let addrs = match resolve_and_pin(&host, port, &policy).await {
            Ok(a) => a,
            Err((code, msg)) => {
                let _ = write_error_response(&mut client, code, &msg).await;
                return Ok(());
            }
        };
        let mut upstream = match connect_pinned(&addrs, policy.idle_timeout).await {
            Ok(u) => u,
            Err(msg) => {
                let _ = write_error_response(&mut client, 502, &msg).await;
                return Ok(());
            }
        };
        client
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await?;
        client.flush().await?;
        if !leftover.is_empty() {
            upstream.write_all(&leftover).await?;
        }
        let _ = relay_bounded(
            &mut client,
            &mut upstream,
            policy.max_bytes_per_conn,
            policy.idle_timeout,
        )
        .await;
        return Ok(());
    }

    // Plain HTTP absolute-URI proxy request: http://host[:port]/path
    let method_upper = method.to_ascii_uppercase();
    if !matches!(method_upper.as_str(), "GET" | "HEAD" | "POST") {
        let _ = write_error_response(&mut client, 405, "only CONNECT, GET, HEAD, POST allowed")
            .await;
        return Ok(());
    }
    let Some(after_scheme) = target
        .strip_prefix("http://")
        .or_else(|| target.strip_prefix("HTTP://"))
    else {
        let _ = write_error_response(
            &mut client,
            400,
            "plain HTTP proxy requires http:// absolute URI",
        )
        .await;
        return Ok(());
    };
    let (authority, path) = match after_scheme.find('/') {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, "/"),
    };
    let (host, port) = match parse_authority(authority, 80) {
        Ok(v) => v,
        Err(msg) => {
            let _ = write_error_response(&mut client, 400, msg).await;
            return Ok(());
        }
    };
    if let Err((code, msg)) = check_target_policy(&host, port, &policy) {
        let _ = write_error_response(&mut client, code, &msg).await;
        return Ok(());
    }
    let addrs = match resolve_and_pin(&host, port, &policy).await {
        Ok(a) => a,
        Err((code, msg)) => {
            let _ = write_error_response(&mut client, code, &msg).await;
            return Ok(());
        }
    };
    let mut upstream = match connect_pinned(&addrs, policy.idle_timeout).await {
        Ok(u) => u,
        Err(msg) => {
            let _ = write_error_response(&mut client, 502, &msg).await;
            return Ok(());
        }
    };

    // Rebuild origin-form request, stripping Proxy-* and Connection headers.
    let mut forward = format!("{method_upper} {path} HTTP/1.1\r\n");
    let mut has_host = false;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("proxy-") || lower.starts_with("connection:") {
            continue;
        }
        if lower.starts_with("host:") {
            has_host = true;
        }
        forward.push_str(line);
        forward.push_str("\r\n");
    }
    if !has_host {
        if port == 80 {
            forward.push_str(&format!("Host: {host}\r\n"));
        } else {
            forward.push_str(&format!("Host: {host}:{port}\r\n"));
        }
    }
    forward.push_str("Connection: close\r\n\r\n");

    upstream.write_all(forward.as_bytes()).await?;
    if !leftover.is_empty() {
        upstream.write_all(&leftover).await?;
    }
    upstream.flush().await?;

    let _ = relay_bounded(
        &mut client,
        &mut upstream,
        policy.max_bytes_per_conn,
        policy.idle_timeout,
    )
    .await;
    Ok(())
}

async fn relay_bounded<A, B>(
    client: &mut A,
    upstream: &mut B,
    max_bytes: usize,
    idle_timeout: Duration,
) -> std::io::Result<usize>
where
    A: AsyncRead + AsyncWrite + Unpin,
    B: AsyncRead + AsyncWrite + Unpin,
{
    let (mut c_r, mut c_w) = tokio::io::split(client);
    let (mut u_r, mut u_w) = tokio::io::split(upstream);
    let total = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let t1 = Arc::clone(&total);
    let c_to_u = async move {
        let mut buf = [0u8; 8192];
        loop {
            let n = match timeout(idle_timeout, c_r.read(&mut buf)).await {
                Ok(Ok(0)) | Err(_) | Ok(Err(_)) => break,
                Ok(Ok(n)) => n,
            };
            let prev = t1.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            if prev >= max_bytes {
                break;
            }
            let keep = n.min(max_bytes - prev);
            if timeout(idle_timeout, u_w.write_all(&buf[..keep]))
                .await
                .is_err()
            {
                break;
            }
            if keep < n {
                break;
            }
        }
        let _ = u_w.shutdown().await;
    };

    let t2 = Arc::clone(&total);
    let u_to_c = async move {
        let mut buf = [0u8; 8192];
        loop {
            let n = match timeout(idle_timeout, u_r.read(&mut buf)).await {
                Ok(Ok(0)) | Err(_) | Ok(Err(_)) => break,
                Ok(Ok(n)) => n,
            };
            let prev = t2.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            if prev >= max_bytes {
                break;
            }
            let keep = n.min(max_bytes - prev);
            if timeout(idle_timeout, c_w.write_all(&buf[..keep]))
                .await
                .is_err()
            {
                break;
            }
            if keep < n {
                break;
            }
        }
        let _ = c_w.shutdown().await;
    };

    tokio::join!(c_to_u, u_to_c);
    Ok(total.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn send_raw_request(addr: SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(req.as_bytes()).await.unwrap();
        s.flush().await.unwrap();
        let mut out = Vec::new();
        let _ = timeout(Duration::from_secs(3), s.read_to_end(&mut out)).await;
        String::from_utf8_lossy(&out).into_owned()
    }

    #[test]
    fn host_allowed_exact_and_strict_wildcard_only() {
        let policy = EgressPolicy::new(vec![
            "example.com".to_owned(),
            "*.github.com".to_owned(),
            "*.ts.net".to_owned(),
        ]);
        assert!(policy.host_allowed("example.com"));
        assert!(policy.host_allowed("EXAMPLE.COM."));
        assert!(!policy.host_allowed("sub.example.com"));
        assert!(policy.host_allowed("api.github.com"));
        assert!(!policy.host_allowed("github.com"));
        assert!(!policy.host_allowed("oracle-main.tailfedf90.ts.net"));
        assert!(!policy.host_allowed("localhost"));
        assert!(!policy.host_allowed("127.0.0.1"));
        assert!(!policy.host_allowed("100.99.88.48"));
    }

    #[tokio::test]
    async fn proxy_blocks_non_allowlisted_ssrf_and_bad_ports() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = listener.local_addr().unwrap();
        let policy = EgressPolicy::new(vec!["example.com".to_owned()]);
        let task = tokio::spawn(async move {
            let _ = EgressProxy::serve_listener(listener, policy).await;
        });

        let cases = [
            "CONNECT evil.org:443 HTTP/1.1\r\nHost: evil.org:443\r\n\r\n",
            "CONNECT 127.0.0.1:443 HTTP/1.1\r\nHost: 127.0.0.1:443\r\n\r\n",
            "CONNECT 10.0.0.1:443 HTTP/1.1\r\nHost: 10.0.0.1:443\r\n\r\n",
            "CONNECT 100.99.88.48:443 HTTP/1.1\r\nHost: 100.99.88.48:443\r\n\r\n",
            "CONNECT 169.254.169.254:80 HTTP/1.1\r\nHost: 169.254.169.254:80\r\n\r\n",
            "CONNECT [::1]:443 HTTP/1.1\r\nHost: [::1]:443\r\n\r\n",
            "CONNECT [fe80::1]:443 HTTP/1.1\r\nHost: [fe80::1]:443\r\n\r\n",
            "CONNECT example.com:22 HTTP/1.1\r\nHost: example.com:22\r\n\r\n",
            "GET http://100.99.88.48/secret HTTP/1.1\r\nHost: 100.99.88.48\r\n\r\n",
            "GET http://oracle-main.tailfedf90.ts.net/ HTTP/1.1\r\nHost: oracle-main.tailfedf90.ts.net\r\n\r\n",
        ];
        for req in cases {
            let resp = send_raw_request(proxy_addr, req).await;
            assert!(
                resp.starts_with("HTTP/1.1 403 "),
                "expected 403 for {req:?}, got {resp:?}"
            );
        }
        task.abort();
    }

    #[tokio::test]
    async fn relay_enforces_byte_cap() {
        let (mut a, mut b) = tokio::io::duplex(4096);
        let (mut c, mut d) = tokio::io::duplex(4096);
        let writer = tokio::spawn(async move {
            let payload = vec![b'X'; 4096];
            for _ in 0..8 {
                if b.write_all(&payload).await.is_err() {
                    break;
                }
            }
            let _ = b.shutdown().await;
        });
        let reader = tokio::spawn(async move {
            let mut got = Vec::new();
            let _ = d.read_to_end(&mut got).await;
            got
        });

        let relayed = relay_bounded(&mut c, &mut a, 1024, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(relayed >= 1024);
        let got = reader.await.unwrap();
        writer.abort();
        assert!(got.len() <= 1024, "expected <=1024 bytes, got {}", got.len());
    }
}
