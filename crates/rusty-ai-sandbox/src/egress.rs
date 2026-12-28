use rusty_ai_core::net_policy::{is_blocked_host_suffix, is_blocked_ip};
use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
#[cfg(unix)]
use tokio::sync::oneshot;
use tokio::sync::Semaphore;
use tokio::time::{timeout, timeout_at, Instant};

pub const DEFAULT_ALLOWED_PORTS: [u16; 2] = [80, 443];
pub const DEFAULT_MAX_CONCURRENT_CONNS: usize = 16;
pub const DEFAULT_MAX_BYTES_PER_CONN: usize = 2 * 1024 * 1024;
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(15);
pub const DEFAULT_TOTAL_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_REQUEST_HEADER_BYTES: usize = 16 * 1024;
const BUSY_RESPONSE_TIMEOUT: Duration = Duration::from_secs(1);
const ERROR_CLOSE_DRAIN_TIMEOUT: Duration = Duration::from_millis(50);
const ERROR_CLOSE_DRAIN_MAX_BYTES: usize = 4096;
const MAX_CONCURRENT_BUSY_RESPONSES: usize = 16;
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcceptErrorAction {
    ContinueImmediate,
    BackoffAndContinue,
    Fatal,
}

fn classify_accept_error(err: &std::io::Error) -> AcceptErrorAction {
    match err.kind() {
        std::io::ErrorKind::ConnectionRefused
        | std::io::ErrorKind::ConnectionAborted
        | std::io::ErrorKind::ConnectionReset
        | std::io::ErrorKind::Interrupted
        | std::io::ErrorKind::WouldBlock
        | std::io::ErrorKind::TimedOut => AcceptErrorAction::ContinueImmediate,
        std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported => {
            AcceptErrorAction::Fatal
        }
        _ => {
            // EBADF (9 on Unix, 10009 on Windows) or ENOTSOCK (88 Linux / 38 macOS / 10038 Windows)
            // indicate the listener socket itself is closed or invalid.
            if matches!(err.raw_os_error(), Some(9 | 38 | 88 | 10009 | 10038)) {
                AcceptErrorAction::Fatal
            } else {
                // Resource exhaustion (EMFILE/ENFILE/ENOBUFS/ENOMEM) or other transient error.
                AcceptErrorAction::BackoffAndContinue
            }
        }
    }
}

/// Attempts to spawn a bounded 503 busy response task. If the busy-response
/// semaphore is exhausted, drops `stream` immediately without spawning.
fn try_spawn_busy_response<S>(stream: S, busy_sem: &Arc<Semaphore>) -> bool
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let Ok(busy_permit) = Arc::clone(busy_sem).try_acquire_owned() else {
        drop(stream);
        return false;
    };
    tokio::spawn(async move {
        let _busy_permit = busy_permit;
        let mut s = stream;
        send_error_bounded(&mut s, 503, "egress proxy busy", BUSY_RESPONSE_TIMEOUT).await;
    });
    true
}

#[derive(Debug, Clone)]
pub struct EgressPolicy {
    pub allow_hosts: Vec<String>,
    pub allowed_ports: Vec<u16>,
    pub max_concurrent_conns: usize,
    pub max_bytes_per_conn: usize,
    pub idle_timeout: Duration,
    pub total_timeout: Duration,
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
            total_timeout: DEFAULT_TOTAL_TIMEOUT,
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
        let busy_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_BUSY_RESPONSES));
        loop {
            let stream = match listener.accept().await {
                Ok((stream, _)) => stream,
                Err(err) => match classify_accept_error(&err) {
                    AcceptErrorAction::ContinueImmediate => continue,
                    AcceptErrorAction::BackoffAndContinue => {
                        tokio::time::sleep(ACCEPT_ERROR_BACKOFF).await;
                        continue;
                    }
                    AcceptErrorAction::Fatal => return Err(err),
                },
            };
            let Ok(permit) = sem.clone().try_acquire_owned() else {
                try_spawn_busy_response(stream, &busy_sem);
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
    /// with mode `0600`, unlinking the socket on exit.
    #[cfg(unix)]
    pub async fn serve_unix_socket(
        socket_path: &std::path::Path,
        policy: EgressPolicy,
    ) -> std::io::Result<()> {
        Self::serve_unix_socket_with_ready(socket_path, policy, None).await
    }

    /// Same as `serve_unix_socket`, optionally firing `ready` only after the
    /// socket is bound and `chmod 0600` has succeeded.
    #[cfg(unix)]
    pub async fn serve_unix_socket_with_ready(
        socket_path: &std::path::Path,
        policy: EgressPolicy,
        ready: Option<oneshot::Sender<()>>,
    ) -> std::io::Result<()> {
        use std::os::unix::fs::{FileTypeExt, PermissionsExt};
        use std::sync::Mutex;

        static UMASK_LOCK: Mutex<()> = Mutex::new(());

        struct SocketCleanup(std::path::PathBuf);
        impl Drop for SocketCleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        struct UmaskGuard(libc::mode_t);
        impl Drop for UmaskGuard {
            fn drop(&mut self) {
                unsafe {
                    libc::umask(self.0);
                }
            }
        }

        if let Ok(meta) = std::fs::symlink_metadata(socket_path) {
            if !meta.file_type().is_socket() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!(
                        "refusing to replace non-socket path '{}'",
                        socket_path.display()
                    ),
                ));
            }
            let _ = std::fs::remove_file(socket_path);
        }
        // Restrict umask to 0177 around bind() so the socket inode is created
        // atomically with mode 0600 (eliminating any bind->chmod race window).
        let listener = {
            let _lock = UMASK_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prev_umask = unsafe { libc::umask(0o177) };
            let _restore = UmaskGuard(prev_umask);
            tokio::net::UnixListener::bind(socket_path)?
        };
        let _cleanup = SocketCleanup(socket_path.to_path_buf());
        std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o600))?;
        if let Some(tx) = ready {
            let _ = tx.send(());
        }
        let policy = Arc::new(policy);
        let sem = Arc::new(Semaphore::new(policy.max_concurrent_conns.max(1)));
        let busy_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_BUSY_RESPONSES));
        loop {
            let stream = match listener.accept().await {
                Ok((stream, _)) => stream,
                Err(err) => match classify_accept_error(&err) {
                    AcceptErrorAction::ContinueImmediate => continue,
                    AcceptErrorAction::BackoffAndContinue => {
                        tokio::time::sleep(ACCEPT_ERROR_BACKOFF).await;
                        continue;
                    }
                    AcceptErrorAction::Fatal => return Err(err),
                },
            };
            let Ok(permit) = sem.clone().try_acquire_owned() else {
                try_spawn_busy_response(stream, &busy_sem);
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
        501 => "Not Implemented",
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
    stream.flush().await?;
    let _ = stream.shutdown().await;
    Ok(())
}

async fn send_error_bounded<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    status: u16,
    reason: &str,
    write_timeout: Duration,
) {
    if timeout(write_timeout, write_error_response(stream, status, reason))
        .await
        .is_ok()
    {
        // RFC 9112 §9.6 graceful half-close drain: briefly drain a bounded
        // number of unread bytes so closing the socket does not emit a TCP RST
        // that discards our 400/503 response in the peer's receive buffer.
        let _ = timeout(ERROR_CLOSE_DRAIN_TIMEOUT, async {
            let mut discard = [0u8; 512];
            let mut drained = 0usize;
            while drained < ERROR_CLOSE_DRAIN_MAX_BYTES {
                match stream.read(&mut discard).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => drained += n,
                }
            }
        })
        .await;
    }
}

fn operation_deadline(idle_timeout: Duration, total_deadline: Instant) -> Instant {
    let idle_deadline = Instant::now() + idle_timeout;
    if idle_deadline < total_deadline {
        idle_deadline
    } else {
        total_deadline
    }
}

/// Reads request headers with a strict TOTAL deadline (preventing Slowloris stalls)
/// and enforces `MAX_REQUEST_HEADER_BYTES` while reading so buffered headers
/// can never exceed the cap by even one byte.
async fn read_request_head<R: AsyncRead + Unpin>(
    stream: &mut R,
    deadline: Instant,
) -> Result<(Vec<u8>, Vec<u8>), &'static str> {
    let mut buf = Vec::with_capacity(1024);
    let mut tmp = [0u8; 2048];
    loop {
        let remaining = MAX_REQUEST_HEADER_BYTES.saturating_sub(buf.len());
        if remaining == 0 {
            return Err("request headers too large");
        }
        let max_read = remaining.min(tmp.len());
        let n = match timeout_at(deadline, stream.read(&mut tmp[..max_read])).await {
            Ok(Ok(n)) => n,
            Ok(Err(_)) => return Err("read error"),
            Err(_) => return Err("header deadline exceeded"),
        };
        if n == 0 {
            return Err("client closed before headers completed");
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_header_end(&buf) {
            if pos > MAX_REQUEST_HEADER_BYTES {
                return Err("request headers too large");
            }
            let head = buf[..pos].to_vec();
            let rest = buf[pos..].to_vec();
            return Ok((head, rest));
        }
        if buf.len() >= MAX_REQUEST_HEADER_BYTES {
            return Err("request headers too large");
        }
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

fn is_valid_header_value(val: &str) -> bool {
    !val.bytes()
        .any(|b| b == b'\r' || b == b'\n' || b == 0 || (b < 0x20 && b != b'\t') || b == 0x7f)
}

fn parse_request_line(req_line: &str) -> Result<(&str, &str, &str), &'static str> {
    if req_line
        .bytes()
        .any(|b| b == b'\r' || b == b'\n' || b == 0 || b < 0x20 || b == 0x7f)
    {
        return Err("invalid control character in request line");
    }
    let parts: Vec<&str> = req_line.split(' ').collect();
    if parts.len() != 3 {
        return Err("request line must have exactly 3 space-separated tokens");
    }
    let (method, target, version) = (parts[0], parts[1], parts[2]);
    if method.is_empty() || target.is_empty() {
        return Err("empty method or target");
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err("unsupported HTTP version");
    }
    Ok((method, target, version))
}

fn parse_authority(authority: &str, default_port: u16) -> Result<(String, u16), &'static str> {
    let a = authority.trim();
    if a.is_empty() || a.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("invalid authority");
    }
    if a.contains('@') {
        return Err("userinfo in authority is forbidden");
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
    total_deadline: Instant,
) -> Result<Vec<SocketAddr>, (u16, String)> {
    if Instant::now() >= total_deadline {
        return Err((
            504,
            format!("total timeout exceeded before DNS lookup for '{host}'"),
        ));
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        if let Err(reason) = policy.ip_allowed(ip) {
            return Err((403, format!("blocked IP {ip}: {reason}")));
        }
        return Ok(vec![SocketAddr::new(ip, port)]);
    }

    let deadline = operation_deadline(policy.idle_timeout, total_deadline);
    let lookup = timeout_at(deadline, tokio::net::lookup_host((host, port)))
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

async fn connect_pinned(
    addrs: &[SocketAddr],
    idle_timeout: Duration,
    total_deadline: Instant,
) -> Result<TcpStream, String> {
    let mut last_err = "no addresses".to_owned();
    for addr in addrs {
        if Instant::now() >= total_deadline {
            return Err("total timeout exceeded during connect".to_owned());
        }
        let deadline = operation_deadline(idle_timeout, total_deadline);
        match timeout_at(deadline, TcpStream::connect(addr)).await {
            Ok(Ok(stream)) => return Ok(stream),
            Ok(Err(e)) => last_err = e.to_string(),
            Err(_) => {
                if Instant::now() >= total_deadline {
                    return Err("total timeout exceeded during connect".to_owned());
                }
                last_err = "connect timed out".to_owned();
            }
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
    let total_deadline = Instant::now() + policy.total_timeout;
    let head_deadline = operation_deadline(policy.idle_timeout, total_deadline);
    let (head_bytes, leftover) = match read_request_head(&mut client, head_deadline).await {
        Ok(v) => v,
        Err(msg) => {
            send_error_bounded(&mut client, 400, msg, policy.idle_timeout).await;
            return Ok(());
        }
    };

    // Strip only the trailing \r\n\r\n terminator before splitting header lines.
    let head_trimmed = head_bytes.strip_suffix(b"\r\n\r\n").unwrap_or(&head_bytes);

    let head_str = match std::str::from_utf8(head_trimmed) {
        Ok(s) => s,
        Err(_) => {
            send_error_bounded(
                &mut client,
                400,
                "non-UTF8 request headers",
                policy.idle_timeout,
            )
            .await;
            return Ok(());
        }
    };

    let mut lines = head_str.split("\r\n");
    let Some(req_line) = lines.next() else {
        send_error_bounded(
            &mut client,
            400,
            "missing request line",
            policy.idle_timeout,
        )
        .await;
        return Ok(());
    };
    let (method, target, _version) = match parse_request_line(req_line) {
        Ok(v) => v,
        Err(msg) => {
            send_error_bounded(&mut client, 400, msg, policy.idle_timeout).await;
            return Ok(());
        }
    };

    // Validate all header lines strictly against bare CR/LF/NUL injection.
    let mut parsed_headers: Vec<(&str, &str)> = Vec::new();
    for line in lines {
        if line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            send_error_bounded(
                &mut client,
                400,
                "invalid CR/LF/NUL in header line",
                policy.idle_timeout,
            )
            .await;
            return Ok(());
        }
        let Some((name, val)) = line.split_once(':') else {
            send_error_bounded(
                &mut client,
                400,
                "malformed header line",
                policy.idle_timeout,
            )
            .await;
            return Ok(());
        };
        if !is_valid_header_name(name) || !is_valid_header_value(val.trim()) {
            send_error_bounded(
                &mut client,
                400,
                "invalid header name or value",
                policy.idle_timeout,
            )
            .await;
            return Ok(());
        }
        parsed_headers.push((name, val.trim()));
    }

    if method.eq_ignore_ascii_case("CONNECT") {
        let (host, port) = match parse_authority(target, 443) {
            Ok(v) => v,
            Err(msg) => {
                send_error_bounded(&mut client, 400, msg, policy.idle_timeout).await;
                return Ok(());
            }
        };
        if let Err((code, msg)) = check_target_policy(&host, port, &policy) {
            send_error_bounded(&mut client, code, &msg, policy.idle_timeout).await;
            return Ok(());
        }
        let addrs = match resolve_and_pin(&host, port, &policy, total_deadline).await {
            Ok(a) => a,
            Err((code, msg)) => {
                send_error_bounded(&mut client, code, &msg, policy.idle_timeout).await;
                return Ok(());
            }
        };
        let mut upstream = match connect_pinned(&addrs, policy.idle_timeout, total_deadline).await {
            Ok(u) => u,
            Err(msg) => {
                send_error_bounded(&mut client, 502, &msg, policy.idle_timeout).await;
                return Ok(());
            }
        };
        if timeout_at(
            operation_deadline(policy.idle_timeout, total_deadline),
            async {
                client
                    .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    .await?;
                client.flush().await
            },
        )
        .await
        .is_err()
        {
            return Ok(());
        }

        let mut remaining_budget = policy.max_bytes_per_conn;
        if !leftover.is_empty() {
            let keep = leftover.len().min(remaining_budget);
            if timeout_at(
                operation_deadline(policy.idle_timeout, total_deadline),
                upstream.write_all(&leftover[..keep]),
            )
            .await
            .is_err()
            {
                return Ok(());
            }
            remaining_budget -= keep;
            if keep < leftover.len() {
                return Ok(());
            }
        }

        let _ = relay_bounded(
            &mut client,
            &mut upstream,
            remaining_budget,
            policy.idle_timeout,
            total_deadline,
        )
        .await;
        return Ok(());
    }

    // Plain HTTP absolute-URI proxy request: http://host[:port]/path
    let method_upper = method.to_ascii_uppercase();
    if !matches!(method_upper.as_str(), "GET" | "HEAD" | "POST") {
        send_error_bounded(
            &mut client,
            405,
            "only CONNECT, GET, HEAD, POST allowed",
            policy.idle_timeout,
        )
        .await;
        return Ok(());
    }
    let Some(after_scheme) = target
        .strip_prefix("http://")
        .or_else(|| target.strip_prefix("HTTP://"))
    else {
        send_error_bounded(
            &mut client,
            400,
            "plain HTTP proxy requires http:// absolute URI",
            policy.idle_timeout,
        )
        .await;
        return Ok(());
    };
    let (authority, path) = match after_scheme.find('/') {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, "/"),
    };
    if path
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || c == '#')
    {
        send_error_bounded(
            &mut client,
            400,
            "invalid characters in request target path",
            policy.idle_timeout,
        )
        .await;
        return Ok(());
    }
    let (host, port) = match parse_authority(authority, 80) {
        Ok(v) => v,
        Err(msg) => {
            send_error_bounded(&mut client, 400, msg, policy.idle_timeout).await;
            return Ok(());
        }
    };
    if let Err((code, msg)) = check_target_policy(&host, port, &policy) {
        send_error_bounded(&mut client, code, &msg, policy.idle_timeout).await;
        return Ok(());
    }

    // Inspect Host, Upgrade, Connection, Transfer-Encoding, Content-Length.
    let mut host_header_count = 0usize;
    let mut has_te = false;
    let mut has_cl = false;
    let mut content_length: usize = 0;
    let mut connection_tokens: HashSet<String> = HashSet::new();

    for (name, val) in &parsed_headers {
        let lower = name.to_ascii_lowercase();
        match lower.as_str() {
            "host" => {
                host_header_count += 1;
                if host_header_count > 1 {
                    send_error_bounded(
                        &mut client,
                        400,
                        "duplicate Host header",
                        policy.idle_timeout,
                    )
                    .await;
                    return Ok(());
                }
                let Ok((hdr_host, hdr_port)) = parse_authority(val, 80) else {
                    send_error_bounded(
                        &mut client,
                        400,
                        "malformed Host header",
                        policy.idle_timeout,
                    )
                    .await;
                    return Ok(());
                };
                if hdr_host != host || hdr_port != port {
                    send_error_bounded(
                        &mut client,
                        403,
                        "Host header does not match request URI",
                        policy.idle_timeout,
                    )
                    .await;
                    return Ok(());
                }
            }
            "upgrade" => {
                send_error_bounded(
                    &mut client,
                    400,
                    "Upgrade header is forbidden",
                    policy.idle_timeout,
                )
                .await;
                return Ok(());
            }
            "transfer-encoding" => {
                has_te = true;
            }
            "content-length" => {
                if has_cl {
                    send_error_bounded(
                        &mut client,
                        400,
                        "duplicate Content-Length header",
                        policy.idle_timeout,
                    )
                    .await;
                    return Ok(());
                }
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    send_error_bounded(
                        &mut client,
                        400,
                        "invalid Content-Length header",
                        policy.idle_timeout,
                    )
                    .await;
                    return Ok(());
                }
                let Ok(cl) = val.parse::<usize>() else {
                    send_error_bounded(
                        &mut client,
                        400,
                        "invalid Content-Length header",
                        policy.idle_timeout,
                    )
                    .await;
                    return Ok(());
                };
                has_cl = true;
                content_length = cl;
            }
            "connection" => {
                for tok in val.split(',') {
                    let t = tok.trim().to_ascii_lowercase();
                    if t.is_empty() {
                        continue;
                    }
                    if matches!(
                        t.as_str(),
                        "host"
                            | "content-length"
                            | "transfer-encoding"
                            | "te"
                            | "trailer"
                            | "upgrade"
                            | "connection"
                    ) {
                        send_error_bounded(
                            &mut client,
                            400,
                            "Connection header must not nominate framing or routing headers",
                            policy.idle_timeout,
                        )
                        .await;
                        return Ok(());
                    }
                    connection_tokens.insert(t);
                }
            }
            _ => {}
        }
    }

    if host_header_count == 0 {
        send_error_bounded(&mut client, 400, "missing Host header", policy.idle_timeout).await;
        return Ok(());
    }
    if has_te && has_cl {
        send_error_bounded(
            &mut client,
            400,
            "conflicting Transfer-Encoding and Content-Length headers",
            policy.idle_timeout,
        )
        .await;
        return Ok(());
    }
    if has_te {
        send_error_bounded(
            &mut client,
            501,
            "chunked Transfer-Encoding request bodies are not supported",
            policy.idle_timeout,
        )
        .await;
        return Ok(());
    }
    if content_length > policy.max_bytes_per_conn {
        send_error_bounded(
            &mut client,
            400,
            "request body exceeds egress byte cap",
            policy.idle_timeout,
        )
        .await;
        return Ok(());
    }

    let addrs = match resolve_and_pin(&host, port, &policy, total_deadline).await {
        Ok(a) => a,
        Err((code, msg)) => {
            send_error_bounded(&mut client, code, &msg, policy.idle_timeout).await;
            return Ok(());
        }
    };
    let mut upstream = match connect_pinned(&addrs, policy.idle_timeout, total_deadline).await {
        Ok(u) => u,
        Err(msg) => {
            send_error_bounded(&mut client, 502, &msg, policy.idle_timeout).await;
            return Ok(());
        }
    };

    // Rebuild origin-form request with canonical Host/Content-Length and hop-by-hop headers stripped.
    let mut forward = format!("{method_upper} {path} HTTP/1.1\r\n");
    if port == 80 {
        forward.push_str(&format!("Host: {host}\r\n"));
    } else {
        forward.push_str(&format!("Host: {host}:{port}\r\n"));
    }
    if has_cl {
        forward.push_str(&format!("Content-Length: {content_length}\r\n"));
    }
    for (name, val) in parsed_headers {
        let lower = name.to_ascii_lowercase();
        let nominated_by_connection =
            lower != "content-length" && connection_tokens.contains(&lower);
        if lower == "host"
            || lower == "content-length"
            || lower == "connection"
            || lower == "keep-alive"
            || lower == "te"
            || lower == "trailer"
            || lower == "upgrade"
            || lower.starts_with("proxy-")
            || nominated_by_connection
        {
            continue;
        }
        forward.push_str(name);
        forward.push_str(": ");
        forward.push_str(val);
        forward.push_str("\r\n");
    }
    forward.push_str("Connection: close\r\n\r\n");

    if timeout_at(
        operation_deadline(policy.idle_timeout, total_deadline),
        async {
            upstream.write_all(forward.as_bytes()).await?;
            Ok::<(), std::io::Error>(())
        },
    )
    .await
    .is_err()
    {
        return Ok(());
    }

    // Forward ONLY the declared Content-Length body, then half-close upstream.
    let mut budget = policy.max_bytes_per_conn;
    if content_length > 0 {
        let mut remaining_body = content_length;
        if !leftover.is_empty() {
            let take = leftover.len().min(remaining_body).min(budget);
            if timeout_at(
                operation_deadline(policy.idle_timeout, total_deadline),
                upstream.write_all(&leftover[..take]),
            )
            .await
            .is_err()
            {
                return Ok(());
            }
            remaining_body -= take;
            budget -= take;
        }
        let mut buf = [0u8; 8192];
        while remaining_body > 0 && budget > 0 {
            let want = buf.len().min(remaining_body).min(budget);
            let n = match timeout_at(
                operation_deadline(policy.idle_timeout, total_deadline),
                client.read(&mut buf[..want]),
            )
            .await
            {
                Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
                Ok(Ok(n)) => n,
            };
            if timeout_at(
                operation_deadline(policy.idle_timeout, total_deadline),
                upstream.write_all(&buf[..n]),
            )
            .await
            .is_err()
            {
                return Ok(());
            }
            remaining_body -= n;
            budget -= n;
        }
    }
    let _ = timeout_at(
        operation_deadline(policy.idle_timeout, total_deadline),
        upstream.flush(),
    )
    .await;
    let _ = timeout_at(
        operation_deadline(policy.idle_timeout, total_deadline),
        upstream.shutdown(),
    )
    .await;

    // One-way bounded response copy (prevents pipelining / Upgrade smuggling).
    let mut resp_buf = [0u8; 8192];
    while budget > 0 {
        let want = resp_buf.len().min(budget);
        let n = match timeout_at(
            operation_deadline(policy.idle_timeout, total_deadline),
            upstream.read(&mut resp_buf[..want]),
        )
        .await
        {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
            Ok(Ok(n)) => n,
        };
        if timeout_at(
            operation_deadline(policy.idle_timeout, total_deadline),
            client.write_all(&resp_buf[..n]),
        )
        .await
        .is_err()
        {
            break;
        }
        budget -= n;
    }
    let _ = timeout_at(
        operation_deadline(policy.idle_timeout, total_deadline),
        client.flush(),
    )
    .await;
    let _ = timeout_at(
        operation_deadline(policy.idle_timeout, total_deadline),
        client.shutdown(),
    )
    .await;
    Ok(())
}

async fn relay_bounded<A, B>(
    client: &mut A,
    upstream: &mut B,
    max_bytes: usize,
    idle_timeout: Duration,
    total_deadline: Instant,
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
            let n = match timeout_at(
                operation_deadline(idle_timeout, total_deadline),
                c_r.read(&mut buf),
            )
            .await
            {
                Ok(Ok(0)) | Err(_) | Ok(Err(_)) => break,
                Ok(Ok(n)) => n,
            };
            let prev = t1.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            if prev >= max_bytes {
                break;
            }
            let keep = n.min(max_bytes - prev);
            if timeout_at(
                operation_deadline(idle_timeout, total_deadline),
                u_w.write_all(&buf[..keep]),
            )
            .await
            .is_err()
            {
                break;
            }
            if keep < n {
                break;
            }
        }
        let _ = timeout_at(
            operation_deadline(idle_timeout, total_deadline),
            u_w.shutdown(),
        )
        .await;
    };

    let t2 = Arc::clone(&total);
    let u_to_c = async move {
        let mut buf = [0u8; 8192];
        loop {
            let n = match timeout_at(
                operation_deadline(idle_timeout, total_deadline),
                u_r.read(&mut buf),
            )
            .await
            {
                Ok(Ok(0)) | Err(_) | Ok(Err(_)) => break,
                Ok(Ok(n)) => n,
            };
            let prev = t2.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            if prev >= max_bytes {
                break;
            }
            let keep = n.min(max_bytes - prev);
            if timeout_at(
                operation_deadline(idle_timeout, total_deadline),
                c_w.write_all(&buf[..keep]),
            )
            .await
            .is_err()
            {
                break;
            }
            if keep < n {
                break;
            }
        }
        let _ = timeout_at(
            operation_deadline(idle_timeout, total_deadline),
            c_w.shutdown(),
        )
        .await;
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
    async fn proxy_blocks_host_spoofing_smuggling_and_userinfo() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = listener.local_addr().unwrap();
        let policy = EgressPolicy::new(vec!["example.com".to_owned()]);
        let task = tokio::spawn(async move {
            let _ = EgressProxy::serve_listener(listener, policy).await;
        });

        let cases = [
            // Host spoofing / domain fronting
            ("GET http://example.com/ HTTP/1.1\r\nHost: evil.org\r\n\r\n", "403"),
            // Duplicate Host
            (
                "GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nHost: evil.org\r\n\r\n",
                "400",
            ),
            // Missing Host
            ("GET http://example.com/ HTTP/1.1\r\n\r\n", "400"),
            // Bare-LF injection
            (
                "GET http://example.com/ HTTP/1.1\r\nHost: example.com\nX-Evil: 1\r\n\r\n",
                "400",
            ),
            // @ userinfo bypass
            ("GET http://evil.org@example.com/ HTTP/1.1\r\nHost: example.com\r\n\r\n", "400"),
            ("CONNECT evil.org@example.com:443 HTTP/1.1\r\nHost: example.com:443\r\n\r\n", "400"),
            // Upgrade rejection
            (
                "GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nUpgrade: websocket\r\n\r\n",
                "400",
            ),
            // Dual Transfer-Encoding + Content-Length
            (
                "POST http://example.com/ HTTP/1.1\r\nHost: example.com\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n",
                "400",
            ),
            // Chunked request body rejected
            (
                "POST http://example.com/ HTTP/1.1\r\nHost: example.com\r\nTransfer-Encoding: chunked\r\n\r\n",
                "501",
            ),
            // Extra token on request line
            ("GET http://example.com/ HTTP/1.1 EXTRA\r\nHost: example.com\r\n\r\n", "400"),
            // Leading '+' in Content-Length (RFC 9110 smuggling vector)
            (
                "POST http://example.com/ HTTP/1.1\r\nHost: example.com\r\nContent-Length: +5\r\n\r\nhello",
                "400",
            ),
            // Connection header nominating framing/routing headers
            (
                "POST http://example.com/ HTTP/1.1\r\nHost: example.com\r\nConnection: content-length\r\nContent-Length: 5\r\n\r\nhello",
                "400",
            ),
            (
                "POST http://example.com/ HTTP/1.1\r\nHost: example.com\r\nConnection: transfer-encoding\r\nContent-Length: 5\r\n\r\nhello",
                "400",
            ),
            (
                "GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nConnection: host\r\n\r\n",
                "400",
            ),
        ];

        for (req, expected_code) in cases {
            let resp = send_raw_request(proxy_addr, req).await;
            let prefix = format!("HTTP/1.1 {expected_code} ");
            assert!(
                resp.starts_with(&prefix),
                "expected {expected_code} for {req:?}, got {resp:?}"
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

        let relayed = relay_bounded(
            &mut c,
            &mut a,
            1024,
            Duration::from_secs(2),
            Instant::now() + Duration::from_secs(5),
        )
        .await
        .unwrap();
        assert!(relayed >= 1024);
        let got = reader.await.unwrap();
        writer.abort();
        assert!(
            got.len() <= 1024,
            "expected <=1024 bytes, got {}",
            got.len()
        );
    }

    #[tokio::test]
    async fn relay_enforces_absolute_total_deadline_against_trickling_client() {
        let (mut a, mut b) = tokio::io::duplex(4096);
        let (mut c, mut d) = tokio::io::duplex(4096);
        let writer = tokio::spawn(async move {
            for _ in 0..500 {
                if d.write_all(b"X").await.is_err() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let _ = d.shutdown().await;
        });
        let reader = tokio::spawn(async move {
            let mut got = Vec::new();
            let _ = b.read_to_end(&mut got).await;
            got
        });

        let started = Instant::now();
        let relayed = relay_bounded(
            &mut c,
            &mut a,
            1_000_000,
            Duration::from_secs(5),
            started + Duration::from_millis(150),
        )
        .await
        .unwrap();
        let elapsed = started.elapsed();
        writer.abort();
        reader.abort();
        assert!(relayed > 0);
        assert!(
            elapsed < Duration::from_secs(1),
            "relay exceeded absolute deadline: elapsed={elapsed:?}"
        );
    }

    #[test]
    fn classify_accept_error_distinguishes_transient_and_fatal() {
        for kind in [
            std::io::ErrorKind::ConnectionRefused,
            std::io::ErrorKind::ConnectionAborted,
            std::io::ErrorKind::ConnectionReset,
            std::io::ErrorKind::Interrupted,
            std::io::ErrorKind::WouldBlock,
            std::io::ErrorKind::TimedOut,
        ] {
            assert_eq!(
                classify_accept_error(&std::io::Error::from(kind)),
                AcceptErrorAction::ContinueImmediate,
                "expected immediate continue for {kind:?}"
            );
        }
        assert_eq!(
            classify_accept_error(&std::io::Error::from_raw_os_error(24)),
            AcceptErrorAction::BackoffAndContinue
        );
        assert_eq!(
            classify_accept_error(&std::io::Error::other("transient")),
            AcceptErrorAction::BackoffAndContinue
        );
        assert_eq!(
            classify_accept_error(&std::io::Error::from(std::io::ErrorKind::InvalidInput)),
            AcceptErrorAction::Fatal
        );
        assert_eq!(
            classify_accept_error(&std::io::Error::from_raw_os_error(9)),
            AcceptErrorAction::Fatal
        );
    }

    #[tokio::test]
    async fn busy_response_spawning_is_bounded() {
        let busy_sem = Arc::new(Semaphore::new(2));
        // Hold both permits to simulate saturated busy-response tasks.
        let p1 = Arc::clone(&busy_sem).try_acquire_owned().unwrap();
        let p2 = Arc::clone(&busy_sem).try_acquire_owned().unwrap();

        let (client, mut peer) = tokio::io::duplex(256);
        assert!(
            !try_spawn_busy_response(client, &busy_sem),
            "must refuse spawning when busy semaphore is exhausted"
        );
        let mut buf = Vec::new();
        let n = peer.read_to_end(&mut buf).await.unwrap();
        assert_eq!(n, 0, "dropped excess connection must not receive data");

        drop(p1);
        let (client2, mut peer2) = tokio::io::duplex(512);
        assert!(
            try_spawn_busy_response(client2, &busy_sem),
            "must spawn 503 response when busy permit is available"
        );
        let mut resp = Vec::new();
        peer2.read_to_end(&mut resp).await.unwrap();
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            resp_str.starts_with("HTTP/1.1 503 "),
            "expected 503 response, got {resp_str:?}"
        );
        drop(p2);
    }

    #[tokio::test]
    async fn proxy_returns_503_when_saturated_and_stays_alive() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = listener.local_addr().unwrap();
        let mut policy = EgressPolicy::new(vec!["example.com".to_owned()]);
        policy.max_concurrent_conns = 1;
        policy.idle_timeout = Duration::from_secs(2);
        let task = tokio::spawn(async move {
            let _ = EgressProxy::serve_listener(listener, policy).await;
        });

        // Hold the sole connection permit open with an incomplete request.
        let mut holder = TcpStream::connect(proxy_addr).await.unwrap();
        holder.write_all(b"GET http://example.com/").await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Second connection must get 503.
        let busy_resp = send_raw_request(
            proxy_addr,
            "CONNECT evil.org:443 HTTP/1.1\r\nHost: evil.org:443\r\n\r\n",
        )
        .await;
        assert!(
            busy_resp.starts_with("HTTP/1.1 503 "),
            "expected 503 while saturated, got {busy_resp:?}"
        );

        // Release holder and verify proxy still handles subsequent requests.
        drop(holder);
        tokio::time::sleep(Duration::from_millis(50)).await;
        let next_resp = send_raw_request(
            proxy_addr,
            "CONNECT evil.org:443 HTTP/1.1\r\nHost: evil.org:443\r\n\r\n",
        )
        .await;
        assert!(
            next_resp.starts_with("HTTP/1.1 403 "),
            "expected proxy to keep serving after busy period, got {next_resp:?}"
        );
        task.abort();
    }

    #[tokio::test]
    async fn read_request_head_enforces_exact_max_header_bytes() {
        let prefix = b"GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nX-Pad: ";
        let suffix = b"\r\n\r\n";

        // Exact limit (16384 bytes) must succeed.
        let pad_exact = MAX_REQUEST_HEADER_BYTES - prefix.len() - suffix.len();
        let mut exact = Vec::with_capacity(MAX_REQUEST_HEADER_BYTES);
        exact.extend_from_slice(prefix);
        exact.resize(prefix.len() + pad_exact, b'A');
        exact.extend_from_slice(suffix);
        assert_eq!(exact.len(), MAX_REQUEST_HEADER_BYTES);

        let mut cursor = std::io::Cursor::new(exact.clone());
        let (head, rest) = read_request_head(&mut cursor, Instant::now() + Duration::from_secs(2))
            .await
            .expect("exact 16KB header must succeed");
        assert_eq!(head.len(), MAX_REQUEST_HEADER_BYTES);
        assert!(rest.is_empty());

        // One byte over limit (16385 bytes) MUST be rejected (not accepted by one chunk).
        let mut over = Vec::with_capacity(MAX_REQUEST_HEADER_BYTES + 1);
        over.extend_from_slice(prefix);
        over.resize(prefix.len() + pad_exact + 1, b'A');
        over.extend_from_slice(suffix);
        assert_eq!(over.len(), MAX_REQUEST_HEADER_BYTES + 1);

        let mut cursor_over = std::io::Cursor::new(over.clone());
        let err = read_request_head(&mut cursor_over, Instant::now() + Duration::from_secs(2))
            .await
            .unwrap_err();
        assert_eq!(err, "request headers too large");

        // Valid header near limit followed by body bytes must succeed and preserve body.
        let pad_near = MAX_REQUEST_HEADER_BYTES - prefix.len() - suffix.len() - 10;
        let mut with_body = Vec::new();
        with_body.extend_from_slice(prefix);
        with_body.resize(prefix.len() + pad_near, b'B');
        with_body.extend_from_slice(suffix);
        let expected_head_len = with_body.len();
        with_body.extend_from_slice(b"0123456789ABCDEF_BODY");
        let mut cursor_body = std::io::Cursor::new(with_body);
        let (head2, rest2) =
            read_request_head(&mut cursor_body, Instant::now() + Duration::from_secs(2))
                .await
                .expect("header <= 16KB with trailing body must succeed");
        assert_eq!(head2.len(), expected_head_len);
        let mut tail = rest2;
        cursor_body.read_to_end(&mut tail).await.unwrap();
        assert_eq!(tail, b"0123456789ABCDEF_BODY");

        // End-to-end check against live listener for 16385-byte header.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = listener.local_addr().unwrap();
        let policy = EgressPolicy::new(vec!["example.com".to_owned()]);
        let task = tokio::spawn(async move {
            let _ = EgressProxy::serve_listener(listener, policy).await;
        });
        let resp = send_raw_request(proxy_addr, std::str::from_utf8(&over).unwrap()).await;
        assert!(
            resp.starts_with("HTTP/1.1 400 "),
            "expected 400 for 16385-byte header, got {resp:?}"
        );
        task.abort();
    }

    #[tokio::test]
    async fn resolve_and_connect_pinned_respect_total_deadline() {
        let policy = EgressPolicy::new(vec!["example.com".to_owned()]);
        let already_expired = Instant::now() - Duration::from_millis(1);

        // resolve_and_pin must bail immediately once total_deadline has passed.
        let res_err = resolve_and_pin("example.com", 443, &policy, already_expired)
            .await
            .unwrap_err();
        assert_eq!(res_err.0, 504);

        // connect_pinned must bail immediately once total_deadline has passed.
        let addrs: Vec<SocketAddr> = [
            "192.0.2.1:443",
            "192.0.2.2:443",
            "198.51.100.1:443",
            "203.0.113.1:443",
        ]
        .iter()
        .map(|s| s.parse().unwrap())
        .collect();
        let err_expired = connect_pinned(&addrs, Duration::from_secs(10), already_expired)
            .await
            .unwrap_err();
        assert!(
            err_expired.contains("total timeout exceeded"),
            "unexpected expired error: {err_expired}"
        );

        // Multi-address connect with long idle_timeout (10s each) must be
        // bounded by the short total_deadline (150ms), not 4 * 10s.
        let started = Instant::now();
        let short_deadline = started + Duration::from_millis(150);
        let err = connect_pinned(&addrs, Duration::from_secs(10), short_deadline)
            .await
            .unwrap_err();
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "connect_pinned exceeded total_deadline: elapsed={elapsed:?}, err={err}"
        );
    }
}
