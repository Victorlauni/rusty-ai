//! Confined static file serving for the built Amadeus Console (`web/dist/`).
//!
//! Every request path is validated lexically (no `..`, NUL, backslashes, drive/ADS colons,
//! empty or dot segments) and then canonicalized; the canonical file must live inside the
//! canonical web root, so symlinks that escape the root are rejected.

use crate::error::ApiError;
use crate::state::WebState;
use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures_util::stream;
use std::path::{Path, PathBuf};
use tokio::io::AsyncReadExt;

/// Hard cap for any single static file (the production bundle is a few hundred KiB).
pub const MAX_STATIC_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Read chunk size when streaming a static file body.
const STREAM_CHUNK_BYTES: usize = 64 * 1024;
const IMMUTABLE_CACHE: &str = "public, max-age=31536000, immutable";

/// Content type allowlist. Files with any other extension are never served.
pub fn content_type_for(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "webmanifest" => "application/manifest+json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "txt" => "text/plain; charset=utf-8",
        "wasm" => "application/wasm",
        "vrm" | "vrma" => "model/gltf-binary",
        _ => return None,
    })
}

#[derive(Debug)]
pub enum StaticReject {
    /// Lexically invalid path (traversal attempt, NUL, backslash, ...).
    Forbidden,
    NotFound,
    TooLarge,
}

impl StaticReject {
    fn into_api_error(self) -> ApiError {
        match self {
            Self::Forbidden => ApiError::forbidden("path_violation", "static path not permitted"),
            Self::NotFound => ApiError::not_found("not_found", "not found"),
            Self::TooLarge => ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "file_too_large",
                "static file exceeds size limit",
            ),
        }
    }
}

/// Lexically validate a request-relative path and return its normal segments.
fn clean_segments(rel: &str) -> Result<Vec<&str>, StaticReject> {
    if rel.is_empty() || rel.len() > 512 {
        return Err(StaticReject::Forbidden);
    }
    if rel.contains(['\0', '\\', ':']) || rel.chars().any(char::is_control) {
        return Err(StaticReject::Forbidden);
    }
    let mut out = Vec::new();
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(StaticReject::Forbidden);
        }
        out.push(seg);
    }
    Ok(out)
}

/// Resolve `rel` inside `web_dir`, returning the canonical file path.
pub fn resolve_confined(web_dir: &Path, rel: &str) -> Result<PathBuf, StaticReject> {
    let segments = clean_segments(rel)?;
    let canon_root = web_dir.canonicalize().map_err(|_| StaticReject::NotFound)?;
    let mut candidate = canon_root.clone();
    for seg in &segments {
        candidate.push(seg);
    }
    let canon_file = candidate
        .canonicalize()
        .map_err(|_| StaticReject::NotFound)?;
    if !canon_file.starts_with(&canon_root) {
        return Err(StaticReject::Forbidden);
    }
    if !canon_file.is_file() {
        return Err(StaticReject::NotFound);
    }
    Ok(canon_file)
}

/// Build a streaming response body that reads `file` in bounded chunks.
///
/// This avoids buffering a whole (up to `MAX_STATIC_FILE_BYTES`) file in memory; the read
/// error type is `std::io::Error`, which axum's `Body::from_stream` boxes automatically.
fn stream_file_body(file: tokio::fs::File) -> Body {
    let chunks = stream::try_unfold(file, |mut file| async move {
        let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
        let read = file.read(&mut buf).await?;
        if read == 0 {
            return Ok::<_, std::io::Error>(None);
        }
        buf.truncate(read);
        Ok(Some((Bytes::from(buf), file)))
    });
    Body::from_stream(chunks)
}

fn file_response(
    path: &Path,
    file: tokio::fs::File,
    content_len: u64,
    cache_control: &'static str,
) -> Result<Response, ApiError> {
    let Some(content_type) = content_type_for(path) else {
        return Err(ApiError::not_found("not_found", "not found"));
    };
    let mut resp = Response::new(stream_file_body(file));
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(cache_control),
    );
    resp.headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from(content_len));
    Ok(resp)
}

async fn serve(
    state: &WebState,
    rel: String,
    cache_control: &'static str,
) -> Result<Response, ApiError> {
    let Some(web_dir) = state.config.web_dir.clone() else {
        return Err(ApiError::not_found("not_found", "not found"));
    };
    // Reject unknown extensions before touching the disk.
    let is_avatar = rel.starts_with("avatar/");
    if content_type_for(Path::new(&rel)).is_none() {
        return Err(ApiError::not_found("not_found", "not found"));
    }
    // Canonicalization/confinement stays on the blocking pool.
    let resolved = tokio::task::spawn_blocking(move || resolve_confined(&web_dir, &rel))
        .await
        .map_err(|_| ApiError::internal("internal_error", "static file task failed"))?
        .map_err(StaticReject::into_api_error)?;

    // Open the already-confined canonical path and trust the open handle for metadata so the
    // size cap cannot be raced by swapping the file after this check.
    if is_avatar {
        let resolved_ext = resolved
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        if !matches!(resolved_ext.as_deref(), Some("vrm" | "vrma")) {
            return Err(StaticReject::NotFound.into_api_error());
        }
    }
    let file = tokio::fs::File::open(&resolved)
        .await
        .map_err(|_| StaticReject::NotFound.into_api_error())?;
    let meta = file
        .metadata()
        .await
        .map_err(|_| StaticReject::NotFound.into_api_error())?;
    if meta.len() > MAX_STATIC_FILE_BYTES {
        return Err(StaticReject::TooLarge.into_api_error());
    }
    file_response(&resolved, file, meta.len(), cache_control)
}

/// Returns `true` when `<web_dir>/index.html` exists as a confined regular file.
pub fn web_console_available(state: &WebState) -> bool {
    state
        .config
        .web_dir
        .as_deref()
        .is_some_and(|dir| resolve_confined(dir, "index.html").is_ok())
}

/// Serve the built `index.html` (no-cache so rebuilds are picked up immediately).
pub async fn serve_index(state: &WebState) -> Option<Response> {
    if !web_console_available(state) {
        return None;
    }
    serve(state, "index.html".to_owned(), "no-cache")
        .await
        .ok()
}

/// `GET /avatar/*path` — confined local VRM/VRMA avatar assets (`.vrm`/`.vrma` only, 16 MiB
/// cap, canonical confinement, no-cache so local model replacement is picked up).
pub async fn handle_avatar_asset(
    State(state): State<WebState>,
    AxumPath(path): AxumPath<String>,
) -> Result<Response, ApiError> {
    let lower = path.to_ascii_lowercase();
    if !(lower.ends_with(".vrm") || lower.ends_with(".vrma")) {
        return Err(ApiError::not_found("not_found", "not found"));
    }
    serve(&state, format!("avatar/{path}"), "no-cache").await
}

/// `GET /assets/*path` — hashed Vite assets, immutable cache.
pub async fn handle_asset(
    State(state): State<WebState>,
    AxumPath(path): AxumPath<String>,
) -> Result<Response, ApiError> {
    serve(&state, format!("assets/{path}"), IMMUTABLE_CACHE).await
}

/// Fallback: single-segment root files (favicon, manifest, ...) when the console is built;
/// otherwise a JSON 404.
pub async fn handle_fallback(State(state): State<WebState>, method: Method, uri: Uri) -> Response {
    let not_found = || ApiError::not_found("not_found", "not found").into_response();
    if !matches!(method, Method::GET | Method::HEAD) {
        return not_found();
    }
    let path = uri.path();
    if path == "/api" || path.starts_with("/api/") {
        return not_found();
    }
    let decoded = percent_decode(path.trim_start_matches('/'));
    if decoded.is_empty() || decoded.contains('/') {
        return not_found();
    }
    match serve(&state, decoded, "no-cache").await {
        Ok(resp) => resp,
        Err(err) => err.into_response(),
    }
}

/// Minimal percent-decoder (invalid sequences are kept literally; result is lossy UTF-8).
fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
            if let Some(v) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mime_allowlist() {
        assert_eq!(
            content_type_for(Path::new("a.js")),
            Some("text/javascript; charset=utf-8")
        );
        assert_eq!(content_type_for(Path::new("a.md")), None);
        assert_eq!(content_type_for(Path::new("noext")), None);
    }

    #[test]
    fn rejects_lexical_traversal() {
        for bad in ["", "../x", "a/../x", "a//b", "a\\b", "a\0b", "C:/x", "a:b", "./a"] {
            assert!(clean_segments(bad).is_err(), "{bad:?} should be rejected");
        }
        assert!(clean_segments("assets/app-abc123.js").is_ok());
    }

    #[test]
    fn percent_decode_handles_edges() {
        assert_eq!(percent_decode("%2e%2e"), "..");
        assert_eq!(percent_decode("a%2"), "a%2");
        assert_eq!(percent_decode("%"), "%");
        assert_eq!(percent_decode("fav%69con.svg"), "favicon.svg");
    }
}
