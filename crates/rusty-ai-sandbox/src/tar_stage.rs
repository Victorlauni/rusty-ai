use crate::policy::{is_danger_filename, is_staging_excluded_dir, SandboxError};
use std::fs;
use std::path::{Component, Path};

pub const MAX_STAGE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_STAGE_FILES: usize = 2_000;
/// Hard cap on any tar buffer held in memory (staging or sync-back),
/// including headers and padding overhead.
pub const MAX_TAR_BYTES: usize = MAX_STAGE_BYTES + 8 * 1024 * 1024;
const TAR_BLOCK: usize = 512;

/// Enforces the in-memory tar size cap with a clear, context-aware error.
pub fn check_tar_size_limit(len: usize, context: &str) -> Result<(), SandboxError> {
    if len > MAX_TAR_BYTES {
        return Err(SandboxError::StagingError(format!(
            "{context} tar exceeds maximum size ({MAX_TAR_BYTES} bytes)"
        )));
    }
    Ok(())
}

fn append_tar_bytes(out: &mut Vec<u8>, bytes: &[u8], context: &str) -> Result<(), SandboxError> {
    let new_len = out
        .len()
        .checked_add(bytes.len())
        .ok_or_else(|| SandboxError::StagingError("tar buffer size overflow".to_owned()))?;
    check_tar_size_limit(new_len, context)?;
    out.extend_from_slice(bytes);
    Ok(())
}

fn split_ustar_path(rel_posix: &str) -> Result<(&str, &str), SandboxError> {
    if rel_posix.contains('\0') {
        return Err(SandboxError::StagingError(
            "path contains NUL byte".to_owned(),
        ));
    }
    if rel_posix.len() <= 100 {
        return Ok(("", rel_posix));
    }
    let search_end = rel_posix.len().min(155);
    let mut split_at = None;
    for (idx, b) in rel_posix.bytes().enumerate() {
        if b == b'/' && idx <= search_end {
            let name_len = rel_posix.len() - (idx + 1);
            if name_len > 0 && name_len <= 100 {
                split_at = Some(idx);
            }
        }
    }
    if let Some(idx) = split_at {
        Ok((&rel_posix[..idx], &rel_posix[idx + 1..]))
    } else {
        Err(SandboxError::StagingError(format!(
            "staged path exceeds ustar limit: '{rel_posix}'"
        )))
    }
}

fn build_ustar_header(
    rel_posix: &str,
    size: u64,
    mode: u32,
    typeflag: u8,
) -> Result<[u8; TAR_BLOCK], SandboxError> {
    let (prefix, name) = split_ustar_path(rel_posix)?;
    let mut hdr = [0u8; TAR_BLOCK];
    hdr[..name.len()].copy_from_slice(name.as_bytes());
    let mode_s = format!("{mode:07o}\0");
    hdr[100..108].copy_from_slice(mode_s.as_bytes());
    hdr[108..116].copy_from_slice(b"0000000\0"); // uid
    hdr[116..124].copy_from_slice(b"0000000\0"); // gid
    let size_s = format!("{size:011o}\0");
    hdr[124..136].copy_from_slice(size_s.as_bytes());
    hdr[136..148].copy_from_slice(b"00000000000\0"); // mtime
    hdr[148..156].copy_from_slice(b"        "); // checksum placeholder
    hdr[156] = typeflag;
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
    if !prefix.is_empty() {
        hdr[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
    }
    let cksum: u32 = hdr.iter().map(|&b| b as u32).sum();
    let cksum_s = format!("{cksum:06o}\0 ");
    hdr[148..156].copy_from_slice(cksum_s.as_bytes());
    Ok(hdr)
}

fn parse_octal(field: &[u8]) -> Result<u64, SandboxError> {
    let s = std::str::from_utf8(field)
        .map_err(|_| SandboxError::StagingError("non-UTF8 tar header field".to_owned()))?
        .trim_matches(|c| c == '\0' || c == ' ');
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8)
        .map_err(|_| SandboxError::StagingError(format!("invalid octal field '{s}' in tar header")))
}

fn extract_cstr(field: &[u8]) -> Result<&str, SandboxError> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    std::str::from_utf8(&field[..end])
        .map_err(|_| SandboxError::StagingError("non-UTF8 path in tar header".to_owned()))
}

fn verify_checksum(hdr: &[u8; TAR_BLOCK]) -> Result<(), SandboxError> {
    let expected = parse_octal(&hdr[148..156])?;
    let mut actual: u64 = 0;
    for (i, &b) in hdr.iter().enumerate() {
        if (148..156).contains(&i) {
            actual += b' ' as u64;
        } else {
            actual += b as u64;
        }
    }
    if actual != expected {
        return Err(SandboxError::StagingError(
            "invalid tar header checksum".to_owned(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackMode {
    Stage,
    SyncBack,
}

impl PackMode {
    fn context(self) -> &'static str {
        match self {
            Self::Stage => "workdir staging",
            Self::SyncBack => "sync-back",
        }
    }

    fn rejects_dangerous(self) -> bool {
        matches!(self, Self::SyncBack)
    }
}

/// Packs vetted regular files and directories from `workdir` into a POSIX ustar
/// tar stream, excluding symlinks, Windows reparse points (junctions/mount
/// points), `.git`, `target`, `node_modules`, credential stores/files, and all
/// Unicode-folded danger filenames (`.env`, `.env.*`, `SOUL.md`, `VALUES.md`,
/// keys/certs). Rejects Windows/NTFS alias and reserved device path components
/// (`.env.`, `.env `, `GIT~1`, `CON`, `:`). Enforces `MAX_STAGE_BYTES`,
/// `MAX_STAGE_FILES`, and `MAX_TAR_BYTES`.
pub fn pack_workdir_to_tar(workdir: &Path) -> Result<Vec<u8>, SandboxError> {
    pack_workdir_with_mode(workdir, PackMode::Stage)
}

/// Packs the staged workdir for sync-back. Unlike `pack_workdir_to_tar`, this
/// REJECTS (does not silently skip) dangerous/excluded entries, symlinks,
/// Windows reparse points, and non-regular files so dangerous names are refused
/// before any host write.
pub fn pack_sync_back_tar(workdir: &Path) -> Result<Vec<u8>, SandboxError> {
    pack_workdir_with_mode(workdir, PackMode::SyncBack)
}

#[cfg(any(windows, test))]
pub(crate) const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

#[cfg(any(windows, test))]
pub(crate) fn is_windows_reparse_point_attr(file_attributes: u32) -> bool {
    (file_attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

/// Returns `true` if `meta` (obtained via `symlink_metadata`) represents a
/// symbolic link or any Windows NTFS reparse point (directory junctions,
/// volume mount points, app execution aliases, etc.).
pub(crate) fn is_symlink_or_reparse_point(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if is_windows_reparse_point_attr(meta.file_attributes()) {
            return true;
        }
    }
    false
}

fn pack_workdir_with_mode(workdir: &Path, mode: PackMode) -> Result<Vec<u8>, SandboxError> {
    pack_workdir_with_mode_and_entry_cap(workdir, mode, MAX_STAGE_FILES)
}

fn pack_workdir_with_mode_and_entry_cap(
    workdir: &Path,
    mode: PackMode,
    max_entries: usize,
) -> Result<Vec<u8>, SandboxError> {
    let mut out = Vec::new();
    let mut total_bytes = 0usize;
    let mut total_entries = 0usize;
    pack_dir_recursive(
        workdir,
        "",
        &mut out,
        &mut total_bytes,
        &mut total_entries,
        max_entries,
        mode,
    )?;
    let end_len = out
        .len()
        .checked_add(TAR_BLOCK * 2)
        .ok_or_else(|| SandboxError::StagingError("tar buffer size overflow".to_owned()))?;
    check_tar_size_limit(end_len, mode.context())?;
    // End-of-archive: two 512-byte zero blocks.
    out.resize(end_len, 0);
    Ok(out)
}

fn pack_dir_recursive(
    root: &Path,
    rel_prefix: &str,
    out: &mut Vec<u8>,
    total_bytes: &mut usize,
    total_entries: &mut usize,
    max_entries: usize,
    mode: PackMode,
) -> Result<(), SandboxError> {
    let dir = if rel_prefix.is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel_prefix)
    };
    let entries = fs::read_dir(&dir).map_err(|e| {
        SandboxError::StagingError(format!("failed to read '{}': {e}", dir.display()))
    })?;
    let mut sorted = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|e| SandboxError::StagingError(format!("read_dir entry error: {e}")))?;
        sorted.push(entry);
    }
    sorted.sort_by_key(|e| e.file_name());

    for entry in sorted {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            if mode.rejects_dangerous() {
                return Err(SandboxError::StagingError(
                    "refusing non-UTF8 path during sync-back".to_owned(),
                ));
            }
            continue;
        };
        let meta = fs::symlink_metadata(entry.path()).map_err(|e| {
            SandboxError::StagingError(format!("metadata failed for '{}': {e}", name))
        })?;
        let ft = meta.file_type();
        let rel = if rel_prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{rel_prefix}/{name}")
        };
        // Never follow or include symlinks or Windows reparse points (junctions, mount points).
        if is_symlink_or_reparse_point(&meta) {
            if mode.rejects_dangerous() {
                return Err(SandboxError::StagingError(format!(
                    "refusing to sync back symlink or reparse point '{rel}'"
                )));
            }
            continue;
        }
        // Reject Windows/NTFS alias, reserved device, ADS, and control-char
        // path components in BOTH Stage and SyncBack modes so `.env.`, `.env `,
        // `.git.`, `GIT~1`, or `CON` can never alias protected entries on Windows.
        validate_windows_alias_and_device_component(name, &rel)?;
        if ft.is_dir() {
            if is_staging_excluded_dir(name) || is_danger_filename(name) {
                if mode.rejects_dangerous() {
                    return Err(SandboxError::StagingError(format!(
                        "refusing to sync back protected/excluded directory '{rel}'"
                    )));
                }
                continue;
            }
            if mode.rejects_dangerous() {
                validate_sync_component(name, &rel)?;
            }
            *total_entries += 1;
            if *total_entries > max_entries {
                return Err(SandboxError::StagingError(format!(
                    "workdir exceeds staging entry cap ({max_entries} entries)"
                )));
            }
            let hdr = build_ustar_header(&format!("{rel}/"), 0, 0o755, b'5')?;
            append_tar_bytes(out, &hdr, mode.context())?;
            pack_dir_recursive(
                root,
                &rel,
                out,
                total_bytes,
                total_entries,
                max_entries,
                mode,
            )?;
            continue;
        }
        if !ft.is_file() {
            if mode.rejects_dangerous() {
                return Err(SandboxError::StagingError(format!(
                    "refusing to sync back non-regular entry '{rel}'"
                )));
            }
            continue;
        }
        if is_danger_filename(name) {
            if mode.rejects_dangerous() {
                return Err(SandboxError::StagingError(format!(
                    "refusing to sync back protected/excluded entry '{rel}'"
                )));
            }
            continue;
        }
        if mode.rejects_dangerous() {
            validate_sync_component(name, &rel)?;
        }
        *total_entries += 1;
        if *total_entries > max_entries {
            return Err(SandboxError::StagingError(format!(
                "workdir exceeds staging entry cap ({max_entries} entries)"
            )));
        }
        let file_len = meta.len() as usize;
        *total_bytes = total_bytes.saturating_add(file_len);
        if *total_bytes > MAX_STAGE_BYTES {
            return Err(SandboxError::StagingError(format!(
                "workdir exceeds staging byte cap ({MAX_STAGE_BYTES} bytes)"
            )));
        }
        let data = fs::read(entry.path())
            .map_err(|e| SandboxError::StagingError(format!("failed to read '{}': {e}", name)))?;
        let hdr = build_ustar_header(&rel, data.len() as u64, 0o644, b'0')?;
        append_tar_bytes(out, &hdr, mode.context())?;
        append_tar_bytes(out, &data, mode.context())?;
        let pad = (TAR_BLOCK - (data.len() % TAR_BLOCK)) % TAR_BLOCK;
        if pad > 0 {
            let zeros = [0u8; TAR_BLOCK];
            append_tar_bytes(out, &zeros[..pad], mode.context())?;
        }
    }
    Ok(())
}

fn is_windows_reserved_device_component(seg: &str) -> bool {
    use unicode_normalization::UnicodeNormalization;
    let folded: String = seg.nfkc().collect();
    let base = folded
        .split('.')
        .next()
        .unwrap_or(&folded)
        .trim_end_matches([' ', '.']);
    if base.is_empty() {
        return false;
    }
    let upper = base.to_ascii_uppercase();
    if matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$" | "CLOCK$"
    ) {
        return true;
    }
    if upper.len() == 4 {
        let bytes = upper.as_bytes();
        if (bytes.starts_with(b"COM") || bytes.starts_with(b"LPT")) && bytes[3].is_ascii_digit() {
            return true;
        }
    }
    false
}

/// Detects conventional 8.3 short-name aliases (e.g. `GIT~1`, `PROGRA~1.TXT`).
fn is_windows_8_3_alias_component(seg: &str) -> bool {
    let stem = seg.split('.').next().unwrap_or(seg);
    let Some((base, tail)) = stem.rsplit_once('~') else {
        return false;
    };
    base.chars().count() <= 8
        && !tail.is_empty()
        && tail.len() <= 9
        && tail.bytes().all(|b| b.is_ascii_digit())
}

/// Rejects path components that are unsafe on Windows/NTFS (ADS `:`, control
/// characters, trailing dot/space normalization aliases, reserved DOS device
/// names, and 8.3 short-name aliases). Applied in both Stage and SyncBack modes.
fn validate_windows_alias_and_device_component(seg: &str, raw: &str) -> Result<(), SandboxError> {
    if seg.is_empty() || seg == "." || seg == ".." || seg.contains(':') {
        return Err(SandboxError::StagingError(format!(
            "unsafe tar path component '{seg}' in '{raw}'"
        )));
    }
    if seg.chars().any(|c| c.is_control()) {
        return Err(SandboxError::StagingError(format!(
            "control character in tar path component '{seg}' in '{raw}'"
        )));
    }
    // NTFS silently strips trailing dots/spaces, so `.git.`/`.env ` would alias
    // the protected host entries on staging or sync-back.
    if seg.ends_with('.') || seg.ends_with(' ') {
        return Err(SandboxError::StagingError(format!(
            "refusing NTFS-aliasing component ending in dot/space '{seg}' in '{raw}'"
        )));
    }
    if is_windows_reserved_device_component(seg) {
        return Err(SandboxError::StagingError(format!(
            "refusing Windows reserved device name '{seg}' in '{raw}'"
        )));
    }
    if is_windows_8_3_alias_component(seg) {
        return Err(SandboxError::StagingError(format!(
            "refusing Windows 8.3 short-name alias '{seg}' in '{raw}'"
        )));
    }
    Ok(())
}

fn validate_sync_component(seg: &str, raw: &str) -> Result<(), SandboxError> {
    validate_windows_alias_and_device_component(seg, raw)?;
    if is_danger_filename(seg) || is_staging_excluded_dir(seg) {
        return Err(SandboxError::StagingError(format!(
            "refusing to sync back protected/excluded entry '{seg}' in '{raw}'"
        )));
    }
    Ok(())
}

fn validate_sync_rel_path(raw: &str) -> Result<Option<Vec<String>>, SandboxError> {
    let mut trimmed = raw.trim_end_matches('/');
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }
    if trimmed.is_empty() || trimmed == "." {
        return Ok(None);
    }
    if trimmed.starts_with('/') || trimmed.contains('\\') || trimmed.contains('\0') {
        return Err(SandboxError::StagingError(format!(
            "unsafe tar entry path '{raw}'"
        )));
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        validate_sync_component(seg, raw)?;
        parts.push(seg.to_owned());
    }
    Ok(Some(parts))
}

/// Creates `parts` under `workdir_canon` one component at a time, refusing
/// symlinks, Windows reparse points (junctions/mount points), and non-directory
/// components, and verifying canonical containment inside `workdir_canon`
/// before any `create_dir` or descent.
fn ensure_dir_components_no_symlinks(
    workdir_canon: &Path,
    parts: &[String],
) -> Result<std::path::PathBuf, SandboxError> {
    let mut current = workdir_canon.to_path_buf();
    for part in parts {
        // Verify parent canonical containment BEFORE descending or creating
        // any child directory (defense in depth against junctions/mount points).
        verify_canonical_sync_target(workdir_canon, &current)?;
        current.push(part);
        match fs::symlink_metadata(&current) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(SandboxError::StagingError(format!(
                        "refusing to traverse symlink or reparse point '{}'",
                        current.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(SandboxError::StagingError(format!(
                        "refusing path component that is not a directory '{}'",
                        current.display()
                    )));
                }
                verify_canonical_sync_target(workdir_canon, &current)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&current)?;
                verify_canonical_sync_target(workdir_canon, &current)?;
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(current)
}

/// Verifies the canonical target resides inside `workdir_canon` and that every
/// resolved component is still safe after NTFS/8.3/case aliasing is resolved.
fn verify_canonical_sync_target(
    workdir_canon: &Path,
    candidate: &Path,
) -> Result<(), SandboxError> {
    let canon = fs::canonicalize(candidate).map_err(|e| {
        SandboxError::StagingError(format!(
            "failed to canonicalize sync target '{}': {e}",
            candidate.display()
        ))
    })?;
    let rel = canon.strip_prefix(workdir_canon).map_err(|_| {
        SandboxError::StagingError(format!(
            "refusing sync-back path outside workdir: '{}'",
            canon.display()
        ))
    })?;
    for comp in rel.components() {
        match comp {
            Component::Normal(os) => {
                let seg = os.to_string_lossy();
                validate_sync_component(&seg, &canon.display().to_string())?;
            }
            _ => {
                return Err(SandboxError::StagingError(format!(
                    "unsafe canonical sync-back path '{}'",
                    canon.display()
                )));
            }
        }
    }
    Ok(())
}

struct ValidatedTarEntry {
    parts: Vec<String>,
    is_dir: bool,
    payload_start: usize,
    size: usize,
}

/// First pass: verifies checksums, types, path safety, Unicode-folded danger
/// names, and file/byte/tar caps for the whole stream before any host write.
fn parse_and_validate_tar(tar_bytes: &[u8]) -> Result<Vec<ValidatedTarEntry>, SandboxError> {
    check_tar_size_limit(tar_bytes.len(), "sync-back")?;
    let mut entries = Vec::new();
    let mut pos = 0usize;
    let mut total_bytes = 0usize;
    let mut total_files = 0usize;

    while pos + TAR_BLOCK <= tar_bytes.len() {
        let block = &tar_bytes[pos..pos + TAR_BLOCK];
        if block.iter().all(|&b| b == 0) {
            break;
        }
        let mut hdr = [0u8; TAR_BLOCK];
        hdr.copy_from_slice(block);
        verify_checksum(&hdr)?;
        pos += TAR_BLOCK;

        let name = extract_cstr(&hdr[0..100])?;
        let prefix = extract_cstr(&hdr[345..500])?;
        let size_u64 = parse_octal(&hdr[124..136])?;
        let size = usize::try_from(size_u64)
            .map_err(|_| SandboxError::StagingError("tar entry size too large".to_owned()))?;
        let typeflag = hdr[156];

        let full_rel = if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}/{name}")
        };
        let padding = (TAR_BLOCK - (size % TAR_BLOCK)) % TAR_BLOCK;
        let padded_size = size
            .checked_add(padding)
            .ok_or_else(|| SandboxError::StagingError("tar entry size overflow".to_owned()))?;
        if pos + padded_size > tar_bytes.len() {
            return Err(SandboxError::StagingError(
                "truncated tar entry payload".to_owned(),
            ));
        }
        let payload_start = pos;
        pos += padded_size;

        // Allow only regular files ('0' or '\0') and directories ('5').
        if typeflag != b'0' && typeflag != 0 && typeflag != b'5' {
            return Err(SandboxError::StagingError(format!(
                "refusing non-regular tar entry '{full_rel}' (typeflag={typeflag})"
            )));
        }
        let Some(parts) = validate_sync_rel_path(&full_rel)? else {
            continue;
        };
        total_files += 1;
        if total_files > MAX_STAGE_FILES {
            return Err(SandboxError::StagingError(format!(
                "sync-back exceeds entry cap ({MAX_STAGE_FILES} entries)"
            )));
        }
        if typeflag == b'5' {
            entries.push(ValidatedTarEntry {
                parts,
                is_dir: true,
                payload_start,
                size: 0,
            });
            continue;
        }

        total_bytes = total_bytes.saturating_add(size);
        if total_bytes > MAX_STAGE_BYTES {
            return Err(SandboxError::StagingError(format!(
                "sync-back exceeds byte cap ({MAX_STAGE_BYTES} bytes)"
            )));
        }
        entries.push(ValidatedTarEntry {
            parts,
            is_dir: false,
            payload_start,
            size,
        });
    }

    Ok(entries)
}

/// Validates and unpacks a tar stream produced from the staged scratch workdir
/// back into the host `workdir`. Strictly rejects symlinks, special files,
/// path traversal, and any Unicode-fold, case-insensitive danger/excluded
/// filenames. All validation happens before the first host write.
pub fn unpack_safe_tar_to_workdir(tar_bytes: &[u8], workdir: &Path) -> Result<(), SandboxError> {
    let workdir_canon = fs::canonicalize(workdir).map_err(|e| {
        SandboxError::StagingError(format!(
            "failed to canonicalize workdir '{}': {e}",
            workdir.display()
        ))
    })?;
    let entries = parse_and_validate_tar(tar_bytes)?;

    for entry in entries {
        if entry.is_dir {
            let dest = ensure_dir_components_no_symlinks(&workdir_canon, &entry.parts)?;
            verify_canonical_sync_target(&workdir_canon, &dest)?;
            continue;
        }
        let payload = &tar_bytes[entry.payload_start..entry.payload_start + entry.size];
        let (file_name, parent_parts) = entry
            .parts
            .split_last()
            .ok_or_else(|| SandboxError::StagingError("empty tar path".to_owned()))?;
        let parent = ensure_dir_components_no_symlinks(&workdir_canon, parent_parts)?;
        verify_canonical_sync_target(&workdir_canon, &parent)?;
        let dest = parent.join(file_name);
        if let Ok(meta) = fs::symlink_metadata(&dest) {
            if is_symlink_or_reparse_point(&meta) {
                return Err(SandboxError::StagingError(format!(
                    "refusing to overwrite symlink or reparse point '{}'",
                    dest.display()
                )));
            }
            if meta.is_dir() {
                return Err(SandboxError::StagingError(format!(
                    "refusing to overwrite directory with file '{}'",
                    dest.display()
                )));
            }
            verify_canonical_sync_target(&workdir_canon, &dest)?;
        }
        fs::write(&dest, payload)?;
        verify_canonical_sync_target(&workdir_canon, &dest)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn pack_excludes_danger_files_and_dirs_case_insensitively() {
        let src = TempDir::new().unwrap();
        let root = src.path();
        fs::create_dir_all(root.join(".GIT/hooks")).unwrap();
        fs::write(root.join(".GIT/hooks/pre-commit"), "evil").unwrap();
        fs::create_dir_all(root.join("target/debug")).unwrap();
        fs::write(root.join("target/debug/bin"), "huge").unwrap();
        fs::write(root.join(".ENV"), "SECRET=1").unwrap();
        fs::write(root.join("soul.md"), "soul").unwrap();
        fs::write(root.join("VALUES.MD"), "values").unwrap();
        fs::write(root.join("server.PEM"), "pem").unwrap();
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("sub/ok.txt"), "hello world").unwrap();
        fs::create_dir_all(root.join(".SSH")).unwrap();
        fs::write(root.join(".SSH/id_rsa"), "ssh private key").unwrap();
        fs::create_dir_all(root.join("sub/.aws")).unwrap();
        fs::write(root.join("sub/.aws/credentials"), "aws creds").unwrap();
        fs::write(root.join("credentials"), "creds").unwrap();
        fs::write(root.join("known_hosts"), "host key").unwrap();
        fs::write(root.join(".netrc"), "machine x login y").unwrap();
        fs::write(root.join("sub/id_ed25519"), "ssh key").unwrap();
        fs::create_dir_all(root.join(".GİT/hooks")).unwrap();
        fs::write(root.join(".GİT/hooks/pre-commit"), "evil unicode").unwrap();
        fs::write(root.join("．ｅｎｖ"), "SECRET=2").unwrap();

        let tar = pack_workdir_to_tar(root).unwrap();
        let dst = TempDir::new().unwrap();
        unpack_safe_tar_to_workdir(&tar, dst.path()).unwrap();

        assert_eq!(
            fs::read_to_string(dst.path().join("sub/ok.txt")).unwrap(),
            "hello world"
        );
        for excluded in [
            ".GIT",
            ".GİT",
            ".SSH",
            "target",
            ".ENV",
            "．ｅｎｖ",
            "soul.md",
            "VALUES.MD",
            "server.PEM",
            "credentials",
            "known_hosts",
            ".netrc",
            "sub/.aws",
            "sub/id_ed25519",
        ] {
            assert!(
                !dst.path().join(excluded).exists(),
                "expected '{excluded}' to be excluded"
            );
        }
    }

    #[test]
    fn unpack_rejects_traversal_danger_names_and_symlinks() {
        let dst = TempDir::new().unwrap();

        // Path traversal
        let mut tar = build_ustar_header("../escape.txt", 2, 0o644, b'0')
            .unwrap()
            .to_vec();
        tar.extend_from_slice(b"hi");
        tar.resize(TAR_BLOCK * 4, 0);
        assert!(unpack_safe_tar_to_workdir(&tar, dst.path()).is_err());

        // Symlink entry
        let mut sym = build_ustar_header("evil_link", 0, 0o777, b'2')
            .unwrap()
            .to_vec();
        sym.resize(TAR_BLOCK * 3, 0);
        assert!(unpack_safe_tar_to_workdir(&sym, dst.path()).is_err());

        // Danger filename
        let mut env_tar = build_ustar_header(".ENV", 3, 0o644, b'0').unwrap().to_vec();
        env_tar.extend_from_slice(b"a=b");
        env_tar.resize(TAR_BLOCK * 4, 0);
        assert!(unpack_safe_tar_to_workdir(&env_tar, dst.path()).is_err());
    }

    #[test]
    fn unpack_rejects_windows_aliases_reserved_devices_and_short_names() {
        let dst = TempDir::new().unwrap();
        for bad in [
            ".git.",
            ".git ",
            ".env ",
            ".env.",
            "CON",
            "con.txt",
            "NUL",
            "PRN.log",
            "AUX",
            "COM0",
            "COM1",
            "com9.txt",
            "COM¹",
            "LPT0",
            "LPT1.log",
            "LPT²",
            "ＣＯＮ",
            "GIT~1",
            "sub/GIT~1/hooks/pre-commit",
            "PROGRA~1/file.txt",
        ] {
            let mut tar = build_ustar_header(bad, 2, 0o644, b'0').unwrap().to_vec();
            tar.extend_from_slice(b"hi");
            tar.resize(TAR_BLOCK * 4, 0);
            assert!(
                unpack_safe_tar_to_workdir(&tar, dst.path()).is_err(),
                "expected '{bad}' to be rejected"
            );
        }
        assert!(!dst.path().join("GIT~1").exists());

        let mut safe = build_ustar_header("sub/ok~file.txt", 2, 0o644, b'0')
            .unwrap()
            .to_vec();
        safe.extend_from_slice(b"hi");
        safe.resize(TAR_BLOCK * 4, 0);
        unpack_safe_tar_to_workdir(&safe, dst.path()).unwrap();
        assert_eq!(fs::read(dst.path().join("sub/ok~file.txt")).unwrap(), b"hi");
    }

    #[cfg(unix)]
    #[test]
    fn unpack_rejects_intermediate_symlink_component() {
        let dst = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        std::os::unix::fs::symlink(outside.path(), dst.path().join("link")).unwrap();
        let mut tar = build_ustar_header("link/escape.txt", 2, 0o644, b'0')
            .unwrap()
            .to_vec();
        tar.extend_from_slice(b"hi");
        tar.resize(TAR_BLOCK * 4, 0);
        assert!(unpack_safe_tar_to_workdir(&tar, dst.path()).is_err());
        assert!(!outside.path().join("escape.txt").exists());
    }

    fn one_file_tar(name: &str, data: &[u8]) -> Vec<u8> {
        let mut tar = build_ustar_header(name, data.len() as u64, 0o644, b'0')
            .unwrap()
            .to_vec();
        tar.extend_from_slice(data);
        let padded = tar.len().div_ceil(TAR_BLOCK) * TAR_BLOCK;
        tar.resize(padded + TAR_BLOCK * 2, 0);
        tar
    }

    #[test]
    fn pack_sync_back_rejects_dangerous_and_credential_entries() {
        for bad in [
            ".git/hooks/pre-commit",
            ".GİT/hooks/pre-commit",
            "．ｅｎｖ",
            ".ssh/id_rsa",
            "sub/.aws/credentials",
            "credentials",
            "known_hosts",
            "id_ed25519",
            "target/out.bin",
        ] {
            let src = TempDir::new().unwrap();
            let path = src.path().join(bad);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, "bad").unwrap();
            fs::write(src.path().join("ok.txt"), "ok").unwrap();
            let err = pack_sync_back_tar(src.path())
                .expect_err(&format!("expected sync-back rejection for '{bad}'"));
            let msg = err.to_string();
            assert!(
                msg.contains("sync back") && msg.contains("protected/excluded"),
                "unclear error for '{bad}': {msg}"
            );
        }
    }

    #[test]
    fn unpack_rejects_unicode_credential_aliases_before_any_write() {
        let dst = TempDir::new().unwrap();
        for bad in [
            ".GİT/hooks/pre-commit",
            "．ｅｎｖ",
            "ｓｏｕｌ.ｍｄ",
            ".SSH/id_rsa",
            "sub/.aws/credentials",
            "Credentials",
            "known_hosts",
            "id_ecdsa",
        ] {
            let mut tar = one_file_tar("safe.txt", b"safe");
            // Append a second entry with the dangerous name.
            let hdr = build_ustar_header(bad, 3, 0o644, b'0').unwrap();
            tar.truncate(tar.len() - TAR_BLOCK * 2);
            tar.extend_from_slice(&hdr);
            tar.extend_from_slice(b"bad");
            let pad = (TAR_BLOCK - (3 % TAR_BLOCK)) % TAR_BLOCK;
            tar.resize(tar.len() + pad + TAR_BLOCK * 2, 0);
            assert!(
                unpack_safe_tar_to_workdir(&tar, dst.path()).is_err(),
                "expected '{bad}' to be rejected"
            );
            assert!(
                !dst.path().join("safe.txt").exists(),
                "dangerous entry '{bad}' must be rejected before any host write"
            );
        }
    }

    #[test]
    fn tar_size_cap_returns_clear_error() {
        assert!(check_tar_size_limit(MAX_TAR_BYTES, "sync-back").is_ok());
        let err = check_tar_size_limit(MAX_TAR_BYTES + 1, "sync-back").unwrap_err();
        assert!(
            err.to_string()
                .contains("sync-back tar exceeds maximum size"),
            "unexpected error: {err}"
        );
        let dst = TempDir::new().unwrap();
        let oversized = vec![0u8; MAX_TAR_BYTES + 1];
        let err = unpack_safe_tar_to_workdir(&oversized, dst.path()).unwrap_err();
        assert!(
            err.to_string()
                .contains("sync-back tar exceeds maximum size"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn windows_reparse_point_attr_helper_detects_reparse_flag() {
        assert!(!is_windows_reparse_point_attr(0));
        assert!(!is_windows_reparse_point_attr(0x0010)); // FILE_ATTRIBUTE_DIRECTORY
        assert!(!is_windows_reparse_point_attr(0x0020)); // FILE_ATTRIBUTE_ARCHIVE
        assert!(is_windows_reparse_point_attr(FILE_ATTRIBUTE_REPARSE_POINT));
        assert!(is_windows_reparse_point_attr(
            0x0010 | FILE_ATTRIBUTE_REPARSE_POINT
        ));
    }

    #[cfg(windows)]
    #[test]
    fn windows_ntfs_junction_is_excluded_on_stage_and_rejected_on_sync_back_and_unpack() {
        let outside = TempDir::new().unwrap();
        fs::write(outside.path().join("secret.txt"), "OUTSIDE_SECRET").unwrap();

        let src = TempDir::new().unwrap();
        fs::write(src.path().join("ok.txt"), "hello").unwrap();
        let junction_src = src.path().join("docs");
        let status = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction_src)
            .arg(outside.path())
            .status()
            .expect("failed to invoke cmd mklink /J");
        assert!(status.success(), "mklink /J failed: {status}");

        let meta = fs::symlink_metadata(&junction_src).unwrap();
        assert!(
            is_symlink_or_reparse_point(&meta),
            "expected NTFS junction to be flagged as reparse point"
        );

        // Stage mode must never follow or pack files through the junction.
        let tar = pack_workdir_to_tar(src.path()).unwrap();
        let unpacked = TempDir::new().unwrap();
        unpack_safe_tar_to_workdir(&tar, unpacked.path()).unwrap();
        assert_eq!(
            fs::read_to_string(unpacked.path().join("ok.txt")).unwrap(),
            "hello"
        );
        assert!(!unpacked.path().join("docs").exists());
        assert!(!unpacked.path().join("docs/secret.txt").exists());

        // SyncBack packing must explicitly reject the junction.
        let sync_err = pack_sync_back_tar(src.path()).unwrap_err();
        assert!(
            sync_err.to_string().contains("reparse point"),
            "unexpected sync-back error: {sync_err}"
        );

        // Unpacking through an existing junction in the host workdir must be
        // rejected BEFORE creating any subdirectory or file inside `outside`.
        let dst = TempDir::new().unwrap();
        let junction_dst = dst.path().join("docs");
        let status2 = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction_dst)
            .arg(outside.path())
            .status()
            .expect("failed to invoke cmd mklink /J for dst");
        assert!(status2.success(), "mklink /J for dst failed: {status2}");

        let escape_tar = one_file_tar("docs/new_subdir/escape.txt", b"pwned");
        let unpack_err = unpack_safe_tar_to_workdir(&escape_tar, dst.path()).unwrap_err();
        assert!(
            unpack_err.to_string().contains("reparse point")
                || unpack_err.to_string().contains("outside workdir"),
            "unexpected unpack error: {unpack_err}"
        );
        assert!(
            !outside.path().join("new_subdir").exists(),
            "must not create directories through an NTFS junction"
        );
        assert!(!outside.path().join("new_subdir/escape.txt").exists());

        // Clean up junctions explicitly before TempDir drop.
        let _ = fs::remove_dir(&junction_src);
        let _ = fs::remove_dir(&junction_dst);
    }

    #[test]
    fn pack_stage_rejects_windows_aliases_and_reserved_device_names() {
        for bad in [
            ".env.",
            ".env ",
            ".git.",
            ".git ",
            "CON",
            "con.txt",
            "NUL",
            "PRN.log",
            "AUX",
            "COM0",
            "COM1",
            "com9.txt",
            "COM¹",
            "LPT0",
            "LPT1.log",
            "LPT²",
            "ＣＯＮ",
            "GIT~1",
            "PROGRA~1",
            "foo:stream",
        ] {
            assert!(
                validate_windows_alias_and_device_component(bad, bad).is_err(),
                "expected '{bad}' to be rejected by Windows alias/device validation"
            );
        }
        for ok in ["ok.txt", "sub~file.txt", ".env", ".git", "README.md"] {
            assert!(
                validate_windows_alias_and_device_component(ok, ok).is_ok(),
                "expected '{ok}' to pass Windows alias/device validation"
            );
        }

        // Real filesystem test on all platforms: 8.3 short-name alias file and dir.
        let src_file = TempDir::new().unwrap();
        fs::write(src_file.path().join("GIT~1"), "alias").unwrap();
        assert!(
            pack_workdir_to_tar(src_file.path()).is_err(),
            "expected Stage mode to reject 8.3 alias file 'GIT~1'"
        );

        let src_dir = TempDir::new().unwrap();
        fs::create_dir_all(src_dir.path().join("sub/GIT~1")).unwrap();
        fs::write(src_dir.path().join("sub/GIT~1/x.txt"), "alias").unwrap();
        assert!(
            pack_workdir_to_tar(src_dir.path()).is_err(),
            "expected Stage mode to reject 8.3 alias dir 'sub/GIT~1'"
        );

        // On Unix filesystems we can also create literal `.env.`, `.env `, `.git.`, and `CON`.
        #[cfg(unix)]
        for bad in [".env.", ".env ", ".git.", "CON"] {
            let src = TempDir::new().unwrap();
            fs::write(src.path().join(bad), "alias").unwrap();
            assert!(
                pack_workdir_to_tar(src.path()).is_err(),
                "expected Stage mode to reject '{bad}'"
            );
        }
    }

    #[test]
    fn pack_and_unpack_count_directory_entries_toward_entry_cap() {
        // Packing 4 directories with cap 3 must fail.
        let src = TempDir::new().unwrap();
        for i in 0..4 {
            fs::create_dir(src.path().join(format!("d{i}"))).unwrap();
        }
        let err = pack_workdir_with_mode_and_entry_cap(src.path(), PackMode::Stage, 3).unwrap_err();
        assert!(
            err.to_string().contains("staging entry cap"),
            "unexpected pack dir cap error: {err}"
        );
        // Packing 3 directories with cap 3 must succeed.
        let src_ok = TempDir::new().unwrap();
        for i in 0..3 {
            fs::create_dir(src_ok.path().join(format!("d{i}"))).unwrap();
        }
        assert!(pack_workdir_with_mode_and_entry_cap(src_ok.path(), PackMode::Stage, 3).is_ok());

        // Unpacking MAX_STAGE_FILES + 1 directory entries must fail before any host mkdir.
        let mut tar = Vec::with_capacity((MAX_STAGE_FILES + 3) * TAR_BLOCK);
        for i in 0..=MAX_STAGE_FILES {
            let hdr = build_ustar_header(&format!("d{i}/"), 0, 0o755, b'5').unwrap();
            tar.extend_from_slice(&hdr);
        }
        tar.resize(tar.len() + TAR_BLOCK * 2, 0);
        let dst = TempDir::new().unwrap();
        let err = unpack_safe_tar_to_workdir(&tar, dst.path()).unwrap_err();
        assert!(
            err.to_string().contains("sync-back exceeds entry cap"),
            "unexpected unpack dir cap error: {err}"
        );
        assert!(
            !dst.path().join("d0").exists(),
            "dir cap overflow must be rejected before creating any host directory"
        );
    }

    #[test]
    fn pack_and_unpack_exclude_and_reject_dot_orca() {
        let src = TempDir::new().unwrap();
        fs::create_dir_all(src.path().join(".orca")).unwrap();
        fs::write(src.path().join(".orca/secret.json"), "secret").unwrap();
        fs::write(src.path().join("ok.txt"), "ok").unwrap();

        let tar = pack_workdir_to_tar(src.path()).unwrap();
        let dst = TempDir::new().unwrap();
        unpack_safe_tar_to_workdir(&tar, dst.path()).unwrap();
        assert!(dst.path().join("ok.txt").exists());
        assert!(!dst.path().join(".orca").exists());

        assert!(pack_sync_back_tar(src.path()).is_err());

        let bad_tar = one_file_tar(".orca/config.json", b"{}");
        assert!(unpack_safe_tar_to_workdir(&bad_tar, dst.path()).is_err());
    }
}
