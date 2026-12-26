use crate::policy::{is_danger_filename, is_staging_excluded_dir, SandboxError};
use std::fs;
use std::path::{Component, Path};

pub const MAX_STAGE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_STAGE_FILES: usize = 2_000;
const TAR_BLOCK: usize = 512;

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

/// Packs vetted regular files and directories from `workdir` into a POSIX ustar
/// tar stream, excluding symlinks, `.git`, `target`, `node_modules`, and all
/// case-insensitive danger filenames (`.env`, `.env.*`, `SOUL.md`, `VALUES.md`,
/// keys/certs). Enforces `MAX_STAGE_BYTES` and `MAX_STAGE_FILES`.
pub fn pack_workdir_to_tar(workdir: &Path) -> Result<Vec<u8>, SandboxError> {
    let mut out = Vec::new();
    let mut total_bytes = 0usize;
    let mut total_files = 0usize;
    pack_dir_recursive(workdir, "", &mut out, &mut total_bytes, &mut total_files)?;
    // End-of-archive: two 512-byte zero blocks.
    out.resize(out.len() + TAR_BLOCK * 2, 0);
    Ok(out)
}

fn pack_dir_recursive(
    root: &Path,
    rel_prefix: &str,
    out: &mut Vec<u8>,
    total_bytes: &mut usize,
    total_files: &mut usize,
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
        let name = name_os.to_string_lossy();
        let meta = fs::symlink_metadata(entry.path()).map_err(|e| {
            SandboxError::StagingError(format!("metadata failed for '{}': {e}", name))
        })?;
        let ft = meta.file_type();
        // Never follow or include symlinks.
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            if is_staging_excluded_dir(&name) {
                continue;
            }
            let rel = if rel_prefix.is_empty() {
                name.to_string()
            } else {
                format!("{rel_prefix}/{name}")
            };
            let hdr = build_ustar_header(&format!("{rel}/"), 0, 0o755, b'5')?;
            out.extend_from_slice(&hdr);
            pack_dir_recursive(root, &rel, out, total_bytes, total_files)?;
            continue;
        }
        if !ft.is_file() {
            continue;
        }
        if is_danger_filename(&name) {
            continue;
        }
        *total_files += 1;
        if *total_files > MAX_STAGE_FILES {
            return Err(SandboxError::StagingError(format!(
                "workdir exceeds staging file cap ({MAX_STAGE_FILES} files)"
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
        let rel = if rel_prefix.is_empty() {
            name.to_string()
        } else {
            format!("{rel_prefix}/{name}")
        };
        let hdr = build_ustar_header(&rel, data.len() as u64, 0o644, b'0')?;
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&data);
        let pad = (TAR_BLOCK - (data.len() % TAR_BLOCK)) % TAR_BLOCK;
        out.resize(out.len() + pad, 0);
    }
    Ok(())
}

fn is_windows_reserved_device_component(seg: &str) -> bool {
    let base = seg
        .split('.')
        .next()
        .unwrap_or(seg)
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
        if (bytes.starts_with(b"COM") || bytes.starts_with(b"LPT"))
            && (b'1'..=b'9').contains(&bytes[3])
        {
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

fn validate_sync_component(seg: &str, raw: &str) -> Result<(), SandboxError> {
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
    // the protected host entries on sync-back.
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

/// Creates `parts` under `root` one component at a time, refusing symlinks and
/// non-directory components at every existing intermediate path.
fn ensure_dir_components_no_symlinks(
    root: &Path,
    parts: &[String],
) -> Result<std::path::PathBuf, SandboxError> {
    let mut current = root.to_path_buf();
    for part in parts {
        current.push(part);
        match fs::symlink_metadata(&current) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(SandboxError::StagingError(format!(
                        "refusing to traverse symlink '{}'",
                        current.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(SandboxError::StagingError(format!(
                        "refusing path component that is not a directory '{}'",
                        current.display()
                    )));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&current)?;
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

/// Validates and unpacks a tar stream produced from the WSL2 ext4 scratch workdir
/// back into the Windows host `workdir`. Strictly rejects symlinks, special files,
/// path traversal, and any case-insensitive danger/excluded filenames.
pub fn unpack_safe_tar_to_workdir(tar_bytes: &[u8], workdir: &Path) -> Result<(), SandboxError> {
    let workdir_canon = fs::canonicalize(workdir).map_err(|e| {
        SandboxError::StagingError(format!(
            "failed to canonicalize workdir '{}': {e}",
            workdir.display()
        ))
    })?;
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
        let size = parse_octal(&hdr[124..136])? as usize;
        let typeflag = hdr[156];

        let full_rel = if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}/{name}")
        };
        let padded_size = size
            .checked_add((TAR_BLOCK - (size % TAR_BLOCK)) % TAR_BLOCK)
            .ok_or_else(|| SandboxError::StagingError("tar entry size overflow".to_owned()))?;
        if pos + padded_size > tar_bytes.len() {
            return Err(SandboxError::StagingError(
                "truncated tar entry payload".to_owned(),
            ));
        }
        let payload = &tar_bytes[pos..pos + size];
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

        if typeflag == b'5' {
            let dest = ensure_dir_components_no_symlinks(&workdir_canon, &parts)?;
            verify_canonical_sync_target(&workdir_canon, &dest)?;
            continue;
        }

        total_files += 1;
        if total_files > MAX_STAGE_FILES {
            return Err(SandboxError::StagingError(format!(
                "sync-back exceeds file cap ({MAX_STAGE_FILES} files)"
            )));
        }
        total_bytes = total_bytes.saturating_add(size);
        if total_bytes > MAX_STAGE_BYTES {
            return Err(SandboxError::StagingError(format!(
                "sync-back exceeds byte cap ({MAX_STAGE_BYTES} bytes)"
            )));
        }

        let (file_name, parent_parts) = parts
            .split_last()
            .ok_or_else(|| SandboxError::StagingError(format!("empty tar path '{full_rel}'")))?;
        let parent = ensure_dir_components_no_symlinks(&workdir_canon, parent_parts)?;
        verify_canonical_sync_target(&workdir_canon, &parent)?;
        let dest = parent.join(file_name);
        if let Ok(meta) = fs::symlink_metadata(&dest) {
            if meta.file_type().is_symlink() {
                return Err(SandboxError::StagingError(format!(
                    "refusing to overwrite symlink '{}'",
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

        let tar = pack_workdir_to_tar(root).unwrap();
        let dst = TempDir::new().unwrap();
        unpack_safe_tar_to_workdir(&tar, dst.path()).unwrap();

        assert_eq!(
            fs::read_to_string(dst.path().join("sub/ok.txt")).unwrap(),
            "hello world"
        );
        for excluded in [
            ".GIT",
            "target",
            ".ENV",
            "soul.md",
            "VALUES.MD",
            "server.PEM",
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
            "COM1",
            "com9.txt",
            "LPT1.log",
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
}
