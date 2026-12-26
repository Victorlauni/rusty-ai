use crate::policy::{is_danger_filename, is_staging_excluded_dir, SandboxError};
use std::fs;
use std::path::Path;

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
        if seg.is_empty() || seg == "." || seg == ".." || seg.contains(':') {
            return Err(SandboxError::StagingError(format!(
                "unsafe tar path component '{seg}' in '{raw}'"
            )));
        }
        if is_danger_filename(seg) || is_staging_excluded_dir(seg) {
            return Err(SandboxError::StagingError(format!(
                "refusing to sync back protected/excluded entry '{seg}' in '{raw}'"
            )));
        }
        parts.push(seg.to_owned());
    }
    Ok(Some(parts))
}

/// Validates and unpacks a tar stream produced from the WSL2 ext4 scratch workdir
/// back into the Windows host `workdir`. Strictly rejects symlinks, special files,
/// path traversal, and any case-insensitive danger/excluded filenames.
pub fn unpack_safe_tar_to_workdir(tar_bytes: &[u8], workdir: &Path) -> Result<(), SandboxError> {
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

        let mut dest = workdir.to_path_buf();
        for p in &parts {
            dest.push(p);
        }

        if typeflag == b'5' {
            if let Ok(meta) = fs::symlink_metadata(&dest) {
                if meta.file_type().is_symlink() {
                    return Err(SandboxError::StagingError(format!(
                        "refusing to traverse symlink '{}'",
                        dest.display()
                    )));
                }
            }
            fs::create_dir_all(&dest)?;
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

        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Ok(meta) = fs::symlink_metadata(&dest) {
            if meta.file_type().is_symlink() {
                return Err(SandboxError::StagingError(format!(
                    "refusing to overwrite symlink '{}'",
                    dest.display()
                )));
            }
        }
        fs::write(&dest, payload)?;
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
}
