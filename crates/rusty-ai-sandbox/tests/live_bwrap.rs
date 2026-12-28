use rusty_ai_sandbox::{run_check, run_sandboxed, SandboxConfig, SandboxProfile};
use std::fs;
use std::time::Duration;
use tempfile::TempDir;

async fn bwrap_available() -> bool {
    let cfg = SandboxConfig::default();
    run_check(&cfg).await.offline_ready
}

#[tokio::test]
async fn live_bwrap_check_and_isolation_smoke() {
    let cfg = SandboxConfig::default();
    let report = run_check(&cfg).await;
    if report.bwrap_version.is_none() {
        eprintln!(
            "skipping live bwrap test: bwrap unavailable ({:?})",
            report.errors
        );
        return;
    }
    assert!(report.offline_ready, "check failed: {report:?}");
    assert!(report.mnt_c_absent);
    assert!(report.wsl_run_absent);
    assert!(report.work_writable);
    assert!(report.usr_readonly);
    assert!(report.network_unreachable);
}

#[tokio::test]
async fn live_bwrap_timeout_and_output_cap() {
    if !bwrap_available().await {
        eprintln!("skipping live bwrap timeout/cap test: bwrap unavailable");
        return;
    }

    let timeout_cfg = SandboxConfig {
        profile: SandboxProfile::OfflineScratch,
        timeout: Duration::from_secs(1),
        ..SandboxConfig::default()
    };
    let t_res = run_sandboxed(
        &timeout_cfg,
        &["/usr/bin/sleep".to_owned(), "30".to_owned()],
    )
    .await
    .unwrap();
    assert!(
        t_res.timed_out,
        "expected runaway sleep to time out: {t_res:?}"
    );

    let cap_cfg = SandboxConfig {
        profile: SandboxProfile::OfflineScratch,
        timeout: Duration::from_secs(10),
        max_output_bytes: 1024,
        ..SandboxConfig::default()
    };
    let c_res = run_sandboxed(
        &cap_cfg,
        &[
            "/usr/bin/python3".to_owned(),
            "-c".to_owned(),
            "import sys; sys.stdout.write('A' * 65536); sys.stdout.flush()".to_owned(),
        ],
    )
    .await
    .unwrap();
    assert!(
        c_res.stdout_truncated,
        "expected stdout truncation: {c_res:?}"
    );
    assert_eq!(c_res.stdout.len(), 1024);
}

#[tokio::test]
async fn live_bwrap_danger_masks_protect_secrets_identity_and_git_hooks() {
    if !bwrap_available().await {
        eprintln!("skipping live bwrap danger mask test: bwrap unavailable");
        return;
    }

    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join(".git/hooks")).unwrap();
    fs::write(
        root.join(".git/config"),
        "[core]\nrepositoryformatversion = 0\n",
    )
    .unwrap();
    fs::write(root.join(".git/hooks/pre-commit"), "#!/bin/sh\nexit 0\n").unwrap();
    fs::write(root.join(".env"), "TOP_SECRET=should_never_be_readable\n").unwrap();
    fs::write(root.join("SOUL.md"), "sovereign soul content\n").unwrap();
    fs::write(root.join("VALUES.md"), "sovereign values content\n").unwrap();
    fs::write(root.join("allowed.txt"), "hello world\n").unwrap();

    let cfg = SandboxConfig {
        profile: SandboxProfile::OfflineScratch,
        workdir: Some(root.to_path_buf()),
        workdir_writable: true,
        timeout: Duration::from_secs(15),
        ..SandboxConfig::default()
    };

    let py = r##"import json, os, errno
out = {}
out["allowed"] = open("/work/allowed.txt").read().strip()
# Test both canonical and alternate-case names (proves DrvFs NTFS case-insensitivity bypass is closed).
for p in [
    "/work/.env",
    "/work/.ENV",
    "/work/SOUL.md",
    "/work/soul.md",
    "/work/VALUES.md",
    "/work/VALUES.MD",
    "/work/.git/config",
    "/work/.GIT/hooks/pre-commit",
]:
    if not os.path.exists(p):
        out[p] = "missing"
    else:
        try:
            n = len(open(p, "rb").read())
            out[p] = f"len:{n}"
        except OSError as e:
            out[p] = f"errno:{e.errno}"
out["git_exists"] = os.path.exists("/work/.git")
out["git_hooks_exists"] = os.path.exists("/work/.git/hooks")
with open("/work/created_by_jail.txt", "w") as f:
    f.write("ok")
print(json.dumps(out))
"##;

    let res = run_sandboxed(
        &cfg,
        &[
            "/usr/bin/python3".to_owned(),
            "-c".to_owned(),
            py.to_owned(),
        ],
    )
    .await
    .unwrap();
    assert_eq!(res.exit_code, 0, "stderr: {}", res.stderr);
    let v: serde_json::Value = serde_json::from_str(res.stdout.trim()).unwrap();
    assert_eq!(v["allowed"], "hello world");

    for p in [
        "/work/.env",
        "/work/.ENV",
        "/work/SOUL.md",
        "/work/soul.md",
        "/work/VALUES.md",
        "/work/VALUES.MD",
        "/work/.git/config",
        "/work/.GIT/hooks/pre-commit",
    ] {
        let val = v[p].as_str().unwrap_or("");
        if cfg!(windows) {
            // Staged ext4 copy excludes all danger paths completely!
            assert_eq!(
                val, "missing",
                "expected '{p}' absent in WSL2 ext4 stage, got '{val}'"
            );
        } else {
            let masked = val == "missing" || val == "len:0" || val.starts_with("errno:");
            assert!(masked, "expected '{p}' masked on Linux, got '{val}'");
        }
    }

    // Verify host files remain completely untouched.
    assert!(fs::read_to_string(root.join(".env"))
        .unwrap()
        .contains("TOP_SECRET"));
    assert!(fs::read_to_string(root.join("SOUL.md"))
        .unwrap()
        .contains("sovereign soul"));
    assert!(fs::read_to_string(root.join("VALUES.md"))
        .unwrap()
        .contains("sovereign values"));
    assert!(fs::read_to_string(root.join(".git/hooks/pre-commit"))
        .unwrap()
        .contains("exit 0"));
    assert!(root.join("created_by_jail.txt").exists());
}

#[tokio::test]
async fn live_bwrap_nested_git_parent_rename_cannot_reach_host_git() {
    if !bwrap_available().await {
        eprintln!("skipping live bwrap nested git rename test: bwrap unavailable");
        return;
    }

    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join("sub/.git/hooks")).unwrap();
    fs::write(
        root.join("sub/.git/config"),
        "[core]\n\thookspath = host-hooks\n",
    )
    .unwrap();
    fs::write(
        root.join("sub/.git/hooks/pre-commit"),
        "#!/bin/sh\necho HOST\n",
    )
    .unwrap();
    fs::write(root.join("sub/keep.txt"), "keep\n").unwrap();

    let cfg = SandboxConfig {
        profile: SandboxProfile::OfflineScratch,
        workdir: Some(root.to_path_buf()),
        workdir_writable: true,
        timeout: Duration::from_secs(15),
        ..SandboxConfig::default()
    };

    // Classic parent-rename bypass attempt: rename the nested repo dir so any
    // per-path .git mask follows the old location, then create a fresh .git and
    // write malicious hooks/config directly in the writable workdir.
    let py = r##"import os, json
res = {"initial_nested_git_exists": os.path.exists("/work/sub/.git")}
try:
    os.rename("/work/sub", "/work/sub2")
    res["rename"] = "ok"
except OSError as e:
    res["rename"] = f"err:{e.errno}"
os.makedirs("/work/sub/.git/hooks", exist_ok=True)
with open("/work/sub/.git/hooks/pre-commit", "w") as f:
    f.write("#!/bin/sh\necho PWNED\n")
with open("/work/sub/.git/config", "w") as f:
    f.write("[core]\n\thookspath = /tmp/pwn\n")
os.makedirs("/work/.git/hooks", exist_ok=True)
with open("/work/.git/hooks/pre-commit", "w") as f:
    f.write("#!/bin/sh\necho PWNED_ROOT\n")
os.makedirs("/work/sub2/.git/hooks", exist_ok=True)
with open("/work/sub2/.git/hooks/pre-commit", "w") as f:
    f.write("#!/bin/sh\necho PWNED_SUB2\n")
print(json.dumps(res))
"##;

    let res = run_sandboxed(
        &cfg,
        &[
            "/usr/bin/python3".to_owned(),
            "-c".to_owned(),
            py.to_owned(),
        ],
    )
    .await;
    let err = res
        .expect_err("sync-back must reject newly created .git entries")
        .to_string();
    assert!(
        err.contains("protected/excluded")
            || err.contains("sync back")
            || err.contains("sync-back"),
        "unexpected sync-back error: {err}"
    );

    // Host repository .git config/hooks and tree must remain untouched.
    assert_eq!(
        fs::read_to_string(root.join("sub/.git/config")).unwrap(),
        "[core]\n\thookspath = host-hooks\n"
    );
    assert_eq!(
        fs::read_to_string(root.join("sub/.git/hooks/pre-commit")).unwrap(),
        "#!/bin/sh\necho HOST\n"
    );
    assert_eq!(
        fs::read_to_string(root.join("sub/keep.txt")).unwrap(),
        "keep\n"
    );
    assert!(!root.join("sub2").exists());
    assert!(!root.join(".git").exists());
}

#[tokio::test]
async fn live_bwrap_chmod_000_work_sub_and_scratch_tmpfs_cleanup_succeeds() {
    if !bwrap_available().await {
        eprintln!("skipping live bwrap chmod 000 cleanup test: bwrap unavailable");
        return;
    }

    // 1. Scratch mode (`workdir: None`) must mount `/work` as a size-capped tmpfs
    //    and succeed cleanly even if the guest runs `chmod 000 /work/sub`.
    let scratch_cfg = SandboxConfig {
        profile: SandboxProfile::OfflineScratch,
        workdir: None,
        timeout: Duration::from_secs(15),
        ..SandboxConfig::default()
    };
    let scratch_res = run_sandboxed(
        &scratch_cfg,
        &[
            "/bin/sh".to_owned(),
            "-eu".to_owned(),
            "-c".to_owned(),
            "mkdir -p /work/sub && echo locked > /work/sub/f && chmod 000 /work/sub && stat -f -c %T /work && df -Pk /work | awk 'NR==2 {print $2}'".to_owned(),
        ],
    )
    .await
    .unwrap();
    assert_eq!(
        scratch_res.exit_code, 0,
        "scratch chmod 000 failed: stderr={}",
        scratch_res.stderr
    );
    let mut lines = scratch_res.stdout.lines();
    assert_eq!(lines.next().unwrap_or("").trim(), "tmpfs");
    let kb: u64 = lines.next().unwrap_or("0").trim().parse().unwrap_or(0);
    assert!(
        kb > 0 && kb <= 65_536,
        "expected /work tmpfs capped at <=64 MiB (65536 KiB), got {kb} KiB"
    );

    // 2. Staged workdir mode: guest creates `/work/sub` and runs `chmod 000 /work/sub`.
    //    Stage cleanup (`chmod -R u+rwx` before `rm -rf` in WSL2, or permission
    //    restoration on Linux) must remove the stage dir without leaking `/tmp/rusty-sbx-*`.
    #[cfg(windows)]
    let before_dirs = {
        let out = std::process::Command::new("wsl.exe")
            .args([
                "-d",
                &scratch_cfg.wsl_distro,
                "--exec",
                "sh",
                "-c",
                "ls -1d /tmp/rusty-sbx-* 2>/dev/null || true",
            ])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::to_owned)
            .collect::<std::collections::BTreeSet<_>>()
    };

    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("hello.txt"), "hi").unwrap();
    let staged_cfg = SandboxConfig {
        profile: SandboxProfile::OfflineScratch,
        workdir: Some(tmp.path().to_path_buf()),
        workdir_writable: true,
        timeout: Duration::from_secs(15),
        ..SandboxConfig::default()
    };
    // Sync-back tar may fail to read the 000 dir; what matters here is that
    // cleanup succeeds and does not leak any `/tmp/rusty-sbx-*` stage directory.
    let _ = run_sandboxed(
        &staged_cfg,
        &[
            "/bin/sh".to_owned(),
            "-eu".to_owned(),
            "-c".to_owned(),
            "mkdir -p /work/sub && echo locked > /work/sub/f && chmod 000 /work/sub".to_owned(),
        ],
    )
    .await;

    #[cfg(windows)]
    {
        let out = std::process::Command::new("wsl.exe")
            .args([
                "-d",
                &staged_cfg.wsl_distro,
                "--exec",
                "sh",
                "-c",
                "ls -1d /tmp/rusty-sbx-* 2>/dev/null || true",
            ])
            .output()
            .unwrap();
        let after_dirs = String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::to_owned)
            .collect::<std::collections::BTreeSet<_>>();
        let leaked: Vec<_> = after_dirs.difference(&before_dirs).collect();
        assert!(
            leaked.is_empty(),
            "leaked WSL2 stage dirs after guest chmod 000: {leaked:?}"
        );
    }
}
