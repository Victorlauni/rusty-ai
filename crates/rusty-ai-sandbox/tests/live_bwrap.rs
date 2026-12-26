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
