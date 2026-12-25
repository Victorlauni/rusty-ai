use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use tempfile::TempDir;

fn rusty_ai() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rusty-ai"))
}

fn git_in(repo: &Path, args: &[&str]) -> Output {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .expect("failed to execute git");
    assert!(
        out.status.success(),
        "git {:?} failed: stdout={} stderr={}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn init_temp_repo(branch: &str) -> TempDir {
    let temp = TempDir::new().unwrap();
    git_in(temp.path(), &["init", "-b", branch]);
    git_in(temp.path(), &["config", "user.name", "Test User"]);
    git_in(temp.path(), &["config", "user.email", "test@example.invalid"]);
    temp
}

#[test]
fn hook_pre_commit_blocks_main_and_honors_overrides() {
    let repo = init_temp_repo("main");
    fs::write(repo.path().join("README.md"), "hello\n").unwrap();
    git_in(repo.path(), &["add", "README.md"]);

    let blocked = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(repo.path())
        .env_remove("RUSTY_AI_HUMAN_MAIN_OVERRIDE")
        .env_remove("SUIAI_HUMAN_MAIN_OVERRIDE")
        .output()
        .unwrap();
    assert!(!blocked.status.success());
    assert!(String::from_utf8_lossy(&blocked.stderr).contains("Direct commits to 'main'"));

    let override_rusty = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(repo.path())
        .env("RUSTY_AI_HUMAN_MAIN_OVERRIDE", "1")
        .env_remove("SUIAI_HUMAN_MAIN_OVERRIDE")
        .output()
        .unwrap();
    assert!(override_rusty.status.success());

    let override_suiai = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(repo.path())
        .env_remove("RUSTY_AI_HUMAN_MAIN_OVERRIDE")
        .env("SUIAI_HUMAN_MAIN_OVERRIDE", "1")
        .output()
        .unwrap();
    assert!(override_suiai.status.success());
}

#[test]
fn hook_pre_commit_blocks_env_keys_and_secrets_and_allows_clean_or_opted_out() {
    let repo = init_temp_repo("feat/test");

    // 1. Clean commit passes
    fs::write(repo.path().join("clean.txt"), "safe line\n").unwrap();
    fs::write(repo.path().join(".env.example"), "TOKEN=\n").unwrap();
    git_in(repo.path(), &["add", "clean.txt", ".env.example"]);
    let ok = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(repo.path())
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "expected clean commit to pass: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    // 2. .env blocked
    fs::write(repo.path().join(".env"), "FOO=bar\n").unwrap();
    git_in(repo.path(), &["add", "-f", ".env"]);
    let env_blocked = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(repo.path())
        .output()
        .unwrap();
    assert!(!env_blocked.status.success());
    assert!(String::from_utf8_lossy(&env_blocked.stderr).contains(".env"));
    git_in(repo.path(), &["reset", "HEAD", "--", ".env"]);

    // 3. .pem blocked
    fs::write(repo.path().join("cert.pem"), "dummy\n").unwrap();
    git_in(repo.path(), &["add", "cert.pem"]);
    let pem_blocked = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(repo.path())
        .output()
        .unwrap();
    assert!(!pem_blocked.status.success());
    assert!(String::from_utf8_lossy(&pem_blocked.stderr).contains("cert.pem"));
    git_in(repo.path(), &["reset", "HEAD", "--", "cert.pem"]);

    // 4. Staged secret blocked (constructed dynamically so source stays clean)
    let fake_tok = ["ghp", "_", "0123456789abcdefghijklmnopqrstuvwxyz"].concat();
    fs::write(repo.path().join("secret.txt"), format!("token={fake_tok}\n")).unwrap();
    git_in(repo.path(), &["add", "secret.txt"]);
    let secret_blocked = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(repo.path())
        .output()
        .unwrap();
    assert!(!secret_blocked.status.success());
    let stderr = String::from_utf8_lossy(&secret_blocked.stderr);
    assert!(stderr.contains("Potential secret detected"));
    assert!(!stderr.contains(&fake_tok), "raw secret leaked in hook output!");

    // 5. Opt-out comments allow test fixtures
    fs::write(
        repo.path().join("secret.txt"),
        format!(
            "a={fake_tok} # rusty-ai:allow-secret-example\nb={fake_tok} # suiai:allow-secret-example\n"
        ),
    )
    .unwrap();
    git_in(repo.path(), &["add", "secret.txt"]);
    let opted_out = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(repo.path())
        .output()
        .unwrap();
    assert!(
        opted_out.status.success(),
        "opt-out should pass: {}",
        String::from_utf8_lossy(&opted_out.stderr)
    );
}

#[test]
fn items_cli_full_lifecycle_against_temp_db() {
    let temp = TempDir::new().unwrap();
    let db = temp.path().join("state.db");

    let add_out = rusty_ai()
        .args([
            "items",
            "--db",
            db.to_str().unwrap(),
            "--json",
            "add",
            "--title",
            "Verify Slice 1",
            "--done-means",
            "CLI works",
        ])
        .output()
        .unwrap();
    assert!(add_out.status.success(), "{}", String::from_utf8_lossy(&add_out.stderr));
    let added: Value = serde_json::from_slice(&add_out.stdout).unwrap();
    let id = added["id"].as_i64().unwrap().to_string();
    assert_eq!(added["version"], 1);

    // Ask question via set -> needs_you
    let set_out = rusty_ai()
        .args([
            "items",
            "--db",
            db.to_str().unwrap(),
            "--json",
            "set",
            &id,
            "--expected-version",
            "1",
            "--status",
            "needs_you",
            "--ask",
            "Ship now?",
            "--option",
            "Yes",
            "--option",
            "Wait",
            "--recommended",
            "0",
        ])
        .output()
        .unwrap();
    assert!(set_out.status.success(), "{}", String::from_utf8_lossy(&set_out.stderr));
    let needs_you: Value = serde_json::from_slice(&set_out.stdout).unwrap();
    assert_eq!(needs_you["status"], "needs_you");
    assert_eq!(needs_you["version"], 2);

    // Answer clears question and moves to working
    let ans_out = rusty_ai()
        .args([
            "items",
            "--db",
            db.to_str().unwrap(),
            "--json",
            "answer",
            &id,
            "--expected-version",
            "2",
            "--text",
            "Yes, ship it",
        ])
        .output()
        .unwrap();
    assert!(ans_out.status.success(), "{}", String::from_utf8_lossy(&ans_out.stderr));
    let answered: Value = serde_json::from_slice(&ans_out.stdout).unwrap();
    assert_eq!(answered["status"], "working");
    assert_eq!(answered["version"], 3);
    assert!(answered["question"].is_null());

    // Link active target
    let link_out = rusty_ai()
        .args([
            "items",
            "--db",
            db.to_str().unwrap(),
            "--json",
            "link",
            &id,
            "--kind",
            "branch",
            "--target",
            "feat/m1-rust-control-plane",
        ])
        .output()
        .unwrap();
    assert!(link_out.status.success(), "{}", String::from_utf8_lossy(&link_out.stderr));

    // Unforced done must fail due to active link
    let blocked_done = rusty_ai()
        .args(["items", "--db", db.to_str().unwrap(), "done", &id])
        .output()
        .unwrap();
    assert!(!blocked_done.status.success());
    assert!(String::from_utf8_lossy(&blocked_done.stderr).contains("active link"));

    // Forced done with reason succeeds
    let forced_done = rusty_ai()
        .args([
            "items",
            "--db",
            db.to_str().unwrap(),
            "--json",
            "done",
            &id,
            "--expected-version",
            "4",
            "--force",
            "--reason",
            "verified manually",
        ])
        .output()
        .unwrap();
    assert!(forced_done.status.success(), "{}", String::from_utf8_lossy(&forced_done.stderr));
    let done_val: Value = serde_json::from_slice(&forced_done.stdout).unwrap();
    assert_eq!(done_val["status"], "done");
    assert_eq!(done_val["version"], 5);

    // Show verifies events and links
    let show_out = rusty_ai()
        .args(["items", "--db", db.to_str().unwrap(), "--json", "show", &id])
        .output()
        .unwrap();
    assert!(show_out.status.success());
    let detail: Value = serde_json::from_slice(&show_out.stdout).unwrap();
    assert_eq!(detail["events"].as_array().unwrap().len(), 5);
    assert_eq!(detail["links"].as_array().unwrap().len(), 1);
}

#[test]
fn doctor_skip_hash_does_not_create_state_db() {
    let temp = TempDir::new().unwrap();
    let agent = temp.path().join("agent");
    fs::create_dir_all(&agent).unwrap();
    let manifest_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../agent-release.yaml");
    fs::copy(manifest_src, agent.join("agent-release.yaml")).unwrap();

    let out = rusty_ai()
        .args(["doctor", "--skip-hash", "--json", "--root"])
        .arg(temp.path())
        .output()
        .unwrap();
    // Will exit non-zero because temp workspace lacks repos/weights,
    // but must still emit valid JSON and NEVER create state.db or data/.
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stdout.contains(r"\\?\"),
        "doctor output leaked verbatim prefix: {stdout}"
    );
    let report: Value = serde_json::from_str(&stdout).unwrap();
    assert!(report["checks"].is_array());
    assert!(!agent.join("data").exists());
    assert!(!agent.join("data").join("state.db").exists());
}

#[test]
fn trace_cli_list_show_tag_and_deduped_export() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("state.db");
    let edited_file = temp.path().join("edited.txt");
    fs::write(&edited_file, "Improved answer via file.").unwrap();

    {
        let mut db = rusty_ai_db::StateDb::open(&db_path).unwrap();
        db.insert_trace(rusty_ai_db::InsertTraceRequest {
            created_at_ms: Some(1000),
            session_id: Some("sess-uuid-1".to_owned()),
            source: "proxy".to_owned(),
            model: Some("Qwen3.5-9B-Q5_K_M".to_owned()),
            endpoint: Some("/v1/chat/completions".to_owned()),
            request_json: Some(
                r#"{"messages":[{"role":"user","content":"Hello?"}]}"#.to_owned(),
            ),
            response_text: Some("Original answer.".to_owned()),
            tool_calls_json: None,
            prompt_tokens: Some(5),
            completion_tokens: Some(3),
            ttft_ms: Some(25),
            total_ms: Some(80),
            free_vram_mib: Some(9500),
            truncated: false,
            status: "ok".to_owned(),
            error_text: None,
        })
        .unwrap();
    }

    let list_out = rusty_ai()
        .args(["trace", "--db", db_path.to_str().unwrap(), "--json", "list"])
        .output()
        .unwrap();
    assert!(list_out.status.success(), "{}", String::from_utf8_lossy(&list_out.stderr));
    let listed: Value = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(listed.as_array().unwrap().len(), 1);
    let trace_id = listed[0]["trace"]["id"].as_i64().unwrap().to_string();

    // Tag by session UUID using --edited-response-file
    let tag_out = rusty_ai()
        .args([
            "trace",
            "--db",
            db_path.to_str().unwrap(),
            "--json",
            "tag",
            "sess-uuid-1",
            "edited",
            "--edited-response-file",
            edited_file.to_str().unwrap(),
            "--note",
            "cli test",
        ])
        .output()
        .unwrap();
    assert!(tag_out.status.success(), "{}", String::from_utf8_lossy(&tag_out.stderr));

    // Show by numeric ID verifies tag
    let show_out = rusty_ai()
        .args(["trace", "--db", db_path.to_str().unwrap(), "--json", "show", &trace_id])
        .output()
        .unwrap();
    assert!(show_out.status.success());
    let detail: Value = serde_json::from_slice(&show_out.stdout).unwrap();
    assert_eq!(detail["tags"][0]["edited_response"], "Improved answer via file.");

    // Export DPO twice to verify dedup
    let dpo_out = temp.path().join("dpo.jsonl");
    let exp1 = rusty_ai()
        .args([
            "trace",
            "--db",
            db_path.to_str().unwrap(),
            "--json",
            "export",
            "--out",
            dpo_out.to_str().unwrap(),
            "--tag",
            "edited",
            "--format",
            "dpo",
        ])
        .output()
        .unwrap();
    assert!(exp1.status.success(), "{}", String::from_utf8_lossy(&exp1.stderr));
    let s1: Value = serde_json::from_slice(&exp1.stdout).unwrap();
    assert_eq!(s1["exported"], 1);

    let exp2 = rusty_ai()
        .args([
            "trace",
            "--db",
            db_path.to_str().unwrap(),
            "--json",
            "export",
            "--out",
            dpo_out.to_str().unwrap(),
            "--tag",
            "edited",
            "--format",
            "dpo",
        ])
        .output()
        .unwrap();
    assert!(exp2.status.success());
    let s2: Value = serde_json::from_slice(&exp2.stdout).unwrap();
    assert_eq!(s2["exported"], 0);
    assert_eq!(s2["skipped_duplicate"], 1);
}
