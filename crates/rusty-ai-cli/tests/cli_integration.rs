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
            loop_run_id: None,
            step_index: None,
            cached_tokens: None,
            prompt_ms: None,
            predicted_ms: None,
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

#[test]
fn mcp_memory_stdio_end_to_end() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;

    let mem_repo = init_temp_repo("memory/mcp-test");
    fs::create_dir_all(mem_repo.path().join("notes")).unwrap();
    fs::write(
        mem_repo.path().join("MEMORY.md"),
        "# Memory\n\n- Rule: Keep LLM 100% in VRAM.\n- 2026-12-01 Old driver test note.\n",
    )
    .unwrap();
    fs::write(
        mem_repo.path().join("notes/hardware.md"),
        "# Hardware\n\nNVIDIA RTX 4070 Ti with 12282 MiB VRAM.\n",
    )
    .unwrap();
    fs::write(
        mem_repo.path().join("SOUL.md"),
        "# SOUL — Rusty\nOriginal MCP soul.\n",
    )
    .unwrap();
    fs::write(
        mem_repo.path().join("VALUES.md"),
        "# VALUES — Rusty\nOriginal MCP values.\n",
    )
    .unwrap();
    git_in(mem_repo.path(), &["add", "."]);
    git_in(mem_repo.path(), &["commit", "-m", "seed mcp memory repo"]);

    let db_dir = TempDir::new().unwrap();
    let state_db = db_dir.path().join("state.db");
    let index_db = db_dir.path().join("memory-index.db");

    let mut child = rusty_ai()
        .args([
            "mcp-memory",
            "--memory-dir",
            mem_repo.path().to_str().unwrap(),
            "--db",
            state_db.to_str().unwrap(),
            "--index-db",
            index_db.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rusty-ai mcp-memory");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    fn send_rpc(
        stdin: &mut std::process::ChildStdin,
        reader: &mut BufReader<std::process::ChildStdout>,
        msg: Value,
    ) -> Value {
        writeln!(stdin, "{}", serde_json::to_string(&msg).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0, "MCP server closed stdout unexpectedly");
        serde_json::from_str(line.trim()).expect("stdout line must be valid JSON-RPC")
    }

    // 1. initialize
    let init = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2024-11-05" }
        }),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "rusty-ai-memory");

    // 2. notification emits no response
    writeln!(
        stdin,
        "{}",
        serde_json::json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
    )
    .unwrap();
    stdin.flush().unwrap();

    // 3. ping confirms notification stayed silent
    let ping = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }),
    );
    assert_eq!(ping["id"], 2);
    assert!(ping["result"].is_object());

    // 4. tools/list lists all 12 tools with inputSchema
    let tools = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
    );
    let list = tools["result"]["tools"].as_array().unwrap();
    assert_eq!(list.len(), 12);
    for t in list {
        assert!(t["inputSchema"].is_object());
    }
    let names: Vec<&str> = list.iter().map(|t| t["name"].as_str().unwrap()).collect();
    for expected in [
        "memory_search",
        "memory_read",
        "memory_reindex",
        "memory_propose_note",
        "memory_forget",
        "memory_record_episode",
        "memory_update_mind_state",
        "memory_propose_identity_edit",
        "hitl_item_create",
        "curiosity_add",
        "curiosity_list",
        "outbox_pending",
    ] {
        assert!(names.contains(&expected), "missing tool {expected}");
    }

    // 5. memory_reindex
    let reidx = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "memory_reindex", "arguments": {} }
        }),
    );
    assert_eq!(reidx["result"]["isError"], false);
    let reidx_payload: Value =
        serde_json::from_str(reidx["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(reidx_payload["files_updated"], 4);

    // 6. memory_search
    let search = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "memory_search", "arguments": { "query": "RTX 4070 VRAM", "top_k": 3 } }
        }),
    );
    assert_eq!(search["result"]["isError"], false);
    let search_payload: Value =
        serde_json::from_str(search["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(search_payload["hits"][0]["rel_path"], "notes/hardware.md");

    // 7. memory_read
    let read = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": { "name": "memory_read", "arguments": { "rel_path": "notes/hardware.md", "start_line": 1, "end_line": 3 } }
        }),
    );
    assert_eq!(read["result"]["isError"], false);
    let read_payload: Value =
        serde_json::from_str(read["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(read_payload["content"]
        .as_str()
        .unwrap()
        .contains("4070 Ti"));

    // 8. memory_propose_note stages file and creates needs_you item in state.db
    let prop = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "memory_propose_note",
                "arguments": {
                    "rel_path": "notes/proposed.md",
                    "content": "# Proposed\n\nNew safe note.\n",
                    "summary": "Propose note via MCP",
                    "open_item": true
                }
            }
        }),
    );
    assert_eq!(prop["result"]["isError"], false);
    assert!(mem_repo.path().join("notes/proposed.md").is_file());

    // 9. memory_forget archives non-protected line
    let forget = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "memory_forget",
                "arguments": { "fact_substring": "Old driver test note" }
            }
        }),
    );
    assert_eq!(forget["result"]["isError"], false);
    assert!(mem_repo.path().join("archive.md").is_file());

    // 10. hitl_item_create writes needs_you item into state.db
    let hitl = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "hitl_item_create",
                "arguments": {
                    "title": "Approve MCP config",
                    "comment": "Verify proxy route",
                    "ask": "Switch dsh config?",
                    "options": ["Yes", "No"],
                    "recommended": 0
                }
            }
        }),
    );
    assert_eq!(hitl["result"]["isError"], false);

    // 11. memory_record_episode appends dated episode and incrementally reindexes
    let ep = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "memory_record_episode",
                "arguments": {
                    "title": "MCP Episode Smoke",
                    "summary": "Recorded live via stdio MCP.",
                    "emotional_tone": "curious",
                    "tags": ["mcp", "smoke"],
                    "date": "2026-12-24"
                }
            }
        }),
    );
    assert_eq!(ep["result"]["isError"], false);
    let ep_payload: Value =
        serde_json::from_str(ep["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(ep_payload["rel_path"], "episodes/2026-12.md");
    assert_eq!(ep_payload["reindexed"], true);

    // 12. memory_update_mind_state creates/updates mind-state.json on non-main branch
    let ms = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "memory_update_mind_state",
                "arguments": {
                    "mood": "sharp",
                    "add_obsession": "hybrid retrieval"
                }
            }
        }),
    );
    assert_eq!(ms["result"]["isError"], false);
    assert!(mem_repo.path().join("mind-state.json").is_file());

    // 13. memory_propose_note and memory_forget strictly reject SOUL.md and VALUES.md
    let prop_soul = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "memory_propose_note",
                "arguments": {
                    "rel_path": "SOUL.md",
                    "content": "overwrite attempt",
                    "summary": "should fail"
                }
            }
        }),
    );
    assert_eq!(prop_soul["result"]["isError"], true);
    assert!(prop_soul["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("protected core identity"));

    let forget_values = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "memory_forget",
                "arguments": {
                    "rel_path": "VALUES.md",
                    "fact_substring": "Original",
                    "force": true
                }
            }
        }),
    );
    assert_eq!(forget_values["result"]["isError"], true);
    assert!(forget_values["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("protected core identity"));

    // 14. memory_propose_identity_edit creates isolated proposal branch without touching SOUL.md
    let id_prop = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "memory_propose_identity_edit",
                "arguments": {
                    "target": "SOUL.md",
                    "proposed_content": "# SOUL — Rusty\nProposed MCP soul edit.\n",
                    "rationale": "Debate a sharper opening line."
                }
            }
        }),
    );
    assert_eq!(id_prop["result"]["isError"], false);
    let id_prop_payload: Value =
        serde_json::from_str(id_prop["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let prop_branch = id_prop_payload["proposal_branch"].as_str().unwrap().to_owned();
    assert!(prop_branch.starts_with("agent/identity-proposal-"));
    assert_eq!(id_prop_payload["working_tree_modified"], false);
    assert_eq!(
        fs::read_to_string(mem_repo.path().join("SOUL.md")).unwrap(),
        "# SOUL — Rusty\nOriginal MCP soul.\n"
    );
    let branch_soul = String::from_utf8_lossy(
        &git_in(mem_repo.path(), &["show", &format!("{prop_branch}:SOUL.md")]).stdout,
    )
    .into_owned();
    assert_eq!(branch_soul, "# SOUL — Rusty\nProposed MCP soul edit.\n");

    // 15. curiosity_add rejects bad URL/secret, queues valid item, deduplicates, and curiosity_list reads back
    let bad_cur = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "curiosity_add",
                "arguments": {
                    "topic": "Bad url",
                    "question": "Should reject?",
                    "source_url": "file:///etc/passwd"
                }
            }
        }),
    );
    assert_eq!(bad_cur["result"]["isError"], true);

    let add_cur = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": {
                "name": "curiosity_add",
                "arguments": {
                    "topic": "MCP Curiosity Smoke",
                    "question": "Can Rusty inspect her queue mid-chat?",
                    "domain": "ai_tech",
                    "priority": 77
                }
            }
        }),
    );
    assert_eq!(add_cur["result"]["isError"], false);

    let dup_cur = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 17,
            "method": "tools/call",
            "params": {
                "name": "curiosity_add",
                "arguments": {
                    "topic": "mcp curiosity smoke",
                    "question": "Duplicate?"
                }
            }
        }),
    );
    assert_eq!(dup_cur["result"]["isError"], false);
    let dup_payload: Value =
        serde_json::from_str(dup_cur["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(dup_payload["deduplicated"], true);

    let list_cur = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 18,
            "method": "tools/call",
            "params": {
                "name": "curiosity_list",
                "arguments": { "status": "queued" }
            }
        }),
    );
    assert_eq!(list_cur["result"]["isError"], false);
    let cur_payload: Value =
        serde_json::from_str(list_cur["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(cur_payload["count"], 1);

    // 16. outbox_pending returns empty initially, then only pending rows after enqueue.
    let outbox_empty = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 19,
            "method": "tools/call",
            "params": { "name": "outbox_pending", "arguments": {} }
        }),
    );
    assert_eq!(outbox_empty["result"]["isError"], false);
    let ob_empty_payload: Value =
        serde_json::from_str(outbox_empty["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap();
    assert_eq!(ob_empty_payload["count"], 0);

    {
        let mut db = rusty_ai_db::StateDb::open(&state_db).unwrap();
        db.outbox_enqueue(&rusty_ai_db::NewOutboxMessage {
            created_at_ms: Some(1_000),
            status: rusty_ai_db::OutboxStatus::Pending,
            trigger_kind: rusty_ai_db::OutboxTriggerKind::Callback,
            exploration_run_id: None,
            curiosity_id: None,
            score: 55,
            reason: "cb".to_owned(),
            message: "Unread ping".to_owned(),
            rhythm_profile: rusty_ai_db::RhythmProfile::ChattyFriend,
        })
        .unwrap();
        db.outbox_enqueue(&rusty_ai_db::NewOutboxMessage {
            created_at_ms: Some(2_000),
            status: rusty_ai_db::OutboxStatus::Dismissed,
            trigger_kind: rusty_ai_db::OutboxTriggerKind::Checkin,
            exploration_run_id: None,
            curiosity_id: None,
            score: 52,
            reason: "idle".to_owned(),
            message: "Dismissed ping".to_owned(),
            rhythm_profile: rusty_ai_db::RhythmProfile::ChattyFriend,
        })
        .unwrap();
    }
    let outbox_one = send_rpc(
        &mut stdin,
        &mut reader,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": { "name": "outbox_pending", "arguments": { "limit": 5 } }
        }),
    );
    assert_eq!(outbox_one["result"]["isError"], false);
    let ob_one_payload: Value =
        serde_json::from_str(outbox_one["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap();
    assert_eq!(ob_one_payload["count"], 1);
    assert_eq!(ob_one_payload["messages"][0]["message"], "Unread ping");

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());

    let db = rusty_ai_db::StateDb::open(&state_db).unwrap();
    let items = db
        .list_items(rusty_ai_db::ListItemsFilter::default())
        .unwrap();
    assert_eq!(items.len(), 3);
    assert!(items
        .iter()
        .all(|i| i.status == rusty_ai_db::ItemStatus::NeedsYou));
    assert!(items.iter().any(|i| i.title == "Approve MCP config"));
    assert!(items
        .iter()
        .any(|i| i.title == "Review core identity proposal: SOUL.md"));
}

#[test]
fn memory_cli_subcommands_end_to_end() {
    let mem = TempDir::new().unwrap();
    let db_dir = TempDir::new().unwrap();
    let index_db = db_dir.path().join("memory-index.db");
    fs::create_dir_all(mem.path().join("notes")).unwrap();
    fs::write(
        mem.path().join("MEMORY.md"),
        "# Memory\n\n- 2026-12-01 Temporary alpha note.\n- 2026-12-01 PR #51 commit 2b3c4d5 CI green waiting\n",
    )
    .unwrap();
    fs::write(
        mem.path().join("notes/gpu.md"),
        "# GPU\n\nKeep VRAM reserved for Qwen3.5-9B.\n",
    )
    .unwrap();

    let reidx = rusty_ai()
        .args([
            "memory",
            "--memory-dir",
            mem.path().to_str().unwrap(),
            "--index-db",
            index_db.to_str().unwrap(),
            "--json",
            "reindex",
        ])
        .output()
        .unwrap();
    assert!(reidx.status.success(), "{}", String::from_utf8_lossy(&reidx.stderr));
    let r_json: Value = serde_json::from_slice(&reidx.stdout).unwrap();
    assert_eq!(r_json["files_updated"], 2);

    let search = rusty_ai()
        .args([
            "memory",
            "--memory-dir",
            mem.path().to_str().unwrap(),
            "--index-db",
            index_db.to_str().unwrap(),
            "--json",
            "search",
            "VRAM",
            "--mode",
            "hybrid",
        ])
        .output()
        .unwrap();
    assert!(search.status.success(), "{}", String::from_utf8_lossy(&search.stderr));
    let s_json: Value = serde_json::from_slice(&search.stdout).unwrap();
    assert_eq!(s_json["hits"][0]["rel_path"], "notes/gpu.md");

    let read = rusty_ai()
        .args([
            "memory",
            "--memory-dir",
            mem.path().to_str().unwrap(),
            "--json",
            "read",
            "notes/gpu.md",
        ])
        .output()
        .unwrap();
    assert!(read.status.success());
    let rd_json: Value = serde_json::from_slice(&read.stdout).unwrap();
    assert!(rd_json["content"].as_str().unwrap().contains("Qwen3.5-9B"));

    let mig_dry = rusty_ai()
        .args([
            "memory",
            "--memory-dir",
            mem.path().to_str().unwrap(),
            "--json",
            "migrate-status",
            "--dry-run",
        ])
        .output()
        .unwrap();
    assert!(mig_dry.status.success());
    let md_json: Value = serde_json::from_slice(&mig_dry.stdout).unwrap();
    assert_eq!(md_json["migrated_lines"].as_array().unwrap().len(), 1);
    assert_eq!(md_json["applied"], false);

    let forget = rusty_ai()
        .args([
            "memory",
            "--memory-dir",
            mem.path().to_str().unwrap(),
            "--json",
            "forget",
            "Temporary alpha note",
        ])
        .output()
        .unwrap();
    assert!(forget.status.success(), "{}", String::from_utf8_lossy(&forget.stderr));
    assert!(mem.path().join("archive.md").is_file());
}

#[test]
fn render_configs_wires_proxy_and_rusty_ai_memory_only() {
    let temp = TempDir::new().unwrap();
    let agent = temp.path().join("agent");
    let memory = temp.path().join("memory");
    fs::create_dir_all(&agent).unwrap();
    fs::create_dir_all(&memory).unwrap();
    let manifest_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../agent-release.yaml");
    fs::copy(manifest_src, agent.join("agent-release.yaml")).unwrap();

    let out = rusty_ai()
        .args([
            "render-configs",
            "--root",
            temp.path().to_str().unwrap(),
            "--proxy-port",
            "8081",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    let cordis_path = agent.join("harness/.generated/cordis.patch.yml");
    let mcp_path = agent.join("harness/.generated/mcp-servers.json");
    let prompt_path = agent.join("harness/.generated/rusty-system-prompt.md");
    let cordis = fs::read_to_string(&cordis_path).unwrap();
    let mcp = fs::read_to_string(&mcp_path).unwrap();
    let sys_prompt = fs::read_to_string(&prompt_path).unwrap();
    assert!(!sys_prompt.contains('\r'), "rusty-system-prompt.md must use LF endings");
    assert!(sys_prompt.contains("=== SOUL ==="));
    assert!(sys_prompt.contains("=== VALUES ==="));
    assert!(sys_prompt.contains("=== Operating Contract (Chat) ==="));

    // Valid YAML and JSON.
    let cordis_val: serde_yaml::Value = serde_yaml::from_str(&cordis).expect("valid YAML");
    assert!(cordis_val.is_sequence());
    let mcp_val: Value = serde_json::from_str(&mcp).expect("valid JSON");
    assert!(mcp_val["mcpServers"]["rusty-ai-memory"].is_object());
    assert_eq!(mcp_val["mcpServers"].as_object().unwrap().len(), 1);

    // Must route through :8081/v1 (not :8080), use mcp-memory, POSIX slashes, zero legacy refs.
    for (label, text) in [("cordis.patch.yml", &cordis), ("mcp-servers.json", &mcp)] {
        assert!(!text.contains('\r'), "{label} must use LF line endings");
        assert!(!text.contains(r"\\?\"), "{label} leaked verbatim prefix");
        assert!(!text.contains("basic-memory"), "{label} leaked basic-memory");
        assert!(
            !text.contains("memory_mcp_server.py"),
            "{label} leaked memory_mcp_server.py"
        );
        assert!(text.contains("mcp-memory"), "{label} missing mcp-memory");
    }
    assert!(cordis.contains("http://127.0.0.1:8081/v1"));
    assert!(!cordis.contains(":8080"));
    assert!(!mcp.contains('\\'));
}

#[test]
fn schedule_render_generates_templates_for_all_os_targets() {
    for (os_flag, expected_files) in [
        (
            "linux",
            vec![
                ("rusty-ai-brief.service", "DSH_CUA_CONSENT=elicit"),
                ("rusty-ai-heartbeat.service", "heartbeat --explore --root"),
                ("rusty-ai-heartbeat.timer", "OnCalendar=*:00:00"),
            ],
        ),
        (
            "windows",
            vec![
                ("RustyAI-Brief.xml", "<StartWhenAvailable>true</StartWhenAvailable>"),
                ("RustyAI-Heartbeat.xml", "<Interval>PT1H</Interval>"),
            ],
        ),
        (
            "macos",
            vec![
                ("com.rusty-ai.brief.plist", "StartCalendarInterval"),
                ("com.rusty-ai.heartbeat.plist", "<key>StartInterval</key>"),
            ],
        ),
    ] {
        let out = rusty_ai()
            .args(["schedule", "render", "--os", os_flag, "--json"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "schedule render --os {os_flag} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(parsed["generate_only"], true);
        assert_eq!(parsed["os"], os_flag);
        let files = parsed["files"].as_array().unwrap();
        for (expected_file, expected_needle) in expected_files {
            let target = files
                .iter()
                .find(|f| f["filename"] == expected_file)
                .unwrap_or_else(|| panic!("missing {expected_file} for {os_flag}"));
            assert!(target["content"].as_str().unwrap().contains(expected_needle));
        }
    }
}

#[test]
fn brief_cli_precheck_enforces_allowlist_and_records_skipped_precheck() {
    let mem = init_temp_repo("bootstrap/cli-brief");
    fs::write(mem.path().join("MEMORY.md"), "# Memory\n").unwrap();
    let non_git = TempDir::new().unwrap();
    let db_dir = TempDir::new().unwrap();
    let state_db = db_dir.path().join("state.db");

    // Disallowed command must fail before spawning.
    let bad = rusty_ai()
        .args([
            "brief",
            "--memory-dir",
            mem.path().to_str().unwrap(),
            "--db",
            state_db.to_str().unwrap(),
            "--precheck",
            "sh -c true",
        ])
        .current_dir(non_git.path())
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("allowlist"));

    // Allowed read-only command exiting non-zero records skipped_precheck without contacting proxy.
    let skipped = rusty_ai()
        .args([
            "brief",
            "--memory-dir",
            mem.path().to_str().unwrap(),
            "--db",
            state_db.to_str().unwrap(),
            "--precheck",
            "git rev-parse --verify definitely-missing-ref",
            "--proxy-url",
            "http://127.0.0.1:9/v1/chat/completions",
            "--json",
        ])
        .current_dir(non_git.path())
        .output()
        .unwrap();
    assert!(
        skipped.status.success(),
        "expected skipped_precheck to exit 0: {}",
        String::from_utf8_lossy(&skipped.stderr)
    );
    let rep: Value = serde_json::from_slice(&skipped.stdout).unwrap();
    assert_eq!(rep["skipped_precheck"], true);
    assert_eq!(rep["quiet"], true);
    let run_id = rep["run_id"].as_i64().unwrap();
    let db = rusty_ai_db::StateDb::open(&state_db).unwrap();
    let run = db.get_proactive_run(run_id).unwrap();
    assert_eq!(run.state, rusty_ai_db::ProactiveRunState::SkippedPrecheck);
}

#[test]
fn reflect_cli_dry_run_against_mock_http_server() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let mem = init_temp_repo("bootstrap/cli-reflect");
    fs::write(
        mem.path().join("MEMORY.md"),
        "# Memory\n- Rule: Keep LLM in VRAM.\n- 2026-12-01 PR #11 commit 1a2b3c4 CI green waiting\n",
    )
    .unwrap();
    let db_dir = TempDir::new().unwrap();
    let state_db = db_dir.path().join("state.db");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let body = r#"{"id":"m1","choices":[{"index":0,"message":{"role":"assistant","content":"{\"summary\":\"No ops needed\",\"ops\":[]}"},"finish_reason":"stop"}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let out = rusty_ai()
        .args([
            "reflect",
            "--dry-run",
            "--date",
            "2026-12-24",
            "--memory-dir",
            mem.path().to_str().unwrap(),
            "--db",
            state_db.to_str().unwrap(),
            "--proxy-url",
            &format!("http://{addr}/v1/chat/completions"),
            "--json",
        ])
        .output()
        .unwrap();
    server.join().unwrap();

    assert!(
        out.status.success(),
        "reflect --dry-run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rep: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(rep["dry_run"], true);
    assert_eq!(rep["migrated_status_lines"].as_array().unwrap().len(), 1);
    assert_eq!(rep["validated_ops"], 0);
    assert!(!mem.path().join("journal").exists());
}

#[test]
fn posix_pre_commit_hook_shim_blocks_main_and_secrets_and_passes_clean_commit() {
    let hook_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.githooks/pre-commit");
    let hook_bytes = fs::read(&hook_src).unwrap();
    assert!(!hook_bytes.contains(&b'\r'), ".githooks/pre-commit must use LF only");

    let repo = init_temp_repo("main");
    fs::create_dir_all(repo.path().join(".githooks")).unwrap();
    fs::write(repo.path().join(".githooks/pre-commit"), &hook_bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(repo.path().join(".githooks/pre-commit"))
            .unwrap()
            .permissions();
        perms.set_mode(0o755);
        fs::set_permissions(repo.path().join(".githooks/pre-commit"), perms).unwrap();
    }
    git_in(repo.path(), &["config", "core.hooksPath", ".githooks"]);
    let bin = env!("CARGO_BIN_EXE_rusty-ai").replace('\\', "/");

    // 1. Blocked on main
    fs::write(repo.path().join("ok.txt"), "hello\n").unwrap();
    git_in(repo.path(), &["add", "ok.txt"]);
    let main_commit = Command::new("git")
        .arg("-C")
        .arg(repo.path())
        .args(["commit", "-m", "blocked main"])
        .env("RUSTY_AI_BIN", &bin)
        .env_remove("RUSTY_AI_HUMAN_MAIN_OVERRIDE")
        .env_remove("SUIAI_HUMAN_MAIN_OVERRIDE")
        .output()
        .unwrap();
    assert!(!main_commit.status.success());
    assert!(String::from_utf8_lossy(&main_commit.stderr).contains("Direct commits to 'main'"));

    // 2. Switch to feature branch; secret commit blocked
    git_in(repo.path(), &["checkout", "-b", "feat/hook-check"]);
    let fake_tok = ["sk", "-", "ant", "-", "shimtestABCDEFGHIJKLMNOPQRST"].concat();
    fs::write(repo.path().join("bad.txt"), format!("k={fake_tok}\n")).unwrap();
    git_in(repo.path(), &["add", "bad.txt"]);
    let secret_commit = Command::new("git")
        .arg("-C")
        .arg(repo.path())
        .args(["commit", "-m", "blocked secret"])
        .env("RUSTY_AI_BIN", &bin)
        .output()
        .unwrap();
    assert!(!secret_commit.status.success());
    assert!(String::from_utf8_lossy(&secret_commit.stderr).contains("Potential secret detected"));
    git_in(repo.path(), &["reset", "HEAD", "--", "bad.txt"]);
    let _ = fs::remove_file(repo.path().join("bad.txt"));

    // 3. Clean commit passes
    let clean_commit = Command::new("git")
        .arg("-C")
        .arg(repo.path())
        .args(["commit", "-m", "clean feature commit"])
        .env("RUSTY_AI_BIN", &bin)
        .output()
        .unwrap();
    assert!(
        clean_commit.status.success(),
        "expected clean commit via POSIX shim to pass: stderr={}",
        String::from_utf8_lossy(&clean_commit.stderr)
    );
}

#[test]
fn items_list_and_show_do_not_create_absent_state_db() {
    let temp = TempDir::new().unwrap();
    let absent_db = temp.path().join("nested").join("state.db");

    let list_out = rusty_ai()
        .args(["items", "--db", absent_db.to_str().unwrap(), "--json", "list"])
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "items list on absent db should succeed empty: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(parsed.as_array().unwrap().len(), 0);
    assert!(!absent_db.exists());
    assert!(!temp.path().join("nested").exists());

    let show_out = rusty_ai()
        .args(["items", "--db", absent_db.to_str().unwrap(), "show", "1"])
        .output()
        .unwrap();
    assert!(!show_out.status.success());
    assert!(!absent_db.exists());
    assert!(!temp.path().join("nested").exists());
}

#[test]
fn schedule_render_windows_writes_valid_utf8_xml_files() {
    let out_dir = TempDir::new().unwrap();
    let out = rusty_ai()
        .args([
            "schedule",
            "render",
            "--os",
            "windows",
            "--out-dir",
            out_dir.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    for name in ["RustyAI-Brief.xml", "RustyAI-Reflect.xml", "RustyAI-Heartbeat.xml"] {
        let content = fs::read_to_string(out_dir.path().join(name)).unwrap();
        assert!(content.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(!content.contains('\r'));
    }
}

#[test]
fn hook_pre_commit_blocks_master_and_renamed_env_files() {
    // 1. master blocked (and override honored)
    let master_repo = init_temp_repo("master");
    fs::write(master_repo.path().join("README.md"), "hi\n").unwrap();
    git_in(master_repo.path(), &["add", "README.md"]);
    let blocked = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(master_repo.path())
        .env_remove("RUSTY_AI_HUMAN_MAIN_OVERRIDE")
        .env_remove("SUIAI_HUMAN_MAIN_OVERRIDE")
        .output()
        .unwrap();
    assert!(!blocked.status.success());
    assert!(String::from_utf8_lossy(&blocked.stderr).contains("Direct commits to 'master'"));

    let overridden = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(master_repo.path())
        .env("RUSTY_AI_HUMAN_MAIN_OVERRIDE", "1")
        .output()
        .unwrap();
    assert!(overridden.status.success());

    // 2. git mv dummy.txt .env blocked via --diff-filter=ACMR
    let feat_repo = init_temp_repo("feat/rename-check");
    fs::write(feat_repo.path().join("dummy.txt"), "FOO=bar\n").unwrap();
    git_in(feat_repo.path(), &["add", "dummy.txt"]);
    git_in(feat_repo.path(), &["commit", "-m", "seed dummy"]);
    git_in(feat_repo.path(), &["mv", "dummy.txt", ".env"]);
    let rename_blocked = rusty_ai()
        .args(["hook", "pre-commit", "--repo"])
        .arg(feat_repo.path())
        .output()
        .unwrap();
    assert!(!rename_blocked.status.success());
    assert!(String::from_utf8_lossy(&rename_blocked.stderr).contains(".env"));
}

#[test]
fn trace_tag_redacts_secrets_in_edited_response_and_note() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("state.db");
    let trace_id = {
        let mut db = rusty_ai_db::StateDb::open(&db_path).unwrap();
        db.insert_trace(rusty_ai_db::InsertTraceRequest {
            created_at_ms: Some(1_000),
            session_id: Some("redact-tag-1".to_owned()),
            source: "proxy".to_owned(),
            model: Some("Qwen3.5-9B-Q5_K_M".to_owned()),
            endpoint: Some("/v1/chat/completions".to_owned()),
            request_json: Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#.to_owned()),
            response_text: Some("orig".to_owned()),
            tool_calls_json: None,
            prompt_tokens: Some(1),
            completion_tokens: Some(1),
            ttft_ms: Some(5),
            total_ms: Some(10),
            free_vram_mib: Some(9500),
            truncated: false,
            status: "ok".to_owned(),
            error_text: None,
            loop_run_id: None,
            step_index: None,
            cached_tokens: None,
            prompt_ms: None,
            predicted_ms: None,
        })
        .unwrap()
        .id
    };

    let fake_ed = ["sk", "-", "ant", "-", "editedSecretABCDEFGHIJKLMN"].concat();
    let fake_note = ["hf", "_", "noteSecretabcdefghijklmnop1234"].concat();
    let out = rusty_ai()
        .args([
            "trace",
            "--db",
            db_path.to_str().unwrap(),
            "--json",
            "tag",
            &trace_id.to_string(),
            "edited",
            "--edited-response",
            &format!("Fixed: {fake_ed}"),
            "--note",
            &format!("See {fake_note}"),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("Redacted"));
    assert!(!stderr.contains(&fake_ed));
    assert!(!stderr.contains(&fake_note));

    let db = rusty_ai_db::StateDb::open(&db_path).unwrap();
    let detail = db.get_trace(trace_id).unwrap();
    let ed = detail.tags[0].edited_response.as_deref().unwrap();
    let note = detail.tags[0].note.as_deref().unwrap();
    assert!(!ed.contains(&fake_ed));
    assert!(ed.contains("[REDACTED:anthropic_api_key]"));
    assert!(!note.contains(&fake_note));
    assert!(note.contains("[REDACTED:huggingface_token]"));
}

#[test]
fn mind_status_prompt_and_doctor_identity_checks_are_readonly_and_clean() {
    let temp = TempDir::new().unwrap();
    let agent = temp.path().join("agent");
    let memory = temp.path().join("memory");
    fs::create_dir_all(memory.join("episodes")).unwrap();
    fs::create_dir_all(&agent).unwrap();
    let manifest_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../agent-release.yaml");
    fs::copy(manifest_src, agent.join("agent-release.yaml")).unwrap();

    fs::write(memory.join("SOUL.md"), "# SOUL — Rusty\nSharp Kurisu energy.\n").unwrap();
    fs::write(memory.join("VALUES.md"), "# VALUES — Rusty\nZero secret leaks.\n").unwrap();
    fs::write(memory.join("BELIEFS.md"), "# BELIEFS\n## 2026-12-24 — Local first\nStance.\n").unwrap();
    fs::write(
        memory.join("mind-state.json"),
        r#"{
  "schema_version": 1,
  "name": "Rusty",
  "mood": "snarky and sharp",
  "energy": "high",
  "active_obsessions": ["git diffing beliefs"],
  "running_jokes": ["overfitting on vibes"],
  "recent_callbacks": [],
  "curiosity_domains": ["science"],
  "proactive_rhythm": "chatty_friend",
  "last_ping_at": null,
  "updated_at": "2026-12-24T23:17:00Z"
}
"#,
    )
    .unwrap();
    fs::write(
        memory.join("episodes/2026-12.md"),
        "# Episodes\n## 2026-12-24 — Genesis\nAwake.\n",
    )
    .unwrap();

    let st_out = rusty_ai()
        .args(["mind", "status", "--root"])
        .arg(temp.path())
        .arg("--json")
        .output()
        .unwrap();
    assert!(st_out.status.success(), "{}", String::from_utf8_lossy(&st_out.stderr));
    let st_str = String::from_utf8_lossy(&st_out.stdout);
    assert!(!st_str.contains(r"\\?\"), "verbatim prefix leaked: {st_str}");
    let st: Value = serde_json::from_str(&st_str).unwrap();
    assert_eq!(st["soul_present"], true);
    assert_eq!(st["values_present"], true);
    assert_eq!(st["beliefs_present"], true);
    assert_eq!(st["mind_state_present"], true);
    assert_eq!(st["mood"], "snarky and sharp");
    assert_eq!(st["belief_count"], 1);
    assert_eq!(st["episode_count"], 1);
    assert_eq!(st["queued_curiosities"], 0);
    assert_eq!(st["exploration_runs"], 0);
    assert_eq!(st["pending_pings"], 0);
    assert!(st["last_ping_at"].is_null());
    assert!(st["active_embedder"]["diagnostic"].as_str().is_some());

    for (mode, needle) in [
        ("chat", "=== Operating Contract (Chat) ==="),
        ("brief", "NO_REPLY"),
        ("reflect", "L<n>#<4-hex>"),
        ("explore", "=== Operating Contract (Explore"),
        ("reach_out", "=== Operating Contract (Reach-Out"),
    ] {
        let p_out = rusty_ai()
            .args(["mind", "prompt", "--mode", mode, "--root"])
            .arg(temp.path())
            .output()
            .unwrap();
        assert!(p_out.status.success(), "{}", String::from_utf8_lossy(&p_out.stderr));
        let p_str = String::from_utf8_lossy(&p_out.stdout);
        assert!(p_str.contains("Sharp Kurisu energy."));
        assert!(p_str.contains("snarky and sharp"));
        assert!(p_str.contains(needle), "mode {mode} missing {needle}");
    }

    let doc_out = rusty_ai()
        .args(["doctor", "--skip-hash", "--json", "--root"])
        .arg(temp.path())
        .output()
        .unwrap();
    let doc_str = String::from_utf8_lossy(&doc_out.stdout);
    assert!(!doc_str.contains(r"\\?\"), "doctor leaked verbatim prefix: {doc_str}");
    let doc: Value = serde_json::from_str(&doc_str).unwrap();
    let checks = doc["checks"].as_array().unwrap();
    for item in ["SOUL.md", "VALUES.md", "BELIEFS.md", "mind-state.json", "Embedder"] {
        let found = checks
            .iter()
            .find(|c| c["item"] == item)
            .unwrap_or_else(|| panic!("missing doctor check {item}"));
        assert_eq!(found["status"], "ok", "unexpected status for {item}: {found}");
    }
    assert!(!agent.join("data").exists(), "doctor/mind must not create data/");
}

#[test]
fn memory_cli_explicit_args_with_root_still_load_workspace_env() {
    let ws = TempDir::new().unwrap();
    let agent = ws.path().join("agent");
    let mem = ws.path().join("memory");
    let idx_dir = TempDir::new().unwrap();
    fs::create_dir_all(&agent).unwrap();
    fs::create_dir_all(&mem).unwrap();
    fs::write(agent.join("agent-release.yaml"), "schema_version: 1\n").unwrap();
    fs::write(mem.join("MEMORY.md"), "# Memory\nhello\n").unwrap();
    fs::write(agent.join(".env"), "RUSTY_AI_EMBEDDER=onnx\n").unwrap();

    let out = rusty_ai()
        .args([
            "memory",
            "--root",
            ws.path().to_str().unwrap(),
            "--memory-dir",
            mem.to_str().unwrap(),
            "--index-db",
            idx_dir.path().join("memory-index.db").to_str().unwrap(),
            "reindex",
        ])
        .env_remove("RUSTY_AI_EMBEDDER")
        .env_remove("SUIAI_EMBEDDER")
        .env_remove("EMBEDDER")
        .output()
        .unwrap();
    assert!(!out.status.success(), "expected strict onnx error from workspace .env");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("onnx-embed") || stderr.contains("ONNX model file not found"),
        "expected ONNX error triggered by .env, got stderr: {stderr}"
    );
}

#[test]
fn curiosity_and_explore_cli_end_to_end() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let ws = TempDir::new().unwrap();
    let agent = ws.path().join("agent");
    let mem = ws.path().join("memory");
    fs::create_dir_all(&agent).unwrap();
    fs::create_dir_all(&mem).unwrap();
    let manifest_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../agent-release.yaml");
    fs::copy(manifest_src, agent.join("agent-release.yaml")).unwrap();

    git_in(&mem, &["init", "-b", "bootstrap/cli-explore"]);
    git_in(&mem, &["config", "user.name", "Test"]);
    git_in(&mem, &["config", "user.email", "test@example.invalid"]);
    fs::write(mem.join("SOUL.md"), "# SOUL\nImmutable.\n").unwrap();
    fs::write(mem.join("VALUES.md"), "# VALUES\nImmutable.\n").unwrap();
    fs::write(mem.join("BELIEFS.md"), "# BELIEFS\n").unwrap();
    fs::write(mem.join("MEMORY.md"), "# MEMORY\n- Local Rust control plane.\n").unwrap();
    fs::write(
        mem.join("mind-state.json"),
        r#"{
  "schema_version": 1,
  "name": "Rusty",
  "mood": "steady",
  "energy": "high",
  "active_obsessions": ["local sovereignty"],
  "running_jokes": [],
  "recent_callbacks": [],
  "curiosity_domains": ["ai_tech"],
  "proactive_rhythm": "chatty_friend",
  "last_ping_at": null,
  "updated_at": "2026-12-25T00:00:00Z"
}
"#,
    )
    .unwrap();
    git_in(&mem, &["add", "."]);
    git_in(&mem, &["commit", "-m", "seed"]);

    // 1. curiosity list on absent DB must not create agent/data/state.db.
    let list_empty = rusty_ai()
        .args(["curiosity", "list", "--root"])
        .arg(ws.path())
        .arg("--json")
        .output()
        .unwrap();
    assert!(list_empty.status.success(), "{}", String::from_utf8_lossy(&list_empty.stderr));
    let empty_arr: Value = serde_json::from_slice(&list_empty.stdout).unwrap();
    assert_eq!(empty_arr.as_array().unwrap().len(), 0);
    assert!(!agent.join("data").exists());

    // 2. Add, dedup, park, drop.
    let add1 = rusty_ai()
        .args([
            "curiosity",
            "add",
            "Work-stealing schedulers",
            "--question",
            "How does Tokio balance tasks?",
            "--domain",
            "ai_tech",
            "--priority",
            "80",
            "--root",
            ws.path().to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(add1.status.success(), "{}", String::from_utf8_lossy(&add1.stderr));
    let id1 = serde_json::from_slice::<Value>(&add1.stdout).unwrap()["item"]["id"]
        .as_i64()
        .unwrap();

    let add2 = rusty_ai()
        .args([
            "curiosity",
            "add",
            "Temp topic",
            "--question",
            "Park and drop test",
            "--root",
            ws.path().to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(add2.status.success());
    let id2 = serde_json::from_slice::<Value>(&add2.stdout).unwrap()["item"]["id"]
        .as_i64()
        .unwrap();

    assert!(rusty_ai()
        .args(["curiosity", "park", &id2.to_string(), "--root", ws.path().to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());
    assert!(rusty_ai()
        .args(["curiosity", "drop", &id2.to_string(), "--root", ws.path().to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());

    // 3. Dry-run explore performs zero mutation.
    let dry = rusty_ai()
        .args([
            "explore",
            "--dry-run",
            "--no-web",
            "--root",
            ws.path().to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    let dry_val: Value = serde_json::from_slice(&dry.stdout).unwrap();
    assert_eq!(dry_val["status"], "dry_run");
    assert_eq!(dry_val["curiosity_id"], id1);
    assert!(!mem.join("explorations").exists());

    // 4. Live explore against mock proxy.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf);
            let inner = serde_json::json!({
                "thought_journal": "Tokio uses LIFO slot + work-stealing deques.",
                "thought_summary": "Explored Tokio scheduling basics.",
                "novelty_score": 73,
                "teaser": "Neat detail about Tokio's LIFO slot!",
                "belief_update": {
                    "statement": "Work-stealing with a LIFO slot keeps local cache hot.",
                    "confidence": "medium",
                    "reason": "CLI integration check"
                },
                "follow_up_curiosities": [
                    { "topic": "io_uring vs IOCP", "question": "How do they compare?", "domain": "ai_tech", "priority": 65 }
                ],
                "mood_shift": "intrigued",
                "new_obsession": null
            })
            .to_string();
            let body = serde_json::json!({
                "id": "cli-exp-1",
                "choices": [{ "index": 0, "message": { "role": "assistant", "content": inner }, "finish_reason": "stop" }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let live = rusty_ai()
        .args([
            "explore",
            "--no-web",
            "--endpoint",
            &format!("http://{addr}/v1"),
            "--root",
            ws.path().to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    server.join().unwrap();
    assert!(live.status.success(), "{}", String::from_utf8_lossy(&live.stderr));
    let live_val: Value = serde_json::from_slice(&live.stdout).unwrap();
    assert_eq!(live_val["status"], "completed");
    assert_eq!(live_val["belief_updated"], true);
    assert_eq!(live_val["followups_spawned"], 1);
    assert_eq!(live_val["novelty_score"], 73);
    let jrel = live_val["journal_rel_path"].as_str().unwrap();
    assert!(mem.join(jrel).is_file());

    // 5. History and mind status reflect the completed run + 1 queued follow-up.
    let hist = rusty_ai()
        .args(["explore", "history", "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(hist.status.success(), "{}", String::from_utf8_lossy(&hist.stderr));
    let hist_arr: Value = serde_json::from_slice(&hist.stdout).unwrap();
    assert_eq!(hist_arr.as_array().unwrap().len(), 1);
    assert_eq!(hist_arr[0]["status"], "completed");

    let ms = rusty_ai()
        .args(["mind", "status", "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(ms.status.success(), "{}", String::from_utf8_lossy(&ms.stderr));
    let ms_val: Value = serde_json::from_slice(&ms.stdout).unwrap();
    assert_eq!(ms_val["queued_curiosities"], 1);
    assert_eq!(ms_val["exploration_runs"], 1);
    assert_eq!(ms_val["mood"], "intrigued");
}

#[test]
fn heartbeat_and_outbox_cli_end_to_end() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let ws = TempDir::new().unwrap();
    let agent = ws.path().join("agent");
    let mem = ws.path().join("memory");
    fs::create_dir_all(&agent).unwrap();
    fs::create_dir_all(&mem).unwrap();
    let manifest_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../agent-release.yaml");
    fs::copy(manifest_src, agent.join("agent-release.yaml")).unwrap();

    git_in(&mem, &["init", "-b", "bootstrap/cli-heartbeat"]);
    git_in(&mem, &["config", "user.name", "Test"]);
    git_in(&mem, &["config", "user.email", "test@example.invalid"]);
    fs::write(mem.join("SOUL.md"), "# SOUL\nSharp.\n").unwrap();
    fs::write(mem.join("VALUES.md"), "# VALUES\nLocal.\n").unwrap();
    fs::write(mem.join("MEMORY.md"), "# MEMORY\n- Local.\n").unwrap();
    fs::write(
        mem.join("mind-state.json"),
        r#"{
  "schema_version": 1,
  "name": "Rusty",
  "mood": "steady",
  "energy": "high",
  "active_obsessions": [],
  "running_jokes": [],
  "recent_callbacks": ["Victor promised real conversations before LoRA"],
  "curiosity_domains": ["ai_tech"],
  "proactive_rhythm": "chatty_friend",
  "last_ping_at": null,
  "updated_at": "2026-12-25T00:00:00Z"
}
"#,
    )
    .unwrap();
    git_in(&mem, &["add", "."]);
    git_in(&mem, &["commit", "-m", "seed"]);

    // 1. outbox list and heartbeat --dry-run do not create state.db.
    let list0 = rusty_ai()
        .args(["outbox", "list", "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(list0.status.success(), "{}", String::from_utf8_lossy(&list0.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&list0.stdout).unwrap().as_array().unwrap().len(), 0);
    assert!(!agent.join("data").exists());

    let dry = rusty_ai()
        .args([
            "heartbeat",
            "--dry-run",
            "--no-web",
            "--root",
            ws.path().to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    let dry_val: Value = serde_json::from_slice(&dry.stdout).unwrap();
    assert_eq!(dry_val["status"], "dry_run");
    assert_eq!(dry_val["initiative"]["outcome"]["kind"], "dry_run_ready");
    assert!(!agent.join("data").exists());

    // 2. Live heartbeat x3 against mock proxy (using --force on 2nd/3rd to skip cooldown).
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        for idx in 1..=3 {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 8192];
                let _ = stream.read(&mut buf);
                let body = serde_json::json!({
                    "id": format!("cli-hb-{idx}"),
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": format!("Hey Victor, ping #{idx}!") },
                        "finish_reason": "stop"
                    }]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        }
    });

    let ep = format!("http://{addr}/v1");
    let run1 = rusty_ai()
        .args(["heartbeat", "--no-web", "--endpoint", &ep, "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(run1.status.success(), "{}", String::from_utf8_lossy(&run1.stderr));
    let r1: Value = serde_json::from_slice(&run1.stdout).unwrap();
    assert_eq!(r1["status"], "completed");
    let id1 = r1["initiative"]["outcome"]["message"]["id"].as_i64().unwrap();

    // mind status shows pending_pings == 1 and non-null last_ping_at.
    let ms = rusty_ai()
        .args(["mind", "status", "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(ms.status.success(), "{}", String::from_utf8_lossy(&ms.stderr));
    let ms_val: Value = serde_json::from_slice(&ms.stdout).unwrap();
    assert_eq!(ms_val["pending_pings"], 1);
    assert!(ms_val["last_ping_at"].as_str().is_some());

    let pending1 = rusty_ai()
        .args(["outbox", "list", "--status", "pending", "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(pending1.status.success());
    assert_eq!(serde_json::from_slice::<Value>(&pending1.stdout).unwrap().as_array().unwrap().len(), 1);

    // Mark ping 1 read.
    let rd = rusty_ai()
        .args(["outbox", "read", &id1.to_string(), "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(rd.status.success(), "{}", String::from_utf8_lossy(&rd.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&rd.stdout).unwrap()["status"], "read");

    // Second ping -> dismiss.
    let run2 = rusty_ai()
        .args(["heartbeat", "--no-web", "--force", "--endpoint", &ep, "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(run2.status.success(), "{}", String::from_utf8_lossy(&run2.stderr));
    let id2 = serde_json::from_slice::<Value>(&run2.stdout).unwrap()["initiative"]["outcome"]["message"]["id"]
        .as_i64()
        .unwrap();
    let dm = rusty_ai()
        .args(["outbox", "dismiss", &id2.to_string(), "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(dm.status.success());
    assert_eq!(serde_json::from_slice::<Value>(&dm.stdout).unwrap()["status"], "dismissed");

    // Third ping -> clear.
    let run3 = rusty_ai()
        .args(["heartbeat", "--no-web", "--force", "--endpoint", &ep, "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(run3.status.success(), "{}", String::from_utf8_lossy(&run3.stderr));
    server.join().unwrap();

    let clr = rusty_ai()
        .args(["outbox", "clear", "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(clr.status.success(), "{}", String::from_utf8_lossy(&clr.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&clr.stdout).unwrap()["dismissed"], 1);

    let pending_after = rusty_ai()
        .args(["outbox", "list", "--status", "pending", "--root", ws.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(serde_json::from_slice::<Value>(&pending_after.stdout).unwrap().as_array().unwrap().len(), 0);
}

#[test]
fn outbox_read_and_dismiss_do_not_create_absent_state_db() {
    let temp = TempDir::new().unwrap();
    let absent_db = temp.path().join("nested").join("state.db");

    for subcmd in ["read", "dismiss"] {
        let out = rusty_ai()
            .args(["outbox", "--db", absent_db.to_str().unwrap(), subcmd, "1"])
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected failure for outbox {subcmd} on absent db");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.to_ascii_lowercase().contains("not found"),
            "expected 'not found' in stderr for outbox {subcmd}, got: {stderr}"
        );
        assert!(!absent_db.exists(), "outbox {subcmd} created absent state.db");
        assert!(
            !temp.path().join("nested").exists(),
            "outbox {subcmd} created parent dir for absent state.db"
        );
    }
}

#[test]
fn loop_cli_list_status_inspect_resume_and_negative_cases() {
    use rusty_ai_db::{
        CreateLoopRunRequest, FinishLoopRunRequest, InsertLoopArtifactRequest,
        InsertLoopStepRequest, LoopMode, LoopStatus, StateDb,
    };

    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("state.db");
    let db_str = db_path.to_str().unwrap();

    {
        let mut db = StateDb::open(&db_path).unwrap();
        db.create_loop_run(CreateLoopRunRequest {
            run_id: "loop-paused-1".to_owned(),
            session_id: Some("sess-a".to_owned()),
            mode: LoopMode::Task,
            status: Some(LoopStatus::PausedHitl),
            max_steps: 6,
            active_step_token_cap: 12_288,
            static_prefix_sha256: "abc123".to_owned(),
            working_memory_json: r#"{"goal_anchor":"verify cli resume","locked_constraints":["stay local"],"verified_facts":[],"open_questions":[],"recent_digests":[],"artifact_pointers":[]}"#.to_owned(),
            created_at_ms: Some(1_700_000_000_000),
        })
        .unwrap();
        db.insert_loop_step(InsertLoopStepRequest {
            run_id: "loop-paused-1".to_owned(),
            step_index: 0,
            stage: "observe".to_owned(),
            action_sig: Some("read:doc".to_owned()),
            outcome: "ok".to_owned(),
            trace_id: None,
            prompt_tokens: Some(1_000),
            completion_tokens: Some(120),
            cached_tokens: Some(600),
            kv_hit_rate_bps: Some(6_000),
            prefix_stable: true,
            context_fill_bps: Some(800),
            ttft_ms: Some(25),
            total_ms: Some(120),
            free_vram_mib: Some(4_096),
            spillover_count: 1,
            truncated_bytes: 5_000,
            repetition_bps: Some(0),
            goal_retention_bps: Some(10_000),
            grounding_ok: true,
            digest_text: Some("step 0 ok".to_owned()),
            created_at_ms: Some(1_700_000_001_000),
        })
        .unwrap();
        db.insert_loop_artifact(InsertLoopArtifactRequest {
            artifact_id: "art-1".to_owned(),
            run_id: "loop-paused-1".to_owned(),
            step_index: 0,
            kind: "web_fetch".to_owned(),
            rel_path: "loop-paused-1/step-0-deadbeef.txt".to_owned(),
            sha256: "deadbeef".to_owned(),
            total_bytes: 6_000,
            total_lines: 40,
            summary_1line: "spilled doc".to_owned(),
            created_at_ms: Some(1_700_000_001_500),
        })
        .unwrap();

        db.create_loop_run(CreateLoopRunRequest {
            run_id: "loop-done-1".to_owned(),
            session_id: None,
            mode: LoopMode::Explore,
            status: Some(LoopStatus::Running),
            max_steps: 4,
            active_step_token_cap: 12_288,
            static_prefix_sha256: "def456".to_owned(),
            working_memory_json: r#"{"goal_anchor":"completed explore"}"#.to_owned(),
            created_at_ms: Some(1_700_000_002_000),
        })
        .unwrap();
        db.finish_loop_run(FinishLoopRunRequest {
            run_id: "loop-done-1".to_owned(),
            status: LoopStatus::Completed,
            expected_version: None,
            rot_score: Some(10),
            avg_kv_hit_rate_bps: Some(7_500),
            halt_reason: None,
            hitl_item_id: None,
            finished_at_ms: Some(1_700_000_003_000),
        })
        .unwrap();
    }

    // loop list --json
    let list_out = rusty_ai()
        .args(["loop", "list", "--db", db_str, "--json"])
        .output()
        .unwrap();
    assert!(list_out.status.success(), "{}", String::from_utf8_lossy(&list_out.stderr));
    let listed: Value = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(listed.as_array().unwrap().len(), 2);

    // loop list --mode explore --status completed --json
    let filt_out = rusty_ai()
        .args([
            "loop", "list", "--db", db_str, "--mode", "explore", "--status", "completed", "--json",
        ])
        .output()
        .unwrap();
    assert!(filt_out.status.success(), "{}", String::from_utf8_lossy(&filt_out.stderr));
    let filtered: Value = serde_json::from_slice(&filt_out.stdout).unwrap();
    assert_eq!(filtered.as_array().unwrap().len(), 1);
    assert_eq!(filtered[0]["run_id"], "loop-done-1");

    // loop status --json
    let status_out = rusty_ai()
        .args(["loop", "status", "--db", db_str, "--json"])
        .output()
        .unwrap();
    assert!(status_out.status.success(), "{}", String::from_utf8_lossy(&status_out.stderr));
    let status_val: Value = serde_json::from_slice(&status_out.stdout).unwrap();
    assert_eq!(status_val["total_runs"], 2);
    assert_eq!(status_val["counts_by_status"]["paused_hitl"], 1);
    assert_eq!(status_val["counts_by_status"]["completed"], 1);
    assert_eq!(status_val["avg_kv_hit_rate_bps"], 7_500);
    assert_eq!(status_val["avg_rot_score"], 10.0);

    // loop inspect <paused_id> --json
    let insp_out = rusty_ai()
        .args(["loop", "inspect", "loop-paused-1", "--db", db_str, "--json"])
        .output()
        .unwrap();
    assert!(insp_out.status.success(), "{}", String::from_utf8_lossy(&insp_out.stderr));
    let insp_val: Value = serde_json::from_slice(&insp_out.stdout).unwrap();
    assert_eq!(insp_val["run"]["run_id"], "loop-paused-1");
    assert_eq!(insp_val["working_memory"]["goal_anchor"], "verify cli resume");
    assert_eq!(insp_val["steps"].as_array().unwrap().len(), 1);
    assert_eq!(insp_val["artifacts"].as_array().unwrap().len(), 1);

    // loop resume <paused_id> --json
    let res_out = rusty_ai()
        .args(["loop", "resume", "loop-paused-1", "--db", db_str, "--json"])
        .output()
        .unwrap();
    assert!(res_out.status.success(), "{}", String::from_utf8_lossy(&res_out.stderr));
    let res_val: Value = serde_json::from_slice(&res_out.stdout).unwrap();
    assert_eq!(res_val["resumed"], true);
    assert_eq!(res_val["previous_status"], "paused_hitl");
    assert_eq!(res_val["run"]["status"], "running");
    assert_eq!(res_val["run"]["version"], 2);

    // Negative: inspect nonexistent exits non-zero.
    let miss_out = rusty_ai()
        .args(["loop", "inspect", "nonexistent", "--db", db_str])
        .output()
        .unwrap();
    assert!(!miss_out.status.success(), "expected non-zero exit for missing run");
    assert!(
        String::from_utf8_lossy(&miss_out.stderr)
            .to_ascii_lowercase()
            .contains("not found")
    );

    // Negative: resume completed run exits non-zero with clear message.
    let done_res = rusty_ai()
        .args(["loop", "resume", "loop-done-1", "--db", db_str])
        .output()
        .unwrap();
    assert!(!done_res.status.success(), "expected non-zero exit resuming completed run");
    let done_err = String::from_utf8_lossy(&done_res.stderr).to_ascii_lowercase();
    assert!(
        done_err.contains("completed") || done_err.contains("non-resumable"),
        "unexpected stderr: {done_err}"
    );
}

#[test]
fn trace_export_promptfoo_emits_deduped_redacted_yaml() {
    use rusty_ai_db::{InsertTraceRequest, StateDb, TagTraceRequest, TraceTagKind};

    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("state.db");
    let out_yaml = temp.path().join("promptfoo-export.yaml");
    let fake_secret = ["sk", "-", "ant", "-", "api03", "-", "CLIPROMPTFOOSECRET111222"].concat();

    {
        let mut db = StateDb::open(&db_path).unwrap();
        let t = db
            .insert_trace(InsertTraceRequest {
                created_at_ms: Some(1_700_000_000_000),
                session_id: Some("cli-pf-1".to_owned()),
                source: "proxy".to_owned(),
                model: Some("local".to_owned()),
                endpoint: None,
                request_json: Some(
                    serde_json::json!({
                        "messages": [{
                            "role": "user",
                            "content": format!("Quote \"hi\": ok\ntoken={fake_secret}")
                        }]
                    })
                    .to_string(),
                ),
                response_text: Some(format!("Acknowledged cleanly. leaked={fake_secret}")),
                tool_calls_json: None,
                prompt_tokens: Some(80),
                completion_tokens: Some(20),
                ttft_ms: Some(10),
                total_ms: Some(45),
                free_vram_mib: None,
                truncated: false,
                status: "ok".to_owned(),
                error_text: None,
                loop_run_id: Some("loop-cli-pf".to_owned()),
                step_index: Some(0),
                cached_tokens: Some(64),
                prompt_ms: Some(8),
                predicted_ms: Some(37),
            })
            .unwrap();
        db.tag_trace(TagTraceRequest {
            trace_id: t.id,
            tag: TraceTagKind::Gold,
            edited_response: None,
            note: Some("cli promptfoo export".to_owned()),
        })
        .unwrap();
    }

    let first = rusty_ai()
        .args([
            "trace",
            "export",
            "--db",
            db_path.to_str().unwrap(),
            "--out",
            out_yaml.to_str().unwrap(),
            "--tag",
            "gold",
            "--format",
            "promptfoo",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));
    let sum1: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(sum1["format"], "promptfoo");
    assert_eq!(sum1["exported"], 1);
    assert_eq!(sum1["skipped_duplicate"], 0);

    let yaml = fs::read_to_string(&out_yaml).unwrap();
    assert!(!yaml.contains(&fake_secret), "exported YAML leaked raw secret");
    assert!(yaml.contains("loop-cli-pf"));
    assert!(yaml.contains("cached_tokens: 64"));
    assert!(yaml.contains("trace_id:"));

    // Second run deduplicates cleanly.
    let second = rusty_ai()
        .args([
            "trace",
            "export",
            "--db",
            db_path.to_str().unwrap(),
            "--out",
            out_yaml.to_str().unwrap(),
            "--tag",
            "gold",
            "--format",
            "promptfoo",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(second.status.success(), "{}", String::from_utf8_lossy(&second.stderr));
    let sum2: Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(sum2["exported"], 0);
    assert_eq!(sum2["skipped_duplicate"], 1);
}
