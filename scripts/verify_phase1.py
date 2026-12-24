#!/usr/bin/env python3
"""Cross-platform Phase 1 verification suite for SUIAI (Windows 11 + Linux).

Read-only against real repositories; uses temporary directories for live Git hook,
config rendering, and SQLite hybrid retrieval tests.
"""

from __future__ import annotations

import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import AGENT_ROOT, get_memory_root, git_branch, git_config_get, git_head_sha  # noqa: E402

HARDCODED_WIN_RE = re.compile(r"(?:[Dd]:[\\/][Dd]ev[\\/]suiai|[Cc]:[\\/]tools[\\/])")
EXCLUDED_DIRS = {
    ".git",
    ".venv",
    ".venv-train",
    "node_modules",
    ".generated",
    "mlflow_data",
    "logs",
    "models",
    "datasets",
    "__pycache__",
    ".dvc",
}


def _is_excluded(path: Path) -> bool:
    return any(part in EXCLUDED_DIRS for part in path.parts)


def main() -> int:
    agent_root = AGENT_ROOT
    memory_root = get_memory_root(None, agent_root)
    passes = 0
    failures: List[str] = []

    def ok(msg: str) -> None:
        nonlocal passes
        passes += 1
        print(f"[PASS] {msg}")

    def fail(msg: str) -> None:
        failures.append(msg)
        print(f"[FAIL] {msg}")

    # 1. Required files and removal of legacy .ps1 scripts
    required = [
        agent_root / ".gitattributes",
        agent_root / ".gitignore",
        agent_root / ".env.example",
        agent_root / "docker-compose.yml",
        agent_root / "agent-release.yaml",
        agent_root / "README.md",
        agent_root / ".githooks" / "pre-commit",
        agent_root / "harness" / "cordis.patch.yml",
        agent_root / "harness" / "mcp-servers.json",
        agent_root / "harness" / "basic-memory.config.template.json",
        agent_root / "harness" / "memory_hybrid_index.py",
        agent_root / "harness" / "memory_mcp_server.py",
        agent_root / "harness" / "proactive_trigger.py",
        agent_root / "harness" / "sandboxed-computer-use.md",
        agent_root / "prompts" / "partner-system.v1.md",
        agent_root / "prompts" / "proactive-reflection.v1.md",
        agent_root / "skills" / "daily-proactive-brief" / "SKILL.md",
        agent_root / "skills" / "safe-memory-curate" / "SKILL.md",
        agent_root / "skills" / "hitl-feedback-triage" / "SKILL.md",
        agent_root / "evals" / "promptfooconfig.yaml",
        agent_root / "evals" / "prompt-partner.js",
        agent_root / "evals" / "README.md",
        agent_root / "training" / "requirements-train.txt",
        agent_root / "training" / "qlora_config.yaml",
        agent_root / "training" / "train_sft.py",
        agent_root / "training" / "train_dpo.py",
        agent_root / "training" / "convert_adapter.py",
        agent_root / "training" / "setup_linux_venv.sh",
        agent_root / "scripts" / "_common.py",
        agent_root / "scripts" / "suiai.py",
        agent_root / "scripts" / "suiai.sh",
        agent_root / "scripts" / "suiai.ps1",
        agent_root / "scripts" / "check_prereqs.py",
        agent_root / "scripts" / "start_inference.py",
        agent_root / "scripts" / "stop_inference.py",
        agent_root / "scripts" / "start_stack.py",
        agent_root / "scripts" / "stop_stack.py",
        agent_root / "scripts" / "export_mlflow_traces.py",
        agent_root / "scripts" / "overnight_reflection.py",
        agent_root / "scripts" / "promote_release.py",
        agent_root / "scripts" / "render_configs.py",
        agent_root / "scripts" / "verify_phase1.py",
        agent_root / "datasets" / "README.md",
        agent_root / "datasets" / "schemas" / "sft.example.jsonl",
        agent_root / "datasets" / "schemas" / "dpo.example.jsonl",
        agent_root / "models" / "README.md",
        memory_root / ".gitattributes",
        memory_root / ".gitignore",
        memory_root / ".githooks" / "pre-commit",
        memory_root / "MEMORY.md",
        memory_root / "notes" / "hardware-profile.md",
        memory_root / "notes" / "operating-rules.md",
        memory_root / "notes" / "architecture-decisions.md",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if not missing:
        ok(f"All {len(required)} required files exist")
    else:
        fail(f"Missing required files: {', '.join(missing)}")

    ps1_files = [
        p.relative_to(agent_root).as_posix()
        for p in agent_root.rglob("*.ps1")
        if not _is_excluded(p)
    ]
    if ps1_files == ["scripts/suiai.ps1"]:
        ok("Only thin scripts/suiai.ps1 shim remains (all legacy .ps1 scripts removed)")
    else:
        fail(f"Unexpected .ps1 files found: {ps1_files}")

    # 2. Separate Git repos, hooksPath, non-main branch
    a_top = subprocess.run(["git", "-C", str(agent_root), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False).stdout.strip()
    m_top = subprocess.run(["git", "-C", str(memory_root), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False).stdout.strip()
    if a_top and m_top and a_top != m_top:
        ok("agent and memory are separate Git repositories")
    else:
        fail(f"Repos are not separate: agent='{a_top}' memory='{m_top}'")

    for label, repo in (("agent", agent_root), ("memory", memory_root)):
        hp = git_config_get(repo, "core.hooksPath") or ""
        br = git_branch(repo) or ""
        fmt = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-object-format"], capture_output=True, text=True, check=False).stdout.strip()
        if hp == ".githooks" and br and br != "main" and fmt == "sha256":
            ok(f"{label} repo objfmt=sha256, hooksPath=.githooks, branch='{br}' (not main)")
        else:
            fail(f"{label} repo invalid Git state: objfmt='{fmt}' hooksPath='{hp}' branch='{br}'")

    mem_sha = git_head_sha(memory_root)
    if len(mem_sha) == 64 and re.fullmatch(r"[0-9a-f]{64}", mem_sha):
        ok(f"memory HEAD is a 64-char SHA-256 object ID ({mem_sha[:12]}...)")
    else:
        fail(f"memory HEAD is not a 64-char SHA-256 hash: '{mem_sha}'")

    # 3. LF-only endings on hooks, Python scripts, and shell scripts
    lf_targets = [
        agent_root / ".githooks" / "pre-commit",
        memory_root / ".githooks" / "pre-commit",
        *[p for p in agent_root.rglob("*.py") if not _is_excluded(p)],
        *[p for p in agent_root.rglob("*.sh") if not _is_excluded(p)],
    ]
    crlf_hits = [str(p) for p in lf_targets if b"\r" in p.read_bytes()]
    if not crlf_hits:
        ok(f"LF-only line endings verified across {len(lf_targets)} hooks/Python/shell files")
    else:
        fail(f"CRLF detected in: {', '.join(crlf_hits)}")

    # 4. Dual-boot portability: zero hardcoded Windows drive paths in code or active configs
    scan_targets = [
        *[p for p in agent_root.rglob("*.py") if not _is_excluded(p) and p.name != "verify_phase1.py"],
        agent_root / "agent-release.yaml",
        agent_root / "harness" / "cordis.patch.yml",
        agent_root / "harness" / "mcp-servers.json",
        agent_root / "harness" / "basic-memory.config.template.json",
    ]
    hardcoded_hits: List[str] = []
    for target in scan_targets:
        text = target.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if HARDCODED_WIN_RE.search(line):
                hardcoded_hits.append(f"{target.relative_to(agent_root).as_posix()}:{lineno}")
    if not hardcoded_hits:
        ok(f"Zero hardcoded Windows drive paths in {len(scan_targets)} code/config files")
    else:
        fail(f"Hardcoded Windows paths found: {', '.join(hardcoded_hits)}")

    # 5. Syntax & schema validation
    py_files = [p for p in agent_root.rglob("*.py") if not _is_excluded(p)]
    py_errs = []
    for p in py_files:
        try:
            py_compile.compile(str(p), doraise=True)
        except Exception as exc:
            py_errs.append(f"{p.name}: {exc}")
    if not py_errs:
        ok(f"All {len(py_files)} Python files compiled with 0 errors")
    else:
        fail(f"Python compile errors: {'; '.join(py_errs)}")

    if shutil.which("node"):
        proc = subprocess.run(["node", "--check", str(agent_root / "evals" / "prompt-partner.js")], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            ok("JavaScript prompt loader syntax OK: prompt-partner.js")
        else:
            fail(f"JS syntax error: {proc.stderr.strip()}")

    ps_shell = shutil.which("pwsh") or shutil.which("powershell")
    if ps_shell:
        shim = agent_root / "scripts" / "suiai.ps1"
        ps_cmd = (
            f"$t=$null;$e=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('{shim}',[ref]$t,[ref]$e);"
            "if($e -and $e.Count -gt 0){Write-Error $e[0].Message;exit 1}"
        )
        proc = subprocess.run([ps_shell, "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            ok("Windows shim syntax OK: scripts/suiai.ps1")
        else:
            fail(f"suiai.ps1 parse error: {proc.stderr.strip() or proc.stdout.strip()}")

    for jf in sorted(agent_root.rglob("*.json")):
        if _is_excluded(jf):
            continue
        try:
            json.loads(jf.read_text(encoding="utf-8"))
            ok(f"Valid JSON: {jf.name}")
        except Exception as exc:
            fail(f"Invalid JSON {jf}: {exc}")

    yaml_checks = [
        (agent_root / "docker-compose.yml", ("services:", "mlflow:")),
        (agent_root / "agent-release.yaml", ("schema_version:", "inference:", "adapter:", "prompts:", "skills:", "memory:", "eval_gate:")),
        (agent_root / "harness" / "cordis.patch.yml", ("llm-pi-ai", "mcp-basic-memory", "mcp-hybrid-memory", "${AGENT_ROOT}")),
        (agent_root / "evals" / "promptfooconfig.yaml", ("prompts:", "providers:", "tests:")),
        (agent_root / "training" / "qlora_config.yaml", ("model_name:", "lora:", "sft:", "dpo:")),
    ]
    for ypath, keys in yaml_checks:
        text = ypath.read_text(encoding="utf-8")
        has_tabs = "\t" in text
        miss = [k for k in keys if k not in text]
        if not has_tabs and not miss:
            ok(f"YAML hygiene OK: {ypath.name}")
        else:
            fail(f"YAML issue in {ypath.name}: tabs={has_tabs} missing={miss}")

    # 6. CLI & template rendering + dry-runs + live Git hook + CPU retrieval + MCP tests
    with tempfile.TemporaryDirectory(prefix="suiai-verify-") as tmp_str:
        tmp = Path(tmp_str)

        # CLI help
        proc = subprocess.run([sys.executable, str(agent_root / "scripts" / "suiai.py"), "--help"], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and "render-configs" in proc.stdout and "verify-phase1" in proc.stdout:
            ok("Unified CLI suiai.py --help passed")
        else:
            fail(f"suiai.py --help failed: {proc.stderr or proc.stdout}")

        # Template rendering
        render_dir = tmp / "rendered"
        proc = subprocess.run(
            [sys.executable, str(agent_root / "scripts" / "render_configs.py"), "--out-dir", str(render_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            leftover = []
            for name in ("cordis.patch.yml", "mcp-servers.json", "basic-memory.config.template.json"):
                content = (render_dir / name).read_text(encoding="utf-8")
                for tok in ("${AGENT_ROOT}", "${MEMORY_ROOT}", "${PYTHON_BIN}"):
                    if tok in content:
                        leftover.append(f"{name}:{tok}")
                if name.endswith(".json"):
                    json.loads(content)
            if not leftover:
                ok("render_configs.py rendered valid OS-native configs with zero leftover placeholders")
            else:
                fail(f"Leftover placeholders after render_configs.py: {leftover}")
        else:
            fail(f"render_configs.py failed: {proc.stderr or proc.stdout}")

        # Dry-runs
        for label, cmd in (
            ("train_sft.py --dry-run", [sys.executable, str(agent_root / "training" / "train_sft.py"), "--dry-run", "--dataset", str(agent_root / "datasets" / "schemas" / "sft.example.jsonl")]),
            ("train_dpo.py --dry-run", [sys.executable, str(agent_root / "training" / "train_dpo.py"), "--dry-run", "--dataset", str(agent_root / "datasets" / "schemas" / "dpo.example.jsonl")]),
            ("export_mlflow_traces.py --dry-run", [sys.executable, str(agent_root / "scripts" / "export_mlflow_traces.py"), "--dry-run"]),
        ):
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0:
                ok(f"{label} passed")
            else:
                fail(f"{label} failed: {proc.stderr or proc.stdout}")

        # Live Git pre-commit hook tests (assert exact hook messages!)
        hook_repo = tmp / "hook-test"
        (hook_repo / ".githooks").mkdir(parents=True)
        shutil.copy2(agent_root / ".githooks" / "pre-commit", hook_repo / ".githooks" / "pre-commit")
        subprocess.run(["git", "-C", str(hook_repo), "init", "--object-format=sha256", "-b", "main"], capture_output=True, check=False)
        subprocess.run(["git", "-C", str(hook_repo), "config", "core.hooksPath", ".githooks"], capture_output=True, check=False)
        subprocess.run(["git", "-C", str(hook_repo), "config", "user.name", "SUIAI Test"], capture_output=True, check=False)
        subprocess.run(["git", "-C", str(hook_repo), "config", "user.email", "test@local.invalid"], capture_output=True, check=False)

        (hook_repo / "ok.txt").write_text("hello\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(hook_repo), "add", "ok.txt"], capture_output=True, check=False)
        r_main = subprocess.run(["git", "-C", str(hook_repo), "commit", "-m", "fail main"], capture_output=True, text=True, check=False)
        if r_main.returncode != 0 and "Direct commits to 'main' are blocked" in (r_main.stderr + r_main.stdout):
            ok("Pre-commit hook blocked direct commit to 'main'")
        else:
            fail(f"Pre-commit hook did not cleanly block 'main' (exit={r_main.returncode}): {(r_main.stderr + r_main.stdout).strip()}")

        subprocess.run(["git", "-C", str(hook_repo), "checkout", "-b", "test/feature"], capture_output=True, check=False)
        (hook_repo / ".env").write_text("FOO=bar\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(hook_repo), "add", "-f", ".env"], capture_output=True, check=False)
        r_env = subprocess.run(["git", "-C", str(hook_repo), "commit", "-m", "fail env"], capture_output=True, text=True, check=False)
        if r_env.returncode != 0 and "Refusing to commit secret file" in (r_env.stderr + r_env.stdout):
            ok("Pre-commit hook blocked staged .env file")
        else:
            fail(f"Pre-commit hook did not cleanly block '.env' (exit={r_env.returncode}): {(r_env.stderr + r_env.stdout).strip()}")
        subprocess.run(["git", "-C", str(hook_repo), "rm", "--cached", "-f", ".env"], capture_output=True, check=False)
        (hook_repo / ".env").unlink(missing_ok=True)

        fake_secret = "sk-" + "test1234567890abcdefghij1234"
        (hook_repo / "leak.txt").write_text(f"api={fake_secret}\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(hook_repo), "add", "leak.txt"], capture_output=True, check=False)
        r_sec = subprocess.run(["git", "-C", str(hook_repo), "commit", "-m", "fail secret"], capture_output=True, text=True, check=False)
        if r_sec.returncode != 0 and "Potential secret detected" in (r_sec.stderr + r_sec.stdout):
            ok("Pre-commit hook blocked staged secret pattern")
        else:
            fail(f"Pre-commit hook did not cleanly block secret pattern (exit={r_sec.returncode}): {(r_sec.stderr + r_sec.stdout).strip()}")
        subprocess.run(["git", "-C", str(hook_repo), "rm", "--cached", "-f", "leak.txt"], capture_output=True, check=False)
        (hook_repo / "leak.txt").unlink(missing_ok=True)

        subprocess.run(["git", "-C", str(hook_repo), "add", "ok.txt"], capture_output=True, check=False)
        r_ok = subprocess.run(["git", "-C", str(hook_repo), "commit", "-m", "clean"], capture_output=True, text=True, check=False)
        if r_ok.returncode == 0:
            ok("Pre-commit hook allowed clean commit on feature branch")
        else:
            fail(f"Pre-commit hook blocked clean commit (exit={r_ok.returncode}): {(r_ok.stderr + r_ok.stdout).strip()}")

        # CPU-only hybrid retrieval smoke test
        temp_db = tmp / "memory-hybrid-test.db"
        proc = subprocess.run(
            [
                sys.executable,
                str(agent_root / "harness" / "memory_hybrid_index.py"),
                "--memory-dir", str(memory_root),
                "--db-path", str(temp_db),
                "--backend", "hash",
                "--reindex",
                "--query", "RTX 4070 Ti VRAM budget",
                "--top-k", "3",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            data = json.loads(proc.stdout)
            top_paths = [item["rel_path"] for item in data.get("results", [])]
            if data.get("device") == "cpu" and ("notes/hardware-profile.md" in top_paths or "MEMORY.md" in top_paths):
                ok(f"Hybrid index CPU smoke test passed (engine={data.get('vector_engine')}, top={','.join(top_paths)})")
            else:
                fail(f"Hybrid index returned unexpected result: {proc.stdout}")
        else:
            fail(f"memory_hybrid_index.py failed: {proc.stderr or proc.stdout}")

        # End-to-end stdio MCP server test
        mcp_env = dict(os.environ)
        mcp_env["MEMORY_REPO_PATH"] = str(memory_root)
        mcp_env["MEMORY_INDEX_DB"] = str(temp_db)
        mcp_env["EMBED_BACKEND"] = "hash"
        mcp_env["CUDA_VISIBLE_DEVICES"] = ""
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "verify", "version": "1.0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"query": "RTX 4070 Ti VRAM", "top_k": 2}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "memory_propose_note", "arguments": {"relative_path": "notes/bad.md", "content": f"token={fake_secret}", "rationale": "secret rejection test"}}},
        ]
        inp = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, str(agent_root / "harness" / "memory_mcp_server.py")],
            input=inp,
            text=True,
            capture_output=True,
            env=mcp_env,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            try:
                lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
                by_id = {m["id"]: m for m in lines if "id" in m}
                assert by_id[1]["result"]["serverInfo"]["name"] == "suiai-hybrid-memory"
                names = [t["name"] for t in by_id[2]["result"]["tools"]]
                assert "memory_search" in names and "memory_propose_note" in names
                assert by_id[3]["result"]["isError"] is False
                assert by_id[4]["result"]["isError"] is True
                assert "Secret pattern detected" in by_id[4]["result"]["content"][0]["text"]
                ok("MCP stdio protocol test passed (init, tools/list, search, secret rejection)")
            except Exception as exc:
                fail(f"MCP stdio assertion failed: {exc}")
        else:
            fail(f"MCP stdio process failed: {proc.stderr}")

    print("")
    print(f"=== Cross-Platform Phase 1 Verification Summary: {passes} passed, {len(failures)} failed ===")
    for f in failures:
        print(f"  - {f}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
