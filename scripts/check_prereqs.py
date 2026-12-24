#!/usr/bin/env python3
"""Read-only dual-boot (Windows 11 + Linux) prerequisite audit for SUIAI."""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    AGENT_ROOT,
    find_llama_server,
    get_memory_root,
    git_branch,
    git_config_get,
    is_windows,
    load_dotenv,
    query_gpu_vram,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="SUIAI cross-platform prerequisite audit")
    parser.add_argument("--agent-root", default=str(AGENT_ROOT))
    parser.add_argument("--memory-root", default=None)
    args = parser.parse_args()

    agent_root = Path(args.agent_root).resolve()
    load_dotenv(agent_root)
    memory_root = get_memory_root(args.memory_root, agent_root)

    rows: List[Tuple[str, str, str, str]] = []

    def add(area: str, item: str, status: str, detail: str) -> None:
        rows.append((area, item, status, detail))

    venv_bin_dir = agent_root / ".venv" / ("Scripts" if is_windows() else "bin")
    local_llama_dir = agent_root.parent / ".tools" / "llama.cpp"

    def check_tool(area: str, name: str, needed_for: str) -> None:
        if name == "llama-server":
            found_llama = find_llama_server(None, agent_root)
            if found_llama:
                add(area, name, "OK", str(found_llama))
                return
            for cand in (local_llama_dir / "llama-server.exe", local_llama_dir / "llama-server"):
                if cand.is_file():
                    add(area, name, "OK", str(cand))
                    return
        found = shutil.which(name)
        if not found and venv_bin_dir.is_dir():
            for ext in ((".exe", ".cmd", ".bat", "") if is_windows() else ("",)):
                cand = venv_bin_dir / f"{name}{ext}"
                if cand.is_file():
                    found = str(cand)
                    break
        if found:
            add(area, name, "OK", found)
        else:
            add(area, name, "MISSING", f"Needed for {needed_for} (Phase 2)")

    add("System", "OS", "OK", f"{platform.system()} {platform.release()} ({platform.machine()})")
    add("System", "Python", "OK", f"{platform.python_version()} ({sys.executable})")

    gpu = query_gpu_vram()
    if gpu:
        vram_st = "OK" if int(gpu["free_mib"]) >= 9000 else "WARN"
        add(
            "Hardware",
            "NVIDIA GPU",
            vram_st,
            f"{gpu['name']}, {gpu['total_mib']} MiB total, {gpu['free_mib']} MiB free, driver {gpu['driver']}",
        )
    else:
        add("Hardware", "NVIDIA GPU", "WARN", "nvidia-smi not found or unavailable")

    check_tool("Runtime", "git", "version control & hooks")
    check_tool("Runtime", "uv", "fast venvs & uvx MCP servers")
    check_tool("Runtime", "node", "dsh & promptfoo")
    check_tool("Runtime", "npx", "promptfoo eval runner")
    check_tool("Runtime", "docker", "MLflow Compose stack")

    if is_windows():
        check_tool("OS-Opt", "pwsh", "optional PowerShell 7+ ergonomics")
        check_tool("OS-Opt", "wsl", "optional WSL2 fallback / NOCA operator")
    else:
        check_tool("OS-Opt", "systemctl", "optional systemd user timers")
        check_tool("OS-Opt", "crontab", "optional cron scheduling")

    check_tool("Stack", "llama-server", "CUDA GGUF inference")
    check_tool("Stack", "dsh", "DeepSeek Harness & CUA")
    check_tool("Stack", "dvc", "dataset & adapter versioning")
    check_tool("Stack", "basic-memory", "Basic Memory MCP server")
    check_tool("Stack", "promptfoo", "regression eval gate")

    # SQLite FTS5
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        conn.close()
        add("Python", "sqlite3 FTS5", "OK", f"SQLite {sqlite3.sqlite_version}")
    except Exception as exc:
        add("Python", "sqlite3 FTS5", "MISSING", str(exc))

    for mod in ("yaml", "sqlite_vec", "sentence_transformers", "mlflow"):
        if importlib.util.find_spec(mod) is not None:
            add("Python", mod, "OK", "installed")
        else:
            add("Python", mod, "DEFERRED", "install in dedicated venv (Phase 2)")

    # Docker daemon check (graceful under sandbox)
    if shutil.which("docker"):
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                add("Services", "Docker daemon", "OK", f"Engine {proc.stdout.strip()}")
            else:
                add("Services", "Docker daemon", "WARN", "Unavailable or access restricted in this session")
        except Exception as exc:
            add("Services", "Docker daemon", "WARN", f"Check failed: {exc}")

    for label, repo in (("agent repo", agent_root), ("memory repo", memory_root)):
        if (repo / ".git").exists():
            hooks = git_config_get(repo, "core.hooksPath") or ""
            br = git_branch(repo) or "DETACHED"
            fmt_proc = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "--show-object-format"],
                capture_output=True,
                text=True,
                check=False,
            )
            objfmt = fmt_proc.stdout.strip() if fmt_proc.returncode == 0 else "unknown"
            st = "OK" if hooks == ".githooks" and br != "main" and objfmt == "sha256" else "WARN"
            add("Repos", label, st, f"objfmt={objfmt} branch={br} hooksPath={hooks} path={repo}")
        else:
            add("Repos", label, "MISSING", f"Not initialized at {repo}")

    env_path = agent_root / ".env"
    add("Config", ".env", "OK" if env_path.is_file() else "INFO", "present (untracked)" if env_path.is_file() else "copy from .env.example in Phase 2")

    model_env = os.environ.get("LLAMA_MODEL_PATH", "").strip()
    model_path = Path(model_env) if model_env else (agent_root / "models" / "base" / "Qwen3.5-9B-Q5_K_M.gguf")
    if not model_path.is_absolute():
        model_path = (agent_root / model_path).resolve()
    add(
        "Weights",
        "Qwen3.5-9B Q5_K_M",
        "OK" if model_path.is_file() else "DEFERRED",
        str(model_path) if model_path.is_file() else "download in Phase 2 after confirmation",
    )

    print("=== SUIAI Cross-Platform Prerequisite Audit ===")
    w_area = max(len(r[0]) for r in rows)
    w_item = max(len(r[1]) for r in rows)
    w_stat = max(len(r[2]) for r in rows)
    print(f"{'Area':<{w_area}}  {'Item':<{w_item}}  {'Status':<{w_stat}}  Detail")
    print(f"{'-' * w_area}  {'-' * w_item}  {'-' * w_stat}  ------")
    for area, item, status, detail in rows:
        print(f"{area:<{w_area}}  {item:<{w_item}}  {status:<{w_stat}}  {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
