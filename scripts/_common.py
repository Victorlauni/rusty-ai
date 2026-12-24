#!/usr/bin/env python3
"""Shared cross-platform (Windows 11 + Linux) stdlib utilities for SUIAI scripts."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Dict, Optional

AGENT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MEMORY_ROOT = AGENT_ROOT.parent / "memory"

ENV_LINE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
YAML_SECTION_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):\s*$")


def is_windows() -> bool:
    return os.name == "nt"


def load_dotenv(agent_root: Path = AGENT_ROOT) -> None:
    """Load .env values into os.environ without overriding explicit env vars."""
    env_file = agent_root / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = ENV_LINE_RE.match(raw)
        if not match:
            continue
        key, val = match.group(1), match.group(2).strip()
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            val = val[1:-1]
        if key not in os.environ:
            expanded = os.path.expanduser(os.path.expandvars(val))
            os.environ[key] = expanded


def resolve_repo_path(raw: str, base: Path = AGENT_ROOT) -> Path:
    """Expand env vars/~ and resolve relative paths against base."""
    expanded = os.path.expanduser(os.path.expandvars(raw.strip()))
    path = Path(expanded)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def get_memory_root(override: Optional[str] = None, agent_root: Path = AGENT_ROOT) -> Path:
    if override:
        return resolve_repo_path(override, base=agent_root)
    env_val = os.environ.get("MEMORY_REPO_PATH", "").strip()
    if env_val:
        return resolve_repo_path(env_val, base=agent_root)
    return (agent_root.parent / "memory").resolve()


def find_llama_server(explicit: Optional[str] = None, agent_root: Path = AGENT_ROOT) -> Optional[Path]:
    """Locate llama-server binary cross-platform (Windows .exe or Linux binary)."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    env_bin = os.environ.get("LLAMA_SERVER_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)
    for item in candidates:
        p = resolve_repo_path(item, base=agent_root)
        if p.is_file():
            return p
    which = shutil.which("llama-server")
    if which:
        return Path(which).resolve()
    return None


def read_release_value(yaml_path: Path, section: str, key: str, default: str = "") -> str:
    """Pure-stdlib section/key reader for agent-release.yaml (no PyYAML required)."""
    if not yaml_path.is_file():
        return default
    in_section = False
    key_re = re.compile(rf"^\s+{re.escape(key)}:\s*(.+?)\s*$")
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        sec_match = YAML_SECTION_RE.match(line)
        if sec_match:
            in_section = sec_match.group(1) == section
            continue
        if in_section:
            km = key_re.match(line)
            if km:
                val = km.group(1).strip()
                if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                    return val[1:-1]
                return val
    return default


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def query_gpu_vram() -> Optional[Dict[str, object]]:
    """Query NVIDIA GPU VRAM via nvidia-smi identically on Windows and Linux."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        res = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        first_line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            return None
        return {
            "name": parts[0],
            "total_mib": int(re.sub(r"[^0-9]", "", parts[1]) or "0"),
            "used_mib": int(re.sub(r"[^0-9]", "", parts[2]) or "0"),
            "free_mib": int(re.sub(r"[^0-9]", "", parts[3]) or "0"),
            "driver": parts[4],
        }
    except Exception:
        return None


def pid_file_path(agent_root: Path = AGENT_ROOT) -> Path:
    return agent_root / "logs" / "llama-server.pid"


def is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if is_windows():
        try:
            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return str(pid) in res.stdout
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def terminate_pid(pid: int) -> bool:
    if pid <= 0:
        return False
    if is_windows():
        res = subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    try:
        os.kill(pid, signal.SIGTERM)
        return True
    except OSError:
        return False


def git_branch(repo_path: Path) -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_path), "symbolic-ref", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
        return None
    except Exception:
        return None


def git_head_sha(repo_path: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
        return "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def git_status_short(repo_path: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_path), "status", "--short"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
        return ""
    except Exception:
        return ""


def git_config_get(repo_path: Path, key: str) -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_path), "config", "--get", key],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
        return None
    except Exception:
        return None
