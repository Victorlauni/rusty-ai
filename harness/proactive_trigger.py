#!/usr/bin/env python3
"""Cross-platform proactive trigger for Windows Task Scheduler, Linux cron, or systemd timers.

Strictly read-only / proposal-only with DSH_CUA_CONSENT=elicit and CUDA_VISIBLE_DEVICES="".
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = AGENT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _common import load_dotenv  # noqa: E402

MODE_PROMPTS = {
    "morning-brief": (
        "Run the daily-proactive-brief skill in read-only mode. Summarize system health, "
        "pending HITL approvals, and top 3 recommended next steps without making any changes."
    ),
    "evening-review": (
        "Run the hitl-feedback-triage skill in proposal-only mode. Report candidate SFT/DPO pairs "
        "and any safety drift without running training or editing agent-release.yaml."
    ),
}


def _append_log(log_file: Path, message: str) -> None:
    stamp = datetime.now().isoformat(timespec="seconds")
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(f"[{stamp}] {message}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="SUIAI cross-platform proactive trigger")
    parser.add_argument("--mode", choices=tuple(MODE_PROMPTS.keys()), required=True)
    parser.add_argument("--agent-root", default=str(AGENT_ROOT))
    args = parser.parse_args()

    # Enforce per-app Computer Use approval gate and CPU-only wrapper
    os.environ["DSH_CUA_CONSENT"] = "elicit"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    agent_root = Path(args.agent_root).resolve()
    load_dotenv(agent_root)

    log_dir = agent_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    date_stamp = datetime.now().strftime("%Y-%m-%d")
    log_file = log_dir / f"{args.mode}-{date_stamp}.log"

    host = os.environ.get("LLAMA_HOST", "127.0.0.1")
    port = os.environ.get("LLAMA_PORT", "8080")
    health_url = f"http://{host}:{port}/health"

    try:
        with urllib.request.urlopen(health_url, timeout=3) as resp:
            if resp.status != 200:
                _append_log(log_file, f"Inference health returned HTTP {resp.status}; skipping {args.mode}.")
                return 0
    except Exception:
        _append_log(log_file, f"Inference server offline at {health_url}; skipping {args.mode}.")
        return 0

    dsh_bin = shutil.which("dsh")
    if not dsh_bin:
        _append_log(log_file, f"dsh CLI not installed yet; skipping {args.mode}.")
        return 0

    prompt = MODE_PROMPTS[args.mode]
    with log_file.open("a", encoding="utf-8") as fh:
        proc = subprocess.run(
            [dsh_bin, "--profile", "headless", prompt],
            stdout=fh,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
