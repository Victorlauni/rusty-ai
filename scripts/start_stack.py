#!/usr/bin/env python3
"""Start local SUIAI stack: CPU-only MLflow (Docker Compose) + llama-server."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import AGENT_ROOT  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Start SUIAI MLflow + inference stack")
    parser.add_argument("--agent-root", default=str(AGENT_ROOT))
    parser.add_argument("--skip-mlflow", action="store_true")
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    agent_root = Path(args.agent_root).resolve()

    if not args.skip_mlflow:
        if not shutil.which("docker"):
            print("ERROR: docker not found in PATH.", file=sys.stderr)
            return 1
        print("[INFO] Starting CPU-only MLflow stack via Docker Compose...")
        proc = subprocess.run(
            ["docker", "compose", "-f", str(agent_root / "docker-compose.yml"), "up", "-d"],
            check=False,
        )
        if proc.returncode != 0:
            print("ERROR: Failed to start MLflow stack (is Docker running?).", file=sys.stderr)
            return int(proc.returncode)

    if not args.skip_inference:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "start_inference.py"), "--agent-root", str(agent_root)],
            check=False,
        )
        return int(proc.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
