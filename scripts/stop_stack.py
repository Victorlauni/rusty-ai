#!/usr/bin/env python3
"""Stop local SUIAI stack: llama-server + MLflow Docker Compose service."""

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
    parser = argparse.ArgumentParser(description="Stop SUIAI inference + MLflow stack")
    parser.add_argument("--agent-root", default=str(AGENT_ROOT))
    parser.add_argument("--skip-mlflow", action="store_true")
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    agent_root = Path(args.agent_root).resolve()

    if not args.skip_inference:
        subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "stop_inference.py"), "--agent-root", str(agent_root)],
            check=False,
        )

    if not args.skip_mlflow and shutil.which("docker"):
        print("[INFO] Stopping MLflow stack...")
        subprocess.run(
            ["docker", "compose", "-f", str(agent_root / "docker-compose.yml"), "down"],
            check=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
