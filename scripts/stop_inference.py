#!/usr/bin/env python3
"""Stop llama-server cleanly on Windows or Linux and report reclaimed VRAM."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    AGENT_ROOT,
    is_pid_running,
    is_windows,
    pid_file_path,
    query_gpu_vram,
    terminate_pid,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stop running llama-server process")
    parser.add_argument("--agent-root", default=str(AGENT_ROOT))
    args = parser.parse_args()

    agent_root = Path(args.agent_root).resolve()
    pid_file = pid_file_path(agent_root)
    stopped_any = False

    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = -1
        if pid > 0 and is_pid_running(pid):
            print(f"[INFO] Stopping llama-server PID {pid}...")
            stopped_any = terminate_pid(pid)
            time.sleep(1)
        pid_file.unlink(missing_ok=True)

    if not stopped_any:
        if is_windows():
            proc = subprocess.run(
                ["taskkill", "/IM", "llama-server.exe", "/F"],
                capture_output=True,
                text=True,
                check=False,
            )
            stopped_any = proc.returncode == 0
        elif shutil.which("pkill"):
            proc = subprocess.run(["pkill", "-f", "llama-server"], capture_output=True, text=True, check=False)
            stopped_any = proc.returncode == 0

    if stopped_any:
        print("[OK] llama-server stopped.")
        time.sleep(1)
    else:
        print("[INFO] No running llama-server process found.")

    gpu = query_gpu_vram()
    if gpu:
        print(f"[OK] GPU VRAM: {gpu['used_mib']} MiB used, {gpu['free_mib']} MiB free")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
