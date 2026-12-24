#!/usr/bin/env python3
"""Unified cross-platform CLI for SUIAI (Windows 11 + Linux)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SCRIPT_DIR.parent

COMMANDS: Dict[str, Tuple[Path, List[str], str]] = {
    "check-prereqs": (SCRIPT_DIR / "check_prereqs.py", [], "Read-only workstation prerequisite audit"),
    "start-inference": (SCRIPT_DIR / "start_inference.py", [], "Start llama-server with strict VRAM gate"),
    "stop-inference": (SCRIPT_DIR / "stop_inference.py", [], "Stop llama-server and show reclaimed VRAM"),
    "start-stack": (SCRIPT_DIR / "start_stack.py", [], "Start MLflow Compose + llama-server"),
    "stop-stack": (SCRIPT_DIR / "stop_stack.py", [], "Stop llama-server + MLflow Compose"),
    "export-traces": (SCRIPT_DIR / "export_mlflow_traces.py", [], "Export HITL MLflow traces to append-only JSONL"),
    "overnight-reflection": (SCRIPT_DIR / "overnight_reflection.py", [], "Generate proposal-only overnight reflection report"),
    "promote-release": (SCRIPT_DIR / "promote_release.py", [], "Gate via promptfoo report and update agent-release.yaml"),
    "render-configs": (SCRIPT_DIR / "render_configs.py", [], "Render OS-specific harness configs from portable templates"),
    "verify-phase1": (SCRIPT_DIR / "verify_phase1.py", [], "Run full cross-platform Phase 1 verification suite"),
    "proactive-brief": (AGENT_ROOT / "harness" / "proactive_trigger.py", ["--mode", "morning-brief"], "Run read-only morning brief trigger"),
    "proactive-review": (AGENT_ROOT / "harness" / "proactive_trigger.py", ["--mode", "evening-review"], "Run proposal-only evening review trigger"),
    "convert-adapter": (AGENT_ROOT / "training" / "convert_adapter.py", [], "Convert PEFT LoRA adapter to GGUF"),
}


def print_help() -> None:
    print("Usage: python scripts/suiai.py <command> [args...]")
    print("       ./scripts/suiai.sh <command> [args...]   (Linux)")
    print("       .\\scripts\\suiai.ps1 <command> [args...]  (Windows)")
    print("")
    print("Available commands:")
    width = max(len(k) for k in COMMANDS)
    for name in sorted(COMMANDS):
        _, _, desc = COMMANDS[name]
        print(f"  {name:<{width}}  {desc}")


def main(argv: List[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print_help()
        return 0

    cmd_name = args[0]
    rest = args[1:]
    if cmd_name not in COMMANDS:
        print(f"ERROR: Unknown command '{cmd_name}'.", file=sys.stderr)
        print_help()
        return 2

    target_script, prefix_args, _ = COMMANDS[cmd_name]
    if not target_script.is_file():
        print(f"ERROR: Target script not found: {target_script}", file=sys.stderr)
        return 1

    proc = subprocess.run([sys.executable, str(target_script), *prefix_args, *rest], check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
