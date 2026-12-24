#!/usr/bin/env python3
"""Render OS-specific harness configs from portable ${PLACEHOLDER} templates.

Generates concrete files inside harness/.generated/ (gitignored) so the tracked
templates stay identical across Windows 11 and Linux in a dual-boot setup.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import AGENT_ROOT, get_memory_root, load_dotenv  # noqa: E402

TEMPLATES = (
    ("cordis.patch.yml", "~/.dsh/profiles/web/cordis.patch.yml"),
    ("mcp-servers.json", "<your MCP client config>"),
    ("basic-memory.config.template.json", "~/.basic-memory/config.json"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render OS-specific harness configs for current OS")
    parser.add_argument("--agent-root", default=str(AGENT_ROOT))
    parser.add_argument("--memory-root", default=None)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    agent_root = Path(args.agent_root).resolve()
    load_dotenv(agent_root)
    memory_root = get_memory_root(args.memory_root, agent_root)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (agent_root / "harness" / ".generated")
    out_dir.mkdir(parents=True, exist_ok=True)

    replacements = {
        "${AGENT_ROOT}": agent_root.as_posix(),
        "${MEMORY_ROOT}": memory_root.as_posix(),
        "${PYTHON_BIN}": Path(args.python_bin).resolve().as_posix(),
    }

    print("[SUIAI] Rendering portable harness templates for current OS:")
    print(f"  AGENT_ROOT  = {replacements['${AGENT_ROOT}']}")
    print(f"  MEMORY_ROOT = {replacements['${MEMORY_ROOT}']}")
    print(f"  PYTHON_BIN  = {replacements['${PYTHON_BIN}']}")
    print("")

    for filename, dest_hint in TEMPLATES:
        src = agent_root / "harness" / filename
        if not src.is_file():
            print(f"ERROR: Template missing: {src}", file=sys.stderr)
            return 1
        content = src.read_text(encoding="utf-8")
        for token, value in replacements.items():
            content = content.replace(token, value)
        dst = out_dir / filename
        dst.write_text(content, encoding="utf-8")
        print(f"[OK] {dst}  -> copy to {dest_hint}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
