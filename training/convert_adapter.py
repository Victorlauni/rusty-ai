#!/usr/bin/env python3
"""Cross-platform wrapper converting a PEFT LoRA adapter to GGUF for llama-server."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = AGENT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _common import load_dotenv, sha256_file  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert PEFT LoRA adapter to GGUF")
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--base", required=True, help="Unquantized Hugging Face base model dir or repo ID")
    parser.add_argument("--outfile", required=True)
    parser.add_argument("--convert-script", default=os.environ.get("LLAMA_CONVERT_LORA_SCRIPT", ""))
    parser.add_argument("--outtype", default="f16")
    parser.add_argument("--python-bin", default=sys.executable)
    args = parser.parse_args()

    load_dotenv(AGENT_ROOT)

    adapter_dir = Path(args.adapter_dir).resolve()
    if not (adapter_dir / "adapter_config.json").is_file():
        print(f"ERROR: adapter_config.json not found in {adapter_dir}", file=sys.stderr)
        return 1

    convert_script_raw = args.convert_script or os.environ.get("LLAMA_CONVERT_LORA_SCRIPT", "")
    if not convert_script_raw:
        print(
            "ERROR: Pass --convert-script /path/to/llama.cpp/convert_lora_to_gguf.py or set LLAMA_CONVERT_LORA_SCRIPT in .env.",
            file=sys.stderr,
        )
        return 1
    convert_script = Path(os.path.expanduser(os.path.expandvars(convert_script_raw))).resolve()
    if not convert_script.is_file():
        print(f"ERROR: convert_lora_to_gguf.py not found at {convert_script}", file=sys.stderr)
        return 1

    outfile = Path(args.outfile).resolve()
    outfile.parent.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        [
            args.python_bin,
            str(convert_script),
            "--base",
            args.base,
            "--outtype",
            args.outtype,
            "--outfile",
            str(outfile),
            str(adapter_dir),
        ],
        check=False,
    )
    if proc.returncode != 0:
        print(f"ERROR: LoRA GGUF conversion failed with exit code {proc.returncode}.", file=sys.stderr)
        return int(proc.returncode)

    digest = sha256_file(outfile)
    print("")
    print(f"[OK] Converted adapter: {outfile}")
    print(f"[OK] SHA-256: {digest}")
    print("")
    print("Next steps (manual HITL gate):")
    print(f'  1. Track with DVC:    dvc add "{outfile}"')
    print("  2. Run eval gate:     npx promptfoo eval -c evals/promptfooconfig.yaml -o logs/eval-candidate.json")
    print(f'  3. Promote release:   python scripts/promote_release.py --eval-report logs/eval-candidate.json --adapter-path "{outfile}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
