#!/usr/bin/env python3
"""Safe cross-platform overnight reflection orchestrator (proposal-only)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    AGENT_ROOT,
    get_memory_root,
    git_branch,
    git_status_short,
    load_dotenv,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate proposal-only overnight reflection report")
    parser.add_argument("--agent-root", default=str(AGENT_ROOT))
    parser.add_argument("--memory-root", default=None)
    parser.add_argument("--live-export", action="store_true")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["DSH_CUA_CONSENT"] = "elicit"

    agent_root = Path(args.agent_root).resolve()
    load_dotenv(agent_root)
    memory_root = get_memory_root(args.memory_root, agent_root)

    date_stamp = datetime.now().strftime("%Y-%m-%d")
    log_dir = agent_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    report_path = log_dir / f"reflection-{date_stamp}.md"

    export_cmd = [sys.executable, str(SCRIPT_DIR / "export_mlflow_traces.py")]
    if not args.live_export:
        export_cmd.append("--dry-run")
    proc = subprocess.run(export_cmd, capture_output=True, text=True, check=False)
    export_out = (proc.stdout or proc.stderr).strip()

    agent_branch = git_branch(agent_root) or "DETACHED"
    mem_branch = git_branch(memory_root) or "DETACHED"
    mem_status = git_status_short(memory_root) or "(clean working tree)"

    if mem_branch == "main":
        branch_note = (
            f"Memory repo is currently on `main`. No writes performed. To stage proposals, run: "
            f"`git -C {memory_root} checkout -b memory/proposal-{date_stamp}`."
        )
    else:
        branch_note = f"Memory repo is on non-main branch `{mem_branch}`. Proposal staging permitted with human review."

    mode_label = "LIVE" if args.live_export else "DRY-RUN"
    report = f"""# SUIAI Overnight Reflection — {date_stamp}

> **Status:** PROPOSAL-ONLY (REQUIRES HUMAN REVIEW)
> No commits were made to `main` and no LoRA adapter or release manifest was promoted.

## 1. Repository State

- **Agent repo branch:** `{agent_branch}`
- **Memory repo branch:** `{mem_branch}`
- **Memory guard:** {branch_note}

```text
{mem_status}
```

## 2. Trace Export Summary ({mode_label})

```json
{export_out}
```

## 3. Morning HITL Review Checklist

- [ ] Inspect candidate memory proposals (if any) and verify zero secrets.
- [ ] Review newly exported SFT/DPO pairs before running `dvc add datasets/sft datasets/dpo`.
- [ ] Decide whether to schedule an offline Unsloth/TRL run (stop `llama-server` first).
"""

    report_path.write_text(report, encoding="utf-8")
    print(f"[OK] Wrote overnight reflection report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
