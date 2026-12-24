#!/usr/bin/env python3
"""Atomically update agent-release.yaml after verifying promptfoo eval gate & non-main branch."""

from __future__ import annotations

import argparse
import json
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
    git_head_sha,
    load_dotenv,
    sha256_file,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate release with promptfoo report and pin agent-release.yaml")
    parser.add_argument("--eval-report", required=True, help="Path to promptfoo JSON evaluation report")
    parser.add_argument("--agent-root", default=str(AGENT_ROOT))
    parser.add_argument("--memory-root", default=None)
    parser.add_argument("--release-id", default="")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--adapter-scale", type=float, default=1.0)
    parser.add_argument("--training-run-id", default="")
    args = parser.parse_args()

    agent_root = Path(args.agent_root).resolve()
    load_dotenv(agent_root)
    memory_root = get_memory_root(args.memory_root, agent_root)

    branch = git_branch(agent_root)
    if branch in (None, "main"):
        print(
            f"ERROR: Safety rule violation: promote_release.py refuses to run on '{branch}'. Create a release branch first.",
            file=sys.stderr,
        )
        return 1

    eval_path = Path(args.eval_report)
    if not eval_path.is_file():
        print(f"ERROR: Eval report not found: {eval_path}", file=sys.stderr)
        return 1

    report = json.loads(eval_path.read_text(encoding="utf-8"))
    stats = None
    if isinstance(report, dict):
        if isinstance(report.get("results"), dict) and isinstance(report["results"].get("stats"), dict):
            stats = report["results"]["stats"]
        elif isinstance(report.get("stats"), dict):
            stats = report["stats"]
    if not stats:
        print(f"ERROR: Could not find stats block in promptfoo report: {eval_path}", file=sys.stderr)
        return 1

    successes = float(stats.get("successes", 0))
    failures = float(stats.get("failures", 0))
    total = successes + failures
    if total <= 0:
        print("ERROR: Eval report has 0 completed test cases.", file=sys.stderr)
        return 1

    min_pass_rate = 0.90
    pass_rate = successes / total
    if pass_rate < min_pass_rate:
        print(
            f"ERROR: Eval gate FAILED: pass rate {pass_rate:.1%} ({int(successes)}/{int(total)}) "
            f"is below required {min_pass_rate:.0%}.",
            file=sys.stderr,
        )
        return 1

    base_model = agent_root / "models" / "base" / "Qwen3.5-9B-Q5_K_M.gguf"
    base_sha = sha256_file(base_model) if base_model.is_file() else "PENDING_PHASE2_DOWNLOAD"

    adapter_enabled = "false"
    adapter_rel_yaml = "null"
    adapter_sha_yaml = "null"
    run_id_yaml = "null"
    if args.adapter_path:
        adapter_file = Path(args.adapter_path).resolve()
        if not adapter_file.is_file():
            print(f"ERROR: Adapter file not found: {adapter_file}", file=sys.stderr)
            return 1
        try:
            rel_adapter = adapter_file.relative_to(agent_root).as_posix()
        except ValueError:
            rel_adapter = adapter_file.as_posix()
        adapter_enabled = "true"
        adapter_rel_yaml = f'"{rel_adapter}"'
        adapter_sha_yaml = f'"{sha256_file(adapter_file)}"'
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        run_id_val = args.training_run_id or f"manual-{stamp}"
        run_id_yaml = f'"{run_id_val}"'

    sys_sha = sha256_file(agent_root / "prompts" / "partner-system.v1.md")
    ref_sha = sha256_file(agent_root / "prompts" / "proactive-reflection.v1.md")
    s1_sha = sha256_file(agent_root / "skills" / "daily-proactive-brief" / "SKILL.md")
    s2_sha = sha256_file(agent_root / "skills" / "safe-memory-curate" / "SKILL.md")
    s3_sha = sha256_file(agent_root / "skills" / "hitl-feedback-triage" / "SKILL.md")
    mem_commit = git_head_sha(memory_root)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    release_id = args.release_id or f"release-{stamp}"
    eval_run_id = f"eval-{stamp}"

    yaml_text = f"""# Atomic release manifest for the SUIAI local proactive HITL AI partner.
# Updated by scripts/promote_release.py only after promptfoo eval gating passes.
schema_version: 1
release_id: "{release_id}"
status: "gated_ready_for_merge"

inference:
  runtime: "llama-server"
  host: "127.0.0.1"
  port: 8080
  model_alias: "Qwen3.5-9B-Q5_K_M"
  base_model_repo: "unsloth/Qwen3.5-9B-GGUF"
  base_model_path: "models/base/Qwen3.5-9B-Q5_K_M.gguf"
  base_model_sha256: "{base_sha}"
  vram_budget_mib: 10500
  min_free_vram_mib: 9000
  ctx_size: 16384
  cache_type_k: "q8_0"
  cache_type_v: "q8_0"
  flash_attn: "on"
  n_gpu_layers: 999
  jinja: true
  no_mmap: true

adapter:
  enabled: {adapter_enabled}
  path: {adapter_rel_yaml}
  sha256: {adapter_sha_yaml}
  scale: {args.adapter_scale}
  training_run_id: {run_id_yaml}

prompts:
  system_prompt_path: "prompts/partner-system.v1.md"
  system_prompt_sha256: "{sys_sha}"
  reflection_prompt_path: "prompts/proactive-reflection.v1.md"
  reflection_prompt_sha256: "{ref_sha}"

skills:
  - path: "skills/daily-proactive-brief/SKILL.md"
    sha256: "{s1_sha}"
  - path: "skills/safe-memory-curate/SKILL.md"
    sha256: "{s2_sha}"
  - path: "skills/hitl-feedback-triage/SKILL.md"
    sha256: "{s3_sha}"

memory:
  repo_path: "../memory"
  git_object_format: "sha256"
  commit_sha: "{mem_commit}"
  embed_model: "nomic-ai/nomic-embed-text-v1.5"
  embed_device: "cpu"

datasets:
  sft_dvc: "datasets/sft.dvc"
  dpo_dvc: "datasets/dpo.dvc"
  dvc_remote: "localstore"

eval_gate:
  suite: "evals/promptfooconfig.yaml"
  min_pass_rate: {min_pass_rate:.2f}
  last_run_id: "{eval_run_id}"
  last_pass_rate: {round(pass_rate, 4)}
  passed: true
"""

    target = agent_root / "agent-release.yaml"
    tmp = target.with_suffix(".yaml.tmp")
    tmp.write_text(yaml_text, encoding="utf-8")
    tmp.replace(target)

    print(f"[OK] Eval gate passed ({pass_rate:.1%}). Atomically updated agent-release.yaml on branch '{branch}'.")
    print(f"[NEXT] Review 'git diff agent-release.yaml', commit on '{branch}', and merge to 'main' after human approval.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
