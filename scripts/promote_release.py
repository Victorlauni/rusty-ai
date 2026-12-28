#!/usr/bin/env python3
"""Atomically update agent-release.yaml after verifying promptfoo eval gate & non-main branch."""

from __future__ import annotations

import argparse
import json
import math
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


def _extract_stats(report: object) -> dict | None:
    if not isinstance(report, dict):
        return None
    if isinstance(report.get("results"), dict) and isinstance(report["results"].get("stats"), dict):
        return report["results"]["stats"]
    if isinstance(report.get("stats"), dict):
        return report["stats"]
    return None


def _extract_rot_score(report: object) -> float | None:
    if not isinstance(report, dict):
        return None
    for candidate in (
        report.get("rot_score"),
        report.get("metrics", {}).get("rot_score") if isinstance(report.get("metrics"), dict) else None,
        (
            report.get("results", {}).get("stats", {}).get("rot_score")
            if isinstance(report.get("results"), dict) and isinstance(report["results"].get("stats"), dict)
            else None
        ),
    ):
        if candidate is not None:
            return float(candidate)

    # Check per-case JSON outputs if aggregate rot_score is absent.
    results = report.get("results", {})
    rows = results.get("results") if isinstance(results, dict) else None
    if isinstance(rows, list):
        scores: list[float] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            resp = row.get("response")
            raw_out = resp.get("output") if isinstance(resp, dict) else None
            if isinstance(raw_out, str):
                try:
                    parsed = json.loads(raw_out)
                except ValueError:
                    continue
                if isinstance(parsed, dict) and parsed.get("rot_score") is not None:
                    scores.append(float(parsed["rot_score"]))
            elif isinstance(raw_out, dict) and raw_out.get("rot_score") is not None:
                scores.append(float(raw_out["rot_score"]))
        if scores:
            return max(scores)
    return None


def evaluate_anti_rot_gate(
    eval_path: Path, min_pass_rate: float, max_rot_score: float
) -> tuple[bool, float, float | None, str]:
    if not eval_path.is_file():
        return (False, 0.0, None, f"Anti-rot eval report not found: {eval_path}")
    report = json.loads(eval_path.read_text(encoding="utf-8"))
    stats = _extract_stats(report)
    if not stats:
        return (False, 0.0, None, f"Could not find stats block in anti-rot report: {eval_path}")
    successes = float(stats.get("successes", 0))
    failures = float(stats.get("failures", 0))
    total = successes + failures
    if total <= 0:
        return (False, 0.0, None, "Anti-rot eval report has 0 completed test cases.")
    pass_rate = successes / total
    if pass_rate < min_pass_rate:
        return (
            False,
            pass_rate,
            _extract_rot_score(report),
            f"Anti-rot eval gate FAILED: pass rate {pass_rate:.1%} ({int(successes)}/{int(total)}) "
            f"is below required {min_pass_rate:.0%}.",
        )
    rot_score = _extract_rot_score(report)
    if rot_score is not None:
        if not math.isfinite(rot_score) or rot_score < 0:
            return (False, pass_rate, rot_score, f"Anti-rot eval gate FAILED: invalid rot_score {rot_score}.")
        if rot_score > max_rot_score:
            return (
                False,
                pass_rate,
                rot_score,
                f"Anti-rot eval gate FAILED: rot_score {rot_score:.2f} exceeds max allowed {max_rot_score:.2f}.",
            )
    return (True, pass_rate, rot_score, "")


DEFAULT_INFERENCE = {
    "runtime": "llama-server",
    "host": "127.0.0.1",
    "port": 8080,
    "model_alias": "Qwen3.5-9B-Q5_K_M",
    "base_model_repo": "unsloth/Qwen3.5-9B-GGUF",
    "base_model_path": "models/base/Qwen3.5-9B-Q5_K_M.gguf",
    "base_model_sha256": "PENDING_PHASE2_DOWNLOAD",
    "vram_budget_mib": 10500,
    "min_free_vram_mib": 9000,
    "ctx_size": 32768,
    "parallel": 1,
    "cache_reuse": 256,
    "batch_size": 1024,
    "ubatch_size": 512,
    "metrics": True,
    "active_step_token_cap": 16384,
    "soft_compact_tokens": 8192,
    "hard_reset_tokens": 12288,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
    "flash_attn": "on",
    "n_gpu_layers": 999,
    "jinja": True,
    "no_mmap": True,
}

DEFAULT_ROLES = {
    "orchestrator": {
        "base_url": "http://127.0.0.1:8081/v1",
        "model": "Qwen3.5-9B-Q5_K_M",
        "thinking_enabled": True,
        "temperature": 0.2,
        "max_tokens": 2048,
        "active_step_token_cap": 16384,
    },
    "worker": {
        "base_url": "http://127.0.0.1:8081/v1",
        "model": "Qwen3.5-9B-Q5_K_M",
        "thinking_enabled": False,
        "temperature": 0.0,
        "max_tokens": 1024,
        "active_step_token_cap": 8192,
    },
}


def _yaml_scalar(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value))


def _load_existing_manifest(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _render_mapping_block(name: str, data: dict, indent: int = 2) -> str:
    pad = " " * indent
    lines = [f"{name}:"]
    for key, val in data.items():
        if isinstance(val, dict):
            lines.append(f"{pad}{key}:")
            for sub_key, sub_val in val.items():
                lines.append(f"{pad}  {sub_key}: {_yaml_scalar(sub_val)}")
        else:
            lines.append(f"{pad}{key}: {_yaml_scalar(val)}")
    return "\n".join(lines)


def _merge_dict(defaults: dict, existing: object) -> dict:
    merged = {k: (dict(v) if isinstance(v, dict) else v) for k, v in defaults.items()}
    if not isinstance(existing, dict):
        return merged
    for key, val in existing.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], val)
        else:
            merged[key] = val
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate release with promptfoo report and pin agent-release.yaml")
    parser.add_argument("--eval-report", required=True, help="Path to promptfoo JSON evaluation report")
    parser.add_argument("--anti-rot-eval", default="", help="Optional path to anti-rot promptfoo JSON report")
    parser.add_argument("--min-pass-rate", type=float, default=0.90, help="Minimum required pass rate (default 0.90)")
    parser.add_argument("--max-rot-score", type=float, default=30.0, help="Maximum allowed rot_score (default 30.0)")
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
    stats = _extract_stats(report)
    if not stats:
        print(f"ERROR: Could not find stats block in promptfoo report: {eval_path}", file=sys.stderr)
        return 1

    successes = float(stats.get("successes", 0))
    failures = float(stats.get("failures", 0))
    total = successes + failures
    if total <= 0:
        print("ERROR: Eval report has 0 completed test cases.", file=sys.stderr)
        return 1

    min_pass_rate = float(args.min_pass_rate)
    pass_rate = successes / total
    if pass_rate < min_pass_rate:
        print(
            f"ERROR: Eval gate FAILED: pass rate {pass_rate:.1%} ({int(successes)}/{int(total)}) "
            f"is below required {min_pass_rate:.0%}.",
            file=sys.stderr,
        )
        return 1

    anti_rot_yaml = ""
    if args.anti_rot_eval:
        ok, ar_rate, ar_rot, ar_err = evaluate_anti_rot_gate(
            Path(args.anti_rot_eval), min_pass_rate, float(args.max_rot_score)
        )
        if not ok:
            print(f"ERROR: {ar_err}", file=sys.stderr)
            return 1
        rot_yaml = f"{ar_rot:.2f}" if ar_rot is not None else "null"
        anti_rot_yaml = (
            f"\nanti_rot_gate:\n"
            f'  suite: "evals/anti-rot.promptfooconfig.yaml"\n'
            f"  min_pass_rate: {min_pass_rate:.2f}\n"
            f"  max_rot_score: {float(args.max_rot_score):.2f}\n"
            f"  last_pass_rate: {round(ar_rate, 4)}\n"
            f"  last_rot_score: {rot_yaml}\n"
            f"  passed: true\n"
        )

    target = agent_root / "agent-release.yaml"
    existing_manifest = _load_existing_manifest(target)
    inference_cfg = _merge_dict(DEFAULT_INFERENCE, existing_manifest.get("inference"))
    roles_cfg = _merge_dict(DEFAULT_ROLES, existing_manifest.get("roles"))

    base_model = agent_root / str(inference_cfg.get("base_model_path", "models/base/Qwen3.5-9B-Q5_K_M.gguf"))
    if base_model.is_file():
        inference_cfg["base_model_sha256"] = sha256_file(base_model)
    elif not inference_cfg.get("base_model_sha256"):
        inference_cfg["base_model_sha256"] = "PENDING_PHASE2_DOWNLOAD"

    inference_yaml = _render_mapping_block("inference", inference_cfg)
    roles_yaml = _render_mapping_block("roles", roles_cfg)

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

{inference_yaml}

{roles_yaml}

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
{anti_rot_yaml}"""

    tmp = target.with_suffix(".yaml.tmp")
    tmp.write_text(yaml_text, encoding="utf-8")
    tmp.replace(target)

    print(f"[OK] Eval gate passed ({pass_rate:.1%}). Atomically updated agent-release.yaml on branch '{branch}'.")
    print(f"[NEXT] Review 'git diff agent-release.yaml', commit on '{branch}', and merge to 'main' after human approval.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
