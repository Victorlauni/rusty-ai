#!/usr/bin/env python3
"""Export HITL-tagged MLflow traces into append-only SFT / DPO JSONL datasets.

Safety features:
  - Filters out any record matching secret patterns (reuses harness/memory_hybrid_index.py).
  - Deduplicates by trace_id so exports remain strictly append-only.
  - Supports --dry-run using Python stdlib only (no mlflow import required).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set

AGENT_ROOT = Path(__file__).resolve().parent.parent
HARNESS_DIR = AGENT_ROOT / "harness"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from memory_hybrid_index import contains_secret  # noqa: E402


def load_existing_trace_ids(jsonl_path: Path) -> Set[str]:
    ids: Set[str] = set()
    if not jsonl_path.is_file():
        return ids
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and obj.get("trace_id"):
                ids.add(str(obj["trace_id"]))
        except json.JSONDecodeError:
            continue
    return ids


def append_records(path: Path, records: List[Dict[str, object]], dry_run: bool) -> Dict[str, int]:
    existing = load_existing_trace_ids(path)
    accepted = 0
    skipped_dup = 0
    skipped_secret = 0
    to_write: List[str] = []

    for rec in records:
        tid = str(rec.get("trace_id", ""))
        if tid and tid in existing:
            skipped_dup += 1
            continue
        serialized = json.dumps(rec, ensure_ascii=False)
        if contains_secret(serialized):
            skipped_secret += 1
            continue
        to_write.append(serialized)
        if tid:
            existing.add(tid)
        accepted += 1

    if not dry_run and to_write:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for line in to_write:
                fh.write(line + "\n")

    return {"accepted": accepted, "skipped_dup": skipped_dup, "skipped_secret": skipped_secret}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export HITL MLflow traces to append-only JSONL")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    parser.add_argument("--experiment", default=os.environ.get("MLFLOW_EXPERIMENT_NAME", "suiai-partner-traces"))
    parser.add_argument("--sft-out", type=Path, default=AGENT_ROOT / "datasets" / "sft" / "hitl_approved.jsonl")
    parser.add_argument("--dpo-out", type=Path, default=AGENT_ROOT / "datasets" / "dpo" / "hitl_preferences.jsonl")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        sft_existing = len(load_existing_trace_ids(args.sft_out))
        dpo_existing = len(load_existing_trace_ids(args.dpo_out))
        print(
            json.dumps(
                {
                    "status": "ok",
                    "mode": "dry-run",
                    "tracking_uri": args.tracking_uri,
                    "experiment": args.experiment,
                    "sft_out": str(args.sft_out),
                    "dpo_out": str(args.dpo_out),
                    "existing_sft_trace_ids": sft_existing,
                    "existing_dpo_trace_ids": dpo_existing,
                    "note": "No network calls made and no files modified.",
                },
                indent=2,
            )
        )
        return 0

    import mlflow  # type: ignore

    mlflow.set_tracking_uri(args.tracking_uri)
    exp = mlflow.get_experiment_by_name(args.experiment)
    if exp is None:
        print(json.dumps({"status": "ok", "message": f"Experiment '{args.experiment}' not found yet.", "sft": {}, "dpo": {}}, indent=2))
        return 0

    traces = mlflow.search_traces(experiment_ids=[exp.experiment_id], max_results=500)
    sft_records: List[Dict[str, object]] = []
    dpo_records: List[Dict[str, object]] = []
    now = datetime.now(timezone.utc).isoformat()

    for _, row in traces.iterrows():
        trace_id = str(row.get("trace_id") or row.get("request_id") or "")
        tags = row.get("tags") or {}
        if not isinstance(tags, dict):
            continue
        hitl_label = str(tags.get("hitl_label", "")).lower()
        prompt = str(tags.get("hitl_prompt") or row.get("request") or "")
        response = str(tags.get("hitl_response") or row.get("response") or "")
        correction = str(tags.get("hitl_correction") or "")

        if hitl_label == "approved" and prompt and response:
            sft_records.append(
                {
                    "id": f"sft-{trace_id}",
                    "trace_id": trace_id,
                    "source": "mlflow_hitl_approved",
                    "created_at": now,
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": response},
                    ],
                }
            )
        elif hitl_label in ("corrected", "rejected") and prompt and correction and response:
            dpo_records.append(
                {
                    "id": f"dpo-{trace_id}",
                    "trace_id": trace_id,
                    "source": "mlflow_hitl_preference",
                    "created_at": now,
                    "prompt": prompt,
                    "chosen": correction,
                    "rejected": response,
                }
            )

    sft_stats = append_records(args.sft_out, sft_records, dry_run=False)
    dpo_stats = append_records(args.dpo_out, dpo_records, dry_run=False)
    print(json.dumps({"status": "ok", "sft": sft_stats, "dpo": dpo_stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
