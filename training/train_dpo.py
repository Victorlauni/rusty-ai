#!/usr/bin/env python3
"""Offline DPO (4-bit QLoRA/DoRA) preference alignment script using Unsloth + TRL.

Hard VRAM Rule:
  Checks 127.0.0.1:8080 and aborts immediately if llama-server is still running.
  Supports --dry-run using Python stdlib only (no GPU/ML imports or downloads).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


def is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        try:
            sock.connect((host, port))
            return True
        except OSError:
            return False


def assert_inference_stopped(host: str = "127.0.0.1", port: int = 8080) -> None:
    if is_port_open(host, port):
        raise RuntimeError(
            f"VRAM Guard: Inference server appears active on {host}:{port}. "
            "Stop llama-server (python scripts/stop_inference.py) before training on the RTX 4070 Ti (12 GB VRAM)."
        )


def validate_dpo_jsonl(dataset_path: Path) -> Tuple[int, List[str]]:
    if not dataset_path.is_file():
        return 0, [f"Dataset file not found: {dataset_path}"]
    errors: List[str] = []
    count = 0
    for lineno, raw in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {lineno}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"Line {lineno}: expected JSON object")
            continue
        for key in ("prompt", "chosen", "rejected"):
            val = obj.get(key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Line {lineno}: missing non-empty string field '{key}'")
        count += 1
    if count == 0 and not errors:
        errors.append("Dataset contains 0 valid JSONL records.")
    return count, errors


def load_yaml_config(config_path: Path) -> Dict[str, object]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except ImportError:
        text = config_path.read_text(encoding="utf-8")
        if "model_name:" not in text or "dpo:" not in text:
            raise ValueError(f"Config {config_path} missing required keys (model_name, dpo).")
        return {"_parsed_mode": "raw_check", "path": str(config_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="SUIAI Offline DPO QLoRA Trainer")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("qlora_config.yaml"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate config & dataset without GPU/downloads.")
    parser.add_argument("--llama-host", default=os.environ.get("LLAMA_HOST", "127.0.0.1"))
    parser.add_argument("--llama-port", type=int, default=int(os.environ.get("LLAMA_PORT", "8080")))
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    count, errors = validate_dpo_jsonl(args.dataset)
    if errors:
        print(json.dumps({"status": "error", "mode": "dpo", "errors": errors}, indent=2), file=sys.stderr)
        return 1

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "mode": "dpo-dry-run",
                    "config": str(args.config),
                    "dataset": str(args.dataset),
                    "records_validated": count,
                    "llama_port_open": is_port_open(args.llama_host, args.llama_port),
                    "note": "No GPU libraries imported and no weights downloaded.",
                },
                indent=2,
            )
        )
        return 0

    assert_inference_stopped(args.llama_host, args.llama_port)

    import mlflow  # type: ignore
    import torch  # type: ignore
    from datasets import load_dataset  # type: ignore
    from trl import DPOConfig, DPOTrainer  # type: ignore
    from unsloth import FastLanguageModel, PatchDPOTrainer  # type: ignore

    PatchDPOTrainer()

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (Path(__file__).resolve().parent.parent / "models" / "adapters" / f"dpo-{run_stamp}" / "peft")
    out_dir.mkdir(parents=True, exist_ok=True)

    mlflow_cfg = cfg.get("mlflow", {})
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", mlflow_cfg.get("tracking_uri", "http://127.0.0.1:5000")))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "suiai-offline-evolution"))

    lora_cfg = cfg["lora"]
    dpo_cfg = cfg["dpo"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model_name"],
        max_seq_length=cfg["max_seq_length"],
        dtype=cfg.get("dtype"),
        load_in_4bit=cfg.get("load_in_4bit", True),
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        target_modules=lora_cfg["target_modules"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        use_dora=lora_cfg.get("use_dora", False),
        use_gradient_checkpointing=lora_cfg["use_gradient_checkpointing"],
        random_state=lora_cfg["random_state"],
    )

    dataset = load_dataset("json", data_files=str(args.dataset), split="train")

    with mlflow.start_run(run_name=f"dpo-{run_stamp}"):
        mlflow.log_params(
            {
                "mode": "dpo",
                "model_name": cfg["model_name"],
                "records": count,
                "lora_r": lora_cfg["r"],
                "beta": dpo_cfg["beta"],
                "lr": dpo_cfg["learning_rate"],
            }
        )
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            tokenizer=tokenizer,
            train_dataset=dataset,
            args=DPOConfig(
                per_device_train_batch_size=dpo_cfg["per_device_train_batch_size"],
                gradient_accumulation_steps=dpo_cfg["gradient_accumulation_steps"],
                warmup_steps=dpo_cfg["warmup_steps"],
                num_train_epochs=dpo_cfg["num_train_epochs"],
                learning_rate=dpo_cfg["learning_rate"],
                beta=dpo_cfg["beta"],
                optim=dpo_cfg["optim"],
                fp16=not torch.cuda.is_bf16_supported(),
                bf16=dpo_cfg.get("bf16", True) and torch.cuda.is_bf16_supported(),
                logging_steps=dpo_cfg["logging_steps"],
                output_dir=str(out_dir / "checkpoints"),
                max_length=cfg["max_seq_length"],
            ),
        )
        stats = trainer.train()
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        mlflow.log_metric("train_loss", float(stats.training_loss))
        print(json.dumps({"status": "ok", "adapter_dir": str(out_dir), "train_loss": float(stats.training_loss)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
