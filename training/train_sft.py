#!/usr/bin/env python3
"""Offline SFT (4-bit QLoRA/DoRA) training script using Unsloth + TRL.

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


def validate_sft_jsonl(dataset_path: Path) -> Tuple[int, List[str]]:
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
        msgs = obj.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            errors.append(f"Line {lineno}: missing 'messages' list with >= 2 turns")
            continue
        for idx, msg in enumerate(msgs):
            if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
                errors.append(f"Line {lineno} message[{idx}]: must contain 'role' and 'content'")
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
        # Lightweight check in --dry-run mode when PyYAML is not installed globally.
        text = config_path.read_text(encoding="utf-8")
        if "model_name:" not in text or "sft:" not in text:
            raise ValueError(f"Config {config_path} missing required keys (model_name, sft).")
        return {"_parsed_mode": "raw_check", "path": str(config_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="SUIAI Offline SFT QLoRA Trainer")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("qlora_config.yaml"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate config & dataset without GPU/downloads.")
    parser.add_argument("--llama-host", default=os.environ.get("LLAMA_HOST", "127.0.0.1"))
    parser.add_argument("--llama-port", type=int, default=int(os.environ.get("LLAMA_PORT", "8080")))
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    count, errors = validate_sft_jsonl(args.dataset)
    if errors:
        print(json.dumps({"status": "error", "mode": "sft", "errors": errors}, indent=2), file=sys.stderr)
        return 1

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "mode": "sft-dry-run",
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
    from transformers import TrainingArguments  # type: ignore
    from trl import SFTTrainer  # type: ignore
    from unsloth import FastLanguageModel  # type: ignore

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (Path(__file__).resolve().parent.parent / "models" / "adapters" / f"sft-{run_stamp}" / "peft")
    out_dir.mkdir(parents=True, exist_ok=True)

    mlflow_cfg = cfg.get("mlflow", {})
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", mlflow_cfg.get("tracking_uri", "http://127.0.0.1:5000")))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "suiai-offline-evolution"))

    lora_cfg = cfg["lora"]
    sft_cfg = cfg["sft"]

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

    def format_chat(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)}

    dataset = dataset.map(format_chat)

    with mlflow.start_run(run_name=f"sft-{run_stamp}"):
        mlflow.log_params(
            {
                "mode": "sft",
                "model_name": cfg["model_name"],
                "records": count,
                "lora_r": lora_cfg["r"],
                "lora_alpha": lora_cfg["lora_alpha"],
                "use_dora": lora_cfg.get("use_dora", False),
                "lr": sft_cfg["learning_rate"],
            }
        )
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=cfg["max_seq_length"],
            packing=False,
            args=TrainingArguments(
                per_device_train_batch_size=sft_cfg["per_device_train_batch_size"],
                gradient_accumulation_steps=sft_cfg["gradient_accumulation_steps"],
                warmup_steps=sft_cfg["warmup_steps"],
                num_train_epochs=sft_cfg["num_train_epochs"],
                learning_rate=sft_cfg["learning_rate"],
                optim=sft_cfg["optim"],
                fp16=not torch.cuda.is_bf16_supported(),
                bf16=sft_cfg.get("bf16", True) and torch.cuda.is_bf16_supported(),
                logging_steps=sft_cfg["logging_steps"],
                output_dir=str(out_dir / "checkpoints"),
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
