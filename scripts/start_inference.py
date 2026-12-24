#!/usr/bin/env python3
"""Start llama-server (Windows CUDA or Linux CUDA) with strict 100% VRAM gate."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    AGENT_ROOT,
    find_llama_server,
    is_windows,
    load_dotenv,
    pid_file_path,
    query_gpu_vram,
    read_release_value,
    resolve_repo_path,
    sha256_file,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Start llama-server with strict VRAM residency checks")
    parser.add_argument("--agent-root", default=str(AGENT_ROOT))
    parser.add_argument("--llama-bin", default=None)
    parser.add_argument("--foreground", action="store_true")
    args = parser.parse_args()

    agent_root = Path(args.agent_root).resolve()
    load_dotenv(agent_root)

    release_file = agent_root / "agent-release.yaml"
    if not release_file.is_file():
        print(f"ERROR: agent-release.yaml not found at {release_file}", file=sys.stderr)
        return 1

    host = read_release_value(release_file, "inference", "host", "127.0.0.1")
    port = read_release_value(release_file, "inference", "port", "8080")
    alias = read_release_value(release_file, "inference", "model_alias", "Qwen3.5-9B-Q5_K_M")
    rel_model = read_release_value(release_file, "inference", "base_model_path", "models/base/Qwen3.5-9B-Q5_K_M.gguf")
    expected_base_sha = read_release_value(release_file, "inference", "base_model_sha256", "PENDING_PHASE2_DOWNLOAD")
    min_free_vram = int(read_release_value(release_file, "inference", "min_free_vram_mib", "9000"))
    ctx_size = read_release_value(release_file, "inference", "ctx_size", "16384")
    cache_k = read_release_value(release_file, "inference", "cache_type_k", "q8_0")
    cache_v = read_release_value(release_file, "inference", "cache_type_v", "q8_0")
    flash_attn = read_release_value(release_file, "inference", "flash_attn", "on")
    ngl = read_release_value(release_file, "inference", "n_gpu_layers", "999")

    adapter_enabled = read_release_value(release_file, "adapter", "enabled", "false").lower() == "true"
    adapter_rel = read_release_value(release_file, "adapter", "path", "null")
    adapter_sha = read_release_value(release_file, "adapter", "sha256", "null")
    adapter_scale = read_release_value(release_file, "adapter", "scale", "1.0")

    llama_bin = find_llama_server(args.llama_bin, agent_root)
    if llama_bin is None:
        print(
            "ERROR: llama-server binary not found. Set LLAMA_SERVER_BIN in .env or add llama-server to PATH (Phase 2).",
            file=sys.stderr,
        )
        return 1

    model_raw = os.environ.get("LLAMA_MODEL_PATH", "").strip() or rel_model
    model_path = resolve_repo_path(model_raw, base=agent_root)
    if not model_path.is_file():
        print(
            f"ERROR: Base model not found at {model_path}. Download Qwen3.5-9B-Q5_K_M.gguf in Phase 2 after confirmation.",
            file=sys.stderr,
        )
        return 1

    gpu = query_gpu_vram()
    if gpu is None:
        print("ERROR: Failed to query GPU free VRAM via nvidia-smi.", file=sys.stderr)
        return 1
    free_mib = int(gpu["free_mib"])
    if free_mib < min_free_vram:
        print(
            f"ERROR: VRAM Gate blocked startup: free VRAM is {free_mib} MiB, required >= {min_free_vram} MiB "
            "to keep Qwen3.5-9B Q5_K_M 100% in VRAM.",
            file=sys.stderr,
        )
        return 1

    if expected_base_sha and expected_base_sha != "PENDING_PHASE2_DOWNLOAD":
        actual_sha = sha256_file(model_path)
        if actual_sha != expected_base_sha.lower():
            print(f"ERROR: Base model SHA-256 mismatch! Expected {expected_base_sha}, got {actual_sha}.", file=sys.stderr)
            return 1
        print("[OK] Base model SHA-256 verified.")

    cmd = [
        str(llama_bin),
        "-m", str(model_path),
        "--alias", alias,
        "--host", host,
        "--port", port,
        "--ctx-size", ctx_size,
        "--cache-type-k", cache_k,
        "--cache-type-v", cache_v,
        "--flash-attn", flash_attn,
        "--n-gpu-layers", ngl,
        "--jinja",
        "--load-mode", "none",
    ]

    if adapter_enabled and adapter_rel and adapter_rel != "null":
        adapter_path = resolve_repo_path(adapter_rel, base=agent_root)
        if not adapter_path.is_file():
            print(f"ERROR: Enabled adapter not found at {adapter_path}.", file=sys.stderr)
            return 1
        if adapter_sha and adapter_sha != "null":
            actual_adapter_sha = sha256_file(adapter_path)
            if actual_adapter_sha != adapter_sha.lower():
                print(
                    f"ERROR: Adapter SHA-256 mismatch! Expected {adapter_sha}, got {actual_adapter_sha}.",
                    file=sys.stderr,
                )
                return 1
            print("[OK] Adapter SHA-256 verified.")
        cmd.extend(["--lora-scaled", f"{adapter_path}:{adapter_scale}"])

    print(f"[INFO] Starting {llama_bin.name} ({free_mib} MiB free VRAM)...")
    if args.foreground:
        return int(subprocess.run(cmd, check=False).returncode)

    log_dir = agent_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_log = log_dir / "llama-server.out.log"
    err_log = log_dir / "llama-server.err.log"

    popen_kwargs = {}
    if is_windows():
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        popen_kwargs["start_new_session"] = True

    with out_log.open("ab") as fh_out, err_log.open("ab") as fh_err:
        proc = subprocess.Popen(cmd, stdout=fh_out, stderr=fh_err, **popen_kwargs)

    pid_file = pid_file_path(agent_root)
    pid_file.write_text(str(proc.pid), encoding="utf-8")

    health_url = f"http://{host}:{port}/health"
    ready = False
    for _ in range(60):
        time.sleep(1)
        if proc.poll() is not None:
            print(f"ERROR: llama-server exited early (code {proc.returncode}). Inspect {err_log}", file=sys.stderr)
            pid_file.unlink(missing_ok=True)
            return 1
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            pass

    if not ready:
        print(f"ERROR: Timed out waiting for {health_url}. Inspect {err_log}", file=sys.stderr)
        return 1

    gpu_now = query_gpu_vram()
    vram_msg = f"{gpu_now['used_mib']} MiB used, {gpu_now['free_mib']} MiB free" if gpu_now else "unknown"
    print(f"[OK] llama-server PID {proc.pid} ready at http://{host}:{port}/v1 | GPU VRAM: {vram_msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
