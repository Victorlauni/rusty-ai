# SUIAI — Local Proactive HITL-Evolving AI Partner (Dual-Boot Windows 11 + Linux)

Scaffold, guardrails, configs, and **cross-platform Python 3** operational scripts for a local-first, human-in-the-loop (HITL) evolving AI partner running identically on **Windows 11 and native Linux** (RTX 4070 Ti 12 GB VRAM / 32 GB RAM).

Two separate Git repositories (**SHA-256 object format**, `--object-format=sha256`) live side by side (`./agent` and `./memory`):

- `agent/` — Inference configs, `dsh` harness templates, prompts, skills, evals, training pipeline, cross-platform Python scripts (`scripts/suiai.py`), Docker Compose MLflow stack, and `agent-release.yaml`.
- `memory/` (`../memory`) — Human-readable Markdown memory (`MEMORY.md` and `notes/`), exposed via MCP and indexed on CPU only.

## Hard Constraints

1. **VRAM Rule:** Active LLM (`Qwen3.5-9B` `Q5_K_M`, 16k `q8_0` KV cache, Flash Attention on) stays **100% in VRAM** (`--n-gpu-layers 999`, `--no-mmap`). Embeddings, vector indexes, and MLflow run strictly on CPU/RAM.
2. **Safety Rule:** Never commit directly to `main` (enforced by `.githooks/pre-commit`), never execute unapproved host shell commands, never store secrets in Git or Markdown memory, keep `DSH_CUA_CONSENT=elicit`.
3. **Human Gate:** No multi-GB model downloads, package-manager/admin installs without explicit confirmation. Complete and verify each phase in order.

## Unified Cross-Platform CLI

Use the exact same commands on **Windows** and **Linux**:

```sh
# Direct (works identically on both OSes):
python scripts/suiai.py verify-phase1
python scripts/suiai.py check-prereqs
python scripts/suiai.py render-configs

# Convenience shims:
./scripts/suiai.sh check-prereqs       # Linux
.\scripts\suiai.ps1 check-prereqs      # Windows
```

`scripts/render_configs.py` materializes native absolute paths for whichever OS you are currently booted into inside `harness/.generated/` (gitignored), keeping tracked templates 100% portable.

## Phased Rollout

| Phase | Scope | Status |
|-------|-------|--------|
| **Phase 1** | Dual-boot repo layout, POSIX Git safety hooks, memory repo, portable templates, prompts, skills, evals, CPU hybrid index & MCP server, training scripts, cross-platform Python ops scripts, automated verification | Ready for verification |
| **Phase 2** | Install native CUDA `llama-server`, DeepSeek Harness (`dsh`), `uv` venvs (`dvc`, `basic-memory`, `sqlite-vec`, `sentence-transformers`, `mlflow`), `promptfoo`; download `Qwen3.5-9B-Q5_K_M.gguf` + `nomic-embed-text-v1.5` | Awaiting confirmation |
| **Phase 3** | Boot `llama-server` + verify 100% VRAM residency, render & install `dsh` profile patch, wire `Basic Memory` + CPU hybrid MCP server, run initial `promptfoo` baseline | Pending |
| **Phase 4** | Start Docker MLflow stack (`docker-compose.yml`), initialize DVC local remote, verify end-to-end trace logging & HITL tagging | Pending |
| **Phase 5** | Register proactive triggers (`harness/proactive_trigger.py`) via Task Scheduler (Windows) or `cron`/`systemd` (Linux) in proposal-only mode | Pending |
| **Phase 6** | Execute first Unsloth/TRL QLoRA/DPO evolution cycle (native Linux or WSL2/Windows, with `llama-server` stopped), convert adapter to GGUF, gate with `promptfoo`, promote via `scripts/promote_release.py` | Pending |
