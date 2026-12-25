# `rusty-ai` — Local Proactive HITL-Evolving AI Partner

Cross-platform Rust control plane (**7-crate Cargo workspace**, `edition = "2021"`, MSRV `1.84`) for a local-first, human-in-the-loop (HITL) evolving AI partner running identically on **Windows 11 and Linux** (RTX 4070 Ti 12 GB VRAM / 32 GB RAM).

Two separate Git repositories (**SHA-256 object format**, `--object-format=sha256`) live side by side (`./agent` and `./memory`):

- `agent/` — 7-crate Rust control plane (`rusty-ai`), `dsh` harness templates, prompts, skills, evals, Phase 6 training scripts (`training/`), Docker Compose MLflow stack, and `agent-release.yaml`.
- `memory/` (`../memory`) — Human-readable Markdown memory (`MEMORY.md`, `notes/`, `journal/`, `memory/`, `archive.md`), exposed via `rusty-ai mcp-memory` and indexed on CPU only.

## Workspace Crates

| Crate | Purpose |
|-------|---------|
| `rusty-ai-core` | Path/env config (`RUSTY_AI_*` -> `SUIAI_*`), release manifest + streaming SHA-256, read-only command allowlist, secret scanner/redactor, quiet `NO_REPLY` + untrusted fencing |
| `rusty-ai-db` | Single WAL SQLite `state.db` with `write_floor` protection: `traces`, `trace_tags`, event-sourced HITL `items`, and `proactive_runs` with single-slot catch-up |
| `rusty-ai-supervisor` | Two-tier VRAM preflight gate, crash-loop brake, Win32 Job Object / Unix process-group containment, PID + start-time identity, clean stop + reclaimed VRAM reporting |
| `rusty-ai-proxy` | Loopback OpenAI-compatible trace & safety proxy (`127.0.0.1:8081/v1`) with SSE pass-through, secret redaction, and non-blocking `state.db` trace capture |
| `rusty-ai-memory` | CPU-only hybrid retrieval (`SQLite FTS5` + vector RRF `k=60`), deterministic status-line migration, owner-rule immunity, `rusty-ai mcp-memory` stdio JSON-RPC 2.0 server, default `HashEmbedder` + optional `--features onnx-embed` CPU-only `nomic-embed-text-v1.5` backend |
| `rusty-ai-proactive` | Zero-LLM `--precheck` gate, single-slot crash/sleep catch-up, tool-free `reflect` with exact line-hash & <=25% loss validation onto `agent/memory-YYYY-MM-DD`, read-only `brief` with `NO_REPLY` handling, and generate-only `schedule render` |
| `rusty-ai-cli` | Unified `rusty-ai` binary exposing all control-plane, hook, memory, proxy, trace, items, and proactive subcommands |

## Hard Constraints

1. **VRAM Rule:** Active LLM (`Qwen3.5-9B` `Q5_K_M`, 16k `q8_0` KV cache, Flash Attention on) stays **100% in VRAM** (`--n-gpu-layers 999`, `--no-mmap`). Embeddings (default `HashEmbedder` or optional CPU-only `onnx-embed`), vector indexes, and MLflow run strictly on CPU/RAM (0 GB VRAM).
2. **Safety Rule:** Never commit directly to `main` (enforced by thin POSIX `.githooks/pre-commit` shims calling `rusty-ai hook pre-commit`), never execute unapproved host shell commands, never store secrets in Git/memory/traces, keep `DSH_CUA_CONSENT=elicit`.
3. **Human Gate:** No silent multi-GB downloads, package/admin installs, or auto-registered OS scheduled tasks (`rusty-ai schedule render` is generate-only).

## Quick Start

```sh
# Build (default offline pure-Rust HashEmbedder; 0 downloads)
cargo build --workspace

# Optional CPU-only ONNX embedding backend (requires local model.onnx, tokenizer.json, and ORT dylib)
cargo check --workspace --features onnx-embed

# Read-only health check & config rendering
rusty-ai doctor --skip-hash
rusty-ai render-configs

# Runtime supervisor + loopback trace proxy (:8081 -> llama-server :8080)
rusty-ai start --skip-hash
rusty-ai status
rusty-ai trace list
rusty-ai stop

# HITL items & CPU-only hybrid memory
rusty-ai items list
rusty-ai memory reindex
rusty-ai memory search "VRAM budget" --mode hybrid
rusty-ai mcp-memory

# Proactive automation (generate-only scheduler templates; proposal-only reflection)
rusty-ai reflect --dry-run
rusty-ai brief --precheck "git status --short"
rusty-ai schedule render --os windows   # or linux | macos
```

## Milestone Status

| Milestone | Scope | Status |
|-----------|-------|--------|
| **M1 — Slices 1–4** | 7-crate Rust control plane (`core`, `db`, `supervisor`, `proxy`, `memory`, `proactive`, `cli`), optional CPU `onnx-embed` feature, thin POSIX `.githooks/pre-commit` shim, legacy Python control-plane retirement | Implemented on `feat/m1-rust-control-plane` |
| **M2+** | Live evolution cycle (`training/` QLoRA/DPO with `llama-server` stopped), GGUF conversion, `promptfoo` eval gate, release promotion (`scripts/promote_release.py`) | Planned |
