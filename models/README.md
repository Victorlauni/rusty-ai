# Models (`models/`)

Large model weights and LoRA adapters are **ignored by Git** and tracked by **DVC** using a local folder remote (`../.dvc-storage`).

## Expected Paths (Populated in Phase 2+)

- `models/base/Qwen3.5-9B-Q5_K_M.gguf` — Quantized base model served natively by `llama-server` (~6.5 GB).
- `models/adapters/<run_id>/peft/` — Unsloth/TRL PEFT LoRA adapter output (`adapter_config.json`, `adapter_model.safetensors`).
- `models/adapters/<run_id>/adapter.gguf` — Converted GGUF LoRA adapter loaded dynamically via `llama-server --lora`.

## Integrity Pinning

Always verify and record SHA-256 hashes in `agent-release.yaml` before launching or promoting a release. `rusty-ai release check` and `rusty-ai start` verify both base model and active adapter SHA-256 hashes when pinned.
