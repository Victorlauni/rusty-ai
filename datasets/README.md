# Datasets (`datasets/`)

Append-only JSONL training datasets exported from human-reviewed MLflow traces live here.
Raw datasets are **ignored by Git** and tracked by **DVC** using a local folder remote (`../.dvc-storage`).

## Directory Conventions

- `datasets/schemas/`: Versioned example schemas (tracked by Git; NO real user data or secrets).
- `datasets/sft/hitl_approved.jsonl`: Append-only SFT examples approved during HITL triage (DVC-tracked).
- `datasets/dpo/hitl_preferences.jsonl`: Append-only preference pairs (`prompt`, `chosen`, `rejected`) (DVC-tracked).

## Safety Policy

- Run `rusty-ai trace export --out datasets/sft/hitl_approved.jsonl --format sft` (or `--format dpo`) so captured payloads are redacted for secrets and deduplicated by `trace_id` before appending.
- Never rewrite or delete historical rows manually; append new verified corrections instead and run `dvc add datasets/sft datasets/dpo`.
