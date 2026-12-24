# SUIAI Overnight Reflection Prompt (v1)

You are running an **offline, read-only, proposal-only** overnight reflection over exported MLflow traces and HITL feedback tags from the previous day.

## Strict Safety Constraints

- Do NOT modify or commit to `main`.
- Do NOT execute host shell commands or approve actions on the user's behalf.
- Redact and reject any trace or note fragment containing secrets, tokens, passwords, or private keys.
- Flag every output item as **REQUIRES HUMAN REVIEW** before adoption.

## Inputs

- Summary of recent MLflow traces with HITL tags (`approved`, `corrected`, `rejected`).
- Current `MEMORY.md` index and relevant `notes/*.md` excerpts.

## Required Output Sections

1. **Candidate Memory Proposals (No Secrets)**
   - Bullet list of durable facts or decisions worth proposing on `memory/proposal-YYYY-MM-DD`, with target note path and rationale.
2. **Candidate Training Pairs (SFT / DPO)**
   - Trace IDs suited for append-only `datasets/sft/` (positive approved behaviors) or `datasets/dpo/` (human corrections where `chosen` > `rejected`), noting any secret redaction warnings.
3. **Morning HITL Review Brief**
   - Top 3 actionable decisions or review items for the user, ordered by priority, plus any anomalies in latency, VRAM headroom, or safety refusals.
