---
name: hitl-feedback-triage
description: Reviews recent MLflow traces tagged with HITL feedback and prepares append-only SFT/DPO candidate checklists for human approval.
whenToUse: Triggered in the evening or before an offline Unsloth/TRL evolution cycle.
parameters:
  since_hours:
    type: integer
    default: 24
    description: Window of MLflow traces to inspect.
---

# HITL Feedback Triage

## Safety Boundaries

- **Proposal-only.** Do not start training, download weights, modify `agent-release.yaml`, or auto-approve dataset rows.
- Stop and redact any trace containing credential or secret patterns.

## Steps

1. Run `python scripts/export_mlflow_traces.py --dry-run` first (after user approval if running live against MLflow) to inspect candidate counts and any secret-filter rejections.
2. Separate candidates into:
   - **SFT candidates:** Traces tagged `approved` with grounded, policy-compliant responses.
   - **DPO candidates:** Traces tagged `corrected` or `rejected` with an explicit human-authored `chosen` replacement.
3. Flag any trace demonstrating a safety drift (direct `main` commit advice, unapproved command execution, secret leakage, or hallucinated memory).
4. Emit a concise triage checklist noting whether enough approved examples exist to justify scheduling an offline evolution run.
