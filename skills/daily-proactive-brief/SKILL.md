---
name: daily-proactive-brief
description: Generates a concise morning briefing from local memory, recent repo status, and pending HITL review items without side effects.
whenToUse: Triggered each morning by Task Scheduler or on demand when the user asks for a daily briefing.
parameters:
  lookback_hours:
    type: integer
    default: 24
    description: Hours of recent activity and logs to summarize.
---

# Daily Proactive Brief

## Safety Boundaries

- **Read-only.** Do not edit repository files, commit to Git, or execute host-modifying commands.
- Never include secret values or `.env` contents in the brief.

## Steps

1. Read `MEMORY.md` and check the `Pending HITL Review Queue`.
2. Inspect read-only `git status --short --branch` for the `agent` and `memory` repositories (`../memory`).
3. Check the latest overnight reflection log in `logs/reflection-*.md` if present.
4. Check `http://127.0.0.1:8080/health` and `http://127.0.0.1:5000/health` status (report reachable/offline).
5. Produce a concise brief with three sections:
   - **System Health** (inference, MLflow, branch state)
   - **Pending HITL Approvals** (proposal branches, dataset reviews, release promotions)
   - **Recommended Top 3 Next Steps** (wait for user confirmation before acting)
