---
name: safe-memory-curate
description: Proposes durable Markdown updates to the separate suiai/memory Git repo on a proposal branch with secret scanning and human review.
whenToUse: Invoke when proposing new preferences, architecture decisions, or project notes for long-term memory.
parameters:
  note_path:
    type: string
    default: "notes/inbox.md"
    description: Relative Markdown path inside notes/ in the memory repository.
  branch_name:
    type: string
    default: "memory/proposal-pending"
    description: Proposal branch name (must never be main).
---

# Safe Memory Curate

## Safety Boundaries

- **NEVER** commit directly to `main`. Verify the active branch in `suiai/memory` (`../memory`) is NOT `main` before writing.
- **NEVER** write API keys, tokens, passwords, private keys, or `.env` values into Markdown notes.
- Only propose writes inside `notes/` (no path traversal).

## Steps

1. Check existing memory via `memory_search` to avoid duplicating or contradicting existing notes.
2. Confirm the proposed content contains zero secrets or personal credentials.
3. Verify the target branch is a proposal branch (e.g., `memory/proposal-YYYY-MM-DD`). If on `main`, stop and ask the user to create/approve the proposal branch first.
4. Call `memory_propose_note` to stage the draft file and return the summary + rationale.
5. Present the draft diff and ask the human to review, commit, and merge when satisfied.
