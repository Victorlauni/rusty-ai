#!/usr/bin/env python3
"""Pure-stdlib stdio MCP server for SUIAI CPU-only hybrid memory & safe note proposals.

Implements JSON-RPC 2.0 MCP protocol (initialize, notifications/initialized,
ping, tools/list, tools/call) with zero third-party dependencies.

Safety controls:
  - Forces CUDA_VISIBLE_DEVICES="" (CPU-only retrieval).
  - Path traversal prevention for memory_read_note and memory_propose_note.
  - Secret scanning via contains_secret() blocks secret writes.
  - Branch guard blocks memory_propose_note if memory repo HEAD is on 'main'.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("EMBED_DEVICE", "cpu")

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from memory_hybrid_index import (  # noqa: E402
    DEFAULT_EMBED_MODEL,
    contains_secret,
    reindex_memory,
    search_memory,
)

DEFAULT_AGENT_ROOT = SCRIPT_DIR.parent
MEMORY_REPO = Path(os.environ.get("MEMORY_REPO_PATH") or (DEFAULT_AGENT_ROOT.parent / "memory")).resolve()
INDEX_DB = Path(os.environ.get("MEMORY_INDEX_DB") or (DEFAULT_AGENT_ROOT / "logs" / "memory-hybrid.db")).resolve()
EMBED_MODEL = os.environ.get("EMBED_MODEL_ID", DEFAULT_EMBED_MODEL)
EMBED_BACKEND = os.environ.get("EMBED_BACKEND", "auto")

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "memory_search",
        "description": "Search suiai/memory (MEMORY.md and notes/) using CPU-only hybrid FTS5 + vector RRF retrieval.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language or keyword query."},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_reindex",
        "description": "Rebuild the CPU-only SQLite FTS5 + vector index from MEMORY.md and notes/**/*.md.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "memory_read_note",
        "description": "Read a Markdown file inside suiai/memory by relative path (read-only, traversal blocked).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "relative_path": {"type": "string", "description": "Relative path such as MEMORY.md or notes/hardware-profile.md"},
            },
            "required": ["relative_path"],
        },
    },
    {
        "name": "memory_propose_note",
        "description": (
            "Stage a proposed Markdown note under notes/ in suiai/memory WITHOUT committing. "
            "Blocks secrets, blocks path traversal, and refuses writes when the memory repo is on 'main'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "relative_path": {"type": "string", "description": "Target relative path inside notes/, e.g. notes/proposal-item.md"},
                "content": {"type": "string", "description": "Proposed Markdown content (must contain zero secrets)."},
                "rationale": {"type": "string", "description": "Short rationale for human review."},
            },
            "required": ["relative_path", "content", "rationale"],
        },
    },
]


def _resolve_safe_path(relative_path: str, must_be_under_notes: bool = False) -> Path:
    candidate = (MEMORY_REPO / relative_path).resolve()
    try:
        candidate.relative_to(MEMORY_REPO)
    except ValueError as exc:
        raise ValueError(f"Path traversal blocked: '{relative_path}' escapes {MEMORY_REPO}") from exc
    if must_be_under_notes:
        notes_root = (MEMORY_REPO / "notes").resolve()
        try:
            candidate.relative_to(notes_root)
        except ValueError as exc:
            raise ValueError("memory_propose_note only permits targets under notes/") from exc
        if candidate.suffix.lower() != ".md":
            raise ValueError("memory_propose_note only permits .md files")
    return candidate


def _get_git_branch(repo_path: Path) -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_path), "symbolic-ref", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
        return None
    except Exception:
        return None


def _text_result(payload: Any, is_error: bool = False) -> Dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


def _handle_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "memory_search":
        query = str(args.get("query", "")).strip()
        if not query:
            return _text_result({"error": "query is required"}, is_error=True)
        top_k = int(args.get("top_k", 5))
        if not INDEX_DB.is_file():
            reindex_memory(MEMORY_REPO, INDEX_DB, backend=EMBED_BACKEND, model_id=EMBED_MODEL)
        res = search_memory(INDEX_DB, query, top_k=top_k, backend=EMBED_BACKEND, model_id=EMBED_MODEL)
        return _text_result(res, is_error=res.get("status") != "ok")

    if name == "memory_reindex":
        res = reindex_memory(MEMORY_REPO, INDEX_DB, backend=EMBED_BACKEND, model_id=EMBED_MODEL)
        return _text_result(res, is_error=res.get("status") != "ok")

    if name == "memory_read_note":
        rel = str(args.get("relative_path", "")).strip()
        try:
            target = _resolve_safe_path(rel, must_be_under_notes=False)
        except ValueError as exc:
            return _text_result({"error": str(exc)}, is_error=True)
        if not target.is_file():
            return _text_result({"error": f"Note not found: {rel}"}, is_error=True)
        return _text_result({"relative_path": rel, "content": target.read_text(encoding="utf-8")})

    if name == "memory_propose_note":
        rel = str(args.get("relative_path", "")).strip()
        content = str(args.get("content", ""))
        rationale = str(args.get("rationale", "")).strip()

        secret_hit = contains_secret(content)
        if secret_hit:
            return _text_result(
                {
                    "status": "rejected",
                    "reason": f"Secret pattern detected ({secret_hit}). Never store secrets in Markdown memory or Git.",
                },
                is_error=True,
            )

        try:
            target = _resolve_safe_path(rel, must_be_under_notes=True)
        except ValueError as exc:
            return _text_result({"status": "rejected", "reason": str(exc)}, is_error=True)

        branch = _get_git_branch(MEMORY_REPO)
        if branch in (None, "main"):
            return _text_result(
                {
                    "status": "rejected",
                    "reason": (
                        f"Memory repo branch is '{branch}'. Direct writes on 'main' are blocked. "
                        "Create a proposal branch first (e.g., git -C <memory_repo> checkout -b memory/proposal-YYYY-MM-DD)."
                    ),
                },
                is_error=True,
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return _text_result(
            {
                "status": "staged_for_human_review",
                "branch": branch,
                "relative_path": target.relative_to(MEMORY_REPO).as_posix(),
                "rationale": rationale,
                "auto_committed": False,
                "next_step": "Human reviews git diff, commits on proposal branch, and merges into main when approved.",
            }
        )

    return _text_result({"error": f"Unknown tool: {name}"}, is_error=True)


def _send(obj: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue

        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no id and expect no response.
        if msg_id is None:
            continue

        if method == "initialize":
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "suiai-hybrid-memory", "version": "0.1.0"},
                    },
                }
            )
        elif method == "ping":
            _send({"jsonrpc": "2.0", "id": msg_id, "result": {}})
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") or {}
            res = _handle_tool_call(tool_name, tool_args)
            _send({"jsonrpc": "2.0", "id": msg_id, "result": res})
        else:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
