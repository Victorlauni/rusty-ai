#!/usr/bin/env python3
"""CPU-only hybrid retrieval index (SQLite FTS5 + sqlite-vec / cosine RRF).

Hard VRAM Rule:
  Forces CUDA_VISIBLE_DEVICES="" before any ML imports so embeddings and vector
  indexing ALWAYS run on CPU/RAM and never compete with llama-server.exe.

Backends:
  - nomic : Production backend using nomic-ai/nomic-embed-text-v1.5 (CPU) via
            sentence-transformers + sqlite-vec (with pure-Python cosine fallback).
  - hash  : Zero-download deterministic stdlib feature-hash vector backend for
            Phase 1 offline verification without PyTorch/HuggingFace weights.
  - auto  : Uses 'nomic' if sentence-transformers is installed and local weights
            are available, otherwise falls back cleanly to 'hash'.
"""

from __future__ import annotations

import os

# Enforce CPU-only execution BEFORE importing any ML/CUDA libraries.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("EMBED_DEVICE", "cpu")

import argparse
import hashlib
import json
import math
import re
import sqlite3
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("openai_or_api_key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("github_pat_classic", re.compile(r"ghp_[A-Za-z0-9]{30,}")),
    ("github_pat_fine", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("huggingface_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("slack_token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    (
        "private_key_block",
        re.compile(r"-----BEGIN (RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    ),
]

DEFAULT_EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
DEFAULT_AGENT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MEMORY_REPO = DEFAULT_AGENT_ROOT.parent / "memory"
DEFAULT_INDEX_DB = DEFAULT_AGENT_ROOT / "logs" / "memory-hybrid.db"
HASH_DIM = 256
NOMIC_DIM = 768
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_NOMIC_MODEL_CACHE: Dict[str, object] = {}


def contains_secret(text: str) -> Optional[str]:
    """Return the matched secret rule name if text contains a secret pattern."""
    for line in text.splitlines():
        if "# suiai:allow-secret-example" in line:
            continue
        for rule_name, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                return rule_name
    return None


def _try_load_sqlite_vec(conn: sqlite3.Connection) -> bool:
    try:
        import sqlite_vec  # type: ignore

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return True
    except Exception:
        return False


def _serialize_f32(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _deserialize_f32(blob: bytes) -> List[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _hash_embed(text: str, dim: int = HASH_DIM) -> List[float]:
    """Deterministic zero-dependency normalized feature-hash embedding (CPU)."""
    vec = [0.0] * dim
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def _get_nomic_model(model_id: str):
    if model_id not in _NOMIC_MODEL_CACHE:
        try:
            from fastembed import TextEmbedding  # type: ignore

            _NOMIC_MODEL_CACHE[model_id] = ("fastembed", TextEmbedding(model_name=model_id))
        except Exception:
            from sentence_transformers import SentenceTransformer  # type: ignore

            _NOMIC_MODEL_CACHE[model_id] = (
                "sentence_transformers",
                SentenceTransformer(model_id, trust_remote_code=True, device="cpu"),
            )
    return _NOMIC_MODEL_CACHE[model_id]


def _resolve_backend(requested: str) -> str:
    if requested in ("nomic", "hash"):
        return requested
    for mod_name in ("fastembed", "sentence_transformers"):
        try:
            __import__(mod_name)
            return "nomic"
        except Exception:
            continue
    return "hash"


def _embed_text(text: str, backend: str, is_query: bool, model_id: str) -> List[float]:
    if backend == "nomic":
        engine, model = _get_nomic_model(model_id)
        prefix = "search_query: " if is_query else "search_document: "
        if engine == "fastembed":
            raw = next(iter(model.embed([prefix + text])))
            vec = [float(x) for x in raw]
            norm = math.sqrt(sum(v * v for v in vec))
            return [v / norm for v in vec] if norm > 0.0 else vec
        emb = model.encode(prefix + text, normalize_embeddings=True)
        return [float(x) for x in emb]
    return _hash_embed(text, HASH_DIM)


def _markdown_chunks(memory_dir: Path) -> List[Tuple[str, str, str]]:
    """Collect (relative_path, heading, content) chunks from MEMORY.md and notes/."""
    files: List[Path] = []
    root_memory = memory_dir / "MEMORY.md"
    if root_memory.is_file():
        files.append(root_memory)
    notes_dir = memory_dir / "notes"
    if notes_dir.is_dir():
        files.extend(sorted(notes_dir.rglob("*.md")))

    chunks: List[Tuple[str, str, str]] = []
    for path in files:
        rel = path.relative_to(memory_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        current_heading = path.stem
        buffer: List[str] = []

        def flush() -> None:
            body = "\n".join(buffer).strip()
            if body:
                chunks.append((rel, current_heading, body))

        for line in text.splitlines():
            if line.startswith("#"):
                flush()
                buffer = []
                current_heading = line.lstrip("#").strip() or path.stem
            else:
                buffer.append(line)
        flush()
    return chunks


def _init_schema(
    conn: sqlite3.Connection,
    dim: int,
    use_sqlite_vec: bool,
) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rel_path TEXT NOT NULL,
            heading TEXT NOT NULL,
            text TEXT NOT NULL,
            content_sha256 TEXT NOT NULL
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
            rel_path,
            heading,
            text,
            content='documents',
            content_rowid='id'
        );

        CREATE TABLE IF NOT EXISTS documents_vec_fallback (
            doc_id INTEGER PRIMARY KEY,
            embedding BLOB NOT NULL
        );
        """
    )
    if use_sqlite_vec:
        conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS documents_vec USING vec0("
            f"doc_id INTEGER PRIMARY KEY, embedding float[{dim}])"
        )


def _fts_safe_query(query: str) -> str:
    tokens = [t for t in TOKEN_RE.findall(query) if len(t) > 1]
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens)


def reindex_memory(
    memory_dir: Path,
    db_path: Path,
    backend: str = "auto",
    model_id: str = DEFAULT_EMBED_MODEL,
) -> Dict[str, object]:
    resolved = _resolve_backend(backend)
    dim = NOMIC_DIM if resolved == "nomic" else HASH_DIM

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        use_sqlite_vec = _try_load_sqlite_vec(conn)
        _init_schema(conn, dim, use_sqlite_vec)

        conn.execute("DELETE FROM documents")
        conn.execute("DELETE FROM documents_fts")
        conn.execute("DELETE FROM documents_vec_fallback")
        if use_sqlite_vec:
            conn.execute("DELETE FROM documents_vec")

        chunks = _markdown_chunks(memory_dir)
        for rel_path, heading, body in chunks:
            combined = f"{heading}\n{body}"
            digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()
            cur = conn.execute(
                "INSERT INTO documents (rel_path, heading, text, content_sha256) VALUES (?, ?, ?, ?)",
                (rel_path, heading, body, digest),
            )
            doc_id = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO documents_fts(rowid, rel_path, heading, text) VALUES (?, ?, ?, ?)",
                (doc_id, rel_path, heading, body),
            )
            emb = _embed_text(combined, resolved, is_query=False, model_id=model_id)
            blob = _serialize_f32(emb)
            conn.execute(
                "INSERT INTO documents_vec_fallback(doc_id, embedding) VALUES (?, ?)",
                (doc_id, blob),
            )
            if use_sqlite_vec:
                conn.execute(
                    "INSERT INTO documents_vec(doc_id, embedding) VALUES (?, ?)",
                    (doc_id, blob),
                )

        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('backend', ?)", (resolved,))
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('dim', ?)", (str(dim),))
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('model_id', ?)", (model_id,))
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('vector_engine', ?)",
            ("sqlite-vec" if use_sqlite_vec else "cosine-fallback",),
        )
        conn.commit()
        return {
            "status": "ok",
            "device": "cpu",
            "backend": resolved,
            "vector_engine": "sqlite-vec" if use_sqlite_vec else "cosine-fallback",
            "chunks_indexed": len(chunks),
            "db_path": str(db_path),
        }
    finally:
        conn.close()


def search_memory(
    db_path: Path,
    query: str,
    top_k: int = 5,
    rrf_k: int = 60,
    backend: str = "auto",
    model_id: str = DEFAULT_EMBED_MODEL,
) -> Dict[str, object]:
    if not db_path.is_file():
        return {
            "status": "error",
            "error": f"Index database not found: {db_path}. Run with --reindex first.",
            "device": "cpu",
            "results": [],
        }

    conn = sqlite3.connect(str(db_path))
    try:
        use_sqlite_vec = _try_load_sqlite_vec(conn)
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        active_backend = meta.get("backend") or _resolve_backend(backend)
        active_model = meta.get("model_id") or model_id
        vector_engine = "sqlite-vec" if use_sqlite_vec and meta.get("vector_engine") == "sqlite-vec" else "cosine-fallback"

        fts_scores: List[int] = []
        fts_query = _fts_safe_query(query)
        if fts_query:
            rows = conn.execute(
                "SELECT rowid FROM documents_fts WHERE documents_fts MATCH ? ORDER BY bm25(documents_fts) LIMIT ?",
                (fts_query, max(top_k * 4, 20)),
            ).fetchall()
            fts_scores = [int(r[0]) for r in rows]

        query_emb = _embed_text(query, active_backend, is_query=True, model_id=active_model)
        query_blob = _serialize_f32(query_emb)

        vec_ranks: List[int] = []
        if vector_engine == "sqlite-vec":
            try:
                rows = conn.execute(
                    "SELECT doc_id, distance FROM documents_vec WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
                    (query_blob, max(top_k * 4, 20)),
                ).fetchall()
                vec_ranks = [int(r[0]) for r in rows]
            except Exception:
                vector_engine = "cosine-fallback"

        if vector_engine == "cosine-fallback":
            rows = conn.execute("SELECT doc_id, embedding FROM documents_vec_fallback").fetchall()
            scored = []
            for doc_id, blob in rows:
                emb = _deserialize_f32(blob)
                scored.append((int(doc_id), _cosine_similarity(query_emb, emb)))
            scored.sort(key=lambda item: item[1], reverse=True)
            vec_ranks = [doc_id for doc_id, _ in scored[: max(top_k * 4, 20)]]

        rrf: Dict[int, float] = {}
        for rank, doc_id in enumerate(fts_scores, start=1):
            rrf[doc_id] = rrf.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))
        for rank, doc_id in enumerate(vec_ranks, start=1):
            rrf[doc_id] = rrf.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

        top_ids = sorted(rrf.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results = []
        for doc_id, score in top_ids:
            row = conn.execute(
                "SELECT rel_path, heading, text FROM documents WHERE id = ?",
                (doc_id,),
            ).fetchone()
            if row:
                results.append(
                    {
                        "id": doc_id,
                        "rel_path": row[0],
                        "heading": row[1],
                        "score": round(score, 6),
                        "snippet": row[2][:400],
                    }
                )

        return {
            "status": "ok",
            "device": "cpu",
            "backend": active_backend,
            "vector_engine": vector_engine,
            "query": query,
            "results": results,
        }
    finally:
        conn.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SUIAI CPU-only hybrid memory index")
    parser.add_argument("--memory-dir", type=Path, default=Path(os.environ.get("MEMORY_REPO_PATH") or DEFAULT_MEMORY_REPO))
    parser.add_argument("--db-path", type=Path, default=Path(os.environ.get("MEMORY_INDEX_DB") or DEFAULT_INDEX_DB))
    parser.add_argument("--backend", choices=("auto", "nomic", "hash"), default="auto")
    parser.add_argument("--model-id", default=os.environ.get("EMBED_MODEL_ID", DEFAULT_EMBED_MODEL))
    parser.add_argument("--reindex", action="store_true")
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    payload: Dict[str, object] = {}
    if args.reindex:
        payload["reindex"] = reindex_memory(
            args.memory_dir,
            args.db_path,
            backend=args.backend,
            model_id=args.model_id,
        )
    if args.query is not None:
        search_res = search_memory(
            args.db_path,
            args.query,
            top_k=args.top_k,
            backend=args.backend,
            model_id=args.model_id,
        )
        if args.reindex:
            payload.update(search_res)
        else:
            payload = search_res
    elif not args.reindex:
        parser.error("Specify --reindex and/or --query")

    print(json.dumps(payload, indent=2))
    return 0 if payload.get("status", "ok") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
