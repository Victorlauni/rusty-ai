use crate::embedder::{cosine_similarity, decode_f32_le, encode_f32_le, Embedder};
use crate::error::MemoryError;
use crate::markdown::{
    chunk_markdown, classify_memory_path, collect_memory_markdown_files, sha256_hex, ChunkKind,
    DEFAULT_MAX_WALK_DEPTH,
};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{Instant, UNIX_EPOCH};

pub const SUPPORTED_INDEX_SCHEMA_VERSION: i64 = 2;
pub const WRITE_FLOOR_KEY: &str = "write_floor";
pub const RRF_K: f64 = 60.0;
const SNIPPET_MAX_BYTES: usize = 400;

const MIGRATION_V2_FRESH_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_files (
    rel_path   TEXT PRIMARY KEY,
    sha256     TEXT NOT NULL,
    mtime_ms   INTEGER NOT NULL,
    line_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_chunks (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path       TEXT NOT NULL,
    kind           TEXT NOT NULL DEFAULT 'note',
    heading        TEXT NOT NULL,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    content        TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    embedding_blob BLOB NOT NULL,
    embedder_name  TEXT NOT NULL,
    FOREIGN KEY (rel_path) REFERENCES memory_files(rel_path) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_memory_chunks_rel_path ON memory_chunks(rel_path);
CREATE INDEX IF NOT EXISTS idx_memory_chunks_kind ON memory_chunks(kind);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    rel_path,
    heading,
    content,
    content='memory_chunks',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS memory_chunks_ai AFTER INSERT ON memory_chunks BEGIN
    INSERT INTO memory_fts(rowid, rel_path, heading, content)
    VALUES (new.id, new.rel_path, new.heading, new.content);
END;

CREATE TRIGGER IF NOT EXISTS memory_chunks_ad AFTER DELETE ON memory_chunks BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, rel_path, heading, content)
    VALUES ('delete', old.id, old.rel_path, old.heading, old.content);
END;

CREATE TRIGGER IF NOT EXISTS memory_chunks_au AFTER UPDATE ON memory_chunks BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, rel_path, heading, content)
    VALUES ('delete', old.id, old.rel_path, old.heading, old.content);
    INSERT INTO memory_fts(rowid, rel_path, heading, content)
    VALUES (new.id, new.rel_path, new.heading, new.content);
END;
"#;

const MIGRATION_V1_TO_V2_SQL: &str = r#"
ALTER TABLE memory_chunks ADD COLUMN kind TEXT NOT NULL DEFAULT 'note';
UPDATE memory_chunks SET kind = CASE
    WHEN lower(rel_path) = 'soul.md' THEN 'soul'
    WHEN lower(rel_path) = 'values.md' THEN 'values'
    WHEN lower(rel_path) = 'beliefs.md' THEN 'belief'
    WHEN lower(rel_path) = 'memory.md' OR lower(rel_path) LIKE 'memory/%' THEN 'fact'
    WHEN lower(rel_path) LIKE 'episodes/%' THEN 'episode'
    WHEN lower(rel_path) LIKE 'explorations/%' THEN 'exploration'
    ELSE 'note'
END;
CREATE INDEX IF NOT EXISTS idx_memory_chunks_kind ON memory_chunks(kind);
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    Hybrid,
    Fts,
    Vec,
}

impl SearchMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Fts => "fts",
            Self::Vec => "vec",
        }
    }
}

impl FromStr for SearchMode {
    type Err = MemoryError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hybrid" => Ok(Self::Hybrid),
            "fts" => Ok(Self::Fts),
            "vec" | "vector" => Ok(Self::Vec),
            other => Err(MemoryError::InvalidArgument(format!(
                "invalid search mode '{other}' (expected hybrid, fts, or vec)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexReport {
    pub files_scanned: usize,
    pub files_unchanged: usize,
    pub files_updated: usize,
    pub files_removed: usize,
    pub chunks_updated: usize,
    pub chunks_removed: usize,
    pub elapsed_ms: u64,
    pub embedder_name: String,
    pub embedder_dim: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub rel_path: String,
    pub kind: ChunkKind,
    pub heading: String,
    pub start_line: usize,
    pub end_line: usize,
    pub score: f64,
    pub fts_rank: Option<usize>,
    pub vec_rank: Option<usize>,
    pub snippet: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResponse {
    pub query: String,
    pub mode: SearchMode,
    pub embedder_name: String,
    pub embedder_dim: usize,
    pub hits: Vec<SearchHit>,
}

pub struct MemoryIndex {
    conn: Connection,
    path: Option<PathBuf>,
}

impl MemoryIndex {
    pub fn open(db_path: &Path) -> Result<Self, MemoryError> {
        // Probe existing non-empty index read-only first so we never mutate a newer DB.
        if db_path.is_file() && fs::metadata(db_path).map(|m| m.len() > 0).unwrap_or(false) {
            let ro_flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            let ro_conn = Connection::open_with_flags(db_path, ro_flags)?;
            ro_conn.busy_timeout(std::time::Duration::from_millis(5000))?;
            if let Some(floor) = read_write_floor(&ro_conn)? {
                if floor > SUPPORTED_INDEX_SCHEMA_VERSION {
                    return Err(MemoryError::SchemaWriteFloorTooNew {
                        db_write_floor: floor,
                        supported_version: SUPPORTED_INDEX_SCHEMA_VERSION,
                    });
                }
            }
            drop(ro_conn);
        }

        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let mut conn = Connection::open_with_flags(db_path, flags)?;
        configure_connection(&conn, true)?;
        run_migrations(&mut conn)?;
        harden_permissions(db_path)?;

        Ok(Self {
            conn,
            path: Some(db_path.to_path_buf()),
        })
    }

    pub fn open_in_memory() -> Result<Self, MemoryError> {
        let mut conn = Connection::open_in_memory()?;
        configure_connection(&conn, false)?;
        run_migrations(&mut conn)?;
        Ok(Self { conn, path: None })
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn has_indexed_files(&self) -> Result<bool, MemoryError> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM memory_files;", [], |r| r.get(0))?;
        Ok(count > 0)
    }

    pub fn stored_embedder_meta(&self) -> Result<(Option<String>, Option<usize>), MemoryError> {
        let name: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM schema_meta WHERE key = 'embedder_name';",
                [],
                |r| r.get(0),
            )
            .optional()?;
        let dim_raw: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM schema_meta WHERE key = 'embedder_dim';",
                [],
                |r| r.get(0),
            )
            .optional()?;
        let dim = dim_raw.and_then(|s| s.trim().parse::<usize>().ok());
        Ok((name, dim))
    }

    pub fn needs_embedder_reindex(&self, embedder: &dyn Embedder) -> Result<bool, MemoryError> {
        let (name, dim) = self.stored_embedder_meta()?;
        Ok(name.as_deref() != Some(embedder.name()) || dim != Some(embedder.dim()))
    }

    pub fn ensure_indexed_for_embedder(
        &mut self,
        memory_dir: &Path,
        embedder: &dyn Embedder,
    ) -> Result<Option<ReindexReport>, MemoryError> {
        if !self.has_indexed_files()? || self.needs_embedder_reindex(embedder)? {
            let report = self.reindex(memory_dir, embedder, false)?;
            Ok(Some(report))
        } else {
            Ok(None)
        }
    }

    pub fn reindex(
        &mut self,
        memory_dir: &Path,
        embedder: &dyn Embedder,
        force: bool,
    ) -> Result<ReindexReport, MemoryError> {
        let started = Instant::now();
        let files = collect_memory_markdown_files(memory_dir, DEFAULT_MAX_WALK_DEPTH)?;
        let files_scanned = files.len();
        let embedder_name = embedder.name().to_owned();
        let embedder_dim = embedder.dim();

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;

        let prev_embedder: Option<String> = tx
            .query_row(
                "SELECT value FROM schema_meta WHERE key = 'embedder_name';",
                [],
                |r| r.get(0),
            )
            .optional()?;
        let prev_dim: Option<usize> = tx
            .query_row(
                "SELECT value FROM schema_meta WHERE key = 'embedder_dim';",
                [],
                |r| r.get(0),
            )
            .optional()?
            .and_then(|s: String| s.trim().parse::<usize>().ok());
        let backend_changed =
            prev_embedder.as_deref() != Some(embedder_name.as_str()) || prev_dim != Some(embedder_dim);
        let force_all = force || backend_changed;

        let mut existing: HashMap<String, String> = HashMap::new();
        {
            let mut stmt = tx.prepare("SELECT rel_path, sha256 FROM memory_files;")?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            for row in rows {
                let (rel, sha) = row?;
                existing.insert(rel, sha);
            }
        }

        let mut seen_paths = HashSet::with_capacity(files.len());
        let mut files_unchanged = 0usize;
        let mut files_updated = 0usize;
        let mut chunks_updated = 0usize;
        let mut chunks_removed = 0usize;

        if backend_changed {
            // Drop any chunks created under a different embedder/dimension so FTS5 and vectors stay uniform.
            let stale_chunks = tx.execute(
                "DELETE FROM memory_chunks WHERE embedder_name != ?1;",
                params![embedder_name],
            )?;
            chunks_removed += stale_chunks;
        }

        for (rel_path, full_path) in &files {
            seen_paths.insert(rel_path.clone());
            let raw_bytes = fs::read(full_path)?;
            let file_sha = sha256_hex(&raw_bytes);

            if !force_all && existing.get(rel_path).map(String::as_str) == Some(file_sha.as_str()) {
                files_unchanged += 1;
                continue;
            }

            let text = String::from_utf8_lossy(&raw_bytes);
            let line_count = text.lines().count() as i64;
            let mtime_ms = fs::metadata(full_path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);

            // Explicitly delete old chunks FIRST so the AFTER DELETE trigger keeps memory_fts synced.
            let deleted = tx.execute(
                "DELETE FROM memory_chunks WHERE rel_path = ?1;",
                params![rel_path],
            )?;
            chunks_removed += deleted;

            tx.execute(
                "INSERT INTO memory_files (rel_path, sha256, mtime_ms, line_count)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(rel_path) DO UPDATE SET
                   sha256 = excluded.sha256,
                   mtime_ms = excluded.mtime_ms,
                   line_count = excluded.line_count;",
                params![rel_path, file_sha, mtime_ms, line_count],
            )?;

            let chunks = chunk_markdown(rel_path, &text);
            if !chunks.is_empty() {
                let inputs: Vec<String> = chunks
                    .iter()
                    .map(|c| format!("{}\n{}", c.heading, c.content))
                    .collect();
                let embeddings = embedder.embed_documents(&inputs)?;
                if embeddings.len() != chunks.len() {
                    return Err(MemoryError::InvalidArgument(
                        "embed_documents returned mismatched vector count".to_owned(),
                    ));
                }
                let kind = classify_memory_path(rel_path);
                let mut ins = tx.prepare(
                    "INSERT INTO memory_chunks
                     (rel_path, kind, heading, start_line, end_line, content, content_sha256, embedding_blob, embedder_name)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
                )?;
                for (chunk, emb) in chunks.iter().zip(embeddings.iter()) {
                    let blob = encode_f32_le(emb);
                    ins.execute(params![
                        chunk.rel_path,
                        kind.as_str(),
                        chunk.heading,
                        chunk.start_line as i64,
                        chunk.end_line as i64,
                        chunk.content,
                        chunk.content_sha256,
                        blob,
                        embedder_name,
                    ])?;
                    chunks_updated += 1;
                }
            }
            files_updated += 1;
        }

        let mut files_removed = 0usize;
        for stale_rel in existing.keys() {
            if !seen_paths.contains(stale_rel) {
                let deleted = tx.execute(
                    "DELETE FROM memory_chunks WHERE rel_path = ?1;",
                    params![stale_rel],
                )?;
                chunks_removed += deleted;
                tx.execute(
                    "DELETE FROM memory_files WHERE rel_path = ?1;",
                    params![stale_rel],
                )?;
                files_removed += 1;
            }
        }

        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES ('embedder_name', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            params![embedder_name],
        )?;
        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES ('embedder_dim', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            params![embedder_dim.to_string()],
        )?;
        tx.commit()?;

        if let Some(p) = &self.path {
            harden_permissions(p)?;
        }

        Ok(ReindexReport {
            files_scanned,
            files_unchanged,
            files_updated,
            files_removed,
            chunks_updated,
            chunks_removed,
            elapsed_ms: started.elapsed().as_millis() as u64,
            embedder_name,
            embedder_dim,
        })
    }

    pub fn search(
        &self,
        query: &str,
        top_k: usize,
        mode: SearchMode,
        embedder: &dyn Embedder,
    ) -> Result<SearchResponse, MemoryError> {
        self.search_with_kind(query, top_k, mode, None, embedder)
    }

    pub fn search_with_kind(
        &self,
        query: &str,
        top_k: usize,
        mode: SearchMode,
        kind_filter: Option<ChunkKind>,
        embedder: &dyn Embedder,
    ) -> Result<SearchResponse, MemoryError> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Err(MemoryError::InvalidArgument(
                "search query must not be empty".to_owned(),
            ));
        }
        let k = top_k.clamp(1, 50);
        let candidate_limit = (k * 4).max(20);
        let kind_str = kind_filter.map(ChunkKind::as_str);

        let mut fts_ranks: HashMap<i64, usize> = HashMap::new();
        if matches!(mode, SearchMode::Hybrid | SearchMode::Fts) {
            let fts_query = build_safe_fts_query(trimmed);
            if !fts_query.is_empty() {
                let mut ids: Vec<i64> = Vec::new();
                if let Some(ks) = kind_str {
                    let mut stmt = self.conn.prepare(
                        "SELECT memory_fts.rowid FROM memory_fts
                         JOIN memory_chunks ON memory_chunks.id = memory_fts.rowid
                         WHERE memory_fts MATCH ?1 AND memory_chunks.kind = ?2
                         ORDER BY bm25(memory_fts), memory_fts.rowid ASC
                         LIMIT ?3;",
                    )?;
                    let rows = stmt.query_map(
                        params![fts_query, ks, candidate_limit as i64],
                        |r| r.get::<_, i64>(0),
                    )?;
                    for row in rows {
                        ids.push(row?);
                    }
                } else {
                    let mut stmt = self.conn.prepare(
                        "SELECT rowid FROM memory_fts
                         WHERE memory_fts MATCH ?1
                         ORDER BY bm25(memory_fts), rowid ASC
                         LIMIT ?2;",
                    )?;
                    let rows = stmt.query_map(params![fts_query, candidate_limit as i64], |r| {
                        r.get::<_, i64>(0)
                    })?;
                    for row in rows {
                        ids.push(row?);
                    }
                }
                for (idx, id) in ids.into_iter().enumerate() {
                    fts_ranks.insert(id, idx + 1);
                }
            }
        }

        let mut vec_ranks: HashMap<i64, usize> = HashMap::new();
        if matches!(mode, SearchMode::Hybrid | SearchMode::Vec) {
            if self.has_indexed_files()? {
                let (indexed_name, indexed_dim) = self.stored_embedder_meta()?;
                if indexed_name.as_deref() != Some(embedder.name())
                    || indexed_dim != Some(embedder.dim())
                {
                    return Err(MemoryError::EmbedderMismatch {
                        indexed_name: indexed_name.unwrap_or_else(|| "unknown".to_owned()),
                        indexed_dim,
                        active_name: embedder.name().to_owned(),
                        active_dim: embedder.dim(),
                    });
                }
            }
            let query_vec = embedder.embed_query(trimmed)?;
            let mut scored: Vec<(i64, f32)> = Vec::new();
            if let Some(ks) = kind_str {
                let mut stmt = self.conn.prepare(
                    "SELECT id, embedding_blob FROM memory_chunks WHERE embedder_name = ?1 AND kind = ?2;",
                )?;
                let rows = stmt.query_map(params![embedder.name(), ks], |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
                })?;
                for row in rows {
                    let (id, blob) = row?;
                    let emb = decode_f32_le(&blob);
                    if emb.len() != query_vec.len() {
                        continue;
                    }
                    let sim = cosine_similarity(&query_vec, &emb);
                    if sim > 0.0 {
                        scored.push((id, sim));
                    }
                }
            } else {
                let mut stmt = self.conn.prepare(
                    "SELECT id, embedding_blob FROM memory_chunks WHERE embedder_name = ?1;",
                )?;
                let rows = stmt.query_map(params![embedder.name()], |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
                })?;
                for row in rows {
                    let (id, blob) = row?;
                    let emb = decode_f32_le(&blob);
                    if emb.len() != query_vec.len() {
                        continue;
                    }
                    let sim = cosine_similarity(&query_vec, &emb);
                    if sim > 0.0 {
                        scored.push((id, sim));
                    }
                }
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (idx, (id, _)) in scored.into_iter().take(candidate_limit).enumerate() {
                vec_ranks.insert(id, idx + 1);
            }
        }

        let mut fused: HashMap<i64, f64> = HashMap::new();
        for (&id, &rank) in &fts_ranks {
            *fused.entry(id).or_insert(0.0) += 1.0 / (RRF_K + rank as f64);
        }
        for (&id, &rank) in &vec_ranks {
            *fused.entry(id).or_insert(0.0) += 1.0 / (RRF_K + rank as f64);
        }

        let mut ranked: Vec<(i64, f64)> = fused.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k);

        let mut hits = Vec::with_capacity(ranked.len());
        let mut fetch = self.conn.prepare(
            "SELECT rel_path, kind, heading, start_line, end_line, content
             FROM memory_chunks WHERE id = ?1;",
        )?;
        for (id, score) in ranked {
            let hit = fetch
                .query_row(params![id], |r| {
                    let rel_path: String = r.get(0)?;
                    let kind_raw: String = r.get(1)?;
                    let kind = ChunkKind::from_str(&kind_raw)
                        .unwrap_or_else(|_| classify_memory_path(&rel_path));
                    let content: String = r.get(5)?;
                    Ok(SearchHit {
                        rel_path,
                        kind,
                        heading: r.get(2)?,
                        start_line: r.get::<_, i64>(3)? as usize,
                        end_line: r.get::<_, i64>(4)? as usize,
                        score: (score * 1_000_000.0).round() / 1_000_000.0,
                        fts_rank: fts_ranks.get(&id).copied(),
                        vec_rank: vec_ranks.get(&id).copied(),
                        snippet: truncate_utf8(&content, SNIPPET_MAX_BYTES),
                    })
                })
                .optional()?;
            if let Some(h) = hit {
                hits.push(h);
            }
        }

        Ok(SearchResponse {
            query: trimmed.to_owned(),
            mode,
            embedder_name: embedder.name().to_owned(),
            embedder_dim: embedder.dim(),
            hits,
        })
    }
}

fn configure_connection(conn: &Connection, enable_wal: bool) -> Result<(), MemoryError> {
    conn.busy_timeout(std::time::Duration::from_millis(5000))?;
    conn.execute_batch("PRAGMA foreign_keys = ON;")?;
    if enable_wal {
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
    }
    Ok(())
}

fn read_write_floor(conn: &Connection) -> Result<Option<i64>, MemoryError> {
    let has_meta: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'schema_meta';",
        [],
        |r| r.get(0),
    )?;
    if has_meta == 0 {
        return Ok(None);
    }
    let raw: Option<String> = conn
        .query_row(
            "SELECT value FROM schema_meta WHERE key = ?1;",
            params![WRITE_FLOOR_KEY],
            |r| r.get(0),
        )
        .optional()?;
    match raw {
        None => Ok(None),
        Some(v) => v
            .trim()
            .parse::<i64>()
            .map(Some)
            .map_err(|e| MemoryError::InvalidArgument(format!("invalid write_floor '{v}': {e}"))),
    }
}

fn run_migrations(conn: &mut Connection) -> Result<(), MemoryError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if let Some(floor) = read_write_floor(&tx)? {
        if floor > SUPPORTED_INDEX_SCHEMA_VERSION {
            return Err(MemoryError::SchemaWriteFloorTooNew {
                db_write_floor: floor,
                supported_version: SUPPORTED_INDEX_SCHEMA_VERSION,
            });
        }
    }
    let version: i64 = tx.query_row("PRAGMA user_version;", [], |r| r.get(0))?;
    if version < 1 {
        tx.execute_batch(MIGRATION_V2_FRESH_SQL)?;
        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            params![WRITE_FLOOR_KEY, SUPPORTED_INDEX_SCHEMA_VERSION.to_string()],
        )?;
        tx.pragma_update(None, "user_version", SUPPORTED_INDEX_SCHEMA_VERSION)?;
    } else if version < 2 {
        tx.execute_batch(MIGRATION_V1_TO_V2_SQL)?;
        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            params![WRITE_FLOOR_KEY, SUPPORTED_INDEX_SCHEMA_VERSION.to_string()],
        )?;
        tx.pragma_update(None, "user_version", SUPPORTED_INDEX_SCHEMA_VERSION)?;
    }
    tx.commit()?;
    Ok(())
}

fn build_safe_fts_query(query: &str) -> String {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in query.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
        .into_iter()
        .filter(|t| t.len() >= 2)
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let end = floor_char_boundary(s, max_bytes);
    format!("{}...", &s[..end])
}

#[cfg(unix)]
fn harden_permissions(db_path: &Path) -> Result<(), MemoryError> {
    use std::os::unix::fs::PermissionsExt;
    for suffix in ["", "-wal", "-shm"] {
        let mut os = db_path.as_os_str().to_os_string();
        if !suffix.is_empty() {
            os.push(suffix);
        }
        let target = PathBuf::from(os);
        if target.exists() {
            let mut perms = fs::metadata(&target)?.permissions();
            perms.set_mode(0o600);
            fs::set_permissions(&target, perms)?;
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn harden_permissions(_db_path: &Path) -> Result<(), MemoryError> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::HashEmbedder;
    use tempfile::TempDir;

    #[test]
    fn incremental_reindex_delta_delete_force_and_fts_integrity() {
        let mem = TempDir::new().unwrap();
        let db_dir = TempDir::new().unwrap();
        fs::create_dir_all(mem.path().join("notes")).unwrap();
        fs::write(
            mem.path().join("MEMORY.md"),
            "# Partner Memory\n\n- VRAM budget stays under 10500 MiB.\n",
        )
        .unwrap();
        fs::write(
            mem.path().join("notes/gpu.md"),
            "# GPU Notes\n\nRTX 4070 Ti with 12 GB VRAM.\n",
        )
        .unwrap();

        let emb = HashEmbedder::default();
        let mut idx = MemoryIndex::open(&db_dir.path().join("memory-index.db")).unwrap();

        // 1. Initial build
        let r1 = idx.reindex(mem.path(), &emb, false).unwrap();
        assert_eq!(r1.files_scanned, 2);
        assert_eq!(r1.files_updated, 2);
        assert_eq!(r1.files_unchanged, 0);
        assert_eq!(r1.files_removed, 0);
        assert_eq!(r1.chunks_updated, 2);

        // 2. Second run with no edits skips both files
        let r2 = idx.reindex(mem.path(), &emb, false).unwrap();
        assert_eq!(r2.files_scanned, 2);
        assert_eq!(r2.files_unchanged, 2);
        assert_eq!(r2.files_updated, 0);
        assert_eq!(r2.files_removed, 0);

        // 3. Edit 1 file -> 1-file delta
        fs::write(
            mem.path().join("notes/gpu.md"),
            "# GPU Notes\n\nRTX 4070 Ti with q8_0 KV cache.\n",
        )
        .unwrap();
        let r3 = idx.reindex(mem.path(), &emb, false).unwrap();
        assert_eq!(r3.files_scanned, 2);
        assert_eq!(r3.files_unchanged, 1);
        assert_eq!(r3.files_updated, 1);
        assert_eq!(r3.chunks_removed, 1);
        assert_eq!(r3.chunks_updated, 1);

        // 4. Delete 1 file -> removed from both tables and FTS5
        fs::remove_file(mem.path().join("notes/gpu.md")).unwrap();
        let r4 = idx.reindex(mem.path(), &emb, false).unwrap();
        assert_eq!(r4.files_scanned, 1);
        assert_eq!(r4.files_unchanged, 1);
        assert_eq!(r4.files_removed, 1);
        assert_eq!(r4.chunks_removed, 1);

        // 5. Force rebuild
        let r5 = idx.reindex(mem.path(), &emb, true).unwrap();
        assert_eq!(r5.files_updated, 1);
        assert_eq!(r5.files_unchanged, 0);

        // Verify FTS5 internal integrity check succeeds with zero errors.
        idx.conn()
            .execute("INSERT INTO memory_fts(memory_fts) VALUES('integrity-check');", [])
            .unwrap();
    }

    #[test]
    fn hybrid_fts_vec_search_ranks_relevant_chunks_first_with_rrf() {
        let mem = TempDir::new().unwrap();
        fs::create_dir_all(mem.path().join("notes")).unwrap();
        fs::write(
            mem.path().join("notes/vram.md"),
            "# VRAM Budget\n\nKeep Qwen3.5-9B 100% resident in RTX 4070 Ti VRAM with q8_0 KV cache.\n",
        )
        .unwrap();
        fs::write(
            mem.path().join("notes/cooking.md"),
            "# Cooking\n\nSimmer tomatoes with basil and olive oil for twenty minutes.\n",
        )
        .unwrap();

        let emb = HashEmbedder::default();
        let mut idx = MemoryIndex::open_in_memory().unwrap();
        idx.reindex(mem.path(), &emb, false).unwrap();

        let hybrid = idx.search("VRAM KV cache", 5, SearchMode::Hybrid, &emb).unwrap();
        assert!(!hybrid.hits.is_empty());
        assert_eq!(hybrid.hits[0].rel_path, "notes/vram.md");
        assert!(hybrid.hits[0].fts_rank.is_some());
        assert!(hybrid.hits[0].vec_rank.is_some());

        let fts_only = idx.search("tomatoes basil", 5, SearchMode::Fts, &emb).unwrap();
        assert_eq!(fts_only.hits[0].rel_path, "notes/cooking.md");
        assert!(fts_only.hits[0].vec_rank.is_none());

        let vec_only = idx.search("Qwen3.5-9B VRAM", 5, SearchMode::Vec, &emb).unwrap();
        assert_eq!(vec_only.hits[0].rel_path, "notes/vram.md");
        assert!(vec_only.hits[0].fts_rank.is_none());
    }

    #[test]
    fn write_floor_newer_blocks_opening_memory_index() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("memory-index.db");
        {
            let idx = MemoryIndex::open(&db_path).unwrap();
            idx.conn()
                .execute(
                    "UPDATE schema_meta SET value = '42' WHERE key = ?1;",
                    params![WRITE_FLOOR_KEY],
                )
                .unwrap();
        }
        let err = MemoryIndex::open(&db_path).err().expect("must fail");
        assert!(matches!(
            err,
            MemoryError::SchemaWriteFloorTooNew {
                db_write_floor: 42,
                supported_version: SUPPORTED_INDEX_SCHEMA_VERSION
            }
        ));
    }

    #[test]
    fn switching_embedder_backend_or_dimension_rejects_mismatch_and_cleanly_reindexes() {
        struct AltEmbedder {
            name: &'static str,
            dim: usize,
        }
        impl Embedder for AltEmbedder {
            fn name(&self) -> &str {
                self.name
            }
            fn dim(&self) -> usize {
                self.dim
            }
            fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MemoryError> {
                Ok(texts
                    .iter()
                    .map(|t| {
                        let mut v = vec![0.0f32; self.dim];
                        v[0] = (t.len().max(1)) as f32;
                        v[self.dim - 1] = 1.0;
                        v
                    })
                    .collect())
            }
        }

        let mem = TempDir::new().unwrap();
        fs::write(mem.path().join("MEMORY.md"), "# Memory\n\nGPU VRAM budget notes.\n").unwrap();

        let hash_emb = HashEmbedder::new(256);
        let alt_emb = AltEmbedder {
            name: "mock-alt-embed",
            dim: 128,
        };

        let mut idx = MemoryIndex::open_in_memory().unwrap();
        let r1 = idx.reindex(mem.path(), &hash_emb, false).unwrap();
        assert_eq!(r1.embedder_name, "hash-ngram-v1");
        assert_eq!(r1.embedder_dim, 256);
        assert_eq!(
            idx.stored_embedder_meta().unwrap(),
            (Some("hash-ngram-v1".to_owned()), Some(256))
        );
        assert!(!idx.needs_embedder_reindex(&hash_emb).unwrap());
        assert!(idx.needs_embedder_reindex(&alt_emb).unwrap());

        // Searching with mismatched active embedder must fail instead of mixing dimensions.
        let mismatch = idx.search("VRAM", 5, SearchMode::Hybrid, &alt_emb).unwrap_err();
        assert!(matches!(
            mismatch,
            MemoryError::EmbedderMismatch {
                indexed_dim: Some(256),
                active_dim: 128,
                ..
            }
        ));

        // ensure_indexed_for_embedder cleanly rebuilds all chunks with the new backend/dim.
        let r2 = idx
            .ensure_indexed_for_embedder(mem.path(), &alt_emb)
            .unwrap()
            .expect("must trigger reindex on backend change");
        assert_eq!(r2.embedder_name, "mock-alt-embed");
        assert_eq!(r2.embedder_dim, 128);
        assert_eq!(r2.files_updated, 1);
        assert_eq!(
            idx.stored_embedder_meta().unwrap(),
            (Some("mock-alt-embed".to_owned()), Some(128))
        );
        let remaining_old: i64 = idx
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM memory_chunks WHERE embedder_name != 'mock-alt-embed';",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(remaining_old, 0);

        let search_ok = idx.search("VRAM", 5, SearchMode::Vec, &alt_emb).unwrap();
        assert_eq!(search_ok.embedder_dim, 128);
        assert_eq!(search_ok.hits.len(), 1);
    }

    #[test]
    fn indexes_living_mind_files_with_chunk_kinds_and_filters() {
        let mem = TempDir::new().unwrap();
        fs::create_dir_all(mem.path().join("episodes")).unwrap();
        fs::create_dir_all(mem.path().join("explorations")).unwrap();
        fs::create_dir_all(mem.path().join("memory")).unwrap();
        fs::create_dir_all(mem.path().join("notes")).unwrap();

        fs::write(mem.path().join("SOUL.md"), "# SOUL\n\nQuantum phoenix identity anchor.\n").unwrap();
        fs::write(mem.path().join("VALUES.md"), "# VALUES\n\nQuantum phoenix trust pact.\n").unwrap();
        fs::write(mem.path().join("BELIEFS.md"), "# BELIEFS\n\nQuantum phoenix stance.\n").unwrap();
        fs::write(mem.path().join("MEMORY.md"), "# MEMORY\n\nQuantum phoenix durable fact.\n").unwrap();
        fs::write(
            mem.path().join("episodes/2026-12.md"),
            "# Ep\n\n## 2026-12-24 — Genesis\nQuantum phoenix episode entry.\n",
        )
        .unwrap();
        fs::write(
            mem.path().join("explorations/2026-12-25-test.md"),
            "# Exploration\n\nQuantum phoenix exploration note.\n",
        )
        .unwrap();
        fs::write(mem.path().join("memory/topic.md"), "# Topic\n\nQuantum phoenix topic fact.\n").unwrap();
        fs::write(mem.path().join("notes/misc.md"), "# Misc\n\nQuantum phoenix note.\n").unwrap();

        let emb = HashEmbedder::default();
        let mut idx = MemoryIndex::open_in_memory().unwrap();
        let rep = idx.reindex(mem.path(), &emb, false).unwrap();
        assert_eq!(rep.files_updated, 8);

        let all = idx.search("quantum phoenix", 10, SearchMode::Hybrid, &emb).unwrap();
        assert_eq!(all.hits.len(), 8);
        let kinds: HashSet<ChunkKind> = all.hits.iter().map(|h| h.kind).collect();
        for expected in [
            ChunkKind::Soul,
            ChunkKind::Values,
            ChunkKind::Belief,
            ChunkKind::Fact,
            ChunkKind::Episode,
            ChunkKind::Exploration,
            ChunkKind::Note,
        ] {
            assert!(kinds.contains(&expected), "missing chunk kind {expected:?}");
        }

        let ep_only = idx
            .search_with_kind("quantum phoenix", 10, SearchMode::Hybrid, Some(ChunkKind::Episode), &emb)
            .unwrap();
        assert_eq!(ep_only.hits.len(), 1);
        assert_eq!(ep_only.hits[0].rel_path, "episodes/2026-12.md");
        assert_eq!(ep_only.hits[0].kind, ChunkKind::Episode);

        let exp_only = idx
            .search_with_kind("quantum phoenix", 10, SearchMode::Hybrid, Some(ChunkKind::Exploration), &emb)
            .unwrap();
        assert_eq!(exp_only.hits.len(), 1);
        assert_eq!(exp_only.hits[0].rel_path, "explorations/2026-12-25-test.md");
        assert_eq!(exp_only.hits[0].kind, ChunkKind::Exploration);
    }

    #[test]
    fn migrates_v1_index_schema_to_v2_and_backfills_kinds() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("legacy-v1.db");
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                 INSERT INTO schema_meta VALUES ('write_floor', '1');
                 INSERT INTO schema_meta VALUES ('embedder_name', 'hash-ngram-v1');
                 INSERT INTO schema_meta VALUES ('embedder_dim', '256');
                 CREATE TABLE memory_files (rel_path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, mtime_ms INTEGER NOT NULL, line_count INTEGER NOT NULL);
                 INSERT INTO memory_files VALUES ('SOUL.md', 'abc', 1, 1);
                 INSERT INTO memory_files VALUES ('episodes/2026-12.md', 'def', 1, 1);
                 CREATE TABLE memory_chunks (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     rel_path TEXT NOT NULL,
                     heading TEXT NOT NULL,
                     start_line INTEGER NOT NULL,
                     end_line INTEGER NOT NULL,
                     content TEXT NOT NULL,
                     content_sha256 TEXT NOT NULL,
                     embedding_blob BLOB NOT NULL,
                     embedder_name TEXT NOT NULL
                 );
                 CREATE VIRTUAL TABLE memory_fts USING fts5(rel_path, heading, content, content='memory_chunks', content_rowid='id');
                 CREATE TRIGGER memory_chunks_ai AFTER INSERT ON memory_chunks BEGIN
                     INSERT INTO memory_fts(rowid, rel_path, heading, content) VALUES (new.id, new.rel_path, new.heading, new.content);
                 END;
                 INSERT INTO memory_chunks (rel_path, heading, start_line, end_line, content, content_sha256, embedding_blob, embedder_name)
                 VALUES ('SOUL.md', 'SOUL', 1, 1, 'identity text', 's1', X'00000000', 'hash-ngram-v1');
                 INSERT INTO memory_chunks (rel_path, heading, start_line, end_line, content, content_sha256, embedding_blob, embedder_name)
                 VALUES ('episodes/2026-12.md', 'Genesis', 1, 1, 'episode text', 's2', X'00000000', 'hash-ngram-v1');
                 PRAGMA user_version = 1;",
            )
            .unwrap();
        }

        let idx = MemoryIndex::open(&db_path).unwrap();
        let ver: i64 = idx
            .conn()
            .query_row("PRAGMA user_version;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ver, SUPPORTED_INDEX_SCHEMA_VERSION);
        let floor: String = idx
            .conn()
            .query_row("SELECT value FROM schema_meta WHERE key = 'write_floor';", [], |r| r.get(0))
            .unwrap();
        assert_eq!(floor, "2");
        let soul_kind: String = idx
            .conn()
            .query_row("SELECT kind FROM memory_chunks WHERE rel_path = 'SOUL.md';", [], |r| r.get(0))
            .unwrap();
        assert_eq!(soul_kind, "soul");
        let ep_kind: String = idx
            .conn()
            .query_row("SELECT kind FROM memory_chunks WHERE rel_path = 'episodes/2026-12.md';", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ep_kind, "episode");
        idx.conn()
            .execute("INSERT INTO memory_fts(memory_fts) VALUES('integrity-check');", [])
            .unwrap();
    }
}
