use anyhow::Context;
use clap::{Args, Subcommand};
use rusty_ai_core::config::{EnvStore, WorkspacePaths};
use rusty_ai_memory::{
    build_embedder_auto, memory_forget, memory_read, migrate_transient_status_lines,
    resolve_embedder_selection, run_mcp_stdio, EmbedderKind, McpContext, MemoryIndex, SearchMode,
};
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Debug, Args)]
pub struct McpMemoryArgs {
    /// Optional workspace root or agent directory override.
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// Override path to the memory/ repository directory.
    #[arg(long)]
    pub memory_dir: Option<PathBuf>,
    /// Override path to state.db.
    #[arg(long)]
    pub db: Option<PathBuf>,
    /// Override path to memory-index.db.
    #[arg(long)]
    pub index_db: Option<PathBuf>,
    /// Embedding backend: auto (default), hash (offline), or onnx (CPU-only nomic-embed-text-v1.5).
    #[arg(long)]
    pub embedder: Option<String>,
    /// Force offline pure-Rust HashEmbedder backend.
    #[arg(long)]
    pub offline: bool,
    /// Directory containing ONNX model.onnx and tokenizer.json (when --embedder onnx).
    #[arg(long)]
    pub onnx_model_dir: Option<PathBuf>,
    /// Explicit path to ONNX Runtime shared library (onnxruntime.dll / libonnxruntime.so).
    #[arg(long)]
    pub ort_dylib: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct MemoryArgs {
    /// Optional workspace root or agent directory override.
    #[arg(long, global = true)]
    pub root: Option<PathBuf>,
    /// Override path to the memory/ repository directory.
    #[arg(long, global = true)]
    pub memory_dir: Option<PathBuf>,
    /// Override path to memory-index.db.
    #[arg(long, global = true)]
    pub index_db: Option<PathBuf>,
    /// Embedding backend: auto (default), hash (offline), or onnx (CPU-only nomic-embed-text-v1.5).
    #[arg(long, global = true)]
    pub embedder: Option<String>,
    /// Force offline pure-Rust HashEmbedder backend.
    #[arg(long, global = true)]
    pub offline: bool,
    /// Directory containing ONNX model.onnx and tokenizer.json (when --embedder onnx).
    #[arg(long, global = true)]
    pub onnx_model_dir: Option<PathBuf>,
    /// Explicit path to ONNX Runtime shared library (onnxruntime.dll / libonnxruntime.so).
    #[arg(long, global = true)]
    pub ort_dylib: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: MemoryCommands,
}

#[derive(Debug, Subcommand)]
pub enum MemoryCommands {
    /// Incrementally reindex memory/ Markdown files on CPU (FTS5 + vector).
    Reindex(ReindexArgs),
    /// Search memory/ via CPU-only hybrid RRF (k=60), FTS5, or vector mode.
    Search(SearchArgs),
    /// Read a confined Markdown file inside memory/.
    Read(ReadArgs),
    /// Retire matching non-fenced line(s) from MEMORY.md into archive.md first.
    Forget(ForgetArgs),
    /// Deterministically migrate transient status lines from MEMORY.md into journal/YYYY-MM.md.
    MigrateStatus(MigrateStatusArgs),
}

#[derive(Debug, Args)]
pub struct ReindexArgs {
    /// Rebuild all files even when SHA-256 digests are unchanged.
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Args)]
pub struct SearchArgs {
    /// Natural language or keyword search query.
    pub query: String,
    /// Maximum number of ranked hits to return.
    #[arg(long, default_value_t = 5)]
    pub top_k: usize,
    /// Retrieval mode: hybrid, fts, or vec.
    #[arg(long, default_value = "hybrid")]
    pub mode: String,
}

#[derive(Debug, Args)]
pub struct ReadArgs {
    /// Relative path inside memory/ (e.g., MEMORY.md or notes/hardware-profile.md).
    pub rel_path: String,
    /// Optional 1-indexed start line.
    #[arg(long)]
    pub start_line: Option<usize>,
    /// Optional 1-indexed end line (inclusive).
    #[arg(long)]
    pub end_line: Option<usize>,
}

#[derive(Debug, Args)]
pub struct ForgetArgs {
    /// Substring matching line(s) to retire from MEMORY.md.
    pub fact_substring: String,
    /// Override owner-rule immunity protection.
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Args)]
pub struct MigrateStatusArgs {
    /// Preview candidate lines without modifying journal/ or MEMORY.md.
    #[arg(long)]
    pub dry_run: bool,
}

fn resolve_paths_and_env(
    root: Option<&Path>,
    need_workspace: bool,
) -> anyhow::Result<(Option<WorkspacePaths>, EnvStore)> {
    match WorkspacePaths::resolve(root) {
        Ok(base) => {
            let env = EnvStore::load(&base.env_file)?;
            Ok((Some(base.with_env(&env)), env))
        }
        Err(err) if root.is_some() || need_workspace => Err(err.into()),
        Err(_) => Ok((None, EnvStore::default())),
    }
}

fn parse_cli_embedder(raw: Option<&str>) -> anyhow::Result<Option<EmbedderKind>> {
    match raw {
        Some(s) => Ok(Some(EmbedderKind::from_str(s)?)),
        None => Ok(None),
    }
}

fn build_mcp_context(args: McpMemoryArgs) -> anyhow::Result<McpContext> {
    let need_ws = args.memory_dir.is_none() || args.db.is_none() || args.index_db.is_none();
    let (ws, env) = resolve_paths_and_env(args.root.as_deref(), need_ws)?;
    let cli_emb = parse_cli_embedder(args.embedder.as_deref())?;
    let embedder = resolve_embedder_selection(
        cli_emb,
        args.offline,
        args.onnx_model_dir,
        args.ort_dylib,
        &env,
    )?;

    let memory_dir = args
        .memory_dir
        .or_else(|| ws.as_ref().map(|p| p.memory_dir.clone()))
        .context("could not determine --memory-dir")?;
    let state_db = args
        .db
        .or_else(|| ws.as_ref().map(|p| p.state_db.clone()));
    let index_db = args
        .index_db
        .or_else(|| ws.as_ref().map(|p| p.memory_index_db.clone()))
        .context("could not determine --index-db")?;

    let mut ctx = McpContext::new(memory_dir, index_db, state_db, embedder);
    if let Some(ws_paths) = ws {
        ctx = ctx.with_workspace_root(ws_paths.workspace_root);
    }
    Ok(ctx)
}

pub fn run_mcp(args: McpMemoryArgs) -> anyhow::Result<()> {
    let ctx = build_mcp_context(args)?;
    run_mcp_stdio(&ctx)?;
    Ok(())
}

pub fn run_memory(args: MemoryArgs) -> anyhow::Result<()> {
    let json_out = args.json;
    let needs_index_db = matches!(
        args.command,
        MemoryCommands::Reindex(_) | MemoryCommands::Search(_)
    );
    let need_ws = args.memory_dir.is_none() || (needs_index_db && args.index_db.is_none());
    let (ws, env) = resolve_paths_and_env(args.root.as_deref(), need_ws)?;
    let cli_emb = parse_cli_embedder(args.embedder.as_deref())?;
    let embedder_sel = resolve_embedder_selection(
        cli_emb,
        args.offline,
        args.onnx_model_dir,
        args.ort_dylib,
        &env,
    )?;

    let memory_dir = args
        .memory_dir
        .or_else(|| ws.as_ref().map(|p| p.memory_dir.clone()))
        .context("could not determine --memory-dir")?;
    let index_db_opt = args
        .index_db
        .or_else(|| ws.as_ref().map(|p| p.memory_index_db.clone()));

    match args.command {
        MemoryCommands::Reindex(r) => {
            let index_db = index_db_opt.context("could not determine --index-db")?;
            let ws_root = ws.as_ref().map(|p| p.workspace_root.as_path());
            let (emb, _probe) = build_embedder_auto(ws_root, &embedder_sel)?;
            let mut idx = MemoryIndex::open(&index_db)?;
            let report = idx.reindex(&memory_dir, emb.as_ref(), r.force)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Indexed {} files ({} unchanged, {} updated, {} removed; +{} -{} chunks) in {} ms [{} dim={}]",
                    report.files_scanned,
                    report.files_unchanged,
                    report.files_updated,
                    report.files_removed,
                    report.chunks_updated,
                    report.chunks_removed,
                    report.elapsed_ms,
                    report.embedder_name,
                    report.embedder_dim
                );
            }
        }
        MemoryCommands::Search(s) => {
            let index_db = index_db_opt.context("could not determine --index-db")?;
            let mode = SearchMode::from_str(&s.mode)?;
            let ws_root = ws.as_ref().map(|p| p.workspace_root.as_path());
            let (emb, _probe) = build_embedder_auto(ws_root, &embedder_sel)?;
            let mut idx = MemoryIndex::open(&index_db)?;
            let _ = idx.ensure_indexed_for_embedder(&memory_dir, emb.as_ref())?;
            let res = idx.search(&s.query, s.top_k, mode, emb.as_ref())?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if res.hits.is_empty() {
                println!("No matches found for '{}'.", res.query);
            } else {
                println!(
                    "=== Memory Search ({}, {} hits, {} dim={}) ===",
                    res.mode.as_str(),
                    res.hits.len(),
                    res.embedder_name,
                    res.embedder_dim
                );
                for (i, hit) in res.hits.iter().enumerate() {
                    println!(
                        "{}. {}:{}–{} [{}] score={:.6} (fts={:?}, vec={:?})",
                        i + 1,
                        hit.rel_path,
                        hit.start_line,
                        hit.end_line,
                        hit.heading,
                        hit.score,
                        hit.fts_rank,
                        hit.vec_rank
                    );
                    let preview = hit.snippet.replace('\n', " ");
                    println!("   {preview}");
                }
            }
        }
        MemoryCommands::Read(r) => {
            let res = memory_read(&memory_dir, &r.rel_path, r.start_line, r.end_line)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("{}", res.content);
            }
        }
        MemoryCommands::Forget(f) => {
            let res = memory_forget(&memory_dir, &f.fact_substring, f.force)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Archived {} line(s) to {} ({} lines remaining in MEMORY.md).",
                    res.matched_count, res.archive_path, res.memory_lines_remaining
                );
            }
        }
        MemoryCommands::MigrateStatus(m) => {
            let res = migrate_transient_status_lines(&memory_dir, m.dry_run, None)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if res.migrated_lines.is_empty() {
                println!(
                    "No transient status lines to migrate (skipped {} secret-bearing line(s)).",
                    res.skipped_secret_lines
                );
            } else if res.dry_run {
                println!(
                    "Dry run: {} line(s) would migrate to {} (skipped {} secret-bearing line(s)):",
                    res.migrated_lines.len(),
                    res.journal_rel_path,
                    res.skipped_secret_lines
                );
                for line in &res.migrated_lines {
                    println!("  {line}");
                }
            } else {
                println!(
                    "Migrated {} line(s) to {} (skipped {} secret-bearing line(s)).",
                    res.migrated_lines.len(),
                    res.journal_rel_path,
                    res.skipped_secret_lines
                );
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn build_mcp_context_propagates_workspace_root_and_env_with_explicit_paths() {
        let ws = TempDir::new().unwrap();
        let agent = ws.path().join("agent");
        let mem = ws.path().join("memory");
        fs::create_dir_all(&agent).unwrap();
        fs::create_dir_all(&mem).unwrap();
        fs::write(agent.join("agent-release.yaml"), "schema_version: 1\n").unwrap();
        fs::write(
            agent.join(".env"),
            "RUSTY_AI_EMBEDDER=onnx\nRUSTY_AI_EMBED_MODEL_DIR=custom-models/nomic\n",
        )
        .unwrap();

        let ctx = build_mcp_context(McpMemoryArgs {
            root: Some(ws.path().to_path_buf()),
            memory_dir: Some(mem.clone()),
            db: Some(agent.join("data").join("state.db")),
            index_db: Some(agent.join("data").join("memory-index.db")),
            embedder: None,
            offline: false,
            onnx_model_dir: None,
            ort_dylib: None,
        })
        .unwrap();

        assert_eq!(
            ctx.workspace_root,
            Some(ws.path().canonicalize().unwrap())
        );
        assert_eq!(ctx.embedder.kind, EmbedderKind::Onnx);
        assert_eq!(
            ctx.embedder.onnx.model_dir,
            Some(PathBuf::from("custom-models/nomic"))
        );
    }
}
