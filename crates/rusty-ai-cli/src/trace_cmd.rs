use anyhow::Context;
use clap::{Args, Subcommand};
use rusty_ai_core::config::{display_path, EnvStore, WorkspacePaths};
use rusty_ai_core::secrets::redact_secret_like;
use rusty_ai_db::{
    ExportFormat, ExportTracesRequest, ListTracesFilter, StateDb, TagTraceRequest, TraceTagKind,
};
use std::fs;
use std::path::PathBuf;
use std::str::FromStr;

#[derive(Debug, Args)]
pub struct TraceArgs {
    /// Override path to state.db.
    #[arg(long, global = true)]
    pub db: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: TraceCommands,
}

#[derive(Debug, Subcommand)]
pub enum TraceCommands {
    /// List recent captured traces.
    List(ListArgs),
    /// Show a trace by numeric ID or session UUID.
    Show(ShowArgs),
    /// Tag a trace for SFT/DPO curation (gold, edited, rejected).
    Tag(TagArgs),
    /// Export traces to append-only JSONL or promptfoo YAML deduplicated by trace_id.
    Export(ExportArgs),
}

#[derive(Debug, Args)]
pub struct ListArgs {
    #[arg(long, default_value_t = 20)]
    pub limit: usize,
    #[arg(long)]
    pub tag: Option<String>,
}

#[derive(Debug, Args)]
pub struct ShowArgs {
    /// Numeric trace ID or session UUID.
    pub trace_id: String,
}

#[derive(Debug, Args)]
pub struct TagArgs {
    /// Numeric trace ID or session UUID.
    pub trace_id: String,
    /// Tag kind: gold, edited, or rejected.
    pub tag: String,
    /// Inline edited assistant response.
    #[arg(long, conflicts_with = "edited_response_file")]
    pub edited_response: Option<String>,
    /// Path to UTF-8 file containing edited assistant response.
    #[arg(long, conflicts_with = "edited_response")]
    pub edited_response_file: Option<PathBuf>,
    /// Optional curation note.
    #[arg(long)]
    pub note: Option<String>,
}

#[derive(Debug, Args)]
pub struct ExportArgs {
    /// Output file path (append-only, deduplicated by trace_id).
    #[arg(long)]
    pub out: PathBuf,
    /// Filter exported traces by tag (gold, edited, rejected).
    #[arg(long)]
    pub tag: Option<String>,
    /// Export format: jsonl, sft, dpo, or promptfoo.
    #[arg(long, default_value = "jsonl")]
    pub format: String,
}

fn open_state_db(override_path: Option<&PathBuf>) -> anyhow::Result<StateDb> {
    let db_path = match override_path {
        Some(p) => p.clone(),
        None => {
            let base = WorkspacePaths::resolve(None)?;
            let env = EnvStore::load(&base.env_file)?;
            base.with_env(&env).state_db
        }
    };
    Ok(StateDb::open(&db_path)?)
}

fn preview(text: Option<&str>, max_chars: usize) -> String {
    let Some(s) = text else {
        return "-".to_owned();
    };
    let clean = s.replace(['\r', '\n'], " ");
    let mut chars = clean.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

pub fn run(args: TraceArgs) -> anyhow::Result<()> {
    let json_out = args.json;
    let mut db = open_state_db(args.db.as_ref())?;

    match args.command {
        TraceCommands::List(l) => {
            let tag = l
                .tag
                .as_deref()
                .map(TraceTagKind::from_str)
                .transpose()?;
            let rows = db.list_traces(ListTracesFilter {
                limit: l.limit,
                tag,
            })?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else if rows.is_empty() {
                println!("No matching traces.");
            } else {
                for detail in rows {
                    let t = &detail.trace;
                    let tags_str = if detail.tags.is_empty() {
                        "-".to_owned()
                    } else {
                        detail
                            .tags
                            .iter()
                            .map(|tg| tg.tag.as_str())
                            .collect::<Vec<_>>()
                            .join(",")
                    };
                    let tok_in = t
                        .prompt_tokens
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "-".to_owned());
                    let tok_out = t
                        .completion_tokens
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "-".to_owned());
                    let ms = t
                        .total_ms
                        .map(|v| format!("{v}ms"))
                        .unwrap_or_else(|| "-".to_owned());
                    let trunc = if t.truncated { " [TRUNC]" } else { "" };
                    println!(
                        "#{}  [{:<5}]  tok={}/{}  {}  tags={}  model={}  resp={}{trunc}",
                        t.id,
                        t.status,
                        tok_in,
                        tok_out,
                        ms,
                        tags_str,
                        t.model.as_deref().unwrap_or("-"),
                        preview(t.response_text.as_deref(), 50),
                    );
                }
            }
        }
        TraceCommands::Show(s) => {
            let id = db.resolve_trace_id(&s.trace_id)?;
            let detail = db.get_trace(id)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&detail)?);
            } else {
                let t = &detail.trace;
                println!("Trace #{} [{}]", t.id, t.status);
                if let Some(sid) = &t.session_id {
                    println!("Session UUID: {sid}");
                }
                println!("Source:       {}", t.source);
                println!("Endpoint:     {}", t.endpoint.as_deref().unwrap_or("-"));
                println!("Model:        {}", t.model.as_deref().unwrap_or("-"));
                println!(
                    "Tokens:       prompt={} completion={}",
                    t.prompt_tokens
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "-".to_owned()),
                    t.completion_tokens
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "-".to_owned())
                );
                println!(
                    "Latency:      ttft={}ms total={}ms",
                    t.ttft_ms
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "-".to_owned()),
                    t.total_ms
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "-".to_owned())
                );
                if let Some(vram) = t.free_vram_mib {
                    println!("Free VRAM:    {vram} MiB");
                }
                println!("Truncated:    {}", t.truncated);
                if let Some(err) = &t.error_text {
                    println!("Error:        {err}");
                }
                if let Some(req) = &t.request_json {
                    println!("\nRequest:\n{req}");
                }
                if let Some(resp) = &t.response_text {
                    println!("\nResponse:\n{resp}");
                }
                if let Some(tc) = &t.tool_calls_json {
                    println!("\nTool Calls:\n{tc}");
                }
                if !detail.tags.is_empty() {
                    println!("\nTags:");
                    for tg in &detail.tags {
                        let note = tg
                            .note
                            .as_deref()
                            .map(|n| format!(" | note: {n}"))
                            .unwrap_or_default();
                        println!("  - [{}]{note}", tg.tag);
                        if let Some(ed) = &tg.edited_response {
                            println!("    edited_response: {ed}");
                        }
                    }
                }
            }
        }
        TraceCommands::Tag(t) => {
            let id = db.resolve_trace_id(&t.trace_id)?;
            let kind = TraceTagKind::from_str(&t.tag)?;
            let edited_response = match t.edited_response_file {
                Some(path) => Some(
                    fs::read_to_string(&path)
                        .with_context(|| format!("failed to read {}", display_path(&path)))?,
                ),
                None => t.edited_response,
            }
            .map(|text| {
                let res = redact_secret_like(&text);
                if res.redaction_count > 0 {
                    eprintln!(
                        "WARN: Redacted {} secret pattern(s) from edited_response before persisting tag ({}).",
                        res.redaction_count,
                        res.rule_ids.join(", ")
                    );
                }
                res.redacted_text
            });
            let note = t.note.map(|text| {
                let res = redact_secret_like(&text);
                if res.redaction_count > 0 {
                    eprintln!(
                        "WARN: Redacted {} secret pattern(s) from note before persisting tag ({}).",
                        res.redaction_count,
                        res.rule_ids.join(", ")
                    );
                }
                res.redacted_text
            });
            let created = db.tag_trace(TagTraceRequest {
                trace_id: id,
                tag: kind,
                edited_response,
                note,
            })?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&created)?);
            } else {
                println!("Tagged trace #{} as [{}] (tag #{})", created.trace_id, created.tag, created.id);
            }
        }
        TraceCommands::Export(e) => {
            let tag = e
                .tag
                .as_deref()
                .map(TraceTagKind::from_str)
                .transpose()?;
            let format = ExportFormat::from_str(&e.format)?;
            let summary = db.export_traces_jsonl(ExportTracesRequest {
                out_path: e.out,
                tag,
                format,
            })?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!(
                    "Exported {} {} record(s) to {} (skipped_dup={}, skipped_incomplete={}, total_in_file={})",
                    summary.exported,
                    summary.format,
                    display_path(&summary.out_path),
                    summary.skipped_duplicate,
                    summary.skipped_incomplete,
                    summary.total_in_file
                );
            }
        }
    }

    Ok(())
}
