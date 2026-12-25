use anyhow::Context;
use clap::{Args, Subcommand};
use rusty_ai_core::config::{EnvStore, WorkspacePaths};
use rusty_ai_core::secrets::scan_text_strict;
use rusty_ai_db::{
    validate_http_url, AddCuriosityRequest, CuriosityDomain, CuriositySourceKind, CuriosityStatus,
    ListCuriositiesFilter, StateDb,
};
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Debug, Args)]
pub struct CuriosityArgs {
    /// Optional workspace root or agent directory override.
    #[arg(long, global = true)]
    pub root: Option<PathBuf>,
    /// Override path to state.db.
    #[arg(long, global = true)]
    pub db: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: CuriosityCommands,
}

#[derive(Debug, Subcommand)]
pub enum CuriosityCommands {
    /// Queue a new owner-sourced curiosity item in state.db.
    Add(CuriosityAddArgs),
    /// List curiosity items (strictly read-only).
    List(CuriosityListArgs),
    /// Park a curiosity item so autonomous exploration skips it for now.
    Park(CuriosityStateArgs),
    /// Drop a curiosity item from the queue.
    Drop(CuriosityStateArgs),
}

#[derive(Debug, Args)]
pub struct CuriosityAddArgs {
    /// Short topic title.
    pub topic: String,
    /// Specific question to investigate.
    #[arg(long)]
    pub question: String,
    /// Domain: ai_tech, philosophy, culture, owner_notes, or serendipity.
    #[arg(long, default_value = "serendipity")]
    pub domain: String,
    /// Optional public http:// or https:// starting URL.
    #[arg(long)]
    pub url: Option<String>,
    /// Priority (1..=100; clamped automatically).
    #[arg(long, default_value_t = 50)]
    pub priority: i64,
    /// Optional note.
    #[arg(long)]
    pub note: Option<String>,
}

#[derive(Debug, Args)]
pub struct CuriosityListArgs {
    /// Filter: queued, exploring, explored, parked, dropped, or all.
    #[arg(long, default_value = "all")]
    pub status: String,
    /// Maximum number of items to return.
    #[arg(long, default_value_t = 50)]
    pub limit: usize,
}

#[derive(Debug, Args)]
pub struct CuriosityStateArgs {
    /// Curiosity item ID.
    pub id: i64,
    /// Optional note recorded with the status change.
    #[arg(long)]
    pub note: Option<String>,
}

fn resolve_state_db(root: Option<&Path>, db_override: Option<&Path>) -> anyhow::Result<PathBuf> {
    if let Some(p) = db_override {
        return Ok(p.to_path_buf());
    }
    let base = WorkspacePaths::resolve(root)?;
    let env = EnvStore::load(&base.env_file)?;
    Ok(base.with_env(&env).state_db)
}

fn check_no_secrets(label: &str, value: &str) -> anyhow::Result<()> {
    if let Some(hit) = scan_text_strict(value).into_iter().next() {
        anyhow::bail!(
            "secret pattern detected in {label} ({}); refusing to persist",
            hit.rule_id
        );
    }
    Ok(())
}

pub fn run(args: CuriosityArgs) -> anyhow::Result<()> {
    let json_out = args.json;
    let db_path = resolve_state_db(args.root.as_deref(), args.db.as_deref())
        .context("could not resolve state.db path (run inside workspace or pass --root / --db)")?;

    match args.command {
        CuriosityCommands::Add(a) => {
            let domain = CuriosityDomain::from_str(&a.domain)?;
            let source_url = match a.url.as_deref() {
                Some(raw) if !raw.trim().is_empty() => Some(validate_http_url(raw)?),
                _ => None,
            };
            // Secret-scan & URL-validate strictly BEFORE opening or creating state.db.
            check_no_secrets("topic", &a.topic)?;
            check_no_secrets("question", &a.question)?;
            if let Some(u) = source_url.as_deref() {
                check_no_secrets("url", u)?;
            }
            if let Some(n) = a.note.as_deref() {
                check_no_secrets("note", n)?;
            }

            let mut db = StateDb::open(&db_path)?;
            let res = db.curiosity_add(AddCuriosityRequest {
                topic: a.topic,
                question: a.question,
                domain,
                source_kind: CuriositySourceKind::Owner,
                source_url,
                priority: Some(a.priority),
                notes: a.note,
            })?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else if res.deduplicated {
                println!(
                    "Already active: #{} [{} p{}] {} (deduplicated)",
                    res.item.id, res.item.status, res.item.priority, res.item.topic
                );
            } else {
                println!(
                    "Queued curiosity #{} [{} | {} | p{}]: {}",
                    res.item.id, res.item.domain, res.item.status, res.item.priority, res.item.topic
                );
            }
        }
        CuriosityCommands::List(l) => {
            let status = if l.status.trim().is_empty() || l.status.trim().eq_ignore_ascii_case("all")
            {
                None
            } else {
                Some(CuriosityStatus::from_str(&l.status)?)
            };
            let items = match StateDb::open_read_only_if_exists(&db_path)? {
                Some(db) => db.curiosity_list(ListCuriositiesFilter {
                    status,
                    limit: l.limit,
                })?,
                None => Vec::new(),
            };
            if json_out {
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else if items.is_empty() {
                println!("No curiosity items found.");
            } else {
                for item in items {
                    let url_note = item
                        .source_url
                        .as_deref()
                        .map(|u| format!(" ({u})"))
                        .unwrap_or_default();
                    println!(
                        "#{}  [{:<9}]  p{:<3}  {:<11}  {} — {}{url_note}",
                        item.id,
                        item.status.as_str(),
                        item.priority,
                        item.domain.as_str(),
                        item.topic,
                        item.question
                    );
                }
            }
        }
        CuriosityCommands::Park(p) => {
            if let Some(n) = p.note.as_deref() {
                check_no_secrets("note", n)?;
            }
            let mut db = StateDb::open(&db_path)?;
            let item = db.curiosity_set_status(p.id, CuriosityStatus::Parked, p.note)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&item)?);
            } else {
                println!("Parked curiosity #{} ({})", item.id, item.topic);
            }
        }
        CuriosityCommands::Drop(d) => {
            if let Some(n) = d.note.as_deref() {
                check_no_secrets("note", n)?;
            }
            let mut db = StateDb::open(&db_path)?;
            let item = db.curiosity_set_status(d.id, CuriosityStatus::Dropped, d.note)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&item)?);
            } else {
                println!("Dropped curiosity #{} ({})", item.id, item.topic);
            }
        }
    }
    Ok(())
}
