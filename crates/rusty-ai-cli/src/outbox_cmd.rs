use anyhow::Context;
use clap::{Args, Subcommand};
use rusty_ai_core::config::{EnvStore, WorkspacePaths};
use rusty_ai_db::{OutboxStatus, StateDb};
use rusty_ai_memory::utc_timestamp_from_ms;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Args)]
pub struct OutboxArgs {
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
    pub command: OutboxCommands,
}

#[derive(Debug, Subcommand)]
pub enum OutboxCommands {
    /// List proactive outbox messages (strictly read-only).
    List(OutboxListArgs),
    /// Mark a proactive outbox message as read.
    Read(OutboxIdArgs),
    /// Dismiss a proactive outbox message.
    Dismiss(OutboxIdArgs),
    /// Dismiss all currently pending proactive outbox messages.
    Clear,
}

#[derive(Debug, Args)]
pub struct OutboxListArgs {
    /// Filter: pending, delivered, read, dismissed, suppressed, or all.
    #[arg(long, default_value = "all")]
    pub status: String,
    /// Maximum number of messages to display.
    #[arg(long, default_value_t = 50)]
    pub limit: usize,
}

#[derive(Debug, Args)]
pub struct OutboxIdArgs {
    /// Outbox message ID.
    pub id: i64,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn resolve_state_db(root: Option<&Path>, db_override: Option<&Path>) -> anyhow::Result<PathBuf> {
    if let Some(p) = db_override {
        return Ok(p.to_path_buf());
    }
    let base = WorkspacePaths::resolve(root)?;
    let env = EnvStore::load(&base.env_file)?;
    Ok(base.with_env(&env).state_db)
}

pub fn run(args: OutboxArgs) -> anyhow::Result<()> {
    let json_out = args.json;
    let db_path = resolve_state_db(args.root.as_deref(), args.db.as_deref())
        .context("could not resolve state.db path (run inside workspace or pass --root / --db)")?;

    match args.command {
        OutboxCommands::List(l) => {
            let status_filter =
                if l.status.trim().is_empty() || l.status.trim().eq_ignore_ascii_case("all") {
                    None
                } else {
                    Some(OutboxStatus::from_str(&l.status)?)
                };
            let messages = match StateDb::open_read_only_if_exists(&db_path)? {
                Some(db) => db.outbox_list(status_filter, l.limit)?,
                None => Vec::new(),
            };
            if json_out {
                println!("{}", serde_json::to_string_pretty(&messages)?);
            } else if messages.is_empty() {
                println!("No outbox messages found.");
            } else {
                for m in messages {
                    println!(
                        "#{}  [{:<10}]  {:<12}  score={:<3}  {}  {}",
                        m.id,
                        m.status.as_str(),
                        m.trigger_kind.as_str(),
                        m.score,
                        utc_timestamp_from_ms(m.created_at_ms),
                        m.message
                    );
                }
            }
        }
        OutboxCommands::Read(a) => {
            if !db_path.is_file() {
                return Err(rusty_ai_db::DbError::NotFound {
                    entity: "outbox_message",
                    id: a.id.to_string(),
                }
                .into());
            }
            let mut db = StateDb::open(&db_path)?;
            let updated = db.outbox_mark_status(a.id, OutboxStatus::Read, now_ms())?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&updated)?);
            } else {
                println!("Marked outbox message #{} as read.", updated.id);
            }
        }
        OutboxCommands::Dismiss(a) => {
            if !db_path.is_file() {
                return Err(rusty_ai_db::DbError::NotFound {
                    entity: "outbox_message",
                    id: a.id.to_string(),
                }
                .into());
            }
            let mut db = StateDb::open(&db_path)?;
            let updated = db.outbox_mark_status(a.id, OutboxStatus::Dismissed, now_ms())?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&updated)?);
            } else {
                println!("Dismissed outbox message #{}.", updated.id);
            }
        }
        OutboxCommands::Clear => {
            let dismissed = if !db_path.is_file() {
                0usize
            } else {
                let mut db = StateDb::open(&db_path)?;
                db.outbox_dismiss_all_pending(now_ms())?
            };
            if json_out {
                println!("{}", serde_json::to_string_pretty(&json!({ "dismissed": dismissed }))?);
            } else {
                println!("Dismissed {dismissed} pending outbox message(s).");
            }
        }
    }
    Ok(())
}
