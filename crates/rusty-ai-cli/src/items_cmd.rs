use clap::{Args, Subcommand};
use rusty_ai_core::config::{EnvStore, WorkspacePaths};
use rusty_ai_db::{
    AddItemRequest, ItemQuestion, ItemStatus, LinkItemRequest, ListItemsFilter, SetItemRequest,
    StateDb,
};
use std::path::PathBuf;
use std::str::FromStr;

#[derive(Debug, Args)]
pub struct ItemsArgs {
    /// Override path to state.db.
    #[arg(long, global = true)]
    pub db: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: ItemsCommands,
}

#[derive(Debug, Subcommand)]
pub enum ItemsCommands {
    /// Create a new tracked item.
    Add(AddArgs),
    /// List open items (or all items with --all).
    List(ListArgs),
    /// Show an item with its full event history and links.
    Show(ShowArgs),
    /// Update an item's status and metadata.
    Set(SetArgs),
    /// Append a comment event to an item.
    Comment(CommentArgs),
    /// Answer an open needs_you question and transition the item to working.
    Answer(AnswerArgs),
    /// Attach a link to an item.
    Link(LinkArgs),
    /// Close an item as done (enforces fail-closed active-links guard).
    Done(DoneArgs),
    /// Cancel an item (enforces fail-closed active-links guard).
    Cancel(CancelArgs),
}

#[derive(Debug, Args)]
pub struct AddArgs {
    #[arg(long)]
    pub title: String,
    #[arg(long)]
    pub done_means: Option<String>,
    #[arg(long, default_value = "planned")]
    pub status: String,
}

#[derive(Debug, Args)]
pub struct ListArgs {
    #[arg(long)]
    pub all: bool,
    #[arg(long)]
    pub status: Option<String>,
}

#[derive(Debug, Args)]
pub struct ShowArgs {
    pub id: i64,
}

#[derive(Debug, Args)]
pub struct SetArgs {
    pub id: i64,
    #[arg(long)]
    pub expected_version: Option<i64>,
    #[arg(long)]
    pub status: String,
    #[arg(long)]
    pub comment: Option<String>,
    #[arg(long)]
    pub ask: Option<String>,
    #[arg(long = "option")]
    pub options: Vec<String>,
    #[arg(long)]
    pub recommended: Option<usize>,
    #[arg(long)]
    pub wait_note: Option<String>,
    #[arg(long)]
    pub force: bool,
    #[arg(long)]
    pub reason: Option<String>,
}

#[derive(Debug, Args)]
pub struct CommentArgs {
    pub id: i64,
    #[arg(long)]
    pub text: String,
    #[arg(long)]
    pub expected_version: Option<i64>,
}

#[derive(Debug, Args)]
pub struct AnswerArgs {
    pub id: i64,
    #[arg(long)]
    pub text: String,
    #[arg(long)]
    pub expected_version: Option<i64>,
}

#[derive(Debug, Args)]
pub struct LinkArgs {
    pub id: i64,
    #[arg(long)]
    pub kind: String,
    #[arg(long)]
    pub target: String,
    #[arg(long)]
    pub label: Option<String>,
    #[arg(long)]
    pub inactive: bool,
    #[arg(long)]
    pub expected_version: Option<i64>,
}

#[derive(Debug, Args)]
pub struct DoneArgs {
    pub id: i64,
    #[arg(long)]
    pub note: Option<String>,
    #[arg(long)]
    pub force: bool,
    #[arg(long)]
    pub reason: Option<String>,
    #[arg(long)]
    pub expected_version: Option<i64>,
}

#[derive(Debug, Args)]
pub struct CancelArgs {
    pub id: i64,
    #[arg(long)]
    pub reason: String,
    #[arg(long)]
    pub force: bool,
    #[arg(long)]
    pub expected_version: Option<i64>,
}

fn resolve_state_db_path(override_path: Option<&PathBuf>) -> anyhow::Result<PathBuf> {
    match override_path {
        Some(p) => Ok(p.clone()),
        None => {
            let base = WorkspacePaths::resolve(None)?;
            let env = EnvStore::load(&base.env_file)?;
            Ok(base.with_env(&env).state_db)
        }
    }
}

fn actor_name() -> String {
    std::env::var("RUSTY_AI_ACTOR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "cli".to_owned())
}

pub fn run(args: ItemsArgs) -> anyhow::Result<()> {
    let json_out = args.json;
    let db_path = resolve_state_db_path(args.db.as_ref())?;
    let actor = actor_name();

    match args.command {
        ItemsCommands::Add(a) => {
            let mut db = StateDb::open(&db_path)?;
            let status = ItemStatus::from_str(&a.status)?;
            let item = db.add_item(AddItemRequest {
                title: a.title,
                done_means: a.done_means,
                status,
                actor,
            })?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&item)?);
            } else {
                println!(
                    "Created item #{} [{}] (v{}): {}",
                    item.id, item.status, item.version, item.title
                );
            }
        }
        ItemsCommands::List(l) => {
            let status = l
                .status
                .as_deref()
                .map(ItemStatus::from_str)
                .transpose()?;
            let items = match StateDb::open_read_only_if_exists(&db_path)? {
                Some(db) => db.list_items(ListItemsFilter {
                    include_all: l.all,
                    status,
                })?,
                None => Vec::new(),
            };
            if json_out {
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else if items.is_empty() {
                println!("No matching items.");
            } else {
                for item in items {
                    println!(
                        "#{}  [{:<9}]  v{:<2}  {}",
                        item.id,
                        item.status.as_str(),
                        item.version,
                        item.title
                    );
                }
            }
        }
        ItemsCommands::Show(s) => {
            let Some(db) = StateDb::open_read_only_if_exists(&db_path)? else {
                return Err(rusty_ai_db::DbError::NotFound {
                    entity: "item",
                    id: s.id.to_string(),
                }
                .into());
            };
            let detail = db.get_item_detail(s.id)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&detail)?);
            } else {
                let it = &detail.item;
                println!("Item #{} [{}] (v{})", it.id, it.status, it.version);
                println!("Title: {}", it.title);
                if let Some(dm) = &it.done_means {
                    println!("Done means: {dm}");
                }
                if let Some(wn) = &it.wait_note {
                    println!("Wait note: {wn}");
                }
                if let Some(q) = &it.question {
                    println!("Open question: {}", q.prompt);
                    for (idx, opt) in q.options.iter().enumerate() {
                        let rec = if q.recommended == Some(idx) {
                            " (recommended)"
                        } else {
                            ""
                        };
                        println!("  [{idx}] {opt}{rec}");
                    }
                }
                if let Some(cn) = &it.close_note {
                    println!("Close note: {cn}");
                }
                if !detail.links.is_empty() {
                    println!("Links:");
                    for lk in &detail.links {
                        let state = if lk.active { "active" } else { "inactive" };
                        let label = lk
                            .label
                            .as_deref()
                            .map(|l| format!(" ({l})"))
                            .unwrap_or_default();
                        println!("  - [{}] {}: {}{label}", state, lk.kind, lk.target_ref);
                    }
                }
                if !detail.events.is_empty() {
                    println!("Events:");
                    for ev in &detail.events {
                        let body = ev.body.as_deref().unwrap_or("");
                        println!("  - {} by {}: {body}", ev.kind, ev.actor);
                    }
                }
            }
        }
        ItemsCommands::Set(s) => {
            let mut db = StateDb::open(&db_path)?;
            let status = ItemStatus::from_str(&s.status)?;
            let question = s.ask.map(|prompt| ItemQuestion {
                prompt,
                options: s.options,
                recommended: s.recommended,
            });
            let item = db.set_item(SetItemRequest {
                id: s.id,
                status,
                expected_version: s.expected_version,
                comment: s.comment,
                question,
                wait_note: s.wait_note,
                close_note: s.reason.clone(),
                force: s.force,
                reason: s.reason,
                actor,
            })?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&item)?);
            } else {
                println!(
                    "Updated item #{} -> [{}] (v{})",
                    item.id, item.status, item.version
                );
            }
        }
        ItemsCommands::Comment(c) => {
            let mut db = StateDb::open(&db_path)?;
            let item = db.comment_item(c.id, &c.text, c.expected_version, &actor)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&item)?);
            } else {
                println!("Commented on item #{} (v{})", item.id, item.version);
            }
        }
        ItemsCommands::Answer(a) => {
            let mut db = StateDb::open(&db_path)?;
            let item = db.answer_item(a.id, &a.text, a.expected_version, &actor)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&item)?);
            } else {
                println!(
                    "Answered item #{} -> [{}] (v{})",
                    item.id, item.status, item.version
                );
            }
        }
        ItemsCommands::Link(l) => {
            let mut db = StateDb::open(&db_path)?;
            let (item, link) = db.link_item(LinkItemRequest {
                item_id: l.id,
                kind: l.kind,
                target_ref: l.target,
                label: l.label,
                active: !l.inactive,
                expected_version: l.expected_version,
                actor,
            })?;
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "item": item,
                        "link": link,
                    }))?
                );
            } else {
                println!(
                    "Linked item #{} (v{}) -> {}:{} ({})",
                    item.id,
                    item.version,
                    link.kind,
                    link.target_ref,
                    if link.active { "active" } else { "inactive" }
                );
            }
        }
        ItemsCommands::Done(d) => {
            let mut db = StateDb::open(&db_path)?;
            let item = db.done_item(
                d.id,
                d.note,
                d.force,
                d.reason,
                d.expected_version,
                &actor,
            )?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&item)?);
            } else {
                println!("Closed item #{} as [{}] (v{})", item.id, item.status, item.version);
            }
        }
        ItemsCommands::Cancel(c) => {
            let mut db = StateDb::open(&db_path)?;
            let item = db.cancel_item(c.id, c.reason, c.force, c.expected_version, &actor)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&item)?);
            } else {
                println!(
                    "Canceled item #{} as [{}] (v{})",
                    item.id, item.status, item.version
                );
            }
        }
    }

    Ok(())
}
