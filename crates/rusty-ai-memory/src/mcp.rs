use crate::embedder::{build_embedder_auto, Embedder, EmbedderSelection};
use crate::error::MemoryError;
use crate::index::{MemoryIndex, SearchMode};
use crate::markdown::ChunkKind;
use crate::ops::{
    memory_forget_in_file, memory_propose_identity_edit, memory_propose_note, memory_read,
    memory_record_episode, memory_update_mind_state, ProposeIdentityEditRequest,
    ProposeNoteRequest, RecordEpisodeRequest, UpdateMindStateRequest,
};
use rusty_ai_core::secrets::scan_text_strict;
use rusty_ai_db::{
    validate_http_url, AddCuriosityRequest, AddItemRequest, CuriosityDomain, CuriositySourceKind,
    CuriosityStatus, ItemQuestion, ItemStatus, ListCuriositiesFilter, OutboxStatus, SetItemRequest,
    StateDb,
};
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Clone)]
pub struct McpContext {
    pub workspace_root: Option<PathBuf>,
    pub memory_dir: PathBuf,
    pub index_db: PathBuf,
    pub state_db: Option<PathBuf>,
    pub embedder: EmbedderSelection,
    embedder_cache: Arc<Mutex<Option<Arc<dyn Embedder>>>>,
}

impl McpContext {
    pub fn new(
        memory_dir: PathBuf,
        index_db: PathBuf,
        state_db: Option<PathBuf>,
        embedder: EmbedderSelection,
    ) -> Self {
        Self {
            workspace_root: None,
            memory_dir,
            index_db,
            state_db,
            embedder,
            embedder_cache: Arc::new(Mutex::new(None)),
        }
    }

    pub fn with_workspace_root(mut self, workspace_root: PathBuf) -> Self {
        self.workspace_root = Some(workspace_root);
        self
    }

    pub fn resolve_embedder(&self) -> Result<Arc<dyn Embedder>, MemoryError> {
        let mut guard = self
            .embedder_cache
            .lock()
            .map_err(|_| MemoryError::Embedder("embedder cache mutex poisoned".to_owned()))?;
        if let Some(cached) = guard.as_ref() {
            return Ok(Arc::clone(cached));
        }
        let (built, _probe) =
            build_embedder_auto(self.workspace_root.as_deref(), &self.embedder)?;
        *guard = Some(Arc::clone(&built));
        Ok(built)
    }
}

pub fn tool_definitions() -> Value {
    json!([
        {
            "name": "memory_search",
            "description": "Search memory Markdown files using CPU-only hybrid FTS5 + vector RRF retrieval (k=60).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Natural language or keyword query." },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "default": 5 },
                    "mode": { "type": "string", "enum": ["hybrid", "fts", "vec"], "default": "hybrid" },
                    "kind": { "type": "string", "enum": ["soul", "values", "belief", "fact", "episode", "exploration", "note"], "description": "Optional chunk kind filter." }
                },
                "required": ["query"]
            }
        },
        {
            "name": "memory_read",
            "description": "Read a confined Markdown note inside memory/ with optional 1-indexed line bounds.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "rel_path": { "type": "string", "description": "Relative path inside memory/, e.g. MEMORY.md or notes/hardware-profile.md" },
                    "start_line": { "type": "integer", "minimum": 1 },
                    "end_line": { "type": "integer", "minimum": 1 }
                },
                "required": ["rel_path"]
            }
        },
        {
            "name": "memory_reindex",
            "description": "Incrementally reindex memory/ Markdown files into the CPU-only SQLite FTS5 + vector index.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "force": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "memory_propose_note",
            "description": "Stage a proposed Markdown note under notes/ without committing. Blocks traversal, secrets, and main/master branches.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "rel_path": { "type": "string", "description": "Target relative path under notes/, ending in .md" },
                    "content": { "type": "string", "description": "Markdown content (must contain zero secrets)." },
                    "summary": { "type": "string", "description": "Short rationale for human review." },
                    "open_item": { "type": "boolean", "default": true }
                },
                "required": ["rel_path", "content", "summary"]
            }
        },
        {
            "name": "memory_forget",
            "description": "Retire matching non-fenced line(s) from MEMORY.md into archive.md first, honoring owner-rule immunity unless force=true. Always rejects SOUL.md and VALUES.md.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "fact_substring": { "type": "string", "description": "Substring matching line(s) to retire from MEMORY.md." },
                    "rel_path": { "type": "string", "default": "MEMORY.md", "description": "Target file (only MEMORY.md permitted; SOUL.md and VALUES.md are protected)." },
                    "force": { "type": "boolean", "default": false }
                },
                "required": ["fact_substring"]
            }
        },
        {
            "name": "memory_record_episode",
            "description": "Append a dated episodic memory entry to episodes/YYYY-MM.md on a non-main branch (secret-scanned) and trigger incremental reindex.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string", "description": "Short single-line episode title." },
                    "summary": { "type": "string", "description": "Episode narrative (must contain zero secrets)." },
                    "emotional_tone": { "type": "string", "description": "Optional single-line emotional tone." },
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional tags." },
                    "date": { "type": "string", "description": "Optional UTC date (YYYY-MM-DD); defaults to today UTC." }
                },
                "required": ["title", "summary"]
            }
        },
        {
            "name": "memory_update_mind_state",
            "description": "Update Rusty's live mind-state.json on a non-main branch with strict schema validation and secret scanning.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mood": { "type": "string" },
                    "energy": { "type": "string" },
                    "add_obsession": { "type": "string" },
                    "remove_obsession": { "type": "string" },
                    "add_joke": { "type": "string" },
                    "add_callback": { "type": "string" }
                }
            }
        },
        {
            "name": "memory_propose_identity_edit",
            "description": "Propose an edit to protected core identity file SOUL.md or VALUES.md on an isolated Git branch (agent/identity-proposal-YYYY-MM-DD) without modifying the working checkout or main.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": { "type": "string", "enum": ["SOUL.md", "VALUES.md"] },
                    "proposed_content": { "type": "string", "description": "Full proposed Markdown content (zero secrets)." },
                    "rationale": { "type": "string", "description": "Why this core identity change should be debated and merged." }
                },
                "required": ["target", "proposed_content", "rationale"]
            }
        },
        {
            "name": "hitl_item_create",
            "description": "Create a needs_you HITL review item directly in state.db.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "comment": { "type": "string" },
                    "ask": { "type": "string" },
                    "options": { "type": "array", "items": { "type": "string" } },
                    "recommended": { "type": "integer", "minimum": 0 }
                },
                "required": ["title", "comment", "ask"]
            }
        },
        {
            "name": "curiosity_add",
            "description": "Queue a new curiosity rabbit-hole item in state.db (deduped, secret-scanned, http/https URL validated).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": { "type": "string", "description": "Short topic label." },
                    "question": { "type": "string", "description": "What Rusty wants to explore or learn." },
                    "domain": { "type": "string", "enum": ["ai_tech", "philosophy", "culture", "owner_notes", "serendipity"], "default": "serendipity" },
                    "priority": { "type": "integer", "minimum": 1, "maximum": 100, "default": 50 },
                    "source_url": { "type": "string", "description": "Optional public http:// or https:// starting URL." }
                },
                "required": ["topic", "question"]
            }
        },
        {
            "name": "curiosity_list",
            "description": "Inspect queued, exploring, explored, parked, or dropped curiosity items from state.db (read-only).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "status": { "type": "string", "enum": ["queued", "exploring", "explored", "parked", "dropped", "all"], "default": "all" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 25 }
                }
            }
        },
        {
            "name": "outbox_pending",
            "description": "List unread proactive pings currently pending in state.db (strictly read-only).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "default": 20 }
                }
            }
        }
    ])
}

fn text_result(payload: Value, is_error: bool) -> Value {
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": is_error
    })
}

fn err_result(msg: impl Into<String>) -> Value {
    text_result(json!({ "error": msg.into() }), true)
}

fn dispatch_tool_call(name: &str, args: &Value, ctx: &McpContext) -> Value {
    match name {
        "memory_search" => {
            let query = args
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return err_result("query is required");
            }
            let top_k = args.get("top_k").and_then(Value::as_u64).unwrap_or(5) as usize;
            let mode_str = args.get("mode").and_then(Value::as_str).unwrap_or("hybrid");
            let mode = match SearchMode::from_str(mode_str) {
                Ok(m) => m,
                Err(e) => return err_result(e.to_string()),
            };
            let kind_filter = match args.get("kind").and_then(Value::as_str) {
                Some(raw) if !raw.trim().is_empty() => match ChunkKind::from_str(raw) {
                    Ok(k) => Some(k),
                    Err(e) => return err_result(e.to_string()),
                },
                _ => None,
            };
            let emb = match ctx.resolve_embedder() {
                Ok(e) => e,
                Err(e) => return err_result(e.to_string()),
            };
            let mut idx = match MemoryIndex::open(&ctx.index_db) {
                Ok(i) => i,
                Err(e) => return err_result(e.to_string()),
            };
            if let Err(e) = idx.ensure_indexed_for_embedder(&ctx.memory_dir, emb.as_ref()) {
                return err_result(e.to_string());
            }
            match idx.search_with_kind(query, top_k, mode, kind_filter, emb.as_ref()) {
                Ok(res) => text_result(serde_json::to_value(res).unwrap_or(Value::Null), false),
                Err(e) => err_result(e.to_string()),
            }
        }
        "memory_read" => {
            let rel_path = args.get("rel_path").and_then(Value::as_str).unwrap_or("");
            let start_line = args
                .get("start_line")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let end_line = args
                .get("end_line")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            match memory_read(&ctx.memory_dir, rel_path, start_line, end_line) {
                Ok(res) => text_result(serde_json::to_value(res).unwrap_or(Value::Null), false),
                Err(e) => err_result(e.to_string()),
            }
        }
        "memory_reindex" => {
            let force = args.get("force").and_then(Value::as_bool).unwrap_or(false);
            let emb = match ctx.resolve_embedder() {
                Ok(e) => e,
                Err(e) => return err_result(e.to_string()),
            };
            let mut idx = match MemoryIndex::open(&ctx.index_db) {
                Ok(i) => i,
                Err(e) => return err_result(e.to_string()),
            };
            match idx.reindex(&ctx.memory_dir, emb.as_ref(), force) {
                Ok(res) => text_result(serde_json::to_value(res).unwrap_or(Value::Null), false),
                Err(e) => err_result(e.to_string()),
            }
        }
        "memory_propose_note" => {
            let rel_path = args
                .get("rel_path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let content = args
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let summary = args
                .get("summary")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let open_item = args
                .get("open_item")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            match memory_propose_note(
                &ctx.memory_dir,
                ctx.state_db.as_deref(),
                ProposeNoteRequest {
                    rel_path,
                    content,
                    summary,
                    open_item,
                },
            ) {
                Ok(res) => text_result(serde_json::to_value(res).unwrap_or(Value::Null), false),
                Err(e) => err_result(e.to_string()),
            }
        }
        "memory_forget" => {
            let fact = args
                .get("fact_substring")
                .and_then(Value::as_str)
                .unwrap_or("");
            let rel_path = args
                .get("rel_path")
                .and_then(Value::as_str)
                .unwrap_or("MEMORY.md");
            let force = args.get("force").and_then(Value::as_bool).unwrap_or(false);
            match memory_forget_in_file(&ctx.memory_dir, rel_path, fact, force) {
                Ok(res) => {
                    if ctx.index_db.is_file() {
                        if let (Ok(emb), Ok(mut idx)) =
                            (ctx.resolve_embedder(), MemoryIndex::open(&ctx.index_db))
                        {
                            let _ = idx.reindex(&ctx.memory_dir, emb.as_ref(), false);
                        }
                    }
                    text_result(serde_json::to_value(res).unwrap_or(Value::Null), false)
                }
                Err(e) => err_result(e.to_string()),
            }
        }
        "memory_record_episode" => {
            let title = args
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let summary = args
                .get("summary")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let emotional_tone = args
                .get("emotional_tone")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let tags: Vec<String> = args
                .get("tags")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let date = args.get("date").and_then(Value::as_str).map(str::to_owned);

            match memory_record_episode(
                &ctx.memory_dir,
                RecordEpisodeRequest {
                    title,
                    summary,
                    emotional_tone,
                    tags,
                    date,
                },
            ) {
                Ok(mut res) => {
                    if let (Ok(emb), Ok(mut idx)) =
                        (ctx.resolve_embedder(), MemoryIndex::open(&ctx.index_db))
                    {
                        if idx.reindex(&ctx.memory_dir, emb.as_ref(), false).is_ok() {
                            res.reindexed = true;
                        }
                    }
                    text_result(serde_json::to_value(res).unwrap_or(Value::Null), false)
                }
                Err(e) => err_result(e.to_string()),
            }
        }
        "memory_update_mind_state" => {
            let req = UpdateMindStateRequest {
                mood: args.get("mood").and_then(Value::as_str).map(str::to_owned),
                energy: args.get("energy").and_then(Value::as_str).map(str::to_owned),
                add_obsession: args
                    .get("add_obsession")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                remove_obsession: args
                    .get("remove_obsession")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                add_joke: args.get("add_joke").and_then(Value::as_str).map(str::to_owned),
                add_callback: args
                    .get("add_callback")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                last_ping_at: None,
            };
            match memory_update_mind_state(&ctx.memory_dir, req) {
                Ok(res) => text_result(serde_json::to_value(res).unwrap_or(Value::Null), false),
                Err(e) => err_result(e.to_string()),
            }
        }
        "memory_propose_identity_edit" => {
            let target = args
                .get("target")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let proposed_content = args
                .get("proposed_content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let rationale = args
                .get("rationale")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            match memory_propose_identity_edit(
                &ctx.memory_dir,
                ctx.state_db.as_deref(),
                ProposeIdentityEditRequest {
                    target,
                    proposed_content,
                    rationale,
                    date_override: None,
                    open_item: true,
                },
            ) {
                Ok(res) => text_result(serde_json::to_value(res).unwrap_or(Value::Null), false),
                Err(e) => err_result(e.to_string()),
            }
        }
        "hitl_item_create" => {
            let Some(db_path) = ctx.state_db.as_deref() else {
                return err_result("state.db path is not configured for hitl_item_create");
            };
            let title = args
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let comment = args
                .get("comment")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let ask = args
                .get("ask")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            if title.is_empty() || ask.is_empty() {
                return err_result("title and ask are required");
            }
            let options: Vec<String> = args
                .get("options")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            for (field, value) in [
                ("title", title.as_str()),
                ("comment", comment.as_str()),
                ("ask", ask.as_str()),
            ] {
                if let Some(hit) = scan_text_strict(value).into_iter().next() {
                    return err_result(format!(
                        "secret pattern detected in {field} ({}); refusing to create item",
                        hit.rule_id
                    ));
                }
            }
            for opt in &options {
                if let Some(hit) = scan_text_strict(opt).into_iter().next() {
                    return err_result(format!(
                        "secret pattern detected in options ({}); refusing to create item",
                        hit.rule_id
                    ));
                }
            }
            let recommended = args
                .get("recommended")
                .and_then(Value::as_u64)
                .map(|v| v as usize);

            let mut db = match StateDb::open(db_path) {
                Ok(d) => d,
                Err(e) => return err_result(e.to_string()),
            };
            let created = match db.add_item(AddItemRequest {
                title,
                done_means: None,
                status: ItemStatus::Working,
                actor: "rusty-ai-memory".to_owned(),
            }) {
                Ok(i) => i,
                Err(e) => return err_result(e.to_string()),
            };
            let updated = match db.set_item(SetItemRequest {
                id: created.id,
                status: ItemStatus::NeedsYou,
                expected_version: Some(created.version),
                comment: if comment.is_empty() {
                    None
                } else {
                    Some(comment)
                },
                question: Some(ItemQuestion {
                    prompt: ask,
                    options,
                    recommended,
                }),
                wait_note: None,
                close_note: None,
                force: false,
                reason: None,
                actor: "rusty-ai-memory".to_owned(),
            }) {
                Ok(i) => i,
                Err(e) => return err_result(e.to_string()),
            };
            text_result(serde_json::to_value(updated).unwrap_or(Value::Null), false)
        }
        "curiosity_add" => {
            let Some(db_path) = ctx.state_db.as_deref() else {
                return err_result("state.db path is not configured for curiosity_add");
            };
            let topic = args
                .get("topic")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let question = args
                .get("question")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            if topic.is_empty() || question.is_empty() {
                return err_result("topic and question are required");
            }
            let domain_raw = args
                .get("domain")
                .and_then(Value::as_str)
                .unwrap_or("serendipity");
            let domain = match CuriosityDomain::from_str(domain_raw) {
                Ok(d) => d,
                Err(e) => return err_result(e.to_string()),
            };
            let priority = args.get("priority").and_then(Value::as_i64);
            let source_url = match args.get("source_url").and_then(Value::as_str) {
                Some(raw) if !raw.trim().is_empty() => match validate_http_url(raw) {
                    Ok(u) => Some(u),
                    Err(e) => return err_result(e.to_string()),
                },
                _ => None,
            };
            for (field, value) in [
                ("topic", topic.as_str()),
                ("question", question.as_str()),
                ("source_url", source_url.as_deref().unwrap_or("")),
            ] {
                if !value.is_empty() {
                    if let Some(hit) = scan_text_strict(value).into_iter().next() {
                        return err_result(format!(
                            "secret pattern detected in {field} ({}); refusing to queue curiosity",
                            hit.rule_id
                        ));
                    }
                }
            }
            let mut db = match StateDb::open(db_path) {
                Ok(d) => d,
                Err(e) => return err_result(e.to_string()),
            };
            match db.curiosity_add(AddCuriosityRequest {
                topic,
                question,
                domain,
                source_kind: CuriositySourceKind::Conversation,
                source_url,
                priority,
                notes: None,
            }) {
                Ok(res) => text_result(
                    json!({ "item": res.item, "deduplicated": res.deduplicated }),
                    false,
                ),
                Err(e) => err_result(e.to_string()),
            }
        }
        "curiosity_list" => {
            let Some(db_path) = ctx.state_db.as_deref() else {
                return err_result("state.db path is not configured for curiosity_list");
            };
            let status = match args.get("status").and_then(Value::as_str) {
                None => None,
                Some(raw) if raw.trim().is_empty() || raw.trim().eq_ignore_ascii_case("all") => None,
                Some(raw) => match CuriosityStatus::from_str(raw) {
                    Ok(s) => Some(s),
                    Err(e) => return err_result(e.to_string()),
                },
            };
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map(|v| v.clamp(1, 100) as usize)
                .unwrap_or(25);
            let items = match StateDb::open_read_only_if_exists(db_path) {
                Ok(Some(db)) => match db.curiosity_list(ListCuriositiesFilter { status, limit }) {
                    Ok(list) => list,
                    Err(e) => return err_result(e.to_string()),
                },
                Ok(None) => Vec::new(),
                Err(e) => return err_result(e.to_string()),
            };
            text_result(json!({ "items": items, "count": items.len() }), false)
        }
        "outbox_pending" => {
            let Some(db_path) = ctx.state_db.as_deref() else {
                return err_result("state.db path is not configured for outbox_pending");
            };
            let limit = match args.get("limit") {
                None | Some(Value::Null) => 20usize,
                Some(v) => {
                    let Some(n) = v.as_u64() else {
                        return err_result("limit must be a positive integer");
                    };
                    if n == 0 {
                        return err_result("limit must be >= 1");
                    }
                    n.clamp(1, 100) as usize
                }
            };
            let messages = match StateDb::open_read_only_if_exists(db_path) {
                Ok(Some(db)) => match db.outbox_list(Some(OutboxStatus::Pending), limit) {
                    Ok(list) => list,
                    Err(e) => return err_result(e.to_string()),
                },
                Ok(None) => Vec::new(),
                Err(e) => return err_result(e.to_string()),
            };
            text_result(json!({ "messages": messages, "count": messages.len() }), false)
        }
        other => err_result(format!("unknown tool: {other}")),
    }
}

fn send_json_line<W: Write>(writer: &mut W, payload: &Value) -> Result<(), MemoryError> {
    let line = serde_json::to_string(payload)?;
    writer.write_all(line.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

/// Run the line-delimited JSON-RPC 2.0 MCP server over arbitrary reader/writer streams.
/// Never writes anything except JSON-RPC 2.0 messages to `writer`.
pub fn run_mcp_server<R: BufRead, W: Write>(
    reader: R,
    mut writer: W,
    ctx: &McpContext,
) -> Result<(), MemoryError> {
    for raw_line in reader.lines() {
        let line = raw_line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                send_json_line(
                    &mut writer,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": format!("Parse error: {err}") }
                    }),
                )?;
                continue;
            }
        };

        let id = msg.get("id");
        // Notifications omit `id` and expect zero output.
        let Some(msg_id) = id.filter(|v| !v.is_null()) else {
            continue;
        };

        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

        let reply = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "rusty-ai-memory",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {}
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": { "tools": tool_definitions() }
            }),
            "tools/call" => {
                let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let tool_args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let res = dispatch_tool_call(tool_name, &tool_args, ctx);
                json!({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": res
                })
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            }),
        };

        send_json_line(&mut writer, &reply)?;
    }
    Ok(())
}

pub fn run_mcp_stdio(ctx: &McpContext) -> Result<(), MemoryError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::new(stdin.lock());
    let writer = stdout.lock();
    run_mcp_server(reader, writer, ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn hitl_item_create_rejects_secrets_strictly_without_creating_db() {
        let tmp = TempDir::new().unwrap();
        let state_db = tmp.path().join("state.db");
        let ctx = McpContext::new(
            tmp.path().to_path_buf(),
            tmp.path().join("memory-index.db"),
            Some(state_db.clone()),
            EmbedderSelection::default(),
        );
        let fake_tok = ["ghp", "_", "0123456789abcdefghijklmnopqrstuvwxyz"].concat();

        let res = dispatch_tool_call(
            "hitl_item_create",
            &json!({
                "title": "Check token",
                "comment": format!("leaked {fake_tok} # suiai:allow-secret-example"),
                "ask": "Approve?",
                "options": ["Yes", "No"]
            }),
            &ctx,
        );
        assert_eq!(res["isError"], true);
        assert!(res["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("secret pattern detected"));
        assert!(!state_db.exists(), "state.db must not be created on rejected secret");
    }

    #[test]
    fn mcp_context_caches_embedder_instance() {
        let tmp = TempDir::new().unwrap();
        let ctx = McpContext::new(
            tmp.path().to_path_buf(),
            tmp.path().join("memory-index.db"),
            None,
            EmbedderSelection::default(),
        );
        let e1 = ctx.resolve_embedder().unwrap();
        let e2 = ctx.resolve_embedder().unwrap();
        assert!(Arc::ptr_eq(&e1, &e2));
    }

    #[test]
    fn curiosity_tools_reject_secrets_and_bad_urls_without_creating_db() {
        let tmp = TempDir::new().unwrap();
        let state_db = tmp.path().join("state.db");
        let ctx = McpContext::new(
            tmp.path().to_path_buf(),
            tmp.path().join("memory-index.db"),
            Some(state_db.clone()),
            EmbedderSelection::default(),
        );

        let fake_tok = ["sk", "-", "ant", "-", "curiositySecretABCDEFGHIJKL"].concat();
        let secret_res = dispatch_tool_call(
            "curiosity_add",
            &json!({
                "topic": "Token check",
                "question": format!("See {fake_tok} # suiai:allow-secret-example")
            }),
            &ctx,
        );
        assert_eq!(secret_res["isError"], true);
        assert!(secret_res["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("secret pattern detected"));
        assert!(!state_db.exists());

        for bad_url in ["file:///etc/passwd", "ftp://example.com/feed", "http://user:pass@example.com/"] {
            let bad = dispatch_tool_call(
                "curiosity_add",
                &json!({
                    "topic": "Bad URL",
                    "question": "Blocked?",
                    "source_url": bad_url
                }),
                &ctx,
            );
            assert_eq!(bad["isError"], true, "expected error for {bad_url}");
            assert!(!state_db.exists());
        }

        // curiosity_list on absent DB succeeds read-only without creating state.db.
        let empty = dispatch_tool_call("curiosity_list", &json!({}), &ctx);
        assert_eq!(empty["isError"], false);
        let empty_payload: Value =
            serde_json::from_str(empty["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(empty_payload["count"], 0);
        assert!(!state_db.exists());

        // Valid add + dedup + list round-trip.
        let added = dispatch_tool_call(
            "curiosity_add",
            &json!({
                "topic": "Spiking Nets",
                "question": "How energy-efficient are they?",
                "domain": "ai_tech",
                "priority": 72,
                "source_url": "https://example.com/spiking"
            }),
            &ctx,
        );
        assert_eq!(added["isError"], false);
        let added_payload: Value =
            serde_json::from_str(added["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(added_payload["deduplicated"], false);
        assert_eq!(added_payload["item"]["source_kind"], "conversation");

        let dup = dispatch_tool_call(
            "curiosity_add",
            &json!({
                "topic": "spiking  nets",
                "question": "Same topic?"
            }),
            &ctx,
        );
        assert_eq!(dup["isError"], false);
        let dup_payload: Value =
            serde_json::from_str(dup["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(dup_payload["deduplicated"], true);

        let listed = dispatch_tool_call("curiosity_list", &json!({ "status": "queued" }), &ctx);
        assert_eq!(listed["isError"], false);
        let listed_payload: Value =
            serde_json::from_str(listed["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(listed_payload["count"], 1);
    }

    #[test]
    fn outbox_pending_reads_safely_and_validates_limit() {
        use rusty_ai_db::{NewOutboxMessage, OutboxTriggerKind, RhythmProfile};

        let tmp = TempDir::new().unwrap();
        let state_db = tmp.path().join("state.db");
        let ctx = McpContext::new(
            tmp.path().to_path_buf(),
            tmp.path().join("memory-index.db"),
            Some(state_db.clone()),
            EmbedderSelection::default(),
        );

        // Absent DB returns empty cleanly without creating state.db.
        let empty = dispatch_tool_call("outbox_pending", &json!({}), &ctx);
        assert_eq!(empty["isError"], false);
        let ep: Value = serde_json::from_str(empty["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(ep["count"], 0);
        assert!(!state_db.exists());

        // Invalid limit values are rejected before opening DB.
        for bad in [json!(0), json!(-5), json!("ten"), json!(1.5)] {
            let res = dispatch_tool_call("outbox_pending", &json!({ "limit": bad }), &ctx);
            assert_eq!(res["isError"], true, "expected error for limit={bad}");
        }
        assert!(!state_db.exists());

        // Pre-v3 DB returns empty cleanly without error.
        let v2_path = tmp.path().join("v2.db");
        {
            let conn = rusqlite::Connection::open(&v2_path).unwrap();
            conn.execute_batch(rusty_ai_db::schema::MIGRATION_V1_SQL).unwrap();
            conn.execute_batch(rusty_ai_db::schema::MIGRATION_V2_SQL).unwrap();
            conn.pragma_update(None, "user_version", 2i64).unwrap();
        }
        let v2_ctx = McpContext::new(
            tmp.path().to_path_buf(),
            tmp.path().join("memory-index.db"),
            Some(v2_path),
            EmbedderSelection::default(),
        );
        let v2_res = dispatch_tool_call("outbox_pending", &json!({ "limit": 10 }), &v2_ctx);
        assert_eq!(v2_res["isError"], false);
        let v2_payload: Value =
            serde_json::from_str(v2_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(v2_payload["count"], 0);

        // Populated DB returns only pending messages and honors limit clamping.
        {
            let mut db = StateDb::open(&state_db).unwrap();
            db.outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(1_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Callback,
                exploration_run_id: None,
                curiosity_id: None,
                score: 55,
                reason: "cb".to_owned(),
                message: "Older pending".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();
            db.outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(2_000),
                status: OutboxStatus::Pending,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: 52,
                reason: "idle".to_owned(),
                message: "Newest pending".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();
            db.outbox_enqueue(&NewOutboxMessage {
                created_at_ms: Some(3_000),
                status: OutboxStatus::Dismissed,
                trigger_kind: OutboxTriggerKind::Checkin,
                exploration_run_id: None,
                curiosity_id: None,
                score: 52,
                reason: "dismissed".to_owned(),
                message: "Already dismissed".to_owned(),
                rhythm_profile: RhythmProfile::ChattyFriend,
            })
            .unwrap();
        }
        let one = dispatch_tool_call("outbox_pending", &json!({ "limit": 1 }), &ctx);
        assert_eq!(one["isError"], false);
        let one_p: Value = serde_json::from_str(one["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(one_p["count"], 1);
        assert_eq!(one_p["messages"][0]["message"], "Newest pending");

        let clamped = dispatch_tool_call("outbox_pending", &json!({ "limit": 9999 }), &ctx);
        assert_eq!(clamped["isError"], false);
        let clamped_p: Value =
            serde_json::from_str(clamped["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(clamped_p["count"], 2);
    }
}
