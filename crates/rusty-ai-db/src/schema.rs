pub const SUPPORTED_SCHEMA_VERSION: i64 = 3;
pub const WRITE_FLOOR_KEY: &str = "write_floor";

pub const MIGRATION_V1_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS traces (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_ms     INTEGER NOT NULL,
    session_id        TEXT,
    source            TEXT NOT NULL,
    model             TEXT,
    endpoint          TEXT,
    request_json      TEXT,
    response_text     TEXT,
    tool_calls_json   TEXT,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    ttft_ms           INTEGER,
    total_ms          INTEGER,
    free_vram_mib     INTEGER,
    truncated         INTEGER NOT NULL DEFAULT 0,
    status            TEXT NOT NULL,
    error_text        TEXT
);

CREATE INDEX IF NOT EXISTS idx_traces_created_at_ms ON traces(created_at_ms);
CREATE INDEX IF NOT EXISTS idx_traces_session_id ON traces(session_id);

CREATE TABLE IF NOT EXISTS trace_tags (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id        INTEGER NOT NULL,
    tag             TEXT NOT NULL,
    edited_response TEXT,
    note            TEXT,
    created_at_ms   INTEGER NOT NULL,
    FOREIGN KEY (trace_id) REFERENCES traces(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_trace_tags_trace_id ON trace_tags(trace_id);

CREATE TABLE IF NOT EXISTS items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT NOT NULL,
    done_means    TEXT,
    status        TEXT NOT NULL CHECK (status IN ('planned', 'working', 'waiting', 'needs_you', 'done', 'canceled')),
    version       INTEGER NOT NULL DEFAULT 1,
    question_json TEXT,
    wait_note     TEXT,
    close_note    TEXT,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    closed_at_ms  INTEGER
);

CREATE INDEX IF NOT EXISTS idx_items_status ON items(status);

CREATE TABLE IF NOT EXISTS item_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id       INTEGER NOT NULL,
    kind          TEXT NOT NULL,
    actor         TEXT NOT NULL,
    body          TEXT,
    payload_json  TEXT,
    created_at_ms INTEGER NOT NULL,
    FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_item_events_item_id ON item_events(item_id);

CREATE TABLE IF NOT EXISTS item_links (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id       INTEGER NOT NULL,
    kind          TEXT NOT NULL,
    target_ref    TEXT NOT NULL,
    label         TEXT,
    active        INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    created_at_ms INTEGER NOT NULL,
    FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_item_links_item_id ON item_links(item_id);

CREATE TABLE IF NOT EXISTS proactive_runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    job_name         TEXT NOT NULL,
    scheduled_for_ms INTEGER NOT NULL,
    state            TEXT NOT NULL,
    precheck_exit    INTEGER,
    summary          TEXT,
    quiet            INTEGER NOT NULL DEFAULT 0,
    created_at_ms    INTEGER NOT NULL,
    finished_at_ms   INTEGER
);

CREATE INDEX IF NOT EXISTS idx_proactive_runs_job_sched ON proactive_runs(job_name, scheduled_for_ms);
"#;

pub const MIGRATION_V2_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS curiosity_items (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    topic               TEXT NOT NULL,
    question            TEXT NOT NULL,
    domain              TEXT NOT NULL CHECK (domain IN ('ai_tech', 'philosophy', 'culture', 'owner_notes', 'serendipity')),
    source_kind         TEXT NOT NULL CHECK (source_kind IN ('seed', 'conversation', 'followup', 'owner')),
    source_url          TEXT,
    priority            INTEGER NOT NULL DEFAULT 50 CHECK (priority >= 1 AND priority <= 100),
    status              TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'exploring', 'explored', 'parked', 'dropped')),
    attempts            INTEGER NOT NULL DEFAULT 0,
    last_explored_at_ms INTEGER,
    created_at_ms       INTEGER NOT NULL,
    updated_at_ms       INTEGER NOT NULL,
    notes               TEXT
);

CREATE INDEX IF NOT EXISTS idx_curiosity_items_status_prio
    ON curiosity_items(status, priority DESC, created_at_ms ASC);

CREATE TABLE IF NOT EXISTS exploration_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    curiosity_id      INTEGER REFERENCES curiosity_items(id) ON DELETE SET NULL,
    started_at_ms     INTEGER NOT NULL,
    finished_at_ms    INTEGER,
    status            TEXT NOT NULL CHECK (status IN ('running', 'completed', 'skipped', 'failed')),
    sources_json      TEXT NOT NULL DEFAULT '[]',
    journal_rel_path  TEXT,
    belief_updated    INTEGER NOT NULL DEFAULT 0 CHECK (belief_updated IN (0, 1)),
    followups_spawned INTEGER NOT NULL DEFAULT 0,
    novelty_score     INTEGER CHECK (novelty_score IS NULL OR (novelty_score >= 0 AND novelty_score <= 100)),
    teaser            TEXT,
    thought_summary   TEXT,
    error_text        TEXT
);

CREATE INDEX IF NOT EXISTS idx_exploration_runs_started_at
    ON exploration_runs(started_at_ms DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_exploration_runs_curiosity_id
    ON exploration_runs(curiosity_id);
"#;

pub const MIGRATION_V3_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS outbox_messages (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_ms      INTEGER NOT NULL,
    delivered_at_ms    INTEGER,
    read_at_ms         INTEGER,
    dismissed_at_ms    INTEGER,
    status             TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'delivered', 'read', 'dismissed', 'suppressed')),
    trigger_kind       TEXT NOT NULL CHECK (trigger_kind IN ('exploration', 'callback', 'checkin', 'belief_shift')),
    exploration_run_id INTEGER REFERENCES exploration_runs(id) ON DELETE SET NULL,
    curiosity_id       INTEGER REFERENCES curiosity_items(id) ON DELETE SET NULL,
    score              INTEGER NOT NULL CHECK (score >= 0 AND score <= 100),
    reason             TEXT NOT NULL,
    message            TEXT NOT NULL,
    rhythm_profile     TEXT NOT NULL CHECK (rhythm_profile IN ('chatty_friend', 'high_signal', 'quiet_researcher'))
);

CREATE INDEX IF NOT EXISTS idx_outbox_messages_status_created
    ON outbox_messages(status, created_at_ms DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_outbox_messages_exploration_run_id
    ON outbox_messages(exploration_run_id);
"#;
