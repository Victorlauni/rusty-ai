use crate::error::DbError;
use crate::schema::{
    MIGRATION_V1_SQL, MIGRATION_V2_SQL, MIGRATION_V3_SQL, MIGRATION_V4_SQL,
    SUPPORTED_SCHEMA_VERSION, TRACES_V4_COLUMNS, WRITE_FLOOR_KEY,
};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbInspectInfo {
    pub path: PathBuf,
    pub user_version: i64,
    pub write_floor: Option<i64>,
    pub supported_version: i64,
    pub writable: bool,
}

pub struct StateDb {
    conn: Connection,
    path: Option<PathBuf>,
    user_version: i64,
    write_floor: i64,
    read_only_due_to_floor: bool,
}

impl StateDb {
    /// Inspect an existing SQLite database without ever creating files or directories.
    pub fn inspect_read_only(path: &Path) -> Result<Option<DbInspectInfo>, DbError> {
        if !path.is_file() {
            return Ok(None);
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path, flags)?;
        conn.busy_timeout(std::time::Duration::from_millis(5000))?;
        let user_version = read_user_version(&conn)?;
        let write_floor = read_write_floor(&conn)?;
        let writable = write_floor.unwrap_or(0) <= SUPPORTED_SCHEMA_VERSION;
        Ok(Some(DbInspectInfo {
            path: path.to_path_buf(),
            user_version,
            write_floor,
            supported_version: SUPPORTED_SCHEMA_VERSION,
            writable,
        }))
    }

    /// Open an existing SQLite database strictly read-only without ever creating
    /// files or directories. Returns `Ok(None)` if `path` does not exist.
    pub fn open_read_only_if_exists(path: &Path) -> Result<Option<Self>, DbError> {
        if !path.is_file() {
            return Ok(None);
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path, flags)?;
        conn.busy_timeout(std::time::Duration::from_millis(5000))?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        let user_version = read_user_version(&conn)?;
        let write_floor = read_write_floor(&conn)?.unwrap_or(user_version);
        Ok(Some(Self {
            conn,
            path: Some(path.to_path_buf()),
            user_version,
            write_floor,
            read_only_due_to_floor: true,
        }))
    }

    pub fn open(path: &Path) -> Result<Self, DbError> {
        // Probe existing non-empty database read-only first so we never mutate
        // or rewrite a database whose write_floor exceeds our supported schema.
        if path.is_file() && fs::metadata(path).map(|m| m.len() > 0).unwrap_or(false) {
            let ro_flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            let ro_conn = Connection::open_with_flags(path, ro_flags)?;
            ro_conn.busy_timeout(std::time::Duration::from_millis(5000))?;
            ro_conn.execute_batch("PRAGMA foreign_keys = ON;")?;
            if let Some(floor) = read_write_floor(&ro_conn)? {
                if floor > SUPPORTED_SCHEMA_VERSION {
                    let user_version = read_user_version(&ro_conn)?;
                    return Ok(Self {
                        conn: ro_conn,
                        path: Some(path.to_path_buf()),
                        user_version,
                        write_floor: floor,
                        read_only_due_to_floor: true,
                    });
                }
            }
            drop(ro_conn);
        }

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let mut conn = Connection::open_with_flags(path, flags)?;
        configure_connection(&conn, true)?;

        let (user_version, write_floor, read_only_due_to_floor) = run_migrations(&mut conn)?;
        if read_only_due_to_floor {
            drop(conn);
            let ro_flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            let ro_conn = Connection::open_with_flags(path, ro_flags)?;
            ro_conn.busy_timeout(std::time::Duration::from_millis(5000))?;
            ro_conn.execute_batch("PRAGMA foreign_keys = ON;")?;
            return Ok(Self {
                conn: ro_conn,
                path: Some(path.to_path_buf()),
                user_version,
                write_floor,
                read_only_due_to_floor: true,
            });
        }

        harden_sqlite_permissions(path)?;
        Ok(Self {
            conn,
            path: Some(path.to_path_buf()),
            user_version,
            write_floor,
            read_only_due_to_floor: false,
        })
    }

    pub fn open_in_memory() -> Result<Self, DbError> {
        let mut conn = Connection::open_in_memory()?;
        configure_connection(&conn, false)?;
        let (user_version, write_floor, read_only_due_to_floor) = run_migrations(&mut conn)?;
        Ok(Self {
            conn,
            path: None,
            user_version,
            write_floor,
            read_only_due_to_floor,
        })
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub(crate) fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn user_version(&self) -> i64 {
        self.user_version
    }

    pub fn write_floor(&self) -> i64 {
        self.write_floor
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only_due_to_floor
    }

    pub fn ensure_writable(&self) -> Result<(), DbError> {
        if self.read_only_due_to_floor {
            return Err(DbError::SchemaWriteFloorTooNew {
                db_write_floor: self.write_floor,
                supported_version: SUPPORTED_SCHEMA_VERSION,
            });
        }
        Ok(())
    }

    pub(crate) fn harden_if_file_backed(&self) -> Result<(), DbError> {
        if let Some(path) = &self.path {
            harden_sqlite_permissions(path)?;
        }
        Ok(())
    }
}

fn configure_connection(conn: &Connection, enable_wal: bool) -> Result<(), DbError> {
    conn.busy_timeout(std::time::Duration::from_millis(5000))?;
    conn.execute_batch("PRAGMA foreign_keys = ON;")?;
    if enable_wal {
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
    }
    Ok(())
}

fn read_user_version(conn: &Connection) -> Result<i64, DbError> {
    let version: i64 = conn.query_row("PRAGMA user_version;", [], |row| row.get(0))?;
    Ok(version)
}

pub(crate) fn table_exists(conn: &Connection, name: &str) -> Result<bool, DbError> {
    let count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1;",
        params![name],
        |row| row.get(0),
    )?;
    Ok(count > 0)
}

pub(crate) fn column_exists(conn: &Connection, table: &str, column: &str) -> Result<bool, DbError> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table});"))?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        if name.eq_ignore_ascii_case(column) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn read_write_floor(conn: &Connection) -> Result<Option<i64>, DbError> {
    if !table_exists(conn, "schema_meta")? {
        return Ok(None);
    }
    let raw: Option<String> = conn
        .query_row(
            "SELECT value FROM schema_meta WHERE key = ?1;",
            params![WRITE_FLOOR_KEY],
            |row| row.get(0),
        )
        .optional()?;
    match raw {
        None => Ok(None),
        Some(v) => v.trim().parse::<i64>().map(Some).map_err(|e| {
            DbError::ValidationError(format!("invalid schema_meta.{WRITE_FLOOR_KEY} value '{v}': {e}"))
        }),
    }
}

fn run_migrations(conn: &mut Connection) -> Result<(i64, i64, bool), DbError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if let Some(floor) = read_write_floor(&tx)? {
        if floor > SUPPORTED_SCHEMA_VERSION {
            let user_version = read_user_version(&tx)?;
            tx.rollback()?;
            return Ok((user_version, floor, true));
        }
    }

    let mut version = read_user_version(&tx)?;
    if version < 1 {
        tx.execute_batch(MIGRATION_V1_SQL)?;
        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?1, '1')
             ON CONFLICT(key) DO NOTHING;",
            params![WRITE_FLOOR_KEY],
        )?;
        tx.pragma_update(None, "user_version", 1i64)?;
        version = 1;
    }

    if version < 2 {
        tx.execute_batch(MIGRATION_V2_SQL)?;
        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?1, '2')
             ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            params![WRITE_FLOOR_KEY],
        )?;
        tx.pragma_update(None, "user_version", 2i64)?;
        version = 2;
    }

    if version < 3 {
        tx.execute_batch(MIGRATION_V3_SQL)?;
        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?1, '3')
             ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            params![WRITE_FLOOR_KEY],
        )?;
        tx.pragma_update(None, "user_version", 3i64)?;
        version = 3;
    }

    if version < 4 {
        tx.execute_batch(MIGRATION_V4_SQL)?;
        for (col_name, col_type) in TRACES_V4_COLUMNS {
            if !column_exists(&tx, "traces", col_name)? {
                tx.execute_batch(&format!(
                    "ALTER TABLE traces ADD COLUMN {col_name} {col_type};"
                ))?;
            }
        }
        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            params![WRITE_FLOOR_KEY, SUPPORTED_SCHEMA_VERSION.to_string()],
        )?;
        tx.pragma_update(None, "user_version", SUPPORTED_SCHEMA_VERSION)?;
        version = SUPPORTED_SCHEMA_VERSION;
    }

    let floor = read_write_floor(&tx)?.unwrap_or(SUPPORTED_SCHEMA_VERSION);
    if floor > SUPPORTED_SCHEMA_VERSION {
        tx.rollback()?;
        return Ok((version, floor, true));
    }

    tx.commit()?;
    Ok((version, floor, false))
}

#[cfg(unix)]
pub fn harden_sqlite_permissions(db_path: &Path) -> Result<(), DbError> {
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
pub fn harden_sqlite_permissions(_db_path: &Path) -> Result<(), DbError> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn inspect_read_only_does_not_create_absent_db() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("data").join("state.db");
        assert!(StateDb::inspect_read_only(&db_path).unwrap().is_none());
        assert!(StateDb::open_read_only_if_exists(&db_path).unwrap().is_none());
        assert!(!db_path.exists());
        assert!(!temp.path().join("data").exists());
    }

    #[test]
    fn open_read_only_if_exists_reads_without_allowing_writes() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("state.db");
        {
            let mut rw = StateDb::open(&db_path).unwrap();
            rw.add_item(crate::items::AddItemRequest {
                title: "ro check item".to_owned(),
                done_means: None,
                status: crate::items::ItemStatus::Planned,
                actor: "test".to_owned(),
            })
            .unwrap();
        }
        let mut ro = StateDb::open_read_only_if_exists(&db_path)
            .unwrap()
            .expect("existing db should open read-only");
        assert!(ro.is_read_only());
        let listed = ro
            .list_items(crate::items::ListItemsFilter {
                include_all: true,
                status: None,
            })
            .unwrap();
        assert_eq!(listed.len(), 1);
        assert!(ro
            .add_item(crate::items::AddItemRequest {
                title: "blocked".to_owned(),
                done_means: None,
                status: crate::items::ItemStatus::Planned,
                actor: "test".to_owned(),
            })
            .is_err());
    }

    #[test]
    fn migration_v1_creates_tables_wal_and_meta() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("state.db");
        let db = StateDb::open(&db_path).unwrap();

        assert_eq!(db.user_version(), SUPPORTED_SCHEMA_VERSION);
        assert_eq!(db.write_floor(), SUPPORTED_SCHEMA_VERSION);
        assert!(!db.is_read_only());

        let journal_mode: String = db
            .conn()
            .query_row("PRAGMA journal_mode;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(journal_mode.to_ascii_lowercase(), "wal");

        let fk: i64 = db
            .conn()
            .query_row("PRAGMA foreign_keys;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fk, 1);

        let expected = [
            "schema_meta",
            "traces",
            "trace_tags",
            "items",
            "item_events",
            "item_links",
            "proactive_runs",
            "curiosity_items",
            "exploration_runs",
            "outbox_messages",
            "loop_runs",
            "loop_steps",
            "loop_artifacts",
        ];
        for table in expected {
            let count: i64 = db
                .conn()
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1;",
                    params![table],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(count, 1, "missing table {table}");
        }

        for (col_name, _) in TRACES_V4_COLUMNS {
            assert!(
                column_exists(db.conn(), "traces", col_name).unwrap(),
                "missing traces column {col_name}"
            );
        }

        for idx in [
            "idx_loop_runs_session",
            "idx_loop_runs_status",
            "idx_loop_steps_run",
            "idx_loop_artifacts_run",
        ] {
            let count: i64 = db
                .conn()
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = ?1;",
                    params![idx],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(count, 1, "missing index {idx}");
        }

        let info = StateDb::inspect_read_only(&db_path).unwrap().unwrap();
        assert_eq!(info.user_version, 4);
        assert_eq!(info.write_floor, Some(4));
        assert!(info.writable);
    }

    #[test]
    fn migration_v1_to_v3_preserves_existing_rows_and_bumps_write_floor() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("legacy-v1.db");
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(MIGRATION_V1_SQL).unwrap();
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES (?1, '1');",
                params![WRITE_FLOOR_KEY],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO items (title, done_means, status, version, created_at_ms, updated_at_ms)
                 VALUES ('Legacy item', 'kept intact', 'planned', 1, 100, 100);",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO traces (created_at_ms, source, status, truncated)
                 VALUES (100, 'proxy', 'ok', 0);",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO proactive_runs (job_name, scheduled_for_ms, state, quiet, created_at_ms)
                 VALUES ('brief', 100, 'completed', 0, 100);",
                [],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 1i64).unwrap();
        }

        let mut db = StateDb::open(&db_path).unwrap();
        assert_eq!(db.user_version(), 4);
        assert_eq!(db.write_floor(), 4);
        assert!(!db.is_read_only());

        let items = db
            .list_items(crate::items::ListItemsFilter {
                include_all: true,
                status: None,
            })
            .unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "Legacy item");

        let trace_count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM traces;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(trace_count, 1);

        let proactive_count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM proactive_runs;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(proactive_count, 1);

        let added = db
            .curiosity_add(crate::curiosity::AddCuriosityRequest {
                topic: "Post-migration check".to_owned(),
                question: "Does v2 work after upgrade?".to_owned(),
                domain: crate::curiosity::CuriosityDomain::AiTech,
                source_kind: crate::curiosity::CuriositySourceKind::Owner,
                source_url: None,
                priority: Some(70),
                notes: None,
            })
            .unwrap();
        assert!(!added.deduplicated);
        assert_eq!(db.curiosity_count_by_status(crate::curiosity::CuriosityStatus::Queued).unwrap(), 1);
    }

    #[test]
    fn migration_v2_to_v3_preserves_existing_data_and_bumps_write_floor() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("legacy-v2.db");
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(MIGRATION_V1_SQL).unwrap();
            conn.execute_batch(MIGRATION_V2_SQL).unwrap();
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES (?1, '2');",
                params![WRITE_FLOOR_KEY],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO items (title, done_means, status, version, created_at_ms, updated_at_ms)
                 VALUES ('V2 item', 'preserved', 'planned', 1, 200, 200);",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO traces (created_at_ms, source, status, truncated)
                 VALUES (250, 'proxy', 'ok', 0);",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO proactive_runs (job_name, scheduled_for_ms, state, quiet, created_at_ms)
                 VALUES ('reflect', 200, 'completed', 0, 200);",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO curiosity_items (topic, question, domain, source_kind, priority, status, attempts, created_at_ms, updated_at_ms)
                 VALUES ('V2 curiosity', 'Still here?', 'ai_tech', 'owner', 75, 'explored', 1, 200, 220);",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO exploration_runs (curiosity_id, started_at_ms, finished_at_ms, status, sources_json, belief_updated, followups_spawned, novelty_score, teaser, thought_summary)
                 VALUES (1, 210, 220, 'completed', '[]', 1, 0, 82, 'Fun find!', 'Summary');",
                [],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 2i64).unwrap();
        }

        let mut db = StateDb::open(&db_path).unwrap();
        assert_eq!(db.user_version(), 4);
        assert_eq!(db.write_floor(), 4);
        assert!(!db.is_read_only());

        let items = db
            .list_items(crate::items::ListItemsFilter {
                include_all: true,
                status: None,
            })
            .unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "V2 item");
        assert_eq!(db.traces_last_activity_at_ms().unwrap(), Some(250));
        assert_eq!(db.exploration_count().unwrap(), 1);
        assert_eq!(db.curiosity_get(1).unwrap().topic, "V2 curiosity");

        let unpinged = db.exploration_recent_unpinged(5).unwrap();
        assert_eq!(unpinged.len(), 1);
        let msg = db
            .outbox_enqueue(&crate::outbox::NewOutboxMessage {
                created_at_ms: Some(300),
                status: crate::outbox::OutboxStatus::Pending,
                trigger_kind: crate::outbox::OutboxTriggerKind::BeliefShift,
                exploration_run_id: Some(unpinged[0].id),
                curiosity_id: unpinged[0].curiosity_id,
                score: 94,
                reason: "belief shift after v3 upgrade".to_owned(),
                message: "Hey Victor, quick thought on V2 curiosity!".to_owned(),
                rhythm_profile: crate::outbox::RhythmProfile::ChattyFriend,
            })
            .unwrap();
        assert_eq!(msg.status, crate::outbox::OutboxStatus::Pending);
        assert_eq!(db.outbox_pending_count().unwrap(), 1);
        assert!(db.exploration_recent_unpinged(5).unwrap().is_empty());
    }

    #[test]
    fn migration_v3_to_v4_preserves_existing_data_and_adds_loop_tables() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("legacy-v3.db");
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(MIGRATION_V1_SQL).unwrap();
            conn.execute_batch(MIGRATION_V2_SQL).unwrap();
            conn.execute_batch(MIGRATION_V3_SQL).unwrap();
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES (?1, '3');",
                params![WRITE_FLOOR_KEY],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO traces (created_at_ms, source, status, truncated, response_text)
                 VALUES (300, 'proxy', 'ok', 0, 'legacy v3 response');",
                [],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 3i64).unwrap();
        }

        let mut db = StateDb::open(&db_path).unwrap();
        assert_eq!(db.user_version(), 4);
        assert_eq!(db.write_floor(), 4);
        assert!(!db.is_read_only());

        let existing = db.get_trace(1).unwrap().trace;
        assert_eq!(existing.response_text.as_deref(), Some("legacy v3 response"));
        assert_eq!(existing.loop_run_id, None);
        assert_eq!(existing.step_index, None);
        assert_eq!(existing.cached_tokens, None);
        assert_eq!(existing.prompt_ms, None);
        assert_eq!(existing.predicted_ms, None);

        for (col_name, _) in TRACES_V4_COLUMNS {
            assert!(column_exists(db.conn(), "traces", col_name).unwrap());
        }

        let run = db
            .create_loop_run(crate::loops::CreateLoopRunRequest {
                run_id: "v4-run-1".to_owned(),
                session_id: Some("sess-v4".to_owned()),
                mode: crate::loops::LoopMode::Chat,
                status: None,
                max_steps: 2,
                active_step_token_cap: 16_384,
                static_prefix_sha256: "f".repeat(64),
                working_memory_json: "{}".to_owned(),
                created_at_ms: Some(400),
            })
            .unwrap();
        assert_eq!(run.version, 1);
    }

    #[test]
    fn write_floor_newer_opens_read_only_and_blocks_writes() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("state.db");
        {
            let mut db = StateDb::open(&db_path).unwrap();
            db.add_item(crate::items::AddItemRequest {
                title: "existing item".to_owned(),
                done_means: None,
                status: crate::items::ItemStatus::Planned,
                actor: "test".to_owned(),
            })
            .unwrap();
            db.conn()
                .execute(
                    "UPDATE schema_meta SET value = '99' WHERE key = ?1;",
                    params![WRITE_FLOOR_KEY],
                )
                .unwrap();
        }

        let info = StateDb::inspect_read_only(&db_path).unwrap().unwrap();
        assert_eq!(info.write_floor, Some(99));
        assert!(!info.writable);

        let mut ro_db = StateDb::open(&db_path).unwrap();
        assert!(ro_db.is_read_only());
        assert_eq!(ro_db.write_floor(), 99);

        // Reads still succeed.
        let items = ro_db
            .list_items(crate::items::ListItemsFilter {
                include_all: true,
                status: None,
            })
            .unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "existing item");

        // Writes cleanly return SchemaWriteFloorTooNew.
        let err = ro_db
            .add_item(crate::items::AddItemRequest {
                title: "should fail".to_owned(),
                done_means: None,
                status: crate::items::ItemStatus::Planned,
                actor: "test".to_owned(),
            })
            .unwrap_err();
        assert!(matches!(
            err,
            DbError::SchemaWriteFloorTooNew {
                db_write_floor: 99,
                supported_version: SUPPORTED_SCHEMA_VERSION
            }
        ));
    }
}
