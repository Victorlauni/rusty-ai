use rusty_ai_db::{DbError, InsertTraceRequest, StateDb};
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};
use tokio::sync::mpsc;

pub const DEFAULT_TRACE_CHANNEL_CAPACITY: usize = 512;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceWriterStats {
    pub written: u64,
    pub failed: u64,
}

#[derive(Clone)]
pub struct TraceWriter {
    tx: mpsc::Sender<InsertTraceRequest>,
}

impl TraceWriter {
    pub fn try_send(&self, trace: InsertTraceRequest) -> bool {
        self.tx.try_send(trace).is_ok()
    }
}

pub struct TraceWriterHandle {
    tx: Option<mpsc::Sender<InsertTraceRequest>>,
    join: Option<JoinHandle<TraceWriterStats>>,
}

impl TraceWriterHandle {
    pub fn start(db_path: &Path, capacity: usize) -> Result<(TraceWriter, Self), DbError> {
        // Open eagerly on startup so DB/write_floor status is validated immediately.
        let mut db = StateDb::open(db_path)?;
        let cap = capacity.max(1);
        let (tx, mut rx) = mpsc::channel::<InsertTraceRequest>(cap);
        let path_owned: PathBuf = db_path.to_path_buf();

        let join = thread::Builder::new()
            .name("rusty-ai-trace-writer".to_owned())
            .spawn(move || {
                let mut stats = TraceWriterStats::default();
                if db.is_read_only() {
                    eprintln!(
                        "WARNING: trace DB {} opened read-only (write_floor={}); trace capture disabled",
                        path_owned.display(),
                        db.write_floor()
                    );
                }
                while let Some(req) = rx.blocking_recv() {
                    if db.is_read_only() {
                        stats.failed += 1;
                        continue;
                    }
                    match db.insert_trace(req) {
                        Ok(_) => {
                            stats.written += 1;
                        }
                        Err(err) => {
                            stats.failed += 1;
                            eprintln!("WARNING: failed to persist trace row: {err}");
                        }
                    }
                }
                stats
            })
            .map_err(DbError::Io)?;

        Ok((
            TraceWriter { tx: tx.clone() },
            Self {
                tx: Some(tx),
                join: Some(join),
            },
        ))
    }

    pub fn shutdown_and_drain(mut self) -> TraceWriterStats {
        drop(self.tx.take());
        if let Some(join) = self.join.take() {
            join.join().unwrap_or_default()
        } else {
            TraceWriterStats::default()
        }
    }
}

impl Drop for TraceWriterHandle {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}
