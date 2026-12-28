//! Versioned, sequenced SSE event bus with a bounded replay ring and subscriber tracking.

use crate::catalog::RING_CAPACITY;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::broadcast;

pub const ENVELOPE_VERSION: u32 = 1;
pub const BROADCAST_CAPACITY: usize = 256;

#[derive(Debug)]
pub struct StoredEvent {
    pub seq: u64,
    pub ts_ms: u64,
    pub event_type: &'static str,
    pub call_id: Option<String>,
    pub payload: Value,
}

impl StoredEvent {
    pub fn envelope_json(&self) -> Value {
        json!({
            "v": ENVELOPE_VERSION,
            "seq": self.seq,
            "ts_ms": self.ts_ms,
            "type": self.event_type,
            "call_id": self.call_id,
            "payload": self.payload
        })
    }

    pub fn envelope_string(&self) -> String {
        serde_json::to_string(&self.envelope_json()).expect("event envelope serializes")
    }

    /// Stored SSE frame: includes `id: <seq>`.
    pub fn sse_frame(&self) -> String {
        format!(
            "event: {}\ndata: {}\nid: {}\n\n",
            self.event_type,
            self.envelope_string(),
            self.seq
        )
    }
}

pub fn snapshot_frame(envelope: &Value) -> String {
    format!(
        "event: avatar_snapshot\ndata: {}\n\n",
        serde_json::to_string(envelope).expect("snapshot envelope serializes")
    )
}

pub fn ping_envelope(ts_ms: u64) -> Value {
    json!({
        "v": ENVELOPE_VERSION,
        "seq": Value::Null,
        "ts_ms": ts_ms,
        "type": "avatar_ping",
        "call_id": Value::Null,
        "payload": {}
    })
}

pub fn ping_frame(ts_ms: u64) -> String {
    format!(
        "event: avatar_ping\ndata: {}\n\n",
        serde_json::to_string(&ping_envelope(ts_ms)).expect("ping envelope serializes")
    )
}

#[derive(Debug, Clone)]
pub struct ReplayPlan {
    pub replay: Vec<Arc<StoredEvent>>,
    pub head_seq: u64,
    pub gap: bool,
}

struct BusInner {
    seq: u64,
    ring: VecDeque<Arc<StoredEvent>>,
}

pub struct AvatarBus {
    tx: broadcast::Sender<Arc<StoredEvent>>,
    inner: Mutex<BusInner>,
    subscribers: AtomicUsize,
}

impl std::fmt::Debug for AvatarBus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AvatarBus")
            .field("head_seq", &self.head_seq())
            .field("subscribers", &self.subscriber_count())
            .finish()
    }
}

impl Default for AvatarBus {
    fn default() -> Self {
        Self::new()
    }
}

impl AvatarBus {
    pub fn new() -> Self {
        let (tx, _rx) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            tx,
            inner: Mutex::new(BusInner {
                seq: 0,
                ring: VecDeque::with_capacity(RING_CAPACITY),
            }),
            subscribers: AtomicUsize::new(0),
        }
    }

    /// Store a bus event: increments `seq`, pushes into the 64-event ring (evicting the oldest),
    /// and broadcasts to live SSE subscribers. Only `avatar_command` / `avatar_error` events are
    /// stored; snapshots and pings never call this.
    pub fn emit(
        &self,
        event_type: &'static str,
        call_id: Option<String>,
        payload: Value,
        ts_ms: u64,
    ) -> Arc<StoredEvent> {
        let event = {
            let mut inner = self.inner.lock().expect("bus mutex poisoned");
            inner.seq += 1;
            let event = Arc::new(StoredEvent {
                seq: inner.seq,
                ts_ms,
                event_type,
                call_id,
                payload,
            });
            inner.ring.push_back(Arc::clone(&event));
            while inner.ring.len() > RING_CAPACITY {
                inner.ring.pop_front();
            }
            event
        };
        // No subscribers is fine; send returns Err when the receiver set is empty.
        let _ = self.tx.send(Arc::clone(&event));
        event
    }

    pub fn head_seq(&self) -> u64 {
        self.inner.lock().expect("bus mutex poisoned").seq
    }

    pub fn ring_len(&self) -> usize {
        self.inner.lock().expect("bus mutex poisoned").ring.len()
    }

    pub fn subscribe(&self) -> broadcast::Receiver<Arc<StoredEvent>> {
        self.tx.subscribe()
    }

    pub fn register_subscriber(self: &Arc<Self>) -> SubscriberGuard {
        self.subscribers.fetch_add(1, Ordering::SeqCst);
        SubscriberGuard {
            bus: Arc::clone(self),
        }
    }

    pub fn subscriber_count(&self) -> usize {
        self.subscribers.load(Ordering::SeqCst)
    }

    /// Compute replay frames for a (validated) `Last-Event-ID`.
    /// `last_event_id == None` means a fresh connection: no replay, gap=false.
    pub fn replay_plan(&self, last_event_id: Option<u64>) -> ReplayPlan {
        let inner = self.inner.lock().expect("bus mutex poisoned");
        let head = inner.seq;
        let Some(n) = last_event_id else {
            return ReplayPlan {
                replay: Vec::new(),
                head_seq: head,
                gap: false,
            };
        };
        if n > head {
            // Server restarted with a fresh bus (or client is ahead): only a gap snapshot.
            return ReplayPlan {
                replay: Vec::new(),
                head_seq: head,
                gap: true,
            };
        }
        let replay: Vec<Arc<StoredEvent>> =
            inner.ring.iter().filter(|e| e.seq > n).cloned().collect();
        let gap = inner
            .ring
            .front()
            .map(|oldest| n < oldest.seq.saturating_sub(1))
            .unwrap_or(false);
        ReplayPlan {
            replay,
            head_seq: head,
            gap,
        }
    }
}

pub struct SubscriberGuard {
    bus: Arc<AvatarBus>,
}

impl Drop for SubscriberGuard {
    fn drop(&mut self) {
        self.bus.subscribers.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_evicts_oldest_and_replay_reports_gap() {
        let bus = AvatarBus::new();
        for i in 1..=70 {
            bus.emit(
                "avatar_command",
                Some(format!("c{i}")),
                json!({"n": i}),
                1000 + i,
            );
        }
        assert_eq!(bus.head_seq(), 70);
        assert_eq!(bus.ring_len(), RING_CAPACITY);

        let fresh = bus.replay_plan(None);
        assert_eq!(fresh.head_seq, 70);
        assert!(!fresh.gap);
        assert!(fresh.replay.is_empty());

        let recent = bus.replay_plan(Some(68));
        assert!(!recent.gap);
        assert_eq!(
            recent.replay.iter().map(|e| e.seq).collect::<Vec<_>>(),
            vec![69, 70]
        );

        let stale = bus.replay_plan(Some(2));
        assert!(stale.gap);
        assert_eq!(stale.replay.len(), RING_CAPACITY);
        assert_eq!(stale.replay[0].seq, 7);
        assert_eq!(stale.replay.last().unwrap().seq, 70);

        let ahead = bus.replay_plan(Some(999));
        assert!(ahead.gap);
        assert!(ahead.replay.is_empty());
        assert_eq!(ahead.head_seq, 70);
    }

    #[test]
    fn pings_and_snapshots_do_not_advance_seq_or_evict_ring() {
        let bus = AvatarBus::new();
        let ev = bus.emit(
            "avatar_command",
            Some("c1".into()),
            json!({"kind": "motion.idle"}),
            10,
        );
        assert_eq!(ev.seq, 1);
        let ping = ping_envelope(20);
        assert!(ping["seq"].is_null());
        let frame = ping_frame(20);
        assert!(!frame.contains("\nid:"));
        assert_eq!(bus.head_seq(), 1);
        assert_eq!(bus.ring_len(), 1);
        let head_before = bus
            .replay_plan(Some(0))
            .replay
            .iter()
            .map(|e| e.seq)
            .collect::<Vec<_>>();
        assert_eq!(head_before, vec![1]);
    }
}
