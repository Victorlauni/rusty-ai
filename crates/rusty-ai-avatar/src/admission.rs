//! Injectable clock, rate limiting, cooldown and active-speech admission primitives.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

/// Deterministic clock for tests.
#[derive(Debug)]
pub struct FakeClock {
    now: AtomicU64,
}

impl FakeClock {
    pub fn new(now_ms: u64) -> Self {
        Self {
            now: AtomicU64::new(now_ms),
        }
    }

    pub fn advance(&self, ms: u64) {
        self.now.fetch_add(ms, Ordering::SeqCst);
    }

    pub fn set(&self, ms: u64) {
        self.now.store(ms, Ordering::SeqCst);
    }

    pub fn now(&self) -> u64 {
        self.now.load(Ordering::SeqCst)
    }
}

impl Clock for FakeClock {
    fn now_ms(&self) -> u64 {
        self.now.load(Ordering::SeqCst)
    }
}

/// Sliding token bucket: `rate_per_sec` tokens per second, burst capacity `capacity`.
#[derive(Debug, Clone)]
pub struct TokenBucket {
    tokens: f64,
    last_refill_ms: u64,
}

impl TokenBucket {
    pub fn new(now_ms: u64, capacity: f64) -> Self {
        Self {
            tokens: capacity,
            last_refill_ms: now_ms,
        }
    }

    /// Returns `Ok(())` when a token was consumed, or `Err(retry_after_ms)`.
    pub fn try_consume(
        &mut self,
        now_ms: u64,
        rate_per_sec: f64,
        capacity: f64,
    ) -> Result<(), u64> {
        let elapsed = now_ms.saturating_sub(self.last_refill_ms);
        if elapsed > 0 {
            self.tokens = (self.tokens + elapsed as f64 * rate_per_sec / 1000.0).min(capacity);
            self.last_refill_ms = now_ms;
        }
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            Ok(())
        } else {
            let missing = 1.0 - self.tokens;
            let retry = (missing * 1000.0 / rate_per_sec - 1e-9).ceil().max(1.0) as u64;
            Err(retry)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_bucket_allows_burst_then_refills() {
        let mut bucket = TokenBucket::new(1_000, 20.0);
        for _ in 0..20 {
            assert!(bucket.try_consume(1_000, 20.0, 20.0).is_ok());
        }
        let retry = bucket.try_consume(1_000, 20.0, 20.0).unwrap_err();
        assert_eq!(retry, 50);
        assert!(bucket.try_consume(1_050, 20.0, 20.0).is_ok());
    }

    #[test]
    fn fake_clock_advances() {
        let c = FakeClock::new(500);
        assert_eq!(c.now_ms(), 500);
        c.advance(250);
        assert_eq!(c.now_ms(), 750);
    }
}
