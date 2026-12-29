//! The bounded blocking pool (E2): `EMBED_INFERENCE_CONCURRENCY` permits and
//! `EMBED_INFERENCE_THREADS` threads.
//!
//! **THE WAIT IS BOUNDED, FOR EVERY CALLER.** A job that states a deadline
//! waits for a permit under its caller's `grpc-timeout`, and a job whose
//! deadline passes first never runs: the caller gets DEADLINE_EXCEEDED
//! (`service.rs`). A job that states NO deadline waits for nothing: it takes a
//! permit only if one is free this instant, and otherwise is refused at once
//! with the same DEADLINE_EXCEEDED, as if its deadline were now. So no caller
//! ever queues without a time limit, and the waiters are only ever callers
//! that stated one. This is the plan's "no unbounded queue" (yaadgaar #1392,
//! decided under ADR-1804). It adds no chart knob and no constant, and it
//! agrees with ADR-1019: a hop without a caller deadline falls back to its own
//! ceiling, and the ceiling here is no wait. The planned caller, `recall`,
//! sends a deadline on every call (F8), so it never meets the refusal.
//!
//! **INFERENCE NEVER RUNS ON A TOKIO WORKER.** A job runs on a blocking thread,
//! inside a rayon pool of `EMBED_INFERENCE_THREADS` threads: candle's matrix
//! products split across whichever rayon pool calls them, so that pool is the
//! thread bound. The tokio workers stay free to answer every other call while
//! an embedding runs.
//!
//! **THE PERMIT TRAVELS WITH THE JOB.** It moves into the blocking closure, so
//! a caller that gives up mid-inference does not free a permit while its job
//! still holds the threads: the bound counts running work, not waiting callers.

use std::sync::Arc;

use tokio::sync::{Semaphore, TryAcquireError};
use tokio::time::Instant;

/// Why a job did not run, or did not finish.
#[derive(Debug, thiserror::Error)]
pub enum PoolError {
    #[error("the inference pool could not be built: {0}")]
    Build(String),
    #[error("no inference permit came free before the caller's deadline")]
    DeadlineExceeded,
    #[error("the inference job failed: {0}")]
    Failed(String),
}

/// The permits and the threads.
#[derive(Debug)]
pub struct Pool {
    permits: Arc<Semaphore>,
    threads: Arc<rayon::ThreadPool>,
}

impl Pool {
    pub fn new(threads: usize, concurrency: usize) -> Result<Self, PoolError> {
        let threads = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PoolError::Build(e.to_string()))?;
        Ok(Self {
            permits: Arc::new(Semaphore::new(concurrency)),
            threads: Arc::new(threads),
        })
    }

    /// Run `job` on the pool once a permit is free, or refuse it when
    /// `deadline` passes first. `None` does not wait: with no permit free at
    /// once, it is refused with `DeadlineExceeded` (#1392).
    pub async fn run<T, F>(&self, deadline: Option<Instant>, job: F) -> Result<T, PoolError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let permits = self.permits.clone();
        let permit = match deadline {
            None => permits.try_acquire_owned().map_err(|e| match e {
                TryAcquireError::NoPermits => PoolError::DeadlineExceeded,
                TryAcquireError::Closed => PoolError::Failed(e.to_string()),
            })?,
            Some(deadline) => tokio::time::timeout_at(deadline, permits.acquire_owned())
                .await
                .map_err(|_| PoolError::DeadlineExceeded)?
                .map_err(|e| PoolError::Failed(e.to_string()))?,
        };
        let threads = self.threads.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            threads.install(job)
        })
        .await
        .map_err(|e| PoolError::Failed(e.to_string()))
    }
}

/// The `grpc-timeout` a caller stated, if any: at most eight ASCII digits and
/// one unit (`H`, `M`, `S`, `m`, `u`, `n`), as the gRPC HTTP/2 protocol spells
/// it. An unreadable value is no deadline, as tonic's own server reads it.
pub fn grpc_timeout(metadata: &tonic::metadata::MetadataMap) -> Option<std::time::Duration> {
    parse_timeout(metadata.get("grpc-timeout")?.to_str().ok()?)
}

fn parse_timeout(value: &str) -> Option<std::time::Duration> {
    use std::time::Duration;
    if !value.is_ascii() {
        return None;
    }
    let (digits, unit) = value.split_at(value.len().checked_sub(1)?);
    if digits.is_empty() || digits.len() > 8 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u64 = digits.parse().ok()?;
    Some(match unit {
        "H" => Duration::from_secs(n * 3600),
        "M" => Duration::from_secs(n * 60),
        "S" => Duration::from_secs(n),
        "m" => Duration::from_millis(n),
        "u" => Duration::from_micros(n),
        "n" => Duration::from_nanos(n),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::parse_timeout;
    use std::time::Duration;

    #[test]
    fn every_unit_is_read() {
        for (value, expected) in [
            ("2H", Duration::from_secs(7200)),
            ("3M", Duration::from_secs(180)),
            ("1S", Duration::from_secs(1)),
            ("1000m", Duration::from_secs(1)),
            ("5u", Duration::from_micros(5)),
            ("7n", Duration::from_nanos(7)),
        ] {
            assert_eq!(parse_timeout(value), Some(expected), "{value}");
        }
    }

    #[test]
    fn an_unreadable_value_is_no_deadline() {
        for value in ["", "S", "1", "1x", "123456789S", "-1S", "1.5S", "é"] {
            assert_eq!(parse_timeout(value), None, "{value:?}");
        }
    }
}
