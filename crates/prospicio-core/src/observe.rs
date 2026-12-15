//! Cooperative cancellation and progress on the thread that started a run.

use std::ops::Range;

use crate::{Error, Result};

/// Receives progress from an observed computation.
///
/// The caller's thread reports zero before the first block and the running
/// count after each successful block, including the last. Methods document
/// the units and maximum block size. A block may use worker threads, but
/// the observer is never called on one, so it can consult a host runtime
/// or update thread-local state. An atomic flag can signal cancellation
/// from another thread.
///
/// A cancellation request at a boundary, including in the final callback,
/// returns [`Error::Cancelled`] instead of a partial result.
pub trait RunObserver {
    /// `done` of `total` work units have finished.
    fn progress(&self, done: usize, total: usize);

    /// Whether the caller wants the computation to stop.
    fn cancelled(&self) -> bool {
        false
    }
}

/// Process consecutive ranges of absolute work indices, reporting progress
/// only between blocks. Use the absolute index to choose the random stream.
/// Without an observer, work runs as a single range, preserving the ordinary
/// parallel schedule. An empty job reports `(0, 0)` once and does no work.
pub fn run_blocks(
    total: usize,
    block_size: usize,
    observer: Option<&dyn RunObserver>,
    mut work: impl FnMut(Range<usize>) -> Result<()>,
) -> Result<()> {
    if block_size == 0 {
        return Err(Error::Data(
            "a progress block must have positive size".into(),
        ));
    }
    let Some(observer) = observer else {
        return if total == 0 { Ok(()) } else { work(0..total) };
    };
    let mut done = 0;
    loop {
        observer.progress(done, total);
        if observer.cancelled() {
            return Err(Error::Cancelled);
        }
        if done == total {
            return Ok(());
        }
        let end = done.saturating_add(block_size).min(total);
        work(done..end)?;
        done = end;
    }
}

#[cfg(test)]
mod tests;
