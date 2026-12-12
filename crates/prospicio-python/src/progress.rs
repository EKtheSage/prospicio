//! Deliver pending Python exceptions at block boundaries. Only the thread
//! that entered the binding reattaches to Python. The workers never do.

use std::cell::RefCell;

use prospicio_core::RunObserver;
use pyo3::prelude::*;

struct Signals(RefCell<Option<PyErr>>);

impl RunObserver for Signals {
    fn progress(&self, _: usize, _: usize) {
        if let Err(error) = Python::attach(|py| py.check_signals()) {
            self.0.replace(Some(error));
        }
    }

    fn cancelled(&self) -> bool {
        self.0.borrow().is_some()
    }
}

/// Called inside `Python::detach`. Preserve the original exception, including
/// KeyboardInterrupt, instead of translating cancellation to ValueError.
pub(crate) fn check<T, E>(
    work: impl FnOnce(&dyn RunObserver) -> Result<T, E>,
    map_error: impl FnOnce(E) -> PyErr,
) -> PyResult<T> {
    let signals = Signals(RefCell::new(None));
    let result = work(&signals);
    match signals.0.into_inner() {
        Some(error) => Err(error),
        None => result.map_err(map_error),
    }
}
