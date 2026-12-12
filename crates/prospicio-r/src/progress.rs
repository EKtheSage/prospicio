//! Optional R progress callback. A false result cancels, while errors from
//! the callback are returned unchanged. R is only entered on the caller.

use std::cell::{Cell, RefCell};

use extendr_api::Result;
use extendr_api::prelude::*;
use prospicio_core::RunObserver;

struct Progress {
    callback: Function,
    stop: Cell<bool>,
    failure: RefCell<Option<Error>>,
}

impl RunObserver for Progress {
    fn progress(&self, done: usize, total: usize) {
        let result = self.callback.call(pairlist!(done as f64, total as f64));
        match result.and_then(|value| {
            if value.is_null() {
                Ok(true)
            } else {
                bool::try_from(value).map_err(|_| {
                    Error::Other("prospicio.progress must return TRUE, FALSE or NULL".into())
                })
            }
        }) {
            Ok(keep_going) => self.stop.set(!keep_going),
            Err(error) => {
                self.failure.replace(Some(error));
                self.stop.set(true);
            }
        }
    }

    fn cancelled(&self) -> bool {
        self.stop.get()
    }
}

pub(crate) fn with_progress<T>(
    run: impl FnOnce(Option<&dyn RunObserver>) -> Result<T>,
) -> Result<T> {
    let callback = extendr_api::eval_string("base::getOption('prospicio.progress')")?;
    if callback.is_null() {
        return run(None);
    }
    let observer = Progress {
        callback: Function::try_from(callback)
            .map_err(|_| Error::Other("prospicio.progress must be a function".into()))?,
        stop: Cell::new(false),
        failure: RefCell::new(None),
    };
    let result = run(Some(&observer));
    match observer.failure.into_inner() {
        Some(error) => Err(error),
        None => result,
    }
}
