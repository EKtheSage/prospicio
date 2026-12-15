//! Foundation shared by every `prospicio-*` crate: the error type, reproducible
//! random-number streams, and calendar periods.
//!
//! See `docs/architecture.md` (Core abstractions) and `docs/design/rng.md`.

pub mod error;
pub mod observe;
pub mod period;
pub mod rng;

pub use error::{Error, Result};
pub use observe::RunObserver;
pub use period::{Grain, Lag, Month, Period};
pub use rng::StreamRng;

/// Version of this crate as compiled into the running program.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
