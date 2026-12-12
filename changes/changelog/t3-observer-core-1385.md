### Breaking changes

- Rust adds `Error::Cancelled` for cooperative cancellation. Exhaustive
  matches on `prospicio_core::Error` need a new arm (#1385, #1412).
