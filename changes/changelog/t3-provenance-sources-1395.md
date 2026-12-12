### Probability

- Inspect the input streams of merged events, multi-year terms, blends
  and joins, including after saving. The records include resampled years
  and the draws used to reorder groups or components. Independent joins
  check each input and any additional simulation stream. Rust can
  derive a stable random number seed for each component with
  `Provenance::derive_seed` (#1395, #1433).
