### Breaking changes

- Every loss of a Hawkes event set changes at a fixed random number seed
  (Rust `Hawkes::event_set`, Python `Hawkes.event_set`, R
  `hawkes_event_set()`): the losses are drawn from a sub-stream of the
  year's stream of their own, so a change of the process's parameters
  leaves the losses two runs share as they were. The times and counts,
  and `annual_counts`, do not change. The draw order is recorded as the
  sampler id `hawkes_event_set = substreams/2026-12`, and every seeded
  result now lists it in `Provenance::samplers`, so
  `replays_same_draws` no longer matches a record saved by an earlier
  build, for any model. The stream scheme stays
  `chacha20/sim-index/v1` (#1324).

### Aggregate and reinsurance

- A Hawkes event set records the build's samplers in its provenance
  (it recorded none) (#1324).
