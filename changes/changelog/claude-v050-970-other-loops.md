### Breaking changes

- Aggregate: `Hawkes::event_set` asks `Sync` of its severity, as
  `simulate_events` does, since its years now run in parallel; every
  distribution of `prospicio-prob` is `Sync`, and an R function as the
  severity still runs the years in order (#1218).

### Aggregate and reinsurance

- `simulate_events`, `simulate_events_weighted`, `EventLossTable::simulate`,
  `Hawkes::annual_counts` and `Hawkes::event_set` simulate their years in
  parallel blocks, each block into one buffer instead of a vector per year,
  and `prospicio-pricing`'s `frontier_events`, `frontier_annual` and
  `frontier_grid` evaluate their structures in parallel; every result is
  the same bits as before and on any number of threads (#970, #1218).
