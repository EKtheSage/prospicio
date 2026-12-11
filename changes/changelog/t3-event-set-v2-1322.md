### Aggregate and reinsurance

- The event set document (`EventSet::to_json`, `risk_rs.event_set`) is at
  format version 2: it records the stream scheme and the crate versions
  that drew the years (`stream_scheme`, `versions`, as a predictive
  distribution's provenance writes them), and writes the random number
  seed as a string of its decimal digits, so a seed above 2^53 stays exact
  in a JavaScript `JSON.parse`. `EventSet::stream_scheme` and
  `EventSet::versions` return them: set by `simulate_events`,
  `simulate_events_weighted` and a risk profile's simulation, and by the
  new `EventSet::drawn_by_this_build` for years a simulation in this build
  draws by hand; `None` for years from elsewhere and for a version 1
  document, which still reads. A build older than this one
  refuses a version 2 document (#1322).

### Distributions and probability

- One rule for the random number seed in saved documents, written down in
  `docs/architecture.md`: writers write a string of its decimal digits,
  readers take that string (no sign, no leading zeros) or a JSON number
  that fits a `u64`. The provenance
  reader (`Provenance::from_json` and the predictive distribution
  document) now takes a JSON number too (#1322).
