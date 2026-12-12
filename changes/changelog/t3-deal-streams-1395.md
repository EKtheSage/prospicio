### Aggregate and reinsurance

- Book amounts and calendar years now report the simulation streams of
  their tower results, including after saving a deal or book. Rust's
  `DealRun::from_outwards` retains the buyer's inputs just as
  `DealRun::from_tower` does for a written layer (#1395, #1434).
