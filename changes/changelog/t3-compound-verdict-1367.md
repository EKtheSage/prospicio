### Aggregate and reinsurance

- Compound calculations and portfolio grid audits report the moment
  checks on the grids already built. Python, R, Excel and JavaScript show
  the verdict with the result. A failed check keeps the distribution
  available for inspection (#1367).
- **Breaking (Rust)**. Struct literals for `CompoundReport`, `GridCell` and
  `TowerGrids` need the new validation or compound report fields.
