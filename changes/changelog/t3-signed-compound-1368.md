### Aggregate and reinsurance

- Compound signed amounts on a two-sided FFT window in Rust, Python
  and R. Size and audit the window and inspect both tails. Panjer
  recursion also handles nonpositive claims by reflection (#1368, PR #1462).
- **Breaking (Rust)**. `GridSize` and `GridCell` include `zero_index`.
  `CompoundReport` adds `lower_tail_mass`. Supply those fields in literals.
