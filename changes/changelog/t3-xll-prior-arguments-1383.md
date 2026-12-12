### Excel

- Direct Rust calls to `ylt_stats`, `ylt_oep` and `tower_apply` accept
  omitted trailing arguments, including the new occurrence column.
  Excel formulas keep their existing results (#1383, #1443).
