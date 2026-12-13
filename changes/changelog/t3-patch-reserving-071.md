### Reserving

- An overflowing gamma shape now returns a simulation error from the
  ODP bootstrap at every horizon (#1439).
- An intake report for a triangle (#1386, #1409, #1450): `Triangle::validate` lists
  every finding with its severity, kind, segment, column, origin and age
  (negative increments, interior missing cells, empty origins, paid above
  incurred, cells valued after the latest diagonal), and
  `Triangle::from_long_report` builds the triangle `from_long` builds and
  also reports the duplicate rows it summed. Python
  `Triangle.validate`, `Triangle.from_long_report` and
  `Triangle.from_frame_report`; R `validate_triangle()` and
  `triangle_report()`.
- The outcome of a new diagonal: `CompletedTriangle::diagonal_outcome`
  compares the opening fit's completed triangle with the refitted one and
  gives, per origin and in total, the increment the opening fit expected,
  the increment that came, actual less expected, the opening and closing
  ultimates and the claims development result (opening less closing, so
  negative is adverse). It works for every fit with a completed triangle.
  Python: `CompletedTriangle.diagonal_outcome(closing)` returning
  `DiagonalOutcome`; R: `diagonal_outcome(opening, closing)` (#1388, #1411).
- Record the engine versions alongside deterministic fits with
  `ReserveFit::versions()` or `prospicio_reserving::versions()` in Rust,
  `prospicio.reserving.versions()` in Python and `reserving_versions()` in R.
  Each published Rust crate exposes its own `VERSION` (#1400, #1419).
- Cut a triangle at a valuation month with `as_at` in Rust, Python or R.
  The result keeps cumulative or incremental amounts as supplied and
  drops empty origins and ages (#1391, #1421).
- Add or subtract triangle measures with `with_linear_column` in Rust,
  Python or R. A missing input leaves the new cell missing (#1397, #1422).
- Read a triangle from typed rows or Excel bytes with
  `Triangle::from_table` and `Triangle::from_excel` in Rust. Both use
  the same `FileLayout` as the CSV and workbook readers (#1398, #1423).
- Simulate annual and cumulative claims development results by origin
  with the ODP and Mack bootstraps. Each path refits the booking method
  at successive year ends and reproduces the existing one-year draws
  for the first year. R accepts independent and synchronized draws for
  this single-segment path (#1393, #1426).
- Supply the final paid and incurred sigmas in the Munich chain ladder
  and its bootstrap in Rust, Python and R. The fit and every resample
  use the same pair. Supply `terminal_sigmas` by its full name in R. By
  default the model still interpolates (#1275, #1432).

### Models

- Score backtests with `weighted_rmse` in Rust, Python and R. Recoveries
  count by their absolute amount. Zero weights contribute nothing (#1390, #1429).
