---
type: Environment Fact
title: Input hazards when R and Python values cross into Rust
description: Three ways a binding silently changed a result in the pricing bindings of #1219 (PR #1230's review); as.double() on an R factor gives its level codes, extendr's as_real_vector() returns None for integer storage, and NaN compared with max(0.0) reads as zero; as.double() also flattens an R matrix (PR #1239); plus a float bound that P (1 - f) and P - f P place an ulp apart; pyo3 reads True as 1.0 and bytes as a sequence of numbers (PR #1258).
tags: [environment, bindings, r, python, extendr, floating-point]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-30T00:00:00Z }
stale_after: 2027-05-30T00:00:00Z
sources:
  - id: review
    resource: process:local-session, PR #1230 (branch claude/v050-pricing-bindings-1219)
    title: Fixing the review of the deductible, dividend, short-rate and audit bindings, 2026-11-30
  - id: payout-review
    resource: process:local-session, PR #1239 (branch claude/v050-payout-bindings-1231)
    title: Fixing the review of the payout bindings, 2026-11-30
  - id: structural-review
    resource: process:local-session, PR #1258 (branch t3/1242-structural-bindings)
    title: Fixing the review of the structural panel bindings, 2026-12-01
---

# Input hazards when R and Python values cross into Rust

- **A factor is not its labels.** `as.double(factor("2"))` is 1, the level
  code, so an R wrapper that turns a position column into doubles with
  `as.double()` books a factor to the wrong row. `earned_exposure()` now
  refuses a `policy` column that is not numeric (`is.numeric()` is false for
  a factor), refuses NA, and refuses a `changes` or `audits` data frame whose
  columns are not exactly `policy`, `date` and `amount`, where it used to
  read a missing column as `NULL` and drop it.
- **A matrix is not a vector.** `is.numeric()` is true and `is.object()`
  false for a plain matrix or array, and `as.double()` drops its `dim`, so
  `reinsurer_payout(matrix(c(.25, .75), 1, 2))` was read as the pattern
  `c(.25, .75)` (PR #1239's review). The payout validator now refuses any
  value with a `dim` attribute; a wrapper that takes a vector checks
  `is.null(dim(x))` as well as `is.numeric()`.
- **Integer storage is not real storage.** extendr 0.9's
  `Robj::as_real_vector()` returns `None` for an integer vector such as
  `c(0L, 1L)`; `unwrap_or_default()` on it turned a short-rate table into
  "no table" and the cancellation into a pro-rata one. Read both storages
  (`as_integer_vector()`, with `i32::MIN` as NA) or coerce with `as.double()`
  in R after checking `is.numeric()`, and make any other type an error.
- **NaN drops out of `max`.** `f64::max(NaN, 0.0)` is 0, so
  `DividendPlan::dividend` read a NaN loss or threshold (R's `NA_real_`
  included) as no sliding dividend and paid the flat one. The Rust method
  now returns NaN for NaN input, and the Python and R functions refuse a
  loss or threshold that is not finite.
- **Two spellings of one bound.** `100.0 * (1.0 - 0.07)` is 93 but
  `100.0 - 0.07 * 100.0` is 92.99999999999999, so a target net premium
  written the first way sat an ulp above the plan's attainable maximum and
  `DividendPlan::balance` refused it. Bounds compared against a caller's
  target take a slack of a few ulps of the premium.
- **PyO3 reads booleans and bytes as numbers.** pyo3 0.29's `f64`
  extraction takes `True` as 1.0 (a `bool` is an `int`), and `Vec<f64>`
  refuses a `str` but takes `bytes`, `bytearray` and a `memoryview` as
  sequences of byte values, so `StructuralPanel.apply(result, b"01")`
  read an industry loss of `[48, 49]` (PR #1258's review). The structural
  panel's arguments now go through `Real`, `Reals` and `Count`
  (`crates/prospicio-python/src/reinsurance.rs`), `FromPyObject` types
  that refuse a `bool` or NumPy `bool_`, text and byte buffers, take a 1-D
  NumPy array of integers or floats, and keep the stub's `float` and
  `Sequence[float]` through `INPUT_TYPE`. pyo3 0.29 names the argument of
  a failed extraction in a note (`while processing 'capital'`, in
  `__notes__`), not in the message.
