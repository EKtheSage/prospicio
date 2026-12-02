---
type: Environment Fact
title: Input hazards when R and Python values cross into Rust
description: Three ways a binding silently changed a result in the pricing bindings of #1219 (PR #1230's review); as.double() on an R factor gives its level codes, extendr's as_real_vector() returns None for integer storage, and NaN compared with max(0.0) reads as zero; as.double() also flattens an R matrix (PR #1239); plus a float bound that P (1 - f) and P - f P place an ulp apart; pyo3 reads True, 0-d arrays, timedelta64 and bytes as numbers, a dict as its keys and a masked array's hidden values (PR #1258).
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
- **`c()` joins names.** `c(brokerage = x)` with `x <- c(selected = TRUE)`
  is named `brokerage.selected`, so a validator that returned its named
  argument made `panel_setoff(brokerage = c(selected = TRUE))` pass the
  kind `"brokerage.selected"` to Rust (PR #1243's review); `re_flag` now
  returns `unname(x)`.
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
- **PyO3 reads booleans, bytes and mappings as numbers.** pyo3 0.29's
  `f64` extraction calls `float()`, so it takes `True` as 1.0, a NumPy
  0-d array of `True`, `"1"` or `b"1"` as 1.0 and a NumPy complex as its
  real part; `usize` takes `True` and, under NumPy 1.x, `np.bool_(True)`
  (which has `__index__` there, not in NumPy 2) as 1; and `Vec<f64>`
  refuses a `str` but takes `bytes`, `bytearray`, a `memoryview` and any
  iterable, so `StructuralPanel.apply(result, b"01")` read an industry
  loss of `[48, 49]` and `{0: 100, 1: 0}` its keys `[0, 1]`, reversing who
  defaulted (PR #1258's reviews). The structural panel's arguments now go
  through `from_py_with` functions (`real`, `reals` and `count` in
  `crates/prospicio-python/src/reinsurance.rs`) that check the type
  before converting: an `int` that is not a `bool`, a `float`, or a NumPy
  scalar whose `dtype.kind` is `i`, `u` or `f` (`i` or `u` for a count:
  NumPy makes `timedelta64` a subclass of `np.integer`, so an
  `isinstance` check read `np.timedelta64(50, "ns")` as 50); an ordered
  sequence of those (a `collections.abc.Sequence` such as a list, tuple,
  `range`, `deque` or `UserList`, or an `array.array`, which Python 3.9
  does not register as a `Sequence`; not text or a byte buffer, and not
  a `Mapping`, `Set` or `Iterator` even when it also claims `Sequence`,
  since a `dict` subclass registered as a `Sequence` iterates its keys
  and a self-iterating `UserList` is used up; checked before the NumPy
  path too, since an `ndarray` subclass can also be an `Iterator`), or a
  1-D NumPy array of those kinds that is not a masked array (a masked
  array's `astype` and iteration read the hidden values under the mask,
  so two arrays showing `[0.0 --]` gave different defaults), and nothing
  else; so an `int` too large still raises `OverflowError`. A `from_py_with` argument keeps
  a literal default (`collateral = 0.0`), which a `FromPyObject` newtype
  cannot: its default `Real(0.0)` showed as `...` in the stub and broke
  `inspect.signature(...).bind(...).apply_defaults()`; its type comes from
  an annotation in the signature (`capital: "float"`), which the stub
  prints quoted. pyo3 0.29 names the argument of a failed extraction in a
  note (`while processing 'capital'`, in `__notes__`), not in the message,
  and only Python 3.11 and later carry notes (PEP 678); an abi3 class has
  no text signature before Python 3.10, so `inspect.signature` fails on it
  there (checked with one abi3 wheel on Python 3.9.25 with NumPy 1.22.4
  and 1.26.4, and on 3.12.13 with NumPy 2.5.5).
