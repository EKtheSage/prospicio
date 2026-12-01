# Design note: structural reinsurer default

Status: **Done** (`[reinsurer-default-structural]`, one PR) · v0.5 ·
Depends on: `reinsurer-default.md` (`Panel`, its decisions (b), (d), (f)
and its rules over a term), `aggregate.md` (`Tower`, the tower's simulated
years in parallel) · Lane: Aggregate

## Goal

`reinsurer-default.md` draws each reinsurer's default from a probability of
default and a one-factor wrong-way model ranked on the cedant's gross loss
(its decision (g)). It left a structural model as a Next item, because it
"needs market shares and capital the cedant rarely has". A cedant that does
have them (a catastrophe model's industry loss for each simulated year, the
reinsurers' market shares from their filings, their capital from their
accounts) wants a model in which a reinsurer fails for the reason it would
in fact fail: its share of the industry's loss exceeds its capital. The
wrong-way risk then comes from the shared catastrophe, with no correlation
parameter: the years in which the cedant's tower cedes most are those in
which the industry loses most, and so those in which its reinsurers fail.

## What exists

- `Panel` (`crates/prospicio-aggregate/src/reinsurance/panel.rs`) with
  `apply`, `by_reinsurer`, `apply_term` and `by_reinsurer_term`: the lines,
  their check at apply time, the exposure `E = sum_l s_l X_l`, collateral
  netted once across a reinsurer's layers, the credit loss split by layer in
  proportion to the exposure on each, the result's components and the rules
  over a term (a default is final, collateral is used up year by year).
- `Tower::apply`, `apply_annual`, `apply_aggregate` and `apply_term`, whose
  results a panel reads.
- `fill_rows`, the parallel row fill whose result has the same bits on any
  number of threads.

## The model

Reinsurer `r` has a market share `m_r` in `[0, 1]`, capital `K_r >= 0`, a
recovery parameter `R_r` in `[0, 1]` and collateral `C_r >= 0`. In simulated
year `i` the industry's loss is `L_i`, finite and non-negative, given by the
caller.

- **Who defaults.** Reinsurer `r` owes `I_{r,i} = m_r L_i` on the industry's
  loss and defaults in year `i` exactly when `I_{r,i} > K_r`. The inequality
  is strict, so a reinsurer with no share, or a year with no industry loss,
  never defaults, and one with no capital defaults on any positive loss.
  Default is a function of the year: no random number is drawn.
- **The recovery.** With a fixed recovery (the default) the cedant recovers
  `R_r` of its uncollateralised exposure, as for a `Reinsurer`. With a
  pro-rata estate the insolvent reinsurer's capital covers `K_r / I_{r,i}`
  of its obligations, and `R_r` is one minus the bankruptcy haircut, so the
  recovery is `min(R_r K_r / I_{r,i}, 1)`: half for `I = 2K` with no haircut,
  a fifth for `I = 4K` with `R = 0.8`, and towards nothing as the industry's
  loss grows.
- **The credit loss.** As for a `Panel`: the exposure on the cedant's tower
  is `E_{r,i} = sum_l s_{r,l} X_{l,i}`, the credit loss on default is
  `(1 - R) (E_{r,i} - C_r)^+`, split over the layers by
  `s_{r,l} X_{l,i} / E_{r,i}`, each layer's share capped at its ceded loss so
  the recovered amount is never negative. A layer's lines that sum to 1
  within the tolerance (1e-9) but not exactly are scaled to sum to 1 before
  anything is computed, so the reinsurers' credit losses, the layers' and
  the net after default (the input's net plus the layers' credit losses)
  never share out more than the layer ceded.

### Over a term

The industry's loss is given for each path-year, path-major
(`industry_loss[j * T + t]`). A reinsurer that fails in year `t` of a path
stays in default for the rest of the path, whatever the industry loses
later, with the recovery of the year it failed in (with a pro-rata estate,
the solvency ratio of that year), and its collateral is used up across its
years in default, as over `Panel::apply_term`. A term of one year gives
`apply`'s values.

## API

```rust
let panel = StructuralPanel::new(vec![
    StructuralReinsurer::new("Re A", 0.02, 1.5e9, 0.4)?.collateral(5e6)?,
    StructuralReinsurer::new("Re B", 0.05, 2e9, 0.9)?.pro_rata_estate(true),
])?
.line("Re A", "50m xs 50m", 0.6)?
.line("Re B", "50m xs 50m", 0.4)?;
let after = panel.apply(&tower_result, &industry_loss)?;
let by = panel.by_reinsurer(&tower_result, &industry_loss)?;
let paths = panel.apply_term(&term_result, 3, &industry_by_path_year)?;
```

`apply` and `apply_term` give the input's components bit for bit, then
`("credit_loss", layer)`, `("recovered", layer)` and
`("net_after_default", "retained")`, with `""` in any label dimension of a
one-year result and the year on a term, as `Panel` does. `by_reinsurer` and
`by_reinsurer_term` give `credit_loss`, `exposure` (above the collateral
left) and `default` (1 or 0) by reinsurer.

## Decisions

Proposed by the lane with the item, as the brief for it set them out:

(a) *A module and types of their own.* `StructuralPanel` and
`StructuralReinsurer` live in `crates/prospicio-aggregate/src/structural.rs`,
not as a mode of `Panel`. A `Reinsurer` has a probability of default and a
correlation that mean nothing here, and a structural reinsurer has a share
and capital that mean nothing to the Gaussian factor; one type with both
would make half its fields dead in each mode. Keeping `panel.rs` untouched
also lets this item run alongside the other `[reinsurer-default-*]` items.
The tower result's parse (dims, years, layers, the apply-time line checks)
is therefore a copy of `Panel`'s rather than shared, since `panel.rs` was
out of this item's scope; a later refactor can share it.

(b) *The industry's loss is an input, by year.* The cedant's simulation
rarely holds the industry's loss, and when it does it comes from a
catastrophe model's event loss table outside the tower. Taking a slice of
one value per simulated year (per path-year over a term, path-major, like
`Panel::driver`) keeps the model independent of how it was simulated. The
values must be finite and non-negative.

(c) *Strict inequality.* `m L > K`, so a reinsurer exactly at its capital
survives, and no share or no loss never defaults. The test is exact:
`m L` in floating point can round onto `K` from either side, or underflow
to 0 on a subnormal loss, so `m`, `L` and `K` are split into significands
and exponents, the significands' product is held exactly with an FMA, and
the comparison and the pro-rata estate's `K / (m L)` are made from those,
with no overflow or underflow.

(d) *Two recoveries.* A fixed recovery keeps `Panel`'s meaning of `R`; the
pro-rata estate makes the recovery fall with the depth of the failure, which
is what an insolvency pays out, with `R` as one minus the deadweight cost of
the bankruptcy. Both are clamped to `[0, 1]`.

(e) *No seed.* Default is deterministic given the industry's loss, so the
methods take none and draw nothing; the result keeps the tower's provenance
(its seed and streams), so it joins the tower's other results as the same
simulations, with the panel's terms and the model's name as parameters, and
a 64-bit FNV-1a digest of the industry losses' bits
(`default_industry_loss_digest`), so two runs of the same tower on
different industry losses have different provenances.

(f) *Capital does not deplete within a term.* A reinsurer's capital is
tested against each year's industry loss on its own; a model that carries
the losses of years it survives into the next year's capital needs a
reinsurer's premium income and reserving, which this model does not hold.
Default stays final, as for `Panel`.

## Validation

- **Exact identities** (unit tests in `structural.rs`): the threshold at
  `m L = K` and one ulp above it, no share and no capital, the pro-rata
  estate's recoveries at `I = 2K` and `I = 4K`, collateral netted across
  layers, lines summing to 1 within the tolerance never recovering a
  negative amount, the input kept bit for bit, labelled results, a term of
  one year against `apply` bit for bit, a default final over a term with
  the breach year's recovery and the collateral used up, and every refusal.
- **Closed forms against simulation**
  (`validation/tests/aggregate_reinsurer_default_structural.rs`): the
  cedant's loss `G` fixed on 1,000 lognormal quantiles, 200 years at each,
  the industry's loss `G / c + L_rest` with `L_rest` lognormal. Given `G`,
  a reinsurer defaults with a lognormal tail probability, so the mean credit
  loss of a fixed-recovery reinsurer, its default frequency and their
  standard errors are exact, and those of a pro-rata estate follow from a
  quadrature over `L_rest`'s normal score. The simulated means are within 4
  standard errors of them, and the default frequency in the cedant's worst
  tenth of years is more than twice the overall one (2.7 times exactly).
- **Determinism**: `apply`, `by_reinsurer`, `apply_term` and
  `by_reinsurer_term` give the same bits on 1, 2, 3 and 8 threads.

## Bindings

Python, R and JavaScript reach both types (#1242), with the core's values
bit for bit and no JSON document (the panel has none in Rust either):

- Python: `StructuralReinsurer(name, market_share, capital, recovery,
  collateral=0.0, pro_rata_estate=False)` (frozen, with a getter per
  field) and `StructuralPanel(reinsurers)` with `with_line`,
  `reinsurers`, `apply(result, industry_loss)`, `by_reinsurer`,
  `apply_term(result, n_years, industry_loss)` and `by_reinsurer_term`.
  A structural panel does not pickle, since it has no document. Numbers
  are `int`, `float` or NumPy scalars of integer or float dtype, an
  industry loss an ordered sequence of them (a list, tuple, `range`,
  `deque`, `UserList` or `array.array`) or a 1-D NumPy array of integers
  or floats that is not masked (a dict, a set, an iterator and a masked
  array are refused before anything is read) and a count of years an
  `int` or NumPy integer; a `bool`, a complex number, a `timedelta64`, a
  0-d array, text and bytes (which PyO3 would read as numbers) raise
  `TypeError`.
- R: `structural_reinsurer()`, `structural_panel()`,
  `structural_panel_line()` (vectorised as `panel_line()`),
  `apply_structural_panel()`, `structural_panel_by_reinsurer()`,
  `apply_structural_panel_term()` and
  `structural_panel_by_reinsurer_term()`. Every number, flag and name is
  checked in R before it is coerced: a factor, a character or logical
  value where a number is due, a matrix or array, NA and NaN, and a vector
  where one value is due are refused, integers accepted
  (`knowledge/environment/r-binding-input-hazards.md`).
- JavaScript: `new StructuralPanel(reinsurers)` from plain objects
  `{ name, marketShare, capital, recovery, collateral?, proRataEstate? }`,
  `withLine`, `reinsurers`, `apply(result, industryLoss)`,
  `byReinsurer`, `applyTerm(result, nYears, industryLoss)` and
  `byReinsurerTerm` (`wasm.md` decision 13). `EventSet.withLabels`
  makes the labelled events whose tower result the panel extends with an
  empty label.

## Next

- Capital carried over a term (decision (f)), if a user has the reinsurers'
  premium and reserving to make it meaningful.
- Sharing the tower result's parse with `Panel`.

## Sources

- R. C. Merton (1974), On the pricing of corporate debt: the risk structure
  of interest rates, Journal of Finance 29(2), 449-470: default when the
  obligations exceed the assets.
- `reinsurer-default.md`, decision (g), which names this model and the data
  it needs.
