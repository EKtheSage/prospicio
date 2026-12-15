# Design note: the P&L ledger

Status: **Done** (PRs 1 to 6b, follow-ups 7a to 7c, the reinsurance bad debt row 8, its split by cover and the occurrence ledgers 9, investor amounts 10) · Depends on: `Grid`, `Tower::on_annual_grid` and
`Tower::on_grid`, `bivariate::{JointGrid, fft_bivariate}` · Lane: Aggregate

## Goal

A treaty's profit and loss as distributions, not just means: premium,
loss, expenses, ceded premium, recoveries and commissions as signed cash
flows (legs), their totals and the result, each with its exact
distribution, and the scenario view that shows what every line looks like
in an adverse year. This is the last large item parked from `aggregate`
parity (`docs/design/aggregate.md`): the Python package `aggregate`'s
`PnL` (`_pnl.py`), its DecL builders (`pnl` and `xpnl`,
`_pnl_builders.py`) and `pnl_program` (`_program.py`), about 7,300 lines
in 1.0.1.

The lane row used to say the ledger "needs signed grids". It does not need
a signed FFT grid: every row is a function of a non-negative source (the
annual gross loss, or the joint gross and ceded loss), evaluated atom by
atom, so a row's distribution is the source's probabilities grouped by
the row's signed values. What it needs is a distribution on an irregular,
signed support. A regular signed grid comes in only for legs rebucketed
on a step (PR 3).

## What exists

### In `aggregate` 1.0.1

- **The source.** A distribution whose atoms (grid points, or cells of a
  two-dimensional grid) carry probabilities: a gross aggregate, a net
  marginal, or the joint `(gross, ceded)` of an occurrence program. The
  probabilities are rescaled to sum to 1 (`_pnl.py`, about line 1100), so
  a ledger over an FFT density whose mass is `1 − 2e-5` shows the
  rescaled means.
- **Legs.** `Leg(label, func, bs=0, is2d=False, kind=None)`: a constant
  or a function of the source's value (of both axes for `is2d`), written
  as a positive magnitude. `kind` is one of `premium`, `loss`, `expense`,
  `recovery`, `commission` and feeds only the ratio exhibit.
- **Groups.** `Group(label, role, consideration, obligation)`: the role
  `sell` books `+consideration − obligation`, `buy` the contra (`−`ceded
  premium, `+`recovery, `+`commission). The book's result is the sum of
  its signed legs at each atom.
- **The ledger.** `PnL(name, source, groups, result_name, tier_spans)`:
  every row (each leg, each side's total when it has several legs, each
  group's result, the running net through each group, tier and net-of
  blocks, the grand totals and result, and the total impact of the covers
  on the gross result) is a per-atom sum of signed legs. Means add down
  the sheet and the covariance comes for free; no row is arithmetic on
  marginal distributions.
- **Exhibits.** `summary_df`, the card: each block's consideration,
  obligation and margin with `EX`, `SD`, `CV`, skew, `P01`, median and
  `P99` (marginal quantiles, which do not add down the card).
  `economic_df`, the sheet: every row with `EX`, `SD`, `CV`, skew and the
  scenario columns `κ01, κ05, κ10, κ25, κ50, κ75, κ90, κ95, κ99`: the
  conditional mean of each row given that the grand result lands at its
  lower `q`-quantile, so each column is one consistent state of the world
  and foots exactly. Where the result is not monotone in the source the
  condition is a level set (several atoms with the same result).
  `economic_marginal_df` (each row's own quantiles), `legs_df`,
  `economic_ratios_df` (premium, loss, expense, margin and the loss,
  expense and combined ratios per block, with the mean of each ratio per
  atom), `validation_df` (rebucketed legs against their exact means),
  `tail_df` (VaR, TVaR, `VaR − mean` at return periods 2 to 1,000),
  `prob_eq_0`, and `pnl_a + pnl_b` on the same source.
- **The distribution of a row** (`GridDistribution`): values ascending,
  any sign and spacing, with their probabilities. Quantiles (lower and
  upper), `tvar` (always the upper tail, even on a payoff, so on a P&L it
  sits near the mean), `cdf`, `sf`, `mean`, and `return_period`, the only
  accessor that reads the payoff sign (`T = 1 / p` on a P&L,
  `1 / (1 − p)` on a loss). No accessor flips signs: `P_q(−X) =
  −P_{1−q}(X)` holds because the rows are built on signed values.
- **Builders.** `pnl` is the consolidated net position (one group: net
  premium, net loss, commission, expenses); `xpnl` the walk from gross
  through each cover (one buy group per tier, or per layer when peeled
  top down or bottom up); expenses on a fixed, premium or loss basis, and
  `derive premium` (`P = (T + F) / (1 − r)`); variable terms (swing,
  sliding scale, profit commission, corridor, retro) and reinstatement
  premiums as legs.
- **`pnl_program(loss_ratio, expense_ratio, net_combined_ratio, …)`**: a
  premium and each layer's deposit or rate from target combined ratios,
  returned as DecL text.

### In prospicio

- `Grid` holds a non-negative regular grid; `natural::Portfolio`
  (`prospicio-pricing`) holds scenarios' totals with probabilities and
  each unit's `κ`, the probability-weighted mean given the total, which is
  the ledger's scenario column, but it refuses negative values.
- `Tower::on_annual_grid` evaluates every layer's ceded loss, premium
  (with swing rating), reinstatement premium, ceding and profit
  commission at each annual loss: the leg functions of an aggregate cover.
  `Tower::on_grid` gives the gross, each layer's annual ceded and the net
  by FFT.
- `bivariate::{JointGrid, fft_bivariate}` compounds a joint per-claim
  severity: with the comonotone per-claim pair `(X, ceded(X))` it is
  `aggregate`'s `occ_bivariate`, the source of the occurrence walk.
- `quote::{Loads, Quote}` (expenses and brokerage on a technical premium)
  and the contract terms on `Layer`.

## Decisions

1. **A new signed discrete distribution in `prospicio-prob`.**
   `Discrete::new(values, probs)` groups equal values, sorts them and
   rescales the probabilities to 1; any sign, any spacing. It implements
   `Distribution` (mean, variance, `cdf`, `survival`, `quantile`) with
   `quantile_upper`, `tvar` (upper tail, as `aggregate`), skewness,
   `pmf`, `return_period(p, payoff)` and `points()`. `Portfolio` keeps its
   own non-negative check; it can later be built from `Discrete` rows.
   The ledger lives in `prospicio_aggregate::pnl`, next to the towers its
   builders use; `prospicio-prob` gains no dependency.
2. **Atoms are snapped before they are grouped.** Summation order changes
   the last bit of a row's value (`aggregate`'s walk and consolidated
   faces of one program produced `3.1` and `3.0999999999999996`, and
   `0.75` against `0.7499999999999999` for a cumulative probability, so
   their `κ75` differed). Values within `1e-12` relative (and `1e-12`
   absolute near 0) of each other are one atom, both when a row's
   distribution is built and when the `κ` level set is taken. A source
   point's value is its grid point; leg values are not rounded to a step.
   Parity tests compare at a tolerance and keep their ladder points off
   cumulative-probability jumps.
3. **Signs come from the role, once.** A leg is a magnitude; `sell`
   books `+consideration, −obligation`, `buy` the contra. Rows are always
   in the payoff convention (profit positive), so the adverse tail is the
   low one and `κ01` is the bad state. The source probabilities are
   rescaled to 1, as `aggregate`.
4. **`tvar` stays the upper tail on every row**, as `aggregate`, so the
   two agree number for number; the adverse view of a payoff is its low
   quantiles and the `κ` columns, which the exhibits already show. A
   lower-tail measure can be added under its own name.
5. **Legs are closures over the source's value**, `Fn(f64) -> f64` (and
   `Fn(f64, f64) -> f64` on a joint source), or constants. The builders
   pass the towers' own functions (`Tower::year`, `premium_for`,
   `ceding_commission_for`, `profit_commission_for`), so a leg cannot
   disagree with the tower's statistics.
6. **Exhibits are typed rows, not data frames.** The ledger returns its
   rows in plan order, each with label, step, side, kind, its `Discrete`
   and the `κ` column values; the card, sheet, ratios and tail table are
   views over them. The bindings turn them into a pandas data frame and an
   R data frame with `aggregate`'s labels.
7. **`pnl_program` returns numbers** (premium, each layer's deposit or
   rate, the targets used), not DecL text.
8. **Left out:** charts, the DecL writer and parser, help text, the
   massive one-sweep route, the Palm scenario ladder of the stitched peel
   (the stitched peel itself came in 7c, without it), `waterfall_df` and
   `pentagon_df`, `evaluate` (Cherny–Madan break-even), and the engine
   pass-throughs (`stats_df`, `reins_*`).
9. **Reinsurance bad debt is the panel's expected credit loss at each
   atom** (`[reinsurer-default-pnl]`, after #980; `reinsurer-default.md`).
   `Book::panel(panel)` places a book's annual covers with a `Panel`, and
   `Book::ledger` with a tower books a `reinsurance bad debt` row:
   `sum over r of (1 - R_r) (E_rk - C_r)^+ pbar_rk` at atom `k`, where
   `(E_rk - C_r)^+` is reinsurer `r`'s exposure after collateral, as
   `Panel::by_reinsurer` gives it with the atoms as its years (it does not
   depend on the draws), and `pbar_rk` is its probability of default given
   that the year's gross-loss rank `U` falls in the atom's interval
   `(F(G_k-), F(G_k)]`. That is the average of the one-factor
   `Phi((Phi^-1(p) + sqrt(rho) Phi^-1(U)) / sqrt(1 - rho))` over the
   interval, in closed form, `[Phi2(b, q; -sqrt(rho)) - Phi2(a, q;
   -sqrt(rho))] / (F - F-)` with `a`, `b` the interval's normal scores
   and `q = Phi^-1(p)`, so the widths-weighted averages sum to `p` exactly
   and the row's mean is the panel's expected credit loss on the source,
   not a midpoint approximation of it. Atoms with equal gross losses
   share one interval, as tied years share their ranks
   (`reinsurer-default.md` decision (h)). The row is an expectation, not a
   draw: the ledger stays deterministic, and its mean is what
   `Panel::apply` simulates.
   - **Where it books.** On the consolidated face, one obligation of
     the net position, `reinsurance bad debt`. On a walk or a peel, split
     by cover (#1221): each cover the panel places gets a `<cover> bad
     debt` leg in its own buy group, a negative obligation (a
     contra-recovery, booked negative) after its recovery and
     commissions, and a cover none of whose layers carries a line gets
     none. Its kind is `LegKind::Loss`, so the ratios count it in `L`; no
     new kind (a new variant of the public, exhaustive `LegKind` would
     break downstream matches). Every face gives the same margin at every
     atom, to `1e-12` (the peel adds the same pieces in another order).
   - **The split is decision (f) of `reinsurer-default.md`.** Reinsurer
     `r`'s expected credit loss at atom `k`, `c_rk = (1 - R_r) (E_rk -
     C_r)^+ pbar_rk`, goes to layer `i` in proportion to `s_ri x_ki /
     E_rk`, so an atom's layers sum to the panel's credit loss there, and
     a cover's leg is the sum over its layers (one stage on the walk, one
     layer on a peel). The collateral nets across the whole tower at
     every step, as decision (d) has it, not across the layers a walk has
     reached: a layer's share is then the same on a top-down and a
     bottom-up peel, and the running nets telescope to the consolidated
     margin whatever the order. The price is that a running net part way
     up is not the bad debt of the same panel on the partial tower (the
     collateral would cover more of fewer layers there); a peel shows
     each layer's share of the whole programme's credit loss, not the
     credit loss it adds. The ledger reads the panel's lines (`Panel`'s
     `pub(crate)` fields) and computes the exposures itself, checking the
     lines as `Panel::apply` does (every line on a layer of the covers,
     each named layer's lines summing to 1 within `1e-9`, same-named
     layers taking one line); it no longer probes `Panel::by_reinsurer`
     with synthetic results. At a certain default the legs are
     `Panel::apply`'s `credit_loss` by layer, year by year.
   - **The occurrence ledger** (`Book::occurrence_ledger`, #1221). The
     joint source carries the occurrence tier's total cession `T_k`, not
     each layer's, so a reinsurer's line must be the same on every
     occurrence layer with a share (a zero-share layer cedes nothing and
     is not compared); its exposure on the tier is then `s_r T_k`
     exactly, and the tier's group (one group on the walk; one layer on
     the per-atom peel) takes `c_rk s_r T_k / E_rk`. `T_k` is the tier's
     recovery after any annual terms, what the reinsurers owe. The
     aggregate layers behind it cede from `(G_k - T_k)^+` as before. A
     line on a name both towers use is refused (it would not say which
     layer it places). The years are ranked on the annual gross loss
     `G_k`, the joint's first coordinate, as `Panel::apply` ranks a
     simulated year on its `gross` component.
   - **A coarse occurrence grid.** `occurrence_source` builds the joint
     with `fft_bivariate`, which moves or loses mass in three distinct
     ways. Boundary accumulation: the mass beyond the last point of
     either axis is added to the last row or column, so the boundary
     atom stands for the whole tail beyond it, at the boundary's value
     (`Binomial(2, 0.5)` claims of 1, fully ceded, on a `2 × 2` grid give
     masses `[0.25, 0.75]` at 0 and 1, not the `[1/3, 2/3]` of
     conditioning on a loss of at most 1). Periodic aliasing: the FFT's
     buffer is circular, so mass beyond the buffer (at least twice the
     grid) wraps onto low cells; `BivariateReport::aliasing_mass`
     measures it. The tiny-cell filter: `occurrence_source` drops cells
     below `1e-15` of the total, and `Source::joint` rescales the masses
     it keeps when they do not sum to 1 within `1e-12`. The ledger ranks
     the atoms it receives in order of the gross loss and normalizes the
     rank intervals over the total mass of those atoms (`rank_bounds`
     divides by the total), so the probabilities of default average to
     `p` exactly over the source as given, and the row's mean is the
     expected credit loss of that source, the boundary atom's tail
     included at the boundary's value, not of the true distribution.
     Nothing is refused for it; a finer grid shrinks all three.
   - **The stitched peel** (`Book::occurrence_peel`, #1221, #1226).
     Each row is its own marginal, and decision (f)'s bad debt is a
     nonlinear function of several rows at once (the collateral through
     `(E - C)^+`, the correlation through the gross rank), so neither its
     marginal nor its mean is available in general. It is booked where
     every row stays exact. First, every reinsurer whose credit loss can
     be above 0 (a line, a probability of default above 0 and a recovery
     below 1) has no collateral and a probability of default that does
     not move with the gross loss (no correlation, or a certain default).
     Then `c_r = (1 - R_r) p_r E_r` and layer `l`'s leg is `beta_l X_l`,
     `beta_l = sum over r of (1 - R_r) p_r s_rl`, its recovery row's atoms
     scaled. Second, the rows of a recovery less its bad debt (group
     results, span totals, running nets) must not be moved onto the grid:
     a per-claim net of `x - sum of (1 - beta_l) c_l(x)` falls between
     grid points, and the linear split onto the two around it adds a
     spread that is not there (one claim of 1 fully ceded at `beta = 0.5`
     nets to 0.5 every year, but split onto 0 and 1 gave an sd of 0.5),
     while compounding each row's per-claim map separately loses a
     different tail mass on a short grid, so the running nets did not
     foot against the group results (#1226). So with bad debt on an
     occurrence layer, every occurrence layer with a share must cede a
     fixed share `kappa_l` of each claim (to `1e-12` at every point of
     the severity's support): its recovery is then `kappa_l` times the
     gross aggregate, and each running net through the tier `1 - sum of
     (1 - beta_l) kappa_l` times it, each the gross aggregate's own atoms
     and masses scaled, exact and losing the same tail. An excess layer
     beside the bad debt would make a running net the plain net plus the
     bad debt, two marginals whose joint no row carries, and is refused.
     With bad debt on an aggregate layer, its rows are a function of the
     occurrence net alone, so each is its values at the occurrence net's
     atoms with their masses, not moved onto the grid. Behind an
     aggregate tower the occurrence layers may carry no bad debt, since
     the aggregate running nets would then depend on the occurrence net
     and its bad debt together. Without bad debt (no panel, or every
     `beta` 0) the stitched peel is the one before, bit for bit. The rest
     is refused, with a pointer to `occurrence_ledger` over the joint
     source.
   - **Labels.** The bad debt rows' labels are the panel's: with a panel,
     a book whose premium, loss or expense is labelled `reinsurance bad
     debt` or `<layer> bad debt` for a layer of its towers is refused on
     every face alike (#1226), the consolidated face included, though it
     books only the first.
   - **Refused:** a book with a panel and no tower, a panel with a
     `Panel::driver` (a driver ranks simulated years, not a source's
     atoms; the ledger ranks on the gross loss), a line on a layer no
     cover has, a named layer whose lines do not sum to 1, and the cases
     above on the occurrence ledgers.
   - Without a panel every ledger is the one before, bit for bit.

10. **Investor amounts over simulated years** (#1384). A tower of
    outwards covers has the signs of the ledger's buy groups.
    `DealRun::from_outwards` uses `Tower::investor_columns` and keeps the
    tower's provenance. Cash flows and the book keep the original
    simulation order. `deal_ratios`,
    `deal_columns` and `DealRun::from_tower` describe a written cover.
    A quota share added after the last stage would take the retained
    loss but would still use its own stated premium.

    With gross premium 100, buy a 50% quota share for 50 with a 20%
    commission, then 10 xs 10 on the remaining losses for 2 with one
    reinstatement at 100%. On a single loss of 30 the quota share leaves
    15, the excess layer pays 5 and the reinstatement costs `2 * 5/10 = 1`.
    The investor's loss ratio is `10/47`. The commission of 10 increases
    the margin and leaves that denominator unchanged.

    | Gross events | Reinstatement cost | Net premium | Retained loss | Deduction | Margin |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | None | 0 | 48 | 0 | -10 | 58 |
    | 30 | 1 | 47 | 10 | -10 | 47 |
    | 60 | 2 | 46 | 20 | -10 | 36 |
    | 30, 30, 60 | 2 | 46 | 40 | -10 | 16 |

    `validation/tests/aggregate_investor.rs` checks the book and the
    monthly cash flows against separate contracts at those premiums
    (`time-value.md` decision 41).

## PR plan

Each PR is one type or method, with its parity tests, bindings and docs.

1. (Done.) **`Discrete`** in `prospicio-prob`: the signed irregular
   distribution of decision 1, with `aggregate`'s `make_var_tvar` (built on
   the atoms with mass; equal masses read as `k / n` exactly; the lower
   quantile by `searchsorted(F, p, 'left')`, `tvar` at `p ≥ F[n−2]` the
   top atom, and for a lone atom that atom, where `aggregate` raises an
   `IndexError`) and the return-period table. Parity:
   `validation/scripts/aggregate_discrete.py`, 544 values on the results
   of examples 1 and 2, equal masses, a signed sample and a lone atom, at
   `1e-12` (`1e-10` on TVaR and skewness). Python `Discrete`, R
   `discrete_distribution()`. The display snap of values within `1e-12`
   of 0 moves to PR 2, where the exhibits are.
2. (Done.) **The ledger kernel**, `prospicio_aggregate::pnl::{Leg,
   Group, Ledger, Source, Layout}`, over a one-dimensional source: the row
   plan (legs, side totals, group results, running nets, spans with
   subtotal and net-of blocks, grand rows, total impact), the moments, the
   card (`Ledger::card`), the scenario columns (`Ledger::scenarios`), each
   row's own quantiles, the legs, `prob_eq_0`, and `Ledger::extend` (`+`).
   Legs are constants, functions of the source's value, or values at each
   atom (the bindings call a callable once on all the atoms). Parity:
   `validation/scripts/aggregate_pnl_ledger.py`, 1,704 values of
   `aggregate`'s `PnL` built by hand on examples 1, 2, 2c, 3a and a
   three-group ledger with a span and a net-of block, all at `1e-12`
   (`1e-10` on skewness). `Discrete` now keeps probabilities that already
   sum to 1 (to `1e-12`) instead of rescaling them again: the second
   rescaling moved a cumulative 0.1 to 0.09999999999999999 and the 10%
   quantile across its jump. Python `prospicio.aggregate.{Ledger, Group,
   Leg}`, R `pnl_ledger()`, `pnl_group()`, `pnl_leg()` and the
   `ledger_*()` exhibits.
3. (Done.) **Rebucketed legs and ratios**: `Leg::step` puts a leg's own
   distribution on a signed regular grid by `aggregate`'s linear,
   mean-keeping scatter (from `floor(lo / h) h`; a constant gets a span of
   `(|lo| + 1) 1e-9`), which changes only that row's marginal quantiles:
   its mean, the sums down the sheet and the scenario columns stay on the
   exact values. `Ledger::validation` compares the exact and grid means,
   `Ledger::ratios` is `economic_ratios_df` (premium, loss net of
   recoveries, expense net of commission and result by block, the ratios
   of means and, where the premium never vanishes, the means of ratios,
   the shares of the first block; a leg without a kind is premium on the
   consideration side and loss on the other), and `pnl::stack` is
   `stack_marginal_pnls` (each ledger's result statistics, and impacts as
   differences statistic by statistic). Parity:
   `validation/scripts/aggregate_pnl_ratios.py`, 324 values: the ratios of
   examples 1, 2, 3a and the three-group ledger, example 2b's sheet,
   marginals, card, validation and grid, and the stack of 2b, 2c and their
   difference, at `1e-12` (`1e-10` on skewness, `1e-15` on the grid).
   Python `Leg(step=)`, `Ledger.validation`, `Ledger.ratios`,
   `prospicio.aggregate.stack`; R `pnl_leg(step =)`, `ledger_validation()`,
   `ledger_ratios()`, `ledger_stack()`.
4. (Done.) **Builders for annual covers**, `pnl::{Book, Expense, Face,
   derive_premium}`: a seller's book (premium, expenses on a fixed,
   premium or loss basis, and the labels of its legs) laid out over a
   source of annual gross losses with the annual covers of a `Tower`, as
   the consolidated ledger (`pnl`: net premium less net loss less the
   commission received less expenses, over the net loss at each atom),
   the walk (`xpnl`: one buy group per stage) or the per-atom peel (one
   group per layer, top down or bottom up, with an `All aggregate`
   subtotal); without a tower, the plain book or its one-step walk. Each
   layer's ceded loss is `Tower::year` at the annual total, as
   `Tower::on_annual_grid` takes it. The builders book a fixed premium and
   a flat ceding commission and refuse loss-sensitive terms, which PR 6
   adds. Expense legs are named as `aggregate`'s (`expense` alone,
   `<basis> expense` among several, `(2)` on a clash), and a loss-basis
   expense is `rate × E[gross]` off the gross source. Parity:
   `validation/scripts/aggregate_pnl_builders.py`, 2,401 values: examples
   3a, 3b, 5 (the FFT book, 4,096 atoms, at `1e-9`), example 1 as `pnl`
   and as a one-step `xpnl`, two aggregate layers walked and peeled both
   ways, expense names, premium and loss labels on both faces, and
   `derive premium`. The sources are the probabilities `PnL` itself uses:
   `aggregate` normalizes over the engine's whole grid, zeros included,
   and a sum over the atoms with mass alone can differ in the last bit,
   so `Source::new` now keeps probabilities within `1e-12` of 1 as given
   (as `Discrete`). The consolidated face's net source is exact here,
   while `aggregate` rebuckets the net onto its grid and renormalizes it,
   which on 3b puts the result's cumulative at 0.75 a last bit below the
   level: its `κ75` is the next atom (5.1 against 6.1, decision 2); the
   test checks those six cells are that tie. Python `Book`, `Expense`,
   `derive_premium`; R `pnl_book()`, `pnl_expense()`, `book_ledger()`,
   `derive_premium()`.
5. (Done.) **Occurrence covers on a joint source**: `Source::joint`
   (atoms with two coordinates) and `Leg::of2` (a function of both; a
   one-argument leg reads the first), `pnl::occurrence_source` (each claim
   on the severity's grid to `(x, c(x))`, the cession of one event split
   linearly between grid points, compounded by `fft_bivariate`, cells
   below `1e-15` of the total mass dropped as `aggregate`'s
   `_clip_density_fuzz` does) and `Book::occurrence_ledger` (the walk:
   the occurrence tier as one group, its recovery the joint's second
   coordinate, then each aggregate cover on `max(gross − ceded, 0)`, with
   the `Net of occurrence` block; the per-atom peel with one occurrence
   layer; the consolidated face over the net loss at each atom). A peel
   through several occurrence layers on the joint is refused, since the
   joint carries only the total cession; `aggregate`'s stitched route
   (each row its own marginal, no `κ`) is follow-up 7c,
   `Book::occurrence_peel`. Occurrence layers may not carry annual
   terms. Parity: `validation/scripts/aggregate_pnl_occurrence.py`, 1,566
   values: example 4 walked and consolidated, the same with an aggregate
   cover 3 xs 5 on its net walked, consolidated and peeled top down, and
   the joint of example 4 cell by cell (280 cells at `1e-15`, built here
   from the severity and the cover). The ledgers run on `aggregate`'s
   joint with `PnL`'s probabilities, at `1e-12`; the consolidated faces at
   `1e-11`, since `aggregate` reads their net marginal off its 1-D engine
   and prospicio off the joint, and their standard deviations differ by
   about `2e-12`. A joint built here keeps its total (`0.99999999999999`)
   where `aggregate` divides by it, a shift of about `1e-14` in every
   probability. Python `occurrence_source`, `Book.occurrence_ledger` and a
   joint source as a tuple `(gross, ceded, probs)`; R
   `occurrence_source()`, `book_occurrence_ledger()`.
6. PR 6 is two PRs, as its two halves turned out independent:

   a. (Done.) **Variable terms and `pnl_program`.** The builders book a
      layer's loss-sensitive terms as legs at each atom, each from the
      `Layer`'s own function at its annual ceded loss: a swing-rated
      premium (`premium_for`), a sliding-scale commission
      (`ceding_commission_for`, the leg `sliding commission`), a profit
      commission (`profit_commission_for`, `profit commission`) and a
      loss corridor (in the recovery), on the walk, the peel and the
      consolidated face (the net premium and the commission varying per
      atom), on annual covers and on aggregate covers behind occurrence
      covers. `aggregate`'s corridor `s po w xs a` on the ceded loss ratio
      of a premium `P` is `loss_corridor(a P / share, (a + w) P / share,
      s)`. `Book::retro` rates the book retrospectively (the premium is a
      `LossSensitivePremium` at the gross loss; premium expenses on the
      premium given, the collar's basic in `aggregate`); like `aggregate`,
      a retro book buys no cover. Occurrence layers keep fixed terms, as
      `aggregate`'s features go on the aggregate tier. `pnl_program`
      returns the ladder as numbers (decision 7): deposits at 100%
      placement `round(E_j / c_j / s_j)`, the booked premium
      `round((E_net / c_net + Σ s_j d_j) / (1 − ER))`, rounded as
      `aggregate` writes them (whole units above 100, cents below, ties
      to even), with `size_premium` and `round_premium` (the `rate`
      respelling and an engine's stated technical premium came in 7a).
      On the consolidated face `aggregate`'s variable builder books a
      loss-basis expense stochastic on the gross, where its guaranteed
      cost builder books it at the expected gross loss (prospicio's choice
      is 7b). Parity:
      `validation/scripts/aggregate_pnl_variable.py`, 2,342 values: each
      feature walked and consolidated on a 3 xs 5 cover, a profit
      commission on half the layer, a swing-rated cover behind example
      4's occurrence cover (consolidated at `1e-11`, as in PR 5), retro,
      and the ladder on two engines (premiums 817 and 911, deposits 145,
      16.29 and 158), with `aggregate`'s expected losses as inputs. Python
      `Book(retro=)`, `pnl_program`, `size_premium`, `round_premium`; R
      `pnl_book(retro =)`, `pnl_program()`, `size_premium()`,
      `round_premium()`.
   b. (Done.) **Reinstatement premiums** as legs, `D + h(R)` on the
      `(L, R)` joint. An occurrence tier of one layer may carry annual
      terms and paid reinstatements: `occurrence_source` cedes each claim
      without them, so the joint's second coordinate is the unlimited
      annual cession `R`, and `Book::occurrence_ledger` books the recovery
      `A(R) = share × after_terms(R / share)` (the new crate-level
      `Layer::after_terms` applies the deductible, corridor and annual
      limit) and the premium `D + h(R)`, the deposit plus the reinstatement
      premium pro rata as to amount on that layer loss
      (`Layer::reinstatement_premium_on`), on every face; an aggregate
      cover behind it recovers on `max(L − A(R), 0)`. On a tier of several
      layers annual terms and reinstatements are refused (the joint
      carries the total cession), as `aggregate` requires a single
      reinstated layer; annual covers refuse reinstatements, which belong
      to an occurrence cover. `aggregate` refuses to peel a reinstated
      program; prospicio peels it, the tier being one layer. Its
      consolidated face is over the joint with a loss-basis expense
      stochastic on the gross, as prospicio's (7b). Parity:
      `validation/scripts/aggregate_pnl_reinstatements.py`, 1,121 values
      on example 4's joint: one reinstatement at 100%, none (an annual
      limit of 2), and one free and one at 50% with a ceding commission
      and an aggregate cover behind it, each walked and consolidated, at
      `1e-12` (standard deviations relative to `1e-10`: `E[X²] − E[X]²`
      on a net premium of 17.4 with an SD of 0.24 loses about `1e-12` to
      cancellation, summed in different orders on each side).
7. **Follow-ups** to the six PRs, at the user's request (2026-10-14):

   a. (Done.) **`pnl_program`'s rates and an engine's stated premium.**
      `Program::rates` respells each ladder-priced deposit as a rate to
      eight significant figures, `aggregate`'s `premium_style='rate'`
      (`_respell_as_rates`): an occurrence layer's on the booked premium,
      an aggregate layer's on it less the occurrence premiums as their
      rates resolve, so `ProgramLayer` now says its tier (`aggregate`,
      with the constructors `ProgramLayer::occurrence`, `::aggregate` and
      `.stated`); a stated layer has no rate. `pnl_program_stated` prices
      an engine that states its own technical premium (`premium at lr`):
      it takes the net book's place, and with no layer to pay for the
      premium is only grossed up, unrounded, as `aggregate`'s `derive
      premium`. Parity: the `program` block of
      `aggregate_pnl_variable.py` grows to five engines (rates on both
      tiers, a stated engine with and without cover, a layer with its own
      deposit kept), every number exact. Python `pnl_program_stated` and
      `rates`; R `pnl_program_stated()` and `rates`.
   b. (Done.) **A loss-basis expense on the consolidated face** at each
      atom's gross loss, `rate × x` with `x` the gross coordinate of the
      atom whose net loss the face is over. `aggregate` books it three
      ways: at the expected gross loss on its guaranteed-cost and
      occurrence builders (its source there is a net marginal, where the
      gross loss is not measurable), stochastic on its variable builder
      without an occurrence program and on its reinstatement builder.
      prospicio's consolidated face always has the gross loss at hand, so
      it books the expense per atom on every face; the mean is the same,
      and the consolidated margin is then the walk's net margin atom by
      atom (a unit test checks every quantile).
      `Book::expense_at_expected_loss` keeps `aggregate`'s guaranteed-cost booking, which its parity
      case `lblc` uses. Parity: `swlc` (a swing-rated cover, the variable
      builder) and `r1lc` (a reinstated layer) with `10% premium expense
      and 5% loss expense` match `aggregate` exactly. Two cases where
      prospicio builds what `aggregate` refuses are choices, not
      oversights, each with a unit test: a walk over a retro book is the
      one gross group (the consolidated face's result; there is no cover
      to walk through), and a peel of a single reinstated occurrence layer
      is its walk (the tier is one layer). Python `Book(...,
      expense_at_expected_loss=True)`; R `pnl_book(expense_at_expected_loss
      = TRUE)`.
   c. (Done.) **The stitched peel** of several occurrence layers, revising
      decision 8. The joint carries only the occurrence tier's total
      cession, so no shared source can carry a per-layer occurrence walk.
      `Book::occurrence_peel(frequency, severity, occurrence, aggregate,
      face, points)` builds every row as its own exact marginal instead,
      as `aggregate`'s `_peel_stitched`: an occurrence layer's recovery,
      each running net and the tier's total are each one compound (by
      FFT on twice `points`, truncated, no tail lumped) of a per-claim
      map of the severity (the layer's cession of one claim, taken from
      the whole tower so the layers add to the tier), split linearly onto
      the grid; an aggregate layer's recovery and running net are
      pushforwards of the net-of-occurrence aggregate through its annual
      terms; premiums and commissions are constants, and every other row
      is one of these with a sign and a shift. `Ledger::stitched` lays
      such rows out by the same plan as a per-atom ledger. The mean column
      foots by linearity; the standard deviation, skewness and card
      quantiles are each row's own (marginal). Built differently, by
      necessity:
      - no scenario columns: `aggregate` prints a Palm ladder here, which
        conditions each row on the result through the claims or, with an
        aggregate tier, through the retained aggregate, so the same gross
        loss row reads `κ01 = −16` on one program and `−11.55` on another;
        those columns are not statistics of the rows and are not built
        (`scenarios` and `stack` refuse a stitched ledger);
      - the `Impact` row is the differences of the grand result's
        statistics and the gross result's (its standard deviation can be
        negative), as `aggregate`, since the two are not on one source;
      - a loss-basis expense is constant at `rate × E[gross]` (no shared
        source, as `aggregate`'s `on_source_loss=False`): the exception to
        7b.
      Occurrence layers on this route have fixed terms (no annual terms
      or reinstatements) and aggregate layers no loss-sensitive terms,
      as `aggregate`'s stitched route is guaranteed cost. The route is
      chosen by calling it: `occurrence_ledger` still refuses a peel
      through several occurrence layers, and its message points here.
      Parity: `validation/scripts/aggregate_pnl_stitched.py`, 495 values
      (two occurrence layers with a commission peeled top down, and
      bottom up with an aggregate cover behind them; the sheet's mean,
      standard deviation, CV and skewness, the card with its marginal
      quantiles, the legs), every one at `1e-12` (`1e-10` for skewness)
      on the first run. `aggregate` normalizes each marginal by its total
      mass after the FFT's truncation, as `Ledger::stitched` does. Python
      `Book.occurrence_peel` and `Ledger.is_stitched`; R
      `book_occurrence_peel()` and `ledger_is_stitched()`.

8. (Done.) **Reinsurance bad debt** (`[reinsurer-default-pnl]`,
   decision 9): `Book::panel` and the `reinsurance bad debt` row.
   Validation in `validation/tests/aggregate_reinsurer_default_pnl.rs`:
   over equal-probability quantile atoms of the lognormal gross loss of
   `reinsurer_default.csv`, the row's mean matches every one-panel
   `credit_loss_mean` there (independent, collateral, two reinsurers,
   the factor at `rho = 0.5`) to `1e-7` relative on 200,000 atoms, the
   error shrinking as the grid refines; every face's margin agrees at
   every atom, and the ledger's identities hold at every atom and in
   every `κ` column to `1e-12`; a probability of 0 books nothing, one of
   1 books `(1 - R)(E - C)^+` exactly, and one collateral nets a
   reinsurer's exposure across both layers. Python and R bind it as
   `Book(..., panel=)` and `pnl_book(panel = )` (#1229), booking the
   rows of item 9 below on every face and on both occurrence ledgers.

9. (Done.) **Bad debt by cover and on the occurrence ledgers** (#1221,
   decision 9): the walk and the peels split the row over the covers by
   decision (f), each cover's `<cover> bad debt` leg in its own group;
   `occurrence_ledger` takes a panel whose lines agree exactly across
   the occurrence tier, and refuses a negative or non-finite cession;
   the stitched `occurrence_peel` takes one whose bad debt is a fixed
   multiple of each layer's recovery where every row stays exact (the
   review of #1226). Validation in
   `validation/tests/aggregate_reinsurer_default_pnl_layers.rs`: each layer's
   leg against decision (f) by hand and, at a certain default,
   `Panel::apply`'s credit loss by layer year by year to `1e-12`, the
   same on both peels; the occurrence ledger by hand on a joint source,
   and against an event set simulated through the occurrence tier, the
   aggregate cover and `Panel::apply` (exact at a certain default,
   within four standard errors of 20,000 years with the factor); the
   stitched peel's legs as `beta` times their recovery rows, its mean
   against the occurrence ledger over `occurrence_source` to `1e-6`, its
   means footing to `1e-12`, one claim of 1 fully ceded at `beta = 0.5`
   as a margin of 9.5 with no spread, Poisson(2) claims on a grid of 4
   points footing against the plain margin, and its refusals; the
   review's counterexamples (lines of 0 and `1e-10` on a cession of
   `1e12`, a negative cession, a premium labelled as a bad debt leg) as
   refusals.

## Validation

Targets come from `aggregate` 1.0.1 (`uv run --python 3.12 --with
aggregate==1.0.1`), written by a script per PR into
`validation/reference/`, at `1e-12` on exact discrete cases and at the
FFT's tolerance on continuous ones, with the source `(x, p)` taken from
`aggregate` when the engine's grid matters (example 5). The cases, with
the numbers a first run gave (2026-10-14):

- **Example 1**, plain: `build('pnl Ex1 10 premium less agg Ex1e 2
  claims dsev [1 2 4] [.5 .3 .2] fixed less 10% premium expense', log2=6,
  bs=1)`. Margin `EX` 5.2, `SD` 1.60623784, skew −0.7181304929, `P01`,
  median, `P99` 1, 6, 7. `κ01…κ99` of the loss −8, −6, −6, −5, −3, −2,
  −2, −2, −2 and of the margin 1, 3, 3, 4, 6, 7, 7, 7, 7. The result's
  atoms (9 less the loss) 1, 3, 4, 5, 6, 7 with probabilities 0.04, 0.12,
  0.2, 0.09, 0.3, 0.25; `q` at 0.01, 0.05, 0.5, 0.99 is 1, 3, 6, 7; `tvar` at 0.01, 0.5,
  0.9 is 5.242424242, 6.5, 7.
- **Example 2**, a hand-built ledger on `x = [0, 10, 20, 50]`, `p = [.4,
  .3, .2, .1]`: `Gross` sells a premium `clip(5 + 1.1x, 12, 40)` against
  the loss `x` and LAE `0.05x`; `XL` buys for a premium of 4 a recovery
  `clip(x − 15, 0, 25)` with a commission 0.4. Gross margin 6.4 (`SD`
  6.967065379), XL −0.1 (7.433034374), net 6.3 (2.913760457); net `κ`
  1.9, 1.9, 1.9, 1.9, 7.4, 8.4, 8.4, 8.9, 8.9; gross premium `κ` 16, 16,
  16, 16, 27, 12, 12, 40, 40 (not monotone); the result's atoms 1.9, 7.4,
  8.4, 8.9 with 0.3, 0.2, 0.4, 0.1, `tvar(0.5)` 8.5. Ratios over all: P
  15, L 8.5, E 0.2, M 6.3, the mean loss ratio 0.4498792271.
- **Example 2b**: one seller with consideration 20 and the loss `1.03x`
  on a step of 4: loss `EX` −12.36, rebucketed on −52 to 0 by 4 with
  0.0875 at −52, 0.0125 at −48 and 0.4 at 0; the validation error
  1.8e-15.
- **Example 2c**, a level set: premium 30 at `x = 20`, else 10, against
  the loss `x`. Margin `EX` 2, `SD` 14.69693846; `κ50` premium 16.6667,
  loss −6.6667, margin 10 (atoms 0 and 20 share the result 10).
- **Example 3a**, the walk through an aggregate cover: `'xpnl Ex3 10
  premium less agg Ex3e 2 claims dsev [1 2 4] [.5 .3 .2] fixed aggregate
  net of 3 xs 5 deposit 1 cede 10% less 10% premium expense'` (log2=6,
  bs=1). The cover's recovery `EX` 0.24, its margin −0.66 (`SD`
  0.6499230724), the net 4.54 (`SD` 1.21095004), the impact −0.66; net
  `κ` 3.1, 3.1, 3.1, 3.1, 5.1, 6.1, 6.1, 6.1, 6.1.
- **Example 3b**, the same program as `pnl`: net premium 9, net loss
  −3.56, commission 0.1, expense −1, margin 4.54; its `κ75` is 5.1, not
  the walk's 6.1, because of the last-bit tie of decision 2.
- **Example 4**, an occurrence cover: `'xpnl Ex4 20 premium less agg Ex4e
  2 claims dsev [1 2 4] [.5 .3 .2] occurrence net of 2 xs 2 deposit 2
  cede 25% poisson less 10% premium expense'` (log2=6, bs=1; the joint is
  64 × 32). Gross margin 14.2 (`SD` 3.130495168), recovery `EX` 0.8, the
  cover's margin −0.7, net 13.5 (`SD` 2.236067977); loss `κ01`
  −11.80204592, `κ50` −3.685714286; net `κ` 7.5, 9.5, 10.5, 12.5, 13.5,
  15.5, 16.5, 16.5, 16.5.
- **Example 5**, continuous: `'pnl Ex5 1000 premium less agg Ex5e 10
  claims sev lognorm 50 cv 1.5 poisson less 5% loss expense as LAE 25%
  premium expense as Acq'` (log2=12, bs=1). Loss `EX` −499.8136106 (`SD`
  283.4317877; the engine's mean 499.885 over a mass of 0.99998,
  rescaled), LAE −24.99068053, Acq −250, margin 225.1957088 (`SD`
  297.6033771, skew −1.663950107); margin `κ01`, `κ50`, `κ99` −756.75,
  281.7, 659.7; `q(0.005)` −968.85, `cdf(0)` 0.1802988921.
- **`pnl_program`**: `agg … 10 claims sev lognorm 50 cv 1.5 poisson`
  gives a premium of 714 (499.885 / 0.7) and expenses of 25% of premium;
  with `occurrence net of 200 xs 100` and `aggregate net of 500 xs 1000`
  (log2=13) at `net_combined_ratio=.9, occ_combined_ratio=.6,
  agg_combined_ratio=.5`, a premium of 809 and deposits of 146 and 6.09
  on a first run; at `bs=1/8` the ladder gives 817, 145 and 16.29, the
  numbers PR 6a checks.
