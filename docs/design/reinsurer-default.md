# Design note: reinsurer default on a tower

Status: **Done** (#980; decisions (a) to (l) accepted by the user on
2026-11-24 as recommended; PRs 2 to 6 built, #980 done; default over a long
payout added in v0.5, `[reinsurer-default-payout]`, set-off,
`[reinsurer-default-setoff]`, and tail dependence,
`[reinsurer-default-tail]`. Decision (i) records shared default draws
under #1395.) · v0.4 ·
Depends on: `aggregate.md` (`Tower`, `EventSet`, the tower's simulated years
in parallel, #970), `predictive-distribution.md`, `rng.md` · Lane: Aggregate

## Goal

A tower's ceded recoveries are only worth what the reinsurers pay. Capital
models (Solvency II, rating agencies, internal models) take less than full
credit for a recovery because the reinsurer can default, and they want the
default to be likeliest in the years the recoveries are largest: a reinsurer
that pays a large share of an industry-wide catastrophe is the one most
likely to fail on it (wrong-way risk).

This note adds three things to `prospicio-aggregate`:

1. A **panel**: the reinsurers on the tower, each with a one-year
   probability of default, a recovery rate and collateral, and each one's
   signed line on each layer.
2. A **default overlay** on a tower's simulated years: each year draws which
   reinsurers default, with the probability of default rising with the
   year's loss when asked, and gives the recoveries net of the credit loss,
   the credit loss by layer and by reinsurer, and the net loss after
   default, as a `PredictiveDistribution` that feeds `capital(...)` and
   the risk measures directly.
3. **Solvency II helpers**: the standard formula's counterparty default
   module for type 1 exposures (Delegated Regulation (EU) 2015/35, Articles
   192, 199, 200 and 201), as pure functions.

Out of scope for #980, kept as Next items: default during a long payout
(cumulative probabilities of default over a recovery pattern; since done,
"Over a long payout" below and decision (e)), the set-off of premiums owed
to a reinsurer against its recoveries (since done, "Set-off" below and
decision (c)), a structural model in which a
reinsurer fails when its own share of an industry loss exceeds its
capital (since done, `reinsurer-default-structural.md`), copulas with
tail dependence for the systematic factor (since done, "Tail dependence"
below and decision (n)), a
"reinsurance bad debt" row in the P&L ledger (`pnl.md`; since done,
`pnl.md` decision 9), and the panel in the tower's JSON (and so in the
JavaScript and Excel front ends; since done for JavaScript, Python and
R, decision (m)).

## What exists

- `Tower::apply(&EventSet)`, `apply_aggregate`, `apply_annual` and
  `apply_term` return a `PredictiveDistribution` with dims
  `["kind", "layer"]` (plus label dims, or `"year"` for a term): the gross
  loss, each layer's ceded loss, the net loss (`net = gross - sum of ceded`
  in every year) and the annual terms. Simulation `i` of the result is
  year (or path) `i` of the input.
- The tower draws no random numbers; all of them come from the events
  (`StreamRng::new(seed, i)` per year, `rng.md`). PR #1053 (#970) fills the
  years in parallel, each row from its own inputs only, so the result has the
  same bits on any number of threads; its test is
  `validation/tests/aggregate_tower_threads.rs`.
- `Layer::share` is a single participation figure (the placed share); there
  is no reinsurer, panel or rating anywhere in the crates. Nothing in the
  repository models counterparty default or the Solvency II counterparty
  module.
- `prospicio_math::special` has `norm_cdf`, `norm_quantile` and
  `bivariate_norm_cdf`, which are all a one-factor Gaussian model needs.
- `prospicio_prob::capital` allocates capital over a
  `PredictiveDistribution`'s components (Euler, covariance, Shapley and
  others).

## The model

Write `X_{l,i}` for layer `l`'s ceded loss in year `i` (the tower's
`("ceded", l)` component, after `Layer::share`), and `s_{r,l}` for
reinsurer `r`'s signed line on layer `l`, as a fraction of the layer's
ceded loss. Reinsurer `r`'s exposure in year `i` is

    E_{r,i} = sum over l of s_{r,l} X_{l,i},

its exposure at default after collateral `C_r` is `(E_{r,i} - C_r)^+`, and
if it defaults in year `i` the cedant loses

    L_{r,i} = (1 - R_r) (E_{r,i} - C_r)^+,

where `R_r` is the recovery rate (the share of the uncollateralised amount
recovered from the estate). The recoveries after default are
`sum over r of (E_{r,i} - L_{r,i} D_{r,i})`, where `D_{r,i}` is 1 if
reinsurer `r` defaults in year `i`, and the net loss after default is the
net loss plus `sum over r of L_{r,i} D_{r,i}`.

### Who defaults: one systematic factor

Reinsurer `r` defaults in year `i` when

    sqrt(rho_r) Z_i + sqrt(1 - rho_r) eps_{r,i} < Phi^{-1}(p_r),

with `p_r` its one-year probability of default, `eps_{r,i}` independent
standard normals, and `Z_i` one systematic factor per year shared by every
reinsurer (Vasicek's one-factor model). Given `Z_i = z` the reinsurers
default independently, each with

    p_r(z) = Phi((Phi^{-1}(p_r) - sqrt(rho_r) z) / sqrt(1 - rho_r)),

and since `Z_i` is standard normal, `E[p_r(Z)] = p_r`: the correlation moves
defaults into the bad years without changing how often a reinsurer
defaults. Two reinsurers default together with probability
`Phi_2(Phi^{-1}(p_r), Phi^{-1}(p_s); sqrt(rho_r rho_s))`.

Wrong-way risk ties `Z_i` to the year's loss: `Z_i = -Phi^{-1}(U_i)`, where
`U_i` is the rank of a driver in year `i` among all years, so the worst year
has the most negative factor and the highest probability of default. The
driver is the year's gross loss unless the caller gives one per year (an
industry loss, say, aligned with the simulation index). `rho_r = 0` for
every reinsurer gives independent default, and the draws are then the same
uniforms, so an independent run and a correlated run differ only where the
correlation moves a default.

The rank is made exactly uniform even with ties (many years with no loss
tie at zero): with `b_i` years strictly below year `i`'s driver and `t_i`
years tied with it (itself included), `U_i = (b_i + v_i t_i) / n`, with
`v_i` uniform from year `i`'s own stream. Without ties this is the usual
randomised rank, and in either case `U_i` is uniform on (0, 1) over the
years (each tie group fills its own interval `(b_i / n, (b_i + t_i) / n)`),
so `Z_i` is standard normal and the mean probability of default stays
`p_r`. `v_i` comes from `StreamRng::next_open01`, so `U_i` is strictly
inside (0, 1) and `Z_i` is finite; `p_r(z)` is taken as exactly `p_r` when
`rho_r = 0`.

### Over a term

In `apply_term`'s result a row is a path of `T` years. A default is final:
a reinsurer that defaults in year `t` of a path stays in default for the
rest of the path, and each later year's exposure is lost at `1 - R_r` too.
Collateral is held once per path and used up: in each year in default the
collateral still held is set against that year's exposure, and whatever it
covered is gone for the later years. Each year's factor comes from that
year's driver ranked among all path-years (a driver given for a term is
path-major, `n_paths * T` values, year `t` of path `j` at `j * T + t`), and
the draws come from one stream per path, year after year: `v` and the
reinsurers' uniforms for year 1, then for year 2, and so on. A reinsurer
already in default still draws, so the draws do not depend on the path's
history.

### Over a long payout

`Panel::apply_payout` (`[reinsurer-default-payout]`) takes a one-year
result and a `Payout`: each layer's ceded loss from the year, `X_l`, is
paid over settlement periods `k = 1..=K` by non-negative shares `w_lk`
that sum to 1 (one pattern for every layer, and a layer's own where given;
shorter patterns padded with zeros). Period 1 is the year of the losses.
A reinsurer pays its shares in full in each period before it defaults; if
it first defaults in period `k` it owes what is still unpaid on all its
layers,

`E_k = sum over l of s_l X_l T_lk`, with `T_lk = (sum over m >= k of w_lm) / (sum over m of w_lm)`

(`T_l1 = 1`, so `E_1` is the one-year exposure). A pattern sums to 1 only
to 1e-9, so the tails are divided by the pattern's own sum (both summed
from the last period back): then `1 = T_l1 >= T_l2 >= ... >= 0`, a period
after only zero shares owes everything exactly, and a default never loses
more than the ceded loss. `s_l X_l` is multiplied before `T_lk`, so a tiny
line and tail on a huge loss do not underflow; and a layer's credit loss
is capped at its ceded loss against rounding (decision (b)). The collateral, untouched
until then, covers up to `E_k`, and the credit loss is
`(1 - R) (E_k - C)^+`, split over the layers in proportion to
`s_l T_lk X_l` (decision (f)). A reinsurer defaults at most once.

Period 1 draws exactly as `Panel::apply` does: the factor from the year's
rank, `v_i` then one uniform per reinsurer from stream
`DEFAULT_STREAM + i`. Each later period then draws from the same stream,
in order, one uniform `u_k` for its own factor `Z_k = -Phi^{-1}(u_k)`, then
one uniform per reinsurer in panel order, a reinsurer already in default
drawing too, so the draws never depend on the year's history; a reinsurer
still solvent defaults when its uniform is below `p_r(Z_k)`. This gives
four properties at once:

1. With one period (every pattern `[1.0]`) nothing more is drawn, and
   `apply_payout` and `by_reinsurer_payout` are `apply` and
   `by_reinsurer` bit for bit (provenance included: `default_payout` is
   recorded only with more than one period).
2. `Z_k` is standard normal, so `E[p_r(Z_k)] = p_r`: a reinsurer still
   solvent defaults in each later period with its one-year probability,
   first defaults in period `k` with probability `(1 - p)^{k-1} p` and is
   in default by period `K` with probability `1 - (1 - p)^K`, while
   reinsurers defaulting in the same period keep the Vasicek correlation
   `sqrt(rho_r rho_s)`.
3. The wrong-way risk is in period 1 alone: the later factors are
   independent of the year's loss (the run-off economy is not the year's
   catastrophe), so `P(first default in k | year) = (1 - pbar_i)
   (1 - p)^{k-2} p` for `k >= 2`, with `pbar_i` period 1's probability
   given the year's rank.
4. Each year depends only on its own stream and the ranks computed once
   before the years, so the result has the same bits on any number of
   threads.

`by_reinsurer_payout` has `by_reinsurer`'s components: the credit loss
over all periods, the exposure after collateral, `(E_k - C)^+` in the
period of default and `(E_1 - C)^+` if there is none, and `default`, 1
when the reinsurer defaults in any period, even one in which it owes
nothing. Since period 1 draws as `by_reinsurer` does, the payout's
`default` less `by_reinsurer`'s with the same seed is the defaults in the
later periods. A payout over a term's paths is not offered: `apply_payout`
refuses a term as `apply` does.

### Set-off

A reinsurer that defaults is still owed what the cedant has not yet paid
it: a reinstatement premium triggered by the year's losses, an instalment
of premium not yet due, a swing-rated premium adjusted after the year.
Where the contract or the insolvency law allows it, the cedant sets that
off against what the reinsurer owes, and loses only the difference.
`Panel::setoff(Setoff)` (`[reinsurer-default-setoff]`, decision (c))
makes every method that applies the panel do so.

On layer `l` in year `i`, the cedant owes the layer's reinsurers

`P_l = (U_l + RP_l + (W_l - D_l)^+ - K_l)^+`,

an amount for the placed share, as the ceded loss `X_l` is, of which
reinsurer `r` is owed `s_rl P_l`:

- `U_l`, premium unpaid when the reinsurer defaults,
  `Setoff::unpaid_premium(layer, amount)`. The fixed premium has no
  component in the tower's result, and one paid at inception is not owed,
  so it is the caller's to give;
- `RP_l`, the year's `("reinstatement_premium", l)`, counted with
  `reinstatement_premiums()`;
- `W_l`, the year's `("swing_premium", l)`, counted with
  `swing_premiums()`. The tower's swing premium is the whole year's
  premium, not an adjustment, so `D_l`, the part already paid
  (`swing_paid(layer, amount)`), comes off it; a swing premium below what
  was paid owes nothing;
- `K_l`, what the reinsurers give back out of premium or the broker keeps
  of it: the year's `ceding_commission`, `brokerage`, `profit_commission`
  and `no_claims_bonus` on the layer, each counted with its own method
  (`ceding_commissions()` and so on). The tower computes each on the
  year's whole premium, so a commission settled at inception with the
  deposit is not counted.

Nothing is counted unless asked for. A component the result does not
have counts as 0; a deal's own commission or brokerage, keyed by the
deal's name rather than a layer's, is not read. `P_l` is never negative:
what the reinsurers owe the cedant beyond the premium (a profit commission
above the premium still owed) is a debt of theirs the panel does not
model, so a set-off can lower a credit loss but never raise it.

The set-off then reduces the exposure before the collateral, which still
covers what is left (decision (d)):

- `Setoff::per_layer()`: each layer's debt against that layer's recovery
  alone, the contract-by-contract right a treaty gives without a
  cross-contract offset clause, `E_r = sum over l of s_rl (X_l - P_l)^+`,
  and the credit loss split in proportion to `s_rl (X_l - P_l)^+`;
- `Setoff::counterparty()`: all of a reinsurer's debts against all its
  recoveries, as an insolvency's mutual-debts set-off nets them,
  `E_r = (sum over l of s_rl X_l - sum over l of s_rl P_l)^+`, and the
  credit loss split in proportion to `s_rl X_l`, since the set-off belongs
  to no layer.

Either way the credit loss is `(1 - R_r) (E_r - C_r)^+`, at most
`s_rl X_l` on each layer, so `0 <= credit_loss_l <= X_l`, `recovered_l >=
0` and the layers' credit losses sum to the reinsurers'. Over a term each
year's debts are set off against that year's recoveries, and `U_l` is owed
in every year, each year being a year of cover with its own premium; the
collateral each year uses up is what covered the exposure after the
set-off. Over a long payout the year's premiums are settled by the end of
period 1, so only a default in period 1 has a set-off, and a later
period's exposure is what it was. The set-off moves no random draw:
`by_reinsurer`'s `default` is the same with and without it, and with
nothing owed (no premiums in the result, nothing given) the result is the
panel's without a set-off, bit for bit, apart from the provenance
parameter `default_setoff`. The terms of `P_l` are summed with
compensation (Knuth's two-sum, each addition's rounding error kept), so
a reinstatement premium and a commission of `2^54` that cancel leave an
unpaid premium of 1 owed, where a plain sum rounds `1 + 2^54` to `2^54`
first.

```rust
let panel = Panel::new(reinsurers)?
    .line("Re A", "1m xs 1m", 0.5)?
    .line("Re B", "1m xs 1m", 0.5)?
    .setoff(
        Setoff::counterparty()
            .reinstatement_premiums()
            .ceding_commissions()
            .unpaid_premium("1m xs 1m", 75_000.0)?,
    );
let after = panel.apply(&years, seed)?;
```

The P&L ledger's bad debt (`Book::panel`, `pnl.md` decision 9) reads no
premiums from the covers, so a book refuses a panel with a set-off with
an error rather than leave it out silently.

### Tail dependence

The Gaussian factor has no tail dependence. That does not mean a
reinsurer's probability of default given a bad year falls back to its
average: for `0 < p < 1` and `rho > 0`, `Phi((Phi^{-1}(p) - sqrt(rho) Z) /
sqrt(1 - rho))` tends to 1 as `Z -> -inf` (`U -> 1`). It is the joint
extreme-quantile limit, `P(Y_r < Phi^{-1}(q) | Y_0 < Phi^{-1}(q)) -> 0` as
`q -> 0`, a reinsurer's own worst `q` and the year's worst `q` becoming
independent. In practice, at realistic probabilities of default (0.05% to
1%) and `rho < 1`, the Gaussian factor's probabilities of default in the
1-in-100 or 1-in-200 catastrophe years are much lower, and joint defaults
of several reinsurers far rarer, than under a Student t or Clayton copula
with positive tail dependence, while the history of reinsurer failures
after catastrophes is of defaults clustering in the very worst years. In
the validation's panel, Re A (`p = 0.05`, `rho = 0.3`) defaults in the
worst 1% of years with probability 0.413 under the Gaussian, 0.635 under
a t with 3 degrees of freedom and 0.981 under a Clayton with `theta = 2`.
`Panel::factor` takes a `DefaultFactor` with upper tail
dependence instead (decision (n)), each keeping every reinsurer's one-year
probability of default and the year's rank `U_i` as the link to the
losses. With `s_i = 1 - U_i`:

- **Student t** (`DefaultFactor::student_t(nu)`; Schönbucher 2003,
  Krvavych 2009). Reinsurer `r`'s latent variable is `Y_r = (sqrt(rho_r)
  Z + sqrt(1 - rho_r) eps_r) / sqrt(W)`, `W` Gamma(`nu / 2`, rate `nu / 2`),
  so each `Y_r` is a `t_nu` variable and it defaults when `Y_r <
  t_nu^{-1}(p_r)`. The year's factor is `Y_0 = Z / sqrt(W) = t_nu^{-1}(s_i)
  = y_i`, so the year's rank and the reinsurers are in a t copula, at
  correlation `sqrt(rho_r)` with the rank and `sqrt(rho_r rho_s)` between
  reinsurers, with upper tail dependence `2 t_{nu+1}(-sqrt((nu + 1)(1 -
  sqrt(rho)) / (1 + sqrt(rho))))` with the rank. Given `y_i`, `W` is
  Gamma(`(nu + 1) / 2`, rate `(nu + y_i^2) / 2`), so the year draws `G_i`
  Gamma(`(nu + 1) / 2`, 1), sets `W_i = 2 G_i / (nu + y_i^2)`, and reinsurer
  `r` defaults with probability

      p_r(y_i, W_i) = Phi(sqrt(W_i) (t_nu^{-1}(p_r) - sqrt(rho_r) y_i) / sqrt(1 - rho_r)),

  whose average over `G_i` is the conditional t, `t_{nu+1}((t_nu^{-1}(p_r)
  - sqrt(rho_r) y_i) sqrt((nu + 1) / ((1 - rho_r)(nu + y_i^2))))`, and over
  the years `p_r`. `rho_r = 0` is independent default, as under the
  Gaussian factor, even though the year still draws `G_i`. As `nu` grows
  the factor tends to the Gaussian.
- **Clayton** (`DefaultFactor::clayton(theta)`; Marshall and Olkin 1988).
  The year draws a frailty `G_i` Gamma(`1 / theta + 1`, 1), and every
  reinsurer defaults with probability `exp(-G_i s_i^theta (p_r^{-theta} -
  1))`: `Lambda = G_i s_i^theta` is the Gamma(`1 / theta`, 1) frailty of an
  exchangeable Clayton copula given that its first variable is `s_i`, so
  the probability averages to `dC(s_i, p_r) / ds` over `G_i`, to `p_r`
  over the years, and two reinsurers default together with probability
  `C(p_r, p_s) = (p_r^{-theta} + p_s^{-theta} - 1)^{-1/theta}`. The upper
  tail dependence between the year's loss and a default is
  `2^{-1/theta}`, Kendall's tau `theta / (theta + 2)`. `theta` is the
  panel's one dependence parameter: the reinsurers' correlations are not
  used, and no reinsurer defaults independently.

A long payout's later periods (`Panel::apply_payout`) draw a factor of
their own, independent of the year's rank: under a t factor `u` for `Z =
-Phi^{-1}(u)`, then `Lambda` Gamma(`nu / 2`, 1) for `W = 2 Lambda / nu`, a
reinsurer defaulting with probability `Phi((sqrt(W) t_nu^{-1}(p_r) -
sqrt(rho_r) Z) / sqrt(1 - rho_r))`; under a Clayton factor a frailty
`Lambda` Gamma(`1 / theta`, 1), a reinsurer defaulting with probability
`exp(-Lambda (p_r^{-theta} - 1))`. Each keeps `p_r` in every period and
the copula between reinsurers within it.

Random numbers: the year draws `v_i` for the rank, then `G_i` by Marsaglia
and Tsang's method (`prospicio_prob::Gamma`, a normal and a uniform per
attempt, and below shape 1 a draw at the shape plus 1 then one more
uniform), then one uniform per reinsurer; a later period draws `u` (t only)
then `Lambda`, then one uniform per reinsurer. `DefaultFactor::Gaussian`,
the default, draws exactly as before, so every result without a factor is
unchanged bit for bit; a tail factor adds the provenance parameter
`default_factor`.

Numerics, each case tested so that no finite positive parameter gives NaN:

- A gamma variate below shape 1 underflows to 0 for much of its mass (the
  later periods' Gamma(`1 / theta`) at `theta = 200`, Gamma(`nu / 2`) at
  small `nu`), and a frailty of 0 would default every reinsurer. The draw
  is kept in logs, `ln G + ln V / shape` for the boost `G V^{1/shape}`.
- The Clayton probability is `exp(-exp(ln G + theta (ln v - ln p_r) +
  ln(1 - p_r^theta)))` with `v` the rank's `s_i` or the boost's uniform:
  `s^theta` and `p^{-theta}` overflow at large `theta`, but in this form
  only the middle term can be infinite, giving 0 or 1, never `inf - inf`.
  `ln(1 - p^theta)` is taken from `expm1`, or as `ln(theta) + ln(-ln p)`
  when `theta ln p` underflows.
- `y_i^2` overflows when `nu` is small (`y_i` near `1e154` at `nu = 1e-3`),
  so `sqrt(W_i)` is `sqrt(2 G_i) / h` with `h = hypot(sqrt(nu), y_i)`, and
  the product is `sqrt(2 G_i) (q / h - sqrt(rho) y_i / h)` with `y_i / h`
  in [-1, 1]; an infinite quantile is kept at `±f64::MAX`.
- `student_t_quantile` reflects through `1 - p`, losing relative accuracy
  below about `1e-6` (18% to 67% off in the probability at `1e-16`,
  and below that the quantile of `1.1e-16`), so within `1e-6` of 0 or 1
  the panel bisects on the lower tail of `student_t_cdf`, which keeps
  it; and above `1e10` degrees of freedom, where `student_t_cdf` drifts
  (about `1e-3` relative at `1e12`), it takes the normal's quantile.
- `df` must be finite and at least 0.25, already four times heavier in
  the tails than the Cauchy (1 degree of freedom, no mean). There every
  quantile the panel takes, down to `2^-53` from either end of (0, 1), is
  below about `1e65` in size, so its square stays within `f64` with its
  relative accuracy, and the mixing variable's Gamma shapes stay at least
  1/8. Far below it the quantiles leave `f64`'s range and the later
  periods' mixing variable underflows: at `df = 1e-12`, `p = 0.01` and
  `rho = 0.3`, a reinsurer defaulted in 25% of the years in period 1 and
  84% by period 3, against 1% and 2.97%. `theta` must be finite and at
  least `f64::MIN_POSITIVE`, so `1 / theta` and the gamma shapes stay
  finite.
- At a huge `theta` the Clayton probability of default is 1 when `s` is
  below `p` and 0 when above, however close; `ln(s / p)` is taken as
  `ln_1p((s - p) / p)` when `s` is within a factor 2 of `p` (where `s - p`
  is exact, by Sterbenz's lemma), since `ln s - ln p` can round both logs
  to the same number one ulp apart and give 0.

The P&L ledger (`Book::panel`) averages the Gaussian factor over each
atom's ranks in closed form; with no bivariate t distribution function in
`prospicio-math` it refuses a panel with a t or Clayton factor, as it
refuses a set-off, rather than apply the Gaussian average to it. The
panel's JSON writes `"factor": {"kind": "student_t", "df": ...}` or
`{"kind": "clayton", "theta": ...}` for a tail factor, at panel version 3
and tower version 13 (decision (m)).

```rust
let panel = Panel::new(reinsurers)?
    .line("Re A", "1m xs 1m", 0.5)?
    .line("Re B", "1m xs 1m", 0.5)?
    .factor(DefaultFactor::student_t(4.0)?)?;
let after = panel.apply(&years, seed)?;
```

## API

```rust
/// A reinsurer on a panel.
#[non_exhaustive]
pub struct Reinsurer {
    pub name: String,
    /// One-year probability of default, in [0, 1].
    pub probability: f64,
    /// Share of the uncollateralised exposure recovered on default, in [0, 1].
    pub recovery: f64,
    /// Collateral held against this reinsurer, across all its layers, >= 0.
    pub collateral: f64,
    /// Loading on the systematic factor, in [0, 1); 0 is independent default.
    pub correlation: f64,
}

impl Reinsurer {
    pub fn new(name: &str, probability: f64, recovery: f64) -> Result<Self>;
    pub fn collateral(self, amount: f64) -> Result<Self>;
    pub fn correlation(self, rho: f64) -> Result<Self>;
}

/// The reinsurers on a tower and their signed lines.
pub struct Panel { /* reinsurers, lines by (reinsurer, layer), driver */ }

impl Panel {
    pub fn new(reinsurers: Vec<Reinsurer>) -> Result<Self>;
    /// Reinsurer `reinsurer` writes `line` of layer `layer`'s ceded loss.
    pub fn line(self, reinsurer: &str, layer: &str, line: f64) -> Result<Self>;
    /// Rank the years by this driver instead of the gross loss: one value
    /// per year, or over a term one per path-year, path-major.
    pub fn driver(self, by_year: Vec<f64>) -> Result<Self>;
    /// The systematic factor ("Tail dependence"): Gaussian by default, or
    /// `DefaultFactor::student_t(nu)` or `DefaultFactor::clayton(theta)`.
    pub fn factor(self, factor: DefaultFactor) -> Result<Self>;
    pub fn factor_model(&self) -> DefaultFactor;
    /// A one-year result (`apply`, `apply_aggregate`, `apply_annual`) after default.
    pub fn apply(&self, tower: &PredictiveDistribution, seed: u64)
        -> Result<PredictiveDistribution>;
    /// A term's paths (`apply_term`, `apply_aggregate_term`) after default.
    pub fn apply_term(&self, tower: &PredictiveDistribution, n_years: usize, seed: u64)
        -> Result<PredictiveDistribution>;
    /// `by_reinsurer` over a term's paths, from `apply_term`'s draws.
    pub fn by_reinsurer_term(&self, tower: &PredictiveDistribution, n_years: usize,
        seed: u64) -> Result<PredictiveDistribution>;
    /// Credit loss, exposure and default by reinsurer, from the same draws.
    pub fn by_reinsurer(&self, tower: &PredictiveDistribution, seed: u64)
        -> Result<PredictiveDistribution>;
    /// A one-year result after default over a long payout ("Over a long
    /// payout"); one period is `apply` bit for bit.
    pub fn apply_payout(&self, tower: &PredictiveDistribution, payout: &Payout,
        seed: u64) -> Result<PredictiveDistribution>;
    /// `by_reinsurer` over a long payout, from `apply_payout`'s draws.
    pub fn by_reinsurer_payout(&self, tower: &PredictiveDistribution,
        payout: &Payout, seed: u64) -> Result<PredictiveDistribution>;
}

/// Each layer's settlement pattern: shares by period, summing to 1.
pub struct Payout { /* private */ }
impl Payout {
    pub fn new(pattern: Vec<f64>) -> Result<Self>;                 // every layer
    pub fn layer(self, layer: &str, pattern: Vec<f64>) -> Result<Self>; // one layer's own
    pub fn periods(&self) -> usize;                                // the longest pattern
}

/// Solvency II, Delegated Regulation (EU) 2015/35.
pub mod solvency2 {
    pub fn probability_by_step(step: u8) -> Result<f64>;          // Art 199(2)
    pub fn probability_by_ratio(scr_ratio: f64) -> Result<f64>;   // Art 199(3)
    /// `lgd_share` is 0.5, or 0.9 for a counterparty with 60 % or more of
    /// its assets collateralised; `factor` is F, or in the 90 % case F'
    /// (F''' from 2027-01-30, Delegated Regulation (EU) 2026/269).
    pub fn reinsurance_lgd(recoverables: f64, risk_mitigation: f64,
        collateral: f64, lgd_share: f64, factor: f64) -> Result<f64>; // Art 192(2)
    pub fn type1(exposures: &[(f64, f64)]) -> Result<Type1>;       // Arts 200, 201
}
```

`Panel::apply` takes the tower's one-year result and returns it, its
components copied bit for bit, with these components added (`apply_term`
does the same for a term's paths, with the year as the last key of each
new component, as `apply_term`'s own components have it). A term and a
one-year result labelled by `year` have the same dims, so the term has an
entry point of its own rather than being guessed from the shape:

| Component | Meaning |
|---|---|
| `("credit_loss", l)` | the credit loss on layer `l` (decision (f)) |
| `("recovered", l)` | layer `l`'s ceded loss less its credit loss |
| `("net_after_default", "retained")` | the net loss plus the year's credit loss |

On a labelled result the three new kinds go under the label `""` in every
label dim, as the annual terms do: collateral nets across labels, so the
credit loss has no split by label without a further rule, and
`net_after_default` is the total over labels. The three kind names join
`RESERVED` (`deal.rs`), so no deduction can take them.

`ceded` and `net` are left as they are, so `net = gross - sum of ceded`
still holds, and the new kinds sit beside them: `select("kind",
"net_after_default")` is the cedant's loss after default, and
`select("kind", "credit_loss")` feeds `capital(...)`. `by_reinsurer` gives
dims `["kind", "reinsurer"]` with `credit_loss`, `exposure` (after
collateral) and `default` (0 or 1) for each reinsurer, from the same draws
as `apply` with the same seed.

As built in PR 2 (`crates/prospicio-aggregate/src/reinsurance/panel.rs`),
where the note left a choice open: `credit_loss` and `recovered` come for
every layer of the input, in its order, not only the layers the panel
names (zero credit loss, and the ceded loss recovered in full, on a layer
the panel does not name), so `recovered` summed over layers is the total
recovered. The lines are checked against the result when the panel is
applied (a layer the result does not have, a named layer's lines not
summing to 1, a driver of the wrong length), since a panel is built
before it meets a tower. `apply` refuses a result a panel was already
applied to, and a term's paths (a `"year"` dimension with integer years)
until `apply_term` exists; this check reads the result's shape, so it does
not catch a one-year result labelled by year, whose labels are text. The
draw of `U` is kept below 1 and a probability of default of 1 defaults on
any uniform, since `StreamRng::next_open01` can return exactly 1.0 (with
chance about `2^-53`). The provenance also records the driver
(`default_driver`) and each reinsurer's terms and lines
(`reinsurer:<name>`), and `Panel::reinsurers` lists the panel.

As built in PR 4 (`crates/prospicio-aggregate/src/solvency2.rs`, the
public module `prospicio_aggregate::solvency2`, its items not re-exported
at the crate root since their names are generic), where the note left a
choice open: `probability_by_ratio` takes the ratio as a fraction (1.5 for
150 %), so a ratio given in percent lands above 1.96 and gives 0.01 %; it
refuses NaN and a negative ratio, and returns the table's own numbers
exactly at its points. `reinsurance_lgd` accepts any share and factor in
[0, 1] rather than only 0.5 or 0.9 and the factors of Art 197(7), so that
an amendment or a supervisor's reading of F' needs no new version; the
regulatory values are documented on it. It refuses recoverables or `RM_re`
that are not finite and negative collateral, and floors the result at 0.
`type1` groups by exactly equal probabilities of default (the result does
not depend on how a group is split, since `V_inter` is bilinear in the
groups' totals), refuses a probability outside [0, 1] or a negative or
infinite loss given default, and returns `Type1 { v_inter, v_intra, sigma,
total_lgd, scr }` (`#[non_exhaustive]`). No exposures, or only ones with a
probability of 0 or 1, give `sigma = 0` and a charge of 0. The Solvency II
cases are in a file of their own, `reinsurer_default_solvency2.csv`, from
the same generator: the panel's test reads every row of
`reinsurer_default.csv` as one tower. Python binds them as
`prospicio.reinsurance.solvency2_probability_by_step`, `_by_ratio`,
`solvency2_reinsurance_lgd` (share 0.5 and factor 1 by default) and
`solvency2_type1` (a list of `(pd, lgd)` pairs, returning
`Solvency2Type1`), R as `solvency2_probability_by_step()`, `_by_ratio()`,
`solvency2_reinsurance_lgd()` and `solvency2_type1(pd, lgd)` (a list), in
the reinsurance module files; PR 5 is left with the panel's bindings.

As built in PR 5 (the reinsurance module files of both bindings), where
the note left a choice open: Python binds `prospicio.reinsurance.Reinsurer(name,
probability, recovery, collateral=0.0, correlation=0.0)` and
`Panel(reinsurers)`, frozen like `Layer` and `Tower`, so the builders
return a new panel and take the crate's `with_` prefix:
`Panel.with_line(reinsurer, layer, line)` and `with_driver(by_year)` for
the Rust `line` and `driver`; `apply(result, seed=0)` and
`by_reinsurer(result, seed=0)` take and return a `PredictiveDistribution`,
and `Panel.reinsurers` lists the panel. R binds `reinsurer(name,
probability, recovery, collateral = 0, correlation = 0)` and
`reinsurer_panel(reinsurers)` as S7 classes, with `panel_line(panel,
reinsurer, layer, line)` (vectorised: equal lengths or length 1, one line
each), `panel_driver(panel, by_year)`, `apply_panel(panel, result, seed =
0)` and `panel_by_reinsurer(panel, result, seed = 0)`; the names carry
`panel` because R's namespace is flat. The seed defaults to 0 in both, as
`per_risk_inuring`'s does. The Python and R tests check the reference
file's means and default frequencies on stratified years (the gross loss
at the lognormal's quantiles `(i + 1/2) / n`, 100,000 of them), so the
only sampling error is the default draws', at five standard errors.

As built in PR 6 (`Panel::apply_term` and `Panel::by_reinsurer_term`
in `panel.rs`), where the note left a choice open: one core serves both
entry points, a one-year result being a path of one year, so `apply_term`
on a term of one year gives `apply`'s bits on that year (a unit test
checks it). `by_reinsurer_term` was added beside `apply_term` (dims
`["kind", "reinsurer", "year"]`, `by_reinsurer`'s components for each
year in turn): whether a reinsurer is in default cannot be read from the
credit loss in a year with no exposure, and the closed form below needs
it. Its `exposure` is the exposure after the collateral still held at the
start of the year, and its `default` is 1 in every year from the one the
reinsurer defaults in. Collateral is used only in years in default: in
such a year the collateral still held covers up to that year's exposure,
and what it covered is gone; before a default the collateral is untouched.
The new components come year by year after the input's, as the term's
own do (year 1's `credit_loss` by layer, `recovered` by layer and
`net_after_default`, then year 2's). `apply_term` refuses a result whose
dims are not exactly `["kind", "layer", "year"]`, whose years are not
exactly `1..=n_years`, a one-year result, and a driver without
`n_paths * n_years` values; `apply` refuses a term and names
`apply_term`. The provenance gains `default_term_years`, and
`default_streams` reads "3 << 62 plus the path". With a constant
probability `p` and independent default, a reinsurer is in default by
year `t` with probability `1 - (1 - p)^t`. With the factor this holds
only when the years' drivers are independent and identically
distributed: the ranks are taken over all path-years together, so a
driver that trends or changes in spread from year to year moves defaults
between years, and a driver correlated across a path's years moves one
path's factors together. Python binds `Panel.apply_term(result, n_years,
seed=0)` and `by_reinsurer_term`, R `apply_panel_term(panel, result,
n_years, seed = 0)` and `panel_by_reinsurer_term()` (after
`apply_tower_term()`), and R's `reinsurer_panel` gains a `reinsurers`
property returning the `reinsurer` objects, as Python's
`Panel.reinsurers`. The tests are the unit tests in `panel.rs`,
`aggregate_reinsurer_default_threads.rs` (terms on 1, 2, 3 and 8
threads) and `validation/tests/aggregate_reinsurer_default_term.rs`
(closed forms within four standard errors, with a power check against a
default that is not final), and new files in Python and R.

## Decisions

Accepted by the user on 2026-11-24 as the lane recommended them:

(a) *The panel is a value of its own, applied to the tower's result, not a
field of `Tower` or `Layer`.* A field would break the public structs
(`Tower` and `Layer` are not `#[non_exhaustive]`), bump the JSON format
(`serial.rs` version 10) and put default draws inside `push_year`, which
#1053 just made parallel. Applied to the result, the panel touches none of
#1053's code, leaves every tower without a panel bit-identical, and works
the same on `apply`, `apply_aggregate`, `apply_annual` and `apply_term`.
The cost is one extra pass over the result's rows, which is small beside
the tower. Alternative: a `Tower::panel` field with the draws in
`push_year`, breaking, which would only pay if a later feature needs the
default inside the year (a reinstatement not bought after a default, say).

(b) *A line is a share of the layer's ceded loss, and a layer's lines sum
to 1.* "Signed line" here is the line written on the slip, not a sign.
`Layer::share` already holds how much of the layer is placed, so the panel
splits what is placed: lines of one layer must sum to 1 (to 1e-9), or the
panel is rejected, which catches a slip copied wrong. Lines that sum to 1
only to 1e-9 (`0.5000000005` and `0.5`, or thirds written to ten places)
are divided by their sum before use, so the reinsurers on a layer never
owe more than it ceded; lines that sum to exactly 1 are used as written,
bit for bit. Rounding can still leave a layer's share of the credit
losses an ulp above its ceded loss: the layer is then cut to its ceded
loss and each reinsurer's credit loss on it by the same factor, so the
layers' credit losses, the reinsurers' (`by_reinsurer`) and the net
after default agree to rounding in every method. A layer the panel
does not name carries no credit risk (a captive, or a layer fully
collateralised outside the model). Alternative: lines as shares of the
whole layer, summing to `Layer::share`, which makes the panel depend on
the tower's shares.

(c) *Exposure is the ceded loss alone, unless the panel is given a
set-off.* Reinstatement premiums and commissions owed to a defaulted
reinsurer may be set off against its recoveries in practice, but whether
they can depends on the contract and the jurisdiction, so the default is
none, and `Panel::setoff` (`[reinsurer-default-setoff]`, "Set-off" above;
proposed by the lane in that PR, not among the decisions the user
accepted on 2026-11-24) asks for one. Its choices: the set-off is a field
of the panel, not an argument, so every method that applies the panel
sets off without a variant of each, and the JSON carries it (decision
(m)); it is per layer or across a reinsurer's layers (counterparty), the
caller's to choose, as the right is the contract's or the law's; each
component of the tower's result it reads is counted only when asked, and
the fixed premium unpaid and the swing premium already paid are given,
since the result has neither; what is owed on a layer is summed with
compensation, so large terms that cancel keep a small one, and clamped at 0
before it is set off, so a set-off never raises a credit loss and no layer
loses more than it ceded; over a term each year sets off its own debts,
over a long payout only period 1 does; and the P&L ledger refuses a panel
with a set-off.

(d) *Collateral is per reinsurer, netted once across all its layers*
(Article 190's single-name exposure, and how a trust or letter of credit is
usually held). A Solvency II "group" is the caller's to make one reinsurer.

(e) *One-year default at the year's level.* A reinsurer that defaults in a
year fails on all of that year's recoveries, as in the Solvency II one-year
view. Default part way through a long payout, with cumulative probabilities
over a recovery pattern, was Next item `[reinsurer-default-payout]`, now
`Panel::apply_payout` and `by_reinsurer_payout` with a `Payout` ("Over a
long payout" above): the patterns are an argument, not a field of the
panel, so the panel's JSON (decision (m)) is unchanged; period 1 is the
one-year view, drawn as `apply` draws it, and each later period draws a
fresh standard normal factor from the year's stream, so cumulative default
by period `K` is `1 - (1 - p)^K` and the wrong-way risk stays in the year
of the losses.

(f) *Credit loss by layer splits a reinsurer's loss over its layers in
proportion to its exposure on each:* layer `l` gets
`L_{r,i} s_{r,l} X_{l,i} / E_{r,i}` (0 when `E_{r,i} = 0`). Collateral
nets across layers, so some rule is needed, and this one makes the layers'
credit losses sum to the reinsurer's. With a set-off (decision (c)) the
exposure on each layer is after a per-layer set-off, `s_rl (X_l -
P_l)^+`, while a counterparty set-off, which no layer owns, leaves the
split in proportion to `s_rl X_l`. On labelled results the new kinds go
under the label `""`, as the annual terms do.

(g) *Wrong-way risk by one Gaussian factor ranked on the gross loss* (the
model above). It needs one number per reinsurer, keeps each reinsurer's
probability of default, and `rho = 0` is independent default. Alternatives
considered: a stress multiplier (`p` times `k` above a return period) is
simpler but changes the mean probability unless rescaled and has a jump; a
structural model (a reinsurer fails when its share of the industry loss
exceeds its capital) needs market shares and capital the cedant rarely has,
and is `StructuralPanel` (`reinsurer-default-structural.md`,
`[reinsurer-default-structural]`). The Gaussian factor has
no tail dependence; a t or Clayton factor is `Panel::factor` (decision
(n), `[reinsurer-default-tail]`).

(h) *Ties in the rank are broken at random within the tie* (the formula
above), so the factor is standard normal and the mean probability of
default is kept. Mid-ranks would shrink the factor's variance where many
years tie at zero.

(i) *Random numbers.* `Panel::apply` takes its own `seed`, and year `i`
draws from `StreamRng::new(seed, DEFAULT_STREAM + i)` with
`DEFAULT_STREAM = 3 << 62`, in this order: `v_i` for the rank, then one
uniform per reinsurer in panel order, drawn whether or not the reinsurer
has an exposure that year. Reinsurer `r` defaults when its uniform is below
`p_r(Z_i)`. The stream block keeps the draws apart from the events' own
streams (`i` for the year, `TIME_STREAM = 1 << 63` plus `i` for event
times) even when the caller passes the events' seed. The result keeps
the tower's stream records and the parameters `default_seed` and
`default_streams`. It appends a `reinsurer_default` source with scheme
`chacha20/reinsurer-default/v1` (#1395). Annual, term and payout views
all start row `i` at the same stream. An independent join checks the
panel as well as the losses and can detect shared defaults even with
different loss streams. A key used only for losses on one side and only
for defaults on the other remains valid. A single loss stream keeps its
original position on the parent. Manual annual losses with no stream
remain unknown, so the extra draw cannot imply a replay of those losses.
The order of draws is unchanged. It adds no sampler id:
`SAMPLERS` lists a model's draw order only once it changes (`rng.md`), and
the order above is documented here and in the module's doc. Each row
depends only on its index and the ranks, which are computed once before the
rows, so the result is the same on any number of threads (#1053's rule).
Over a term the stream is the path's, and the years draw in order.
`rng.md` rule 4 prefers seeds derived by a label hash, which `prospicio-core`
does not have; the stream block follows `TIME_STREAM`'s precedent and needs
no change to the shared crate.

(j) *Probabilities of default are inputs.* The library ships only the
Solvency II table (`solvency2::probability_by_step` and `_by_ratio`, the
regulation's own numbers). Agency default studies change every year and
are not ours to pin.

(k) *Solvency II helpers are pure functions with every input explicit*: the
best estimate of recoverables, the risk-mitigating effect `RM_re` and the
risk-adjusted collateral are the caller's (the library has no standard
formula underwriting SCR to compute `RM_re` from), and the factor of
Article 197(7) is an argument (F is 100 % or 50 %; F' is 100 % or 18 %, a
figure EIOPA Q&A 3119 questions, until 2027-01-29, and from 2027-01-30
Delegated Regulation (EU) 2026/269 puts F''' of 100 % or 90 % in its
place), as is the share, 50 % or the 90 % of a
counterparty with 60 % or more of its assets collateralised.
`probability_by_ratio` clamps at both ends (0.01 % above 196 %, 4.2 %
below 75 %). `type1` groups exposures by probability of default and
returns `V_inter` (over all ordered pairs `(j, k)`, the diagonal included,
so each pair of different groups counts twice; a term with both
probabilities 0 is 0, EIOPA Q&A 2530, written into Art 201(2)(a) by
2026/269 from 2027-01-30), `V_intra`, the standard deviation
and `SCR_def,1`.

(l) *Weighted years.* `simulate_events_weighted` returns its weights apart
from the `EventSet`, and the tower's result is unweighted, so ranks and
closed forms here are unweighted; a caller with weights applies them to the
result as for any other component.

(m) *The panel travels in the tower's document as a key, not as a field*
(`[reinsurer-default-json]`; proposed by the lane in that PR, not among
the decisions the user accepted on 2026-11-24). `Tower::to_json_with_panel(&panel)` writes
the tower's document with a `"panel"` key beside the stages, stamped
format version 11, and `Tower::from_json_with_panel` returns `(Tower,
Option<Panel>)`; `Tower::to_json` and `Tower::from_json` are unchanged
(a tower's document without a panel is byte for byte what it was, and
`from_json` reads a version 11 document and leaves the panel out), so (a)
holds: no field on `Tower`, no change to how a tower applies. The panel
also has a document of its own, `Panel::to_json` and `Panel::from_json`
(`"format": "risk_rs.panel"`, version 1), with the keys of the
`"panel"` object: `reinsurers` in panel order (the draw order) with
`name`, `probability`, `recovery`, `collateral` and `correlation`;
`lines` in the order given, each `{"reinsurer": name, "layer": name,
"line": share}`, since lines nested under their reinsurer would lose the
order across reinsurers and with it equality; and `driver` only when the
panel has one, a driver being one value per simulated year and so data
for one run rather than a term of the slip; and `setoff` only when the
panel has one (decision (c), `[reinsurer-default-setoff]`):
`{"scope": "per_layer" or "counterparty", "counts": [kinds],
"unpaid_premiums": [{"layer", "amount"}], "swing_paid": [...]}`, the kinds
in a fixed order and the amounts in the order given. A panel with a
set-off is stamped panel format version 2, and a tower's document carrying
one version 12, so that a reader from before refuses it instead of dropping
the set-off and overstating the credit loss; without one the documents
stay at 1 and 11, byte for byte as before. A factor other than the
Gaussian (decision (n), `[reinsurer-default-tail]`) is the key `factor`,
`{"kind": "student_t", "df": nu}` or `{"kind": "clayton", "theta":
theta}`, stamped panel version 3 and tower version 13, with or without a
set-off: a version 2 reader refuses any `"factor"`, but stamping the
factor at its own version makes every older reader refuse it by its
version alone. The Gaussian writes nothing, and a missing or `null`
factor or `{"kind": "gaussian"}` reads as the Gaussian; this build reads
a `"factor"` at any version it reads. Loading goes through
`Panel::new`, `line`, `driver` and the `Setoff` builders, so it refuses what they refuse and a
loaded panel equals the saved one bit for bit (`serde_json` with
`float_roundtrip`). Whether the lines name the tower's layers and sum to
1 stays an apply-time check, as for a panel built in code, so every panel
that can be built can be saved and read back. JavaScript reads both:
`Tower.fromJson` keeps the panel a document carries (`tower.panel`,
`withPanel`, `withoutPanel`, and `toJson` writes it back), and `Panel`
has `fromJson`, `toJson`, `reinsurers`, `withDriver`, `apply`,
`byReinsurer`, `applyTerm` and `byReinsurerTerm`, with `Tower.applyTerm`
for the term's years, drawing what the core draws bit for bit
(`crates/prospicio-wasm/tests/aggregate_panel.rs`; #1222, #1228), and
`withSetoff`, `setoff`, `withFactor`, `factor`, `applyPayout` and
`byReinsurerPayout`, with the `Setoff`, `DefaultFactor` and `Payout`
classes to build them (`wasm.md` decision 14;
`crates/prospicio-wasm/tests/aggregate_setoff_factor.rs`; #1243).
Excel has no tower document and applies no tower to simulated years
(`xll.md` decision 24: towers built from cells and priced on the grid), so
the panel waits there with `Tower::apply`. Python and R read and write
both documents (#1229): Python `Panel.to_json` and `Panel.from_json`
(panels also pickle) and `Tower.to_json_with_panel` and
`Tower.from_json_with_panel`, which returns a `(Tower, Panel or None)`
pair; R `panel_to_json()`, `panel_from_json()`,
`tower_to_json_with_panel()` and `tower_from_json_with_panel()`, which
returns `list(tower, panel)`. In both, a document with no `"panel"` key
or with `"panel": null` reads with no panel (`None`, `NULL`), and any
other `"panel"` that is not a JSON object is refused. Tests: the unit tests in `serial.rs` and
`validation/tests/aggregate_reinsurer_default_json.rs` (round trips with
awkward numbers and a driver, the same defaults drawn on one year and over
a term, the documents' shape, refusals).

(n) *Tail dependence by a Student t or a Clayton factor*
(`[reinsurer-default-tail]`; proposed by the lane in that PR, not among
the decisions the user accepted on 2026-11-24), "Tail dependence" above.
A t factor keeps the Gaussian's parameters, one loading per reinsurer with
`rho = 0` independent, and adds `nu`; it is the natural extension
(Schönbucher 2003, Krvavych 2009) and tends to the Gaussian. A Clayton
factor has one parameter for the panel: an exchangeable Archimedean
copula has one, and giving each reinsurer its own `theta` would need a
nested copula, with constraints between the levels. So `theta` governs
every reinsurer and the correlations are not used, rather than
reinterpreted (`rho > 0` as an opt-in would make 0.1 and 0.9 the same) or
refused (a panel switched to Clayton would fail on correlations it
carries). The panel's draws condition exactly on the year's rank (the
mixing variable given the t factor; the frailty given the Clayton
copula's first variable), so each reinsurer keeps `p` and the joint
default is the copula's in closed form, which the validation checks.
Alternatives considered: the t copula with `rho = 0` still sharing `W`
(then `rho = 0` would not be independent default, against decision (g));
a Gumbel copula (upper tail dependence too, but no closed-form conditional
draw); and supporting the factors in the P&L ledger, which needs a
bivariate t distribution function (Clayton has a closed form, but one
factor supported and the other refused would be harder to explain).

## Validation

- **Exact identities** (unit tests): `p = 0` gives no credit loss; `p = 1`
  gives `(1 - R)(E - C)^+` in every year exactly, and over a term the
  collateral used up year by year; `R = 1` or `C >= E` gives no credit
  loss; `rho = 0` gives the same defaults as the independent draws; credit
  loss by layer sums to the credit loss by reinsurer; the input's
  components are copied bit for bit.
- **Determinism**: the result's bits are the same on 1, 2, 3 and 8 threads,
  as in `aggregate_tower_threads.rs`, for `apply`, labelled `apply` and
  `apply_term`.
- **Closed forms against simulation** (validation test, reference file):
  with independent default, `E[credit loss] = sum over r of p_r (1 - R_r)
  E[(E_r - C_r)^+]` and the variance from the law of total variance; with
  the factor, a single excess layer on an annual lognormal gross loss `G`
  ranked on itself, one reinsurer with line `s` and collateral `C`, has
  `E[credit loss] = (1 - R)` times the integral over `u` in (0, 1) of
  `(s c(F_G^{-1}(u)) - C)^+ p(Phi^{-1}(u))` with
  `p(x) = Phi((Phi^{-1}(p) + sqrt(rho) x) / sqrt(1 - rho))` and `c` the
  layer's ceded loss, by quadrature. The simulated mean must fall within
  four standard errors. The probabilities used here are large (10 % to
  25 %) so that a few hundred thousand years resolve them; realistic
  probabilities (0.05 %) are checked by the exact identities instead.
- **Joint default**: the frequency of two reinsurers defaulting together
  against SciPy's `multivariate_normal.cdf` in the generator (independent
  of the Rust's `bivariate_norm_cdf`), within four standard errors.
- **Over a long payout** (`validation/tests/aggregate_reinsurer_default_payout.rs`,
  no reference file): on fixed gross losses (lognormal quantiles, so year
  `i` has rank `i`) each reinsurer's credit loss given the year has mean
  `sum_k P(k) (1 - R)(E_k - C)^+` and the matching second moment, with
  `P(k) = (1 - p)^{k-1} p` under independent default and period 1's
  probability averaged over the year's rank interval by Gauss-Legendre
  quadrature under the factor. The simulated means and variances (by
  reinsurer, by layer and for the panel) fall within four standard errors
  of these closed forms, the standard errors from the same conditional
  moments; default by period `K` against `1 - (1 - p)^K`; joint default in
  the later periods against
  `s (1 - (1 - p_a)^{K-1} - (1 - p_b)^{K-1} + s^{K-1})` with
  `s = 1 - p_a - p_b + Phi_2(q_a, q_b; sqrt(rho_a rho_b))` from
  `bivariate_norm_cdf`; and the bits on 1, 2, 3 and 8 threads. The unit
  tests in `panel.rs` check one period against `apply` bit for bit, the
  documented stream, `p = 0`, `p = 1`, `R = 1`, `C >= E`, a pattern
  `[1.0, 0.0, 0.0]` (later defaults owe nothing), a bullet payment, the
  layers' credit losses summing to the reinsurers', and the refusals.
- **Set-off** (`validation/tests/aggregate_reinsurer_default_setoff.rs`,
  no reference file): a tower with a reinstatement at 100% and a flat
  ceding commission on one layer and a profit commission and unpaid
  premium on the other, on the same fixed gross losses, so that what the
  cedant owes is known in closed form from the ceded losses
  (`(0.25 X_1 - 25,000)^+` and `(150,000 - 0.2 (210,000 - X_2)^+)^+`),
  checked against the tower's own columns. Per layer and counterparty, with
  independent default and with the factor (the probabilities of default,
  and of two reinsurers together, averaged over each year's rank interval
  by Gauss-Legendre quadrature), each reinsurer's mean credit loss and
  variance, each layer's mean and the panel's mean and variance fall within
  four standard errors of the conditional closed forms; every year's credit
  loss is between 0 and the ceded loss and at most the one without the
  set-off; and the bits are the same on 1, 2, 3 and 8 threads for `apply`,
  labelled `apply`, `by_reinsurer`, the term and the payout. The unit
  tests in `panel.rs` check the reinstatement premium set off exactly,
  per layer against counterparty (a layer's unpaid premium with no loss
  of its own), commissions above what is owed clamping at the whole credit
  loss, a debt above the recovery, the swing premium less what was paid, a
  deal's commission not read, a term using up the collateral after the
  set-off, a payout setting off in period 1 alone, a set-off with nothing
  owed giving the panel's result bit for bit, and the refusals.
- **Solvency II**: `probability_by_step`, `probability_by_ratio`,
  `reinsurance_lgd` and `type1` against an independent implementation of
  Articles 192, 199, 200 and 201 in the generator, to 1e-12 relative.
- **Reference generator**: `validation/scripts/aggregate_reinsurer_default.py`
  (PEP 723 metadata, NumPy and SciPy pinned, `exclude-newer` set), writing
  `validation/reference/reinsurer_default.csv` (the CSV layout of
  `reinsurance_aggregate.csv`: closed-form means and variances, the
  quadrature for the factor case, the joint default probabilities) and
  `validation/reference/reinsurer_default_solvency2.csv` (the Solvency II
  cases), each with its `MANIFEST.toml` entry; the tests are
  `validation/tests/aggregate_reinsurer_default.rs` and
  `aggregate_reinsurer_default_solvency2.rs`. The generator computes
  everything from the formulas, with no simulation, so it does not mirror
  the Rust.
- **Tail dependence** (`[reinsurer-default-tail]`):
  `validation/tests/aggregate_reinsurer_default_tail.rs` on 200,000 fixed
  years (year `i` has rank `i`): each reinsurer's frequency of default, its
  frequency in the worst 1% of years and its mean credit loss against the
  conditional t (by Gauss-Legendre quadrature with the library's
  quantiles) and the Clayton copula's derivative (in closed form), joint
  default against the bivariate t (an integral over the mixing variable of
  the bivariate normal) and `C(p_r, p_s)`, the t and Clayton factors
  putting more defaults in the worst 1% than the Gaussian by many standard
  errors, a long payout keeping `1 - (1 - p)^K` at `nu = 0.5` and `theta =
  200`, and the bits on 1, 2, 3 and 8 threads; unit tests in
  `reinsurance/factor.rs` for the Gaussian bit for bit, the documented
  stream, extreme parameters (`nu` from 0.25 and `theta` from
  `f64::MIN_POSITIVE` to `f64::MAX`, `p` from 0 to 1, ranks at both ends)
  never giving NaN, a `theta` of `f64::MAX` keeping which side of `p` the
  rank is a rounding apart, t quantiles at 0.25 degrees of freedom finite
  down to `2^-53`, and the refusals; a payout of 1, 2 and 3 periods on
  20,000 tied years keeping `1 - (1 - p)^k` at 0.25, 0.5 and 3 degrees of
  freedom, and the format versions 1 and 11, 2 and 12, 3 and 13.

## PR plan

Stacked, each on the one before, after #1053 merges (or on its branch, said
in the PR, if it is still open):

1. This note, the lane's Next bullets and a knowledge reference for the
   Solvency II articles. Docs only.
2. `Panel`, `Reinsurer` and `Panel::apply` and `by_reinsurer` on one-year
   results (`apply`, `apply_aggregate`, `apply_annual`, labelled or not),
   with the unit tests, the determinism test
   (`validation/tests/aggregate_reinsurer_default_threads.rs`), the new
   kinds in `RESERVED`, and allow-list entries (reason: bound in PR 5) for
   `Panel` and `Reinsurer`. Independent and factor default together, since
   the factor with `rho = 0` is the independent case.
3. The reference generator, file and validation test.
4. The `solvency2` module, with its rows in the reference file and its
   Python and R bindings (pure functions on numbers).
5. Python and R bindings for the panel (`reinsurance` module files;
   `prospicio.reinsurance.Panel` and `Reinsurer`, `reinsurer_panel` in R),
   their tests in new files, the allow-list entries removed.
6. Default over a term (`Panel::apply_term`, final default, collateral used
   up), in Rust, Python and R, and the Done bullet `#980`.
7. After #980, `[reinsurer-default-payout]`: `Payout`,
   `Panel::apply_payout` and `by_reinsurer_payout` in Rust, with the
   unit tests and `validation/tests/aggregate_reinsurer_default_payout.rs`;
   Python and R bindings in a separate PR (allow-list entries until
   then).
8. `[reinsurer-default-setoff]`: `Setoff` and `Panel::setoff` in Rust,
   with its JSON (panel version 2, tower version 12), the P&L ledger's
   refusal, the unit tests and
   `validation/tests/aggregate_reinsurer_default_setoff.rs`; Python, R and
   JavaScript bindings in #1243 (Python `Setoff`, R `panel_setoff()` and
   `panel_with_setoff()`, JavaScript `Setoff`).
9. `[reinsurer-default-tail]`: `DefaultFactor` and `Panel::factor` in Rust,
   with its JSON (panel version 3, tower version 13), the P&L ledger's refusal, the
   unit tests and `validation/tests/aggregate_reinsurer_default_tail.rs`;
   Python, R and JavaScript bindings in #1243 (Python `DefaultFactor`, R
   `panel_factor()` and `panel_with_factor()`, JavaScript `DefaultFactor`;
   the core gained the read-only accessors `Setoff::is_counterparty`,
   `counted_kinds`, `unpaid_premiums`, `paid_swing_premiums` and
   `Panel::setoff_model` for the inspectors).

Every PR appends a Done bullet repeating its own Next id
(`[reinsurer-default-core]` and so on) to `docs/lanes/done/aggregate.md`,
adds a knowledge fragment (or says it taught nothing new), and, when it
changes the public API, a changelog fragment under "Aggregate and
reinsurance".

## Next

The Next items with ids in `docs/lanes/aggregate.md`:
`[reinsurer-default-core]`, `[reinsurer-default-validation]`,
`[reinsurer-default-solvency2]`, `[reinsurer-default-bindings]`,
`[reinsurer-default-term]` (all done with #980), and after #980:
`[reinsurer-default-structural]` (`reinsurer-default-structural.md`),
`[reinsurer-default-pnl]` (`pnl.md` decision 9),
`[reinsurer-default-json]` (decision (m)),
`[reinsurer-default-payout]` ("Over a long payout", bound in #1239),
`[reinsurer-default-setoff]` ("Set-off") and `[reinsurer-default-tail]`
("Tail dependence", decision (n)), all done.

## Sources

- Commission Delegated Regulation (EU) 2015/35, Articles 189 to 202, in
  the consolidated texts of 2024-11-14 and 2027-01-30 (the latter after
  Delegated Regulation (EU) 2026/269), checked constant by constant in
  `knowledge/references/solvency2-counterparty-default.md`: Art 192(2) (loss given default of a
  reinsurance arrangement), Art 196 (risk-mitigating effect), Art 197
  (collateral, factors F), Art 199 (probability of default by credit
  quality step and by solvency ratio), Art 200 (`SCR_def,1`), Art 201
  (`V_inter`, `V_intra`). EIOPA Solvency II single rulebook, and EIOPA Q&A 2530 and
  3119,
  https://www.eiopa.europa.eu/rulebook/solvency-ii-single-rulebook_en
- Reinsurance Bad Debt Provisions for General Insurance Companies, working
  party report (Lloyd's and the Institute of Actuaries, 2000, with a 2005
  note): recoveries from failed reinsurers' estates of 20 % to 60 %, and
  defaults clustered after catastrophes.
- Krvavych, Reinsurance Credit Risk Modelling, ASTIN Colloquium 2009:
  reinsurer default in a DFA model with copulas.
- Schönbucher, Credit Derivatives Pricing Models, Wiley 2003, chapter 10:
  the t and Archimedean (Clayton) one-factor default models and their
  conditional default probabilities.
- Marshall and Olkin, Families of Multivariate Distributions, Journal of
  the American Statistical Association 83(403), 1988: the gamma frailty
  construction of the Clayton copula.
- Vasicek, The Distribution of Loan Portfolio Value, Risk 15(12), 2002: the
  one-factor model and its conditional probability of default.
