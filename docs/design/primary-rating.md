# Design note: earned exposure, experience modification and retrospective rating

Status: **Done** (#981; the note merged on the user's go-ahead of
2026-11-24 to start the work, with decisions (a) to (j) as recommended;
PRs 1 to 8 built, the later items under Next) ·
v0.4 · Depends on: `ratemaking.md` (`Period`, `year_fraction`),
`aggregate.md` (`Grid`, `fft`, per-occurrence limits on a grid),
`predictive-distribution.md` · Lane: Aggregate

## Goal

`prospicio-pricing` rates a book in aggregate (the parallelogram method,
trend, the indication) and rates reinsurance layers (exposure and
experience rating). Three things a primary or commercial lines actuary uses
every day are missing (#981):

1. **Earned exposure and premium from policies.** Each policy's term gives
   exactly what it earns in any window, with mid-term endorsements and
   cancellations, by calendar period or policy period. The parallelogram
   method approximates this when only totals are known; with the policy
   list there is nothing to approximate.
2. **Experience modification.** The workers compensation split plan
   (NCCI's Experience Rating Plan: primary and excess losses, D-ratios,
   the weighting value and the ballast) and the general liability plan
   (ISO's Commercial General Liability Experience and Schedule Rating
   Plan: an actual experience ratio against an expected one, with a
   credibility).
3. **Retrospective rating.** The insurance charge `phi(r)` and the
   insurance savings `psi(r)` of an aggregate loss distribution (Table M),
   their versions under a per-occurrence limit (Table L and the limited
   Table M), and the plan parameters that balance a retrospective plan to
   the guaranteed-cost premium.

Out of scope for #981: the bureau's own tables (decision (b)), schedule
rating, loss-sensitive plans with several adjustments over time, and
paid-loss retros. Short-rate cancellations and audit premium adjustments
(`[earned-short-rate]`), and large deductible and dividend plans, which
reuse the charge and savings (`[retro-deductible-dividend]`), followed as
Next items and are built (decisions (d) and (m), items 9 and 10 below),
with their Python and R bindings (#1219).

## What exists

- `ratemaking::Period` (a calendar or a policy window in year fractions),
  `year_fraction` (dates on Werner and Modlin's half-month grid) and
  `RateHistory::rate_level` (the parallelogram method): policies written
  uniformly and earned uniformly over one term. Nothing holds a policy,
  and no date is finer than a half month.
- `prospicio_core::period` has `Month`, `Grain` and `Period` for triangles
  (months, quarters, years). It has no day.
- `prospicio_prob::Severity` gives any distribution, a `Grid` among them,
  `lev(d)`, `stop_loss(d)` and `mean()`, with `lev(d) + stop_loss(d) =
  mean()`. `prospicio_aggregate::fft` and `panjer` give the aggregate on a
  `Grid`, and `grid_reinsurance` applies a per-occurrence limit to the
  severity before compounding. A `PredictiveDistribution` holds simulated
  totals.
- `credibility` has limited fluctuation and Bühlmann credibility;
  `experience` rates a reinsurance layer from large losses. Neither is an
  experience modification of a primary policy.
- `prospicio-aggregate`'s terms include a swing-rated premium for a
  reinsurance layer (`reinsurance/terms.rs`). It applies a formula to each
  simulated year; it does not give the charge and savings curves or
  balance a plan.

## The model

### 1. Earned exposure

A policy has an effective date, an expiration date, and an amount (an
exposure count, or a premium) that is earned evenly over its term. With a
day number `d(date)` and the term `[d_eff, d_exp)`, the part earned in a
window `[a, b)` is

```
earned(a, b) = amount * |[d_eff, d_exp) ∩ [a, b)| / (d_exp - d_eff)
```

The four quantities of Werner and Modlin, chapter 4, follow, each by
calendar window (`Period::Calendar`) or by the window the policy was
written in (`Period::Policy`):

| Quantity | A policy's contribution |
|---|---|
| written | the whole amount, in the window that holds its effective date |
| earned | `earned(a, b)` |
| unearned, at a date `t` | the amount not yet earned at `t`, if in force |
| in force, at a date `t` | the amount, if `d_eff <= t < d_exp` |

A **mid-term endorsement** changes the amount from a date on: it is a
second segment, `[d_end, d_exp)` with the change in the annual amount,
written at `d_end`. A **cancellation** at `d_c` ends every segment at
`d_c`: the amount written is reduced by the unearned part, at `d_c`, which
is how a calendar year's written premium goes negative for a policy
cancelled in the next year.

A **short-rate cancellation** (`[earned-short-rate]`) keeps a share `p`
of the pro-rata unearned premium `U` at `d_c`: the return written on the
last day in force is `(1 - p) U`, and `p U` is earned that day, so nothing
is unearned from `d_c` on. `p` is a fixed penalty (0.1 returns 90% of pro
rata) or comes from a short-rate table of the earned share `s(t)` by the
share `t` of the term elapsed, `p = (s(t) - t) / (1 - t)`. An **audit**
adjusts the premium on its date by a signed amount, written and earned at
once: never unearned, never in force. Both keep unearned rolling forward
as opening plus written less earned.

Two methods:

- **Daily**: exact days, as above.
- **Twenty-fourths**: every policy written in a month is treated as
  written at mid-month, so a twelve-month policy earns 1/24 in its first
  and thirteenth months and 2/24 in the eleven between. It needs only
  written amounts by month, the form in which older data arrives.

### 2. Experience modification

**The split plan** (workers compensation). With expected losses `E`,
expected primary losses `E_p = D * E` (`D` the D-ratio) and expected
excess `E_e = E - E_p`, actual primary `A_p` and actual excess `A_e`, the
weighting value `W` and the ballast `B`:

```
mod = (A_p + W * A_e + (1 - W) * E_e + B) / (E + B)
```

`E` is summed over classes and years as payroll in hundreds times the
expected loss rate. Each claim is split at the split point: its first
`S` is primary and the rest, up to the per-claim limit, excess; the claims
of one accident are limited together; and a medical-only claim enters at a
reduced share (30% under the plan's experience rating adjustment).

**The experience ratio plan** (general liability). With the actual
experience ratio `AER` (basic-limits losses and allocated expense, each
occurrence limited to the maximum single loss, plus the expected
unreported losses, over the subject loss cost), the expected experience
ratio `EER` and the credibility `Z`:

```
mod = 1 + Z * (AER - EER) / EER
```

Both are arithmetic on a table of inputs. What needs care is the order of
the limits and the roll-up over years and classes, so the API takes the
claims and the exposures, not the pre-summed totals, and returns the
exhibit (every intermediate sum) with the modification.

### 3. Retrospective rating

For aggregate losses `A` with mean `E` and the entry ratio `r`:

```
phi(r) = E[max(A / E - r, 0)] = stop_loss(r E) / E        the charge
psi(r) = E[max(r - A / E, 0)] = phi(r) + r - 1            the savings
```

With a per-occurrence limit, `A*` the limited aggregate with mean `E*`
and `k = (E - E*) / E` the share of losses the limit removes:

- **Table L** keeps the entry ratio on the unlimited expected loss and
  puts the limit's cost in the charge:
  `phi*(r) = E[max(A* / E - r, 0)] + k`,
  `psi*(r) = E[max(r - A* / E, 0)]`, so `phi*(r) - psi*(r) = 1 - r` still.
- **The limited Table M** uses the limited aggregate throughout:
  `phi_LM(r) = E[max(A* / E* - r, 0)]`, and the limit's cost is charged
  apart as an excess loss premium.

A retrospective premium is `R = T (b + c L)` held between a minimum `H`
and a maximum `G`, with `T` the tax multiplier, `c` the loss conversion
factor, `b` the basic premium and `L` the losses (limited, when the plan
has a loss limit). The plan balances when its expected premium is the
guaranteed-cost premium `T (e + E)`, `e` being expenses and profit. With
`r_H` and `r_G` the entry ratios at which the minimum and the maximum
bind, that is the pair of equations

```
r_G - r_H           = (G - H) / (c E T)
phi(r_H) - phi(r_G) = (e + E - H / T) / (c E)
```

and then `b = e - (c - 1) E + c E (phi(r_G) - psi(r_H))`. The left side
of the second equation falls as `r_H` rises with the first held, so one
bisection in `r_H` solves the pair.

**A large deductible** (`DeductiblePlan`) has the insured reimburse each
occurrence's losses up to a per-occurrence deductible `d`, and no more
than an aggregate limit `M` in the year. With `A_D` the losses held to `d`
(mean `E_D`) and `k = (E - E_D) / E`, a Table L of `A_D` gives the
insurer's whole expected loss, the per-occurrence and the aggregate
excess, in one reading of the charge:

```
E phi*(M / E) = (E - E_D) + E[max(A_D - M, 0)] = (E - E_D) + E_D phi_LM(M / E_D)
R             = E[min(A_D, M)] = E (1 - phi*(M / E))      the reimbursement
P             = T (e + E - (1 - u) c R)                    the premium
```

with `c` the loss conversion factor billed on the reimbursements and `u`
the share of the bill expected uncollectible. The insured's expected cost
is `P + c R`. `M = 0` gives the guaranteed-cost premium, no `M` and no `d`
the retrospective plan's `e - (c - 1) E`, and at `T = 1`, `u = 0` the
plan is the retrospective plan with minimum `P` and maximum `P + c M`.

**A participating dividend** (`DividendPlan`) on the premium `P` pays
`D(L) = f P + min(D_max, s max(L_0 - L, 0))`: a flat share `f`, and a
share `s` of the shortfall below the threshold `L_0`, capped at `D_max`.
With `L_min = max(L_0 - D_max / s, 0)`,

```
E[D] = f P + s E (psi(L_0 / E) - psi(L_min / E))
```

which rises with `L_0`, so one bisection finds the threshold that leaves
a target net premium `P - E[D]`. With `f = 0` the net premium is the
retrospective premium with `T b = P - s L_0`, `c = s / T`, minimum
`P - D_max` and maximum `P`.

## API

Proposed; the names are open until each PR.

```rust
// prospicio_pricing::earned (built in PR 5, the daily method)
pub struct Date { /* days since 1970-01-01 */ }
impl Date {
    pub fn new(year: i32, month: u8, day: u8) -> Result<Self>;
    pub fn parse(iso: &str) -> Result<Self>;          // "2024-03-15"
    pub fn ymd(self) -> (i32, u8, u8);
    pub fn days_since(self, earlier: Date) -> i64;
    pub fn year_fraction(self) -> f64;                // exact, not the half-month grid
}
pub struct Policy { /* effective, expiration, amount, label, changes, cancellation */ }
impl Policy {
    pub fn new(effective: Date, expiration: Date, amount: f64) -> Result<Self>;
    pub fn with_label(self, label: impl Into<String>) -> Self;
    pub fn earned_between(&self, from: Date, to: Date) -> f64;
    pub fn unearned_at(&self, date: Date) -> f64;
    pub fn in_force_at(&self, date: Date) -> bool;
    // Built in PR 6:
    pub fn endorsed(self, date: Date, full_term_amount: f64) -> Result<Self>;
    pub fn cancelled(self, date: Date) -> Result<Self>;   // the first day not in force
    pub fn amount_at(&self, date: Date) -> f64;           // the full-term amount in effect
}
pub enum EarningMethod { Daily, HalfMonth, TwentyFourths }   // non_exhaustive
pub struct Windows { /* consecutive windows between dates */ }
impl Windows {
    pub fn new(bounds: Vec<Date>) -> Result<Self>;
    pub fn years(first: i32, last: i32) -> Result<Self>;   // also quarters, months
}
pub fn earned_exposure(policies: &[Policy], windows: &Windows, kind: PeriodKind,
                       method: EarningMethod, valuation: Option<Date>) -> Result<EarnedTable>;
pub struct EarnedRow { pub label, pub from, pub to, pub written, pub earned, pub unearned, pub in_force }
pub fn in_force(policies: &[Policy], date: Date) -> f64;   // the book's in-force as of a date

// prospicio_pricing::retro
pub struct InsuranceCharge { /* the expected loss and the stop-loss; the limit's k if any */ }
impl InsuranceCharge {
    // Built in PR 2:
    pub fn from_severity<S: Severity + Send + Sync + 'static>(aggregate: S) -> Result<Self>; // Table M
    pub fn from_sample(losses: &[f64]) -> Result<Self>;                        // empirical
    pub fn expected(&self) -> f64;
    pub fn charge(&self, r: f64) -> f64;
    pub fn savings(&self, r: f64) -> f64;
    pub fn table(&self, entry_ratios: &[f64]) -> Vec<ChargeRow>;               // r, phi, psi
    // Built in PR 3. The limited Table M is the table of the limited
    // aggregate, from the two constructors above; Table L is made from it:
    pub fn table_l(self, unlimited_expected: f64) -> Result<Self>;
    pub fn loss_elimination(&self) -> f64;                                     // k; 0 unless a Table L
}
// Built in PR 4. Amounts in money; f64::INFINITY for no maximum.
pub struct RetroPlan { /* E, e, c, T, H, G */ }
impl RetroPlan {
    pub fn new(expected_loss: f64, expense: f64, loss_conversion: f64, tax_multiplier: f64,
               minimum: f64, maximum: f64) -> Result<Self>;
    pub fn guaranteed_cost(&self) -> f64;                                      // T (e + E)
    pub fn loss_sensitive_premium(&self, basic: f64) -> Result<LossSensitivePremium>; // T b, T c, H, G
    pub fn balance(&self, charge: &InsuranceCharge) -> Result<BalancedPlan>;
}
pub struct BalancedPlan {
    pub basic: f64, pub entry_ratio_minimum: f64, pub entry_ratio_maximum: f64,
    pub net_insurance_charge: f64, pub expected_premium: f64,
}
// Built for [retro-deductible-dividend]. Amounts in money.
pub struct DeductiblePlan { /* E, M, e, c, T, u */ }
impl DeductiblePlan {
    pub fn new(expected_loss: f64, aggregate_limit: f64, expense: f64, loss_conversion: f64,
               tax_multiplier: f64) -> Result<Self>;                         // M may be infinite
    pub fn with_uncollectible(self, uncollectible: f64) -> Result<Self>;      // u in [0, 1]
    pub fn guaranteed_cost(&self) -> f64;                                      // T (e + E)
    pub fn quote(&self, charge: &InsuranceCharge) -> Result<DeductibleQuote>;  // Table L on E
}
pub struct DeductibleQuote {
    pub entry_ratio: f64, pub per_occurrence_excess: f64, pub aggregate_excess: f64,
    pub insurer_loss: f64, pub reimbursement: f64, pub billed: f64, pub uncollectible: f64,
    pub premium: f64, pub insured_cost: f64,
}
pub struct DividendPlan { /* P, s, f, D_max */ }
impl DividendPlan {
    pub fn new(premium: f64, share: f64, flat: f64, maximum: f64) -> Result<Self>;
    pub fn premium(&self) -> f64;
    pub fn dividend(&self, threshold: f64, loss: f64) -> f64;                  // D(L)
    pub fn evaluate(&self, charge: &InsuranceCharge, threshold: f64) -> Result<DividendResult>;
    pub fn balance(&self, charge: &InsuranceCharge, net_premium: f64) -> Result<DividendResult>;
}
pub struct DividendResult {
    pub threshold: f64, pub entry_ratio: f64, pub entry_ratio_cap: f64,
    pub expected_dividend: f64, pub net_premium: f64, pub dividend_ratio: f64,
}

// prospicio_pricing::emod
pub struct SplitPlan { /* split point, per-claim and per-accident limits, medical-only share */ }
pub struct ClassExposure { /* year, class, payroll, expected loss rate, D-ratio */ }
pub struct Claim { /* year, accident id, amount, medical_only */ }
impl SplitPlan {
    pub fn modification(&self, exposures: &[ClassExposure], claims: &[Claim], w: f64, ballast: f64)
        -> Result<SplitExhibit>;
}
pub struct ExperienceRatioPlan { /* maximum single loss, expected experience ratio, credibility */ }
impl ExperienceRatioPlan {
    pub fn modification(&self, years: &[LiabilityYear]) -> Result<RatioExhibit>;
}
```

`retro`'s types are bound in Python and R in one PR after its three Rust
PRs, on the allow-list until then, as the reinsurer panel was; `earned`
is bound the same way after its two Rust PRs (`[earned-bindings]`), and
`emod` gets its bindings in the PR that adds each type (`pricing` module
files), with dates as ISO strings in R and Excel and as
`datetime.date` or ISO strings in Python. The later Rust PRs left
`DeductiblePlan`, `DeductibleQuote`, `DividendPlan`, `DividendResult`,
`ShortRate` and `ShortRateTable` on the allow-list for a bindings PR of
its own, which is #1219 (item 11 below).

## Decisions

Proposed for the user's acceptance; each has a recommendation.

- (a) **A day-level `Date` in `prospicio-pricing`, not in
  `prospicio-core`.** Earned exposure needs days; `prospicio-core` has
  months. A small type in `pricing::earned` (a day number from a civil
  date, no time zones, no dependency) keeps this out of the crate every
  lane shares. If reserving later wants days too, it moves to core in a PR
  of its own. *Recommended.* The alternative is a `chrono` or `time`
  dependency, which the WASM and R builds would then carry for one
  subtraction.
- (b) **The bureaus' tables are inputs, not shipped.** NCCI's expected
  loss rates, D-ratios, weighting and ballast tables and split points, and
  ISO's credibility, expected experience ratios and maximum single losses,
  are licensed and change every filing. The functions take them as
  arguments, and the docs say where an actuary reads each from.
  *Recommended.* The mechanics are the part a library can own.
- (c) **Expiration is exclusive, and days are exact.** A policy effective
  1 January and expiring the next 1 January has 365 or 366 days and earns
  nothing on its expiration date (the 12:01 a.m. convention). *Recommended.*
  As built (PR 5): "at a window's end", and "as of a valuation date", mean
  the close of the day before that date. A policy that expires on it is
  still in force, and one effective on it is not yet written, so the
  in-force and unearned figures agree with what the window wrote and
  earned, and unearned rolls forward as opening plus written less earned.
- (d) **A cancellation earns pro rata to its date.** The return premium
  under a short-rate table is a premium accounting matter, not an
  exposure one, so `cancelled` stays pro rata and the short rate is a separate call. *Recommended.* As built
  (`[earned-short-rate]`): `cancelled` stays pro rata, for exposures and
  premiums alike, and `cancelled_short_rate(date, &ShortRate)` is the
  premium's short-rate cancellation. `ShortRate::Penalty(p)` keeps a share
  `p` in `[0, 1]` of the pro-rata unearned premium; `ShortRate::Table`
  takes a caller's `ShortRateTable` (knots of earned share by elapsed
  share of the term, from `(0, s_0)` to `(1, 1)`, linear between, never
  below pro rata), so no bureau table is shipped (decision (b)). The
  elapsed share is counted on the earning method's axis, and after an
  endorsement the share kept applies to the unearned premium at the
  amount then in effect. The return less the share kept is written on the
  last day in force, and the share kept is earned that day, in the window
  that holds it whatever the method, so nothing stays unearned past it
  (the twenty-fourths rule, which takes a cancellation to the middle of
  its month, still earns pro rata up to there). A penalty of 0 gives the pro-rata
  cancellation bit for bit. `audited(date, adjustment)` books a signed
  audit adjustment on or after the effective date, written and earned on
  its date: a calendar period holds it in the window of its date, a
  policy period in the policy's own window, each once the date is before
  the valuation date; it is never unearned or in force, so
  `unearned_at` leaves it out. Tests in
  `validation/tests/pricing_earned_short_rate.rs` check hand-computed
  cases and the roll-forward in every year, quarter and month for all
  three methods. Python and R (#1219): policies cross as columns, so a
  short-rate cancellation is the `short_rate` argument of
  `earned_exposure` beside `cancellation` (a number is a penalty;
  Python's `ShortRate.penalty` and `ShortRate.table` objects, a
  `ShortRateTable` or `None` are accepted per policy; R takes a numeric
  vector with `NA`, or a list of penalties, `short_rate_table()`s and
  `NULL`), and an audit is a row of `audits` beside `changes` (position
  of the policy, date, signed amount; from 0 in Python, from 1 in R). A
  policy with a short rate needs a cancellation date, and the table
  checks of `ShortRateTable::new` apply unchanged.
- (e) **Endorsements are changes in the annual amount from a date.** A
  change of exposure and a change of premium are both this. An
  endorsement that changes the expiration date is a cancellation followed
  by a new policy. *Recommended.* As built (PR 6), following Werner and
  Modlin's records (Table 3.1): `endorsed(date, full_term_amount)` gives
  the new full-term amount from `date`, as the book states a change ("the
  full-term premium increases from 400 to 800"), not a difference. It is
  written on `date` as the difference in full-term amounts for the term
  still to run, and the in-force amount is the full-term amount in effect.
  `cancelled(date)` takes the first day not in force, like an expiration,
  and writes the return of what was not yet earned on the last day in
  force, the day before, so that a policy cancelled on December 31 has its
  return in that year, as the book's record is dated.
- (f) **`earned_exposure` returns a table, by window, of written, earned,
  unearned and in force**, and can keep a label per policy (state, class)
  so one call gives the table by label. *Recommended.* It does not return
  one row per policy and window, which for a large book is the whole
  input times the number of windows; a per-policy function gives that
  when wanted.
- (g) **The charge comes from any `Severity`**: `phi(r) = stop_loss(r E) /
  E` on the aggregate `Grid` from `fft` or `panjer`, on a fitted
  distribution, or on a sample. *Recommended.* A `Grid`'s `stop_loss` is
  exact on the grid, so the charge inherits the grid audit's error and
  adds none.
- (h) **Both limit conventions, named for what they are**: `table_l`
  (entry ratio on the unlimited mean, `k` in the charge) and
  `limited_table_m` (limited throughout). *Recommended.* They answer
  different filings, and mixing them is the classic error. As built (PR
  3): the limited Table M needs no function of its own, being the table
  of the limited aggregate (`from_severity` or `from_sample` on it), and
  `table_l(unlimited_expected)` is a method that turns that table into a
  Table L, so the limited aggregate is always the starting point and the
  module doc sets the two side by side. The curves are one curve on two
  scales: `phi*(r) = (1 - k) phi_LM(r E / E*) + k`, which the validation
  test checks.
- (i) **`RetroPlan::balance` solves for the basic premium given the
  minimum and maximum**, the common case. Solving for the maximum given
  the basic, or for the loss conversion factor, are small variations on
  the same bisection and can follow as asked. *Recommended.* As built
  (PR 4): a plan with a loss limit balances against a Table L on the
  unlimited expected loss, with `L` the limited losses, and its basic
  premium then carries the cost of the limit; the limited Table M, being
  on another expected loss, is refused with a message that says so. A
  minimum at or above the guaranteed-cost premium, or a maximum at or
  below it, has no balancing basic premium and is an error. An entry ratio
  of the minimum below 0 means the minimum never binds.
  By the user's decisions of 2026-11-25: the plan's premium has one name,
  the existing `LossSensitivePremium` (the reinsurance terms' and the
  P&L's), which `RetroPlan::loss_sensitive_premium(basic)` returns with the
  tax multiplier folded in, and `RetroPlan::premium` is gone; and a plan
  that would balance only with a negative basic premium is refused. That
  happens at ordinary minimums too, not only extreme ones: with expected
  losses 100, expenses 30, `c = 1.1` and `T = 1.03` (guaranteed cost
  133.9) on the tests' ten-year sample, a minimum of 95 with no maximum
  already needs a basic premium of -19.6.
- (j) **Order: retrospective rating, then earned exposure, then the
  modifications.** The charge builds on what the lane already has (the
  aggregate on a grid) and has closed forms to validate against; earned
  exposure is self-contained; the modifications depend most on reference
  exhibits (Validation, below). *Recommended.*
- (k) **The claims of one accident share the per-accident limit, the cut
  taken from their excess first.** As built (PR 7): each claim is first
  held to the per-claim limit and split at the split point; when an
  accident's claims add up to more than the per-accident limit, their
  excess is cut in proportion until they add up to it, and only a limit
  below their primary losses cuts the primary, in proportion. A claim with
  no accident named is an accident of its own. The medical-only share
  applies after the limits, to both parts, as NCCI's Exhibit B shows. The
  public material does not spell out a multiple-claim rule beyond the
  limit itself, so this is the library's reading; a state's manual that
  splits differently can be met by passing each claim's limited amount.
- (l) **The experience ratio plan is checked by hand, not against an
  exhibit.** As built (PR 8): ISO's manual and tables are licensed and no
  free text works a modification through, so the plan is built on the
  formula (the option recommended to the user on 2026-11-27): the tests take the
  worksheet's sums one by one, and check that the modification is linear
  in `Z` and never falls as the MSL rises. Each occurrence's loss and ALAE
  are held to the MSL together, and the expected unreported losses use
  the year's detrend factor (1 by default). A licensed worksheet the user
  supplies becomes a parity test in the same file.
- (m) **Large deductible and dividend plans read the same table.** As
  built (`[retro-deductible-dividend]`): `DeductiblePlan::quote` takes a
  Table L of the losses held to the per-occurrence deductible on the
  unlimited `E` (or the Table M of the whole aggregate when there is no
  per-occurrence deductible) and refuses a table on another mean, so a
  limited Table M cannot drop the per-occurrence excess unnoticed. The
  premium is the library's reading of a balanced deductible plan: the
  guaranteed-cost premium less the reimbursements billed at the loss
  conversion factor, `P = T (e + E - (1 - u) c R)`, the tax multiplier on
  the premium only, so that it is the retrospective plan with minimum
  `P` and maximum `P + c M` at `T = 1`; a premium below 0 is refused. A
  per-occurrence deductible of 0 leaves no table (a zero mean) and is the
  plan with `M = 0`. The dividend's flat part is paid whatever the losses,
  since a flat dividend paid only below `L_0` needs the distribution
  function, which the table does not hold; `D_max` caps the sliding part.
  `DividendPlan::balance` solves for the threshold alone, for any target
  from the premium less the flat dividend down to and including the premium
  less the flat dividend and the cap (a bounded loss distribution reaches
  the cap at a finite threshold; an unbounded one only approaches it, and a
  target it never reaches in `f64` is refused; a target within four ulps of
  the premium of either bound is taken as on it, since `P (1 - f)` and
  `P - f P` can differ in the last place); solving for the
  share or the premium is left until a plan needs it. Python and R
  (#1219): `DeductiblePlan(expected_loss, aggregate_limit, expense,
  loss_conversion, tax_multiplier, uncollectible)` with `quote(charge)`
  giving a `DeductibleQuote`, and `DividendPlan(premium, share, flat,
  maximum)` with `dividend`, `evaluate(charge, threshold)` and
  `balance(charge, net_premium)` giving a `DividendResult`, all fields
  properties; R follows `retro_balance()` in taking the aggregate and the
  plan's parameters in one call: `deductible_quote()`, `dividend_evaluate()`,
  `dividend_balance()`, each with the `unlimited_expected` that turns the
  aggregate into a Table L, and `dividend_paid()`, which takes losses rather
  than an aggregate. The realized dividend in Python and R refuses a loss or
  a threshold that is missing or not finite (NaN would otherwise read as no
  sliding dividend and pay the flat one); in Rust a NaN gives NaN.

## Validation

- **Charge and savings.** Closed forms: for exponential aggregate losses
  `phi(r) = e^{-r}`; for a gamma, the incomplete gamma function. The
  identity `phi(r) - psi(r) = 1 - r` at every entry ratio, and `phi*(r) -
  psi*(r) = 1 - r` for Table L; `phi(0) = 1`; both curves monotone and
  convex. A compound Poisson on a grid against the same from a simulated
  sample, within the sample's error.
- **The balanced plan.** The expected retrospective premium over the
  aggregate distribution, computed directly, equals `T (e + E)` to
  round-off; a plan with no minimum and an unreachable maximum has
  `b = e - (c - 1) E`.
- **Deductible and dividend plans.** As built
  (`validation/tests/pricing_retro_deductible_dividend.rs`): exponential
  and shape-2 gamma closed forms to 1e-13; the quote and the expected
  dividend against direct sums over an FFT aggregate with and without a
  per-occurrence limit and over samples, to 1e-12; `E phi*(M / E)`
  against the limited Table M to 1e-14; `M = 0`, no `M`, a deductible
  near 0; `DividendPlan::balance` returning its target net premium to
  1e-12; and both plans against `RetroPlan::balance` and
  `LossSensitivePremium` at matching parameters.
- **Earned exposure.** As built (PR 5): Werner and Modlin's chapter 4
  exhibits, read from the CAS study note
  (`validation/tests/pricing_earned_exposure.rs`): the six annual policies'
  written exposures by calendar year (Table 4.7) and by policy year (4.9)
  and their policy year earned exposures (4.13) exactly; their calendar
  year earned exposures (4.11: 0.25, 3.25, 2.50) within two days in the
  year, since the book counts months and the daily method counts days
  (92/365 for its 0.25); the in-force exposures as of three dates (4.15)
  exactly, by `in_force`; and the same for its six-month policies (4.18 to
  4.22). With `EarningMethod::HalfMonth` the earned tables are exact too
  (PR 6). Also from PR 6: the cancellation of Policy D (1 and 400 written
  in 2011, -0.25 and -100 in 2012; all of it in policy year 2011) and of
  Table 3.1's Policy B (-150 dated 12/31/10); the mid-term change of Table
  3.1's Policy C (-500 and +600 on 01/01/11, 500 then 600 earned) and of
  chapter 5's Policy D (600 paid, 400 then 800 in force); the
  twenty-fourths of Tables 4.23 and 4.24 (230, 210, ... earned in 2010 of
  240 written each month, and 1,440, 2,880, 1,440 in force); and a policy
  changed twice and cancelled against a day-by-day count. Also a day-by-day count over a fixed
  book of 60 policies with terms of three months to two years across leap
  days, by label and quarter, to 1e-9.
- **Modifications.** Worked exhibits from the CAS study note on
  individual risk rating (Fisher, McTaggart, Petker and Pettingell) and
  from the bureaus' public explanatory material. These texts are the
  reference; the exhibits' numbers go into `validation/reference/` with a
  generator that is a transcription, as the Werner and Modlin appendices
  did. If the cloud session cannot reach a text, the user supplies the
  exhibit, as with the AP pricing demo's inputs.

Each reference file gets its `MANIFEST.toml` entry and a dataset or
reference concept in `knowledge/`.

## PR plan

Stacked, each on the one before:

1. This note and the lane's Next bullets. Docs only.
2. `retro::InsuranceCharge` from a `Severity` and from a sample, with
   `charge`, `savings` and `table`; the closed-form tests; allow-list
   entries (reason: bound in PR 4b). Done.
3. `table_l` and `loss_elimination`; the identities, and an FFT aggregate
   with a per-occurrence limit against the definition. Done.
4. `RetroPlan::balance` and `premium`; the balance tests (the mean
   premium over a sample, an exponential's closed integral, a loss limit
   against Table L). Done.
4b. Python and R bindings for `retro` (`[retro-bindings]`), their tests in
   new files, the allow-list entries removed. Done: `InsuranceCharge`
   (`from_grid`, `from_sample`, `table_l`) and `RetroPlan` in
   `prospicio.pricing`; `insurance_charge()` and `retro_balance()` in R,
   which are functions of the aggregate (a `grid_distribution` or a vector
   of totals), not objects. R's `retro_premium()` already existed, as the
   reinsurance module's `LossSensitivePremium`: `RetroPlan::premium` is
   that premium with the tax multiplier folded into the basic premium and
   the loss conversion factor, and a test holds the two together.
5. `earned::Date`, `Policy`, `Windows` and `earned_exposure` with the
   daily method, by calendar or policy period and as of a valuation date;
   allow-list entries (reason: bound in PR 6b). Done.
6. Endorsements, cancellations and the twenty-fourths method, and
   earning on the book's half-month grid (`ratemaking::year_fraction`),
   which reproduces chapter 4's earned tables exactly. Done.
6b. Python and R bindings for `earned` (`[earned-bindings]`). Done:
   `earned_exposure`, `calendar_windows` and `in_force` in
   `prospicio.pricing`; `earned_exposure()`, `in_force_amount()` and
   `calendar_windows()` in R. Policies cross as columns (effective,
   expiration, amount, and optionally label, changes and cancellation),
   which the core's `policies_from_columns` turns into `Policy`s, and the
   table comes back as a dict of columns or a data frame. Dates are
   `datetime.date` or ISO strings in Python and `Date` or ISO strings in R.
   A change names its policy by position, from 0 in Python and from 1 in
   R, as each language counts.
7. `emod::SplitPlan`; bindings; a reference exhibit. Done:
   `SplitPlan` (split point, per-claim and per-accident limits, the
   medical-only share, 0.3 by default), `ClassExposure`, `Claim` and
   `SplitPlan::modification`, which returns a `SplitExhibit` with every
   sum of the worksheet and a row per class and claim, unrounded; Python's
   `split_plan_modification` (columns in, a dict out) and R's
   `split_plan_modification()` (data frames in, a list out). The reference
   is NCCI's "ABCs of Experience Rating" (Exhibits A, B, G and H,
   `validation/tests/pricing_emod_split.rs`): the worksheet's summary
   gives 223,677 / 223,590 = 1.00, and the split and medical-only examples
   exactly. Decision (k) below records the per-accident rule.
8. `emod::ExperienceRatioPlan`; bindings; a reference exhibit; the Done
   bullet `#981`. Done: `ExperienceRatioPlan` (the maximum single limit,
   `EER`, `Z`), `LiabilityYear` (subject loss cost, unreported share,
   detrend factor, occurrences of loss and ALAE) and
   `ExperienceRatioPlan::modification`, returning a `RatioExhibit` with
   every sum and a row per year; Python's `experience_ratio_modification`
   (columns in, a dict out; an occurrence names its year from 0) and R's
   `experience_ratio_modification()` (data frames in, a list out; from 1).
   No public exhibit exists, so decision (l) below records how it is
   checked (`validation/tests/pricing_emod_ratio.rs`).
9. Short-rate cancellations and audit adjustments (`[earned-short-rate]`):
   `Policy::cancelled_short_rate`, `Policy::audited`, `ShortRate` and
   `ShortRateTable`, decision (d). Done.
10. Large deductible and dividend plans (`[retro-deductible-dividend]`):
   `DeductiblePlan`, `DeductibleQuote`, `DividendPlan` and `DividendResult`,
   decision (m). Done.
11. Python and R bindings for items 9 and 10 (#1219), their tests in new
   files, the six allow-list entries removed. Done: `DeductiblePlan`,
   `DeductibleQuote`, `DividendPlan`, `DividendResult`, `ShortRate` and
   `ShortRateTable` in `prospicio.pricing`, the `short_rate` and `audits`
   arguments of `earned_exposure`; `deductible_quote()`,
   `dividend_evaluate()`, `dividend_balance()`, `dividend_paid()`,
   `short_rate_table()`, `short_rate_earned_share()` and
   `short_rate_retained()` in R, and the same two arguments of
   `earned_exposure()`.

Every PR appends a Done bullet repeating its own Next id to
`docs/lanes/done/aggregate.md`, adds a knowledge fragment (or says it
taught nothing new), and a changelog fragment under "Pricing".

## Next

The Next items with ids in `docs/lanes/aggregate.md`: `[retro-charge]`,
`[retro-limited]`, `[retro-balance]`, `[retro-bindings]`, `[earned-daily]`,
`[earned-endorsements]`, `[earned-bindings]`, `[emod-split]`, `[emod-ratio]`, and after #981:
`[earned-short-rate]`, `[retro-deductible-dividend]`, all done, with their
bindings (#1219).

## Sources

- Werner, G. and Modlin, C., *Basic Ratemaking*, 5th ed., CAS, 2016:
  chapter 4 (exposures: written, earned, unearned, in force; calendar and
  policy year aggregation) and chapter 5 (premium, mid-term changes).
- Fisher, G., McTaggart, L., Petker, J. and Pettingell, R., *Individual
  Risk Rating*, CAS study note: experience rating plans and their
  credibility, the split plan, retrospective rating, Table M, Table L and
  the limited Table M.
- Brosius, E., *Table M Construction*, CAS study note: the charge and
  savings from a sample of risks, and their identities.
- Skurnick, D., "The California Table L", *PCAS* LXI, 1974: the charge
  with a per-occurrence limit.
- NCCI, *Experience Rating Plan Manual* and its public explanatory
  material: the split plan's formula and the treatment of medical-only
  claims and of several claims in one accident. The manual's tables are
  licensed (decision (b)).
- ISO, *Commercial General Liability Experience and Schedule Rating
  Plan*: the experience ratio plan. Its tables are licensed (decision
  (b)).
