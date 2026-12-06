# Logistic credibility with temporal decay

<!-- site: execute -->

## Use this guide when

You price commercial accounts at renewal from multi-year account history. Each
account has an exposure, a prior loss history and a manual or portfolio
complement. You want one likelihood that estimates three quantities together:

- the **complement** `mu` for an account with no history;
- the **credibility weight** `Z` as a logistic function of lookback exposure
  (and optional account features);
- the **experience decay** `lambda` that down-weights older policy years inside
  an exponentially weighted moving average (EWMA).

This framework follows Jake Morris, *Logistic Credibility with Temporal Decay:
Extending Bühlmann-Straub for Commercial Lines* (2026, `arXiv:2606.08692`;
companion repository `jakem87/logistic-credibility`). Rolling Bühlmann-Straub
is nested as a special case with `lambda = 1` and a fixed slope on log lookback
exposure.

The design note is `docs/design/logistic-credibility.md`. Conventions and
comparisons with Morris (2026) are in
`knowledge/references/morris-2026-logistic-credibility.md`. For classic
Bühlmann-Straub and limited-fluctuation credibility on overall indications, read
[`ratemaking-werner-modlin.md`](ratemaking-werner-modlin.md). For reinsurance
layer experience and exposure blending, read
[`experience-and-exposure-rating.md`](experience-and-exposure-rating.md). For
the wider map of methods, read [`choosing-a-method.md`](choosing-a-method.md)
and [`examples/reading_path.ipynb`](../../examples/reading_path.ipynb).

**Units in this guide.** In the loss-ratio sections, earned premium and incurred
losses are in thousands of currency units; loss ratios are dimensionless (loss
divided by earned premium). In section 7's claim-count example, exposure is in
vehicle-years, responses are whole claim counts, and claim frequency is in
claims per vehicle-year. Every account record in this guide is synthetic.

## 1. Response, exposure, and what is known at pricing

`ExperiencePanel` builds an account-period table with strictly time-aligned
lookback lags `t - 1` through `t - max_lags`. Choose `input` to match your
data:

- `"amount"`: developed and trended incurred losses paired with on-level earned
  premium. The panel keeps losses and exposures separate and forms loss ratios
  on demand.
- `"ratio"`: pre-computed loss ratios or rates paired with an exposure weight.
- `"count"`: whole claim counts paired with exposure units such as
  vehicle-years. The panel keeps exact integer counts (including zero-claim
  years) for Poisson and negative binomial models.

Separate three calendar roles before you fit:

1. **Warmup years** (`is_train=False`, here 2019 and 2020): known historical
   years that supply lookback lags for early training rows without entering
   parameter estimation, training standardization, or exposure-band breaks.
2. **Training years** (`is_train=True`, here 2021 to 2024): estimation rows
   that determine all standardization means and standard deviations, tercile
   exposure-band breaks (`Small`, `Mid`, `Large`), and fitted parameters.
3. **Held-out renewal year** (here 2025): withheld from training and scored
   through `panel.score_new(...)` using only the training standardization and
   history available through 2024.

We simulate a synthetic 36-account commercial fleet portfolio across 2019 to
2025 (12 small, 12 mid-size and 12 large fleets) with persistent account
differences, a drifting annual risk factor, and loss-ratio variance that
declines with account size. Account `A16` leaves the book in 2022 and returns
in 2023, so 2022 is a missing policy year.

```python
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from great_tables import GT

from prospicio.credibility import (
    BayesLogisticCredibility,
    ExperiencePanel,
    LogisticCredibility,
    calibration_slope,
    score_predictions,
    signal_check,
)
from prospicio.distributions import Gamma, NegativeBinomial, Normal

N_ACCOUNTS = 36
YEARS = list(range(2019, 2026))
N_YEARS = len(YEARS)
NORM = Normal(0.0, 1.0)

z_perm = list(NORM.sample(N_ACCOUNTS, seed=201))
z_trans = np.array(NORM.sample(N_ACCOUNTS * N_YEARS, seed=202)).reshape(N_ACCOUNTS, N_YEARS)
u_gamma = np.array(NORM.sample(N_ACCOUNTS * N_YEARS, seed=203)).reshape(N_ACCOUNTS, N_YEARS)
u_count = np.array(NORM.sample(N_ACCOUNTS * N_YEARS, seed=204)).reshape(N_ACCOUNTS, N_YEARS)
base_prem = np.concatenate([
    np.linspace(50.0, 125.0, 12),
    np.linspace(250.0, 580.0, 12),
    np.linspace(1200.0, 2800.0, 12),
])

accounts, periods, premium, losses, veh_years, claims = [], [], [], [], [], []
for i in range(N_ACCOUNTS):
    acc_id = f"A{i + 1:02d}"
    perm = 0.22 * z_perm[i]
    trans = 0.32 * float(z_trans[i, 0])
    for j, yr in enumerate(YEARS):
        if j > 0:
            trans = 0.72 * trans + 0.32 * math.sqrt(1.0 - 0.72**2) * float(z_trans[i, j])
        if acc_id == "A16" and yr == 2022:
            continue
        e = round(float(base_prem[i]) * (1.0 + 0.03 * j + 0.02 * (((i + 1) * 7 + (j + 1) * 3) % 5 - 2)), 1)
        mu = 0.64 * (e / 400.0) ** (-0.06) * math.exp(perm + trans)
        shape = 2.5 * (e / 100.0) ** 0.85
        lr = Gamma(shape, mu / shape).quantile(NORM.cdf(float(u_gamma[i, j])))
        vy = float(round(e / 4.0))
        mc = vy * 0.08 * (mu / 0.64)
        c_val = float(NegativeBinomial.from_mean_variance(mc, mc + mc * mc / 2.5).quantile(NORM.cdf(float(u_count[i, j]))))
        accounts.append(acc_id)
        periods.append(yr)
        premium.append(e)
        losses.append(round(e * lr, 2))
        veh_years.append(vy)
        claims.append(c_val)

known = [p <= 2024 for p in periods]
panel_train = ExperiencePanel(
    [a for a, m in zip(accounts, known) if m],
    [p for p, m in zip(periods, known) if m],
    [e for e, m in zip(premium, known) if m],
    [l for l, m in zip(losses, known) if m],
    [p >= 2021 for p, m in zip(periods, known) if m],
    input="amount",
    max_lags=5,
)

rows = []
for band in ("Small", "Mid", "Large"):
    idx = [
        k for k in range(panel_train.n_rows)
        if panel_train.is_train[k] and panel_train.exposure_band_labels[k] == band
    ]
    exp_sum = sum(panel_train.exposure[k] for k in idx)
    loss_sum = sum(panel_train.raw_losses[k] for k in idx)
    rows.append({
        "band": band,
        "train_rows": len(idx),
        "mean_prem": exp_sum / len(idx),
        "total_prem": exp_sum,
        "loss_ratio": loss_sum / exp_sum,
    })

(GT(pd.DataFrame(rows), rowname_col="band")
 .tab_header("Training portfolio by exposure tercile (2021 to 2024)",
             "On-level earned premium in thousands; exposure-weighted loss ratio")
 .cols_label(train_rows="rows", mean_prem="mean prem (k)", total_prem="total prem (k)", loss_ratio="loss ratio")
 .fmt_integer("train_rows")
 .fmt_number(["mean_prem", "total_prem"], decimals=1)
 .fmt_number("loss_ratio", decimals=3))
```

```text
       rows  mean prem (k)  total prem (k)  loss ratio
Small    48           96.7         4,643.8       0.851
Mid      47          459.8        21,610.2       0.764
Large    48        2,209.3       106,048.2       0.690
```

**Calendar-period normalization.** The default is `calendar_normalization=False`
(`"none"`), which expects losses and premiums to be trended and on-level. When
you divide each year's loss ratio by a calendar-year portfolio mean, use
`calendar_normalization="training_only"` (or `True`). That mode fits period
means on training rows only and requires explicit `period_means` for warmup or
future periods so realized future outcomes cannot enter a pricing model. The
`"retrospective"` mode computes period means across all rows in the panel and
is for reproducing historical benchmark tables (Morris 2026, Section 3.1,
Option B; Morris's 27% wMSE reduction on Commercial Auto uses the realized
test-year portfolio mean as complement, while the prior-year mean gives 25%).

```python
norm_train = ExperiencePanel(
    [a for a, m in zip(accounts, known) if m],
    [p for p, m in zip(periods, known) if m],
    [e for e, m in zip(premium, known) if m],
    [l for l, m in zip(losses, known) if m],
    [p >= 2021 for p, m in zip(periods, known) if m],
    input="amount",
    max_lags=5,
    calendar_normalization="training_only",
    period_means={2019: 0.65, 2020: 0.65},
)
try:
    norm_train.score_new(["A01", "A01"], [2024, 2025], [60.0, 62.0], [36.0, 38.0])
except ValueError as err:
    print("missing 2025 period mean refused:", "period_means" in str(err) or "period" in str(err))
scored_norm = norm_train.score_new(
    ["A01", "A01"], [2024, 2025], [60.0, 62.0], [36.0, 38.0],
    period_means={2025: norm_train.period_means[2024]},
)
print(f"2024 fitted mean: {norm_train.period_means[2024]:.4f}; "
      f"2025 carried forward: {scored_norm.row_period_means[1]:.4f}")
```

```text
missing 2025 period mean refused: True
2024 fitted mean: 0.6983; 2025 carried forward: 0.6983
```

## 2. Pre-modelling historical signal check

Before you fit a credibility model, check whether past experience predicts next
year's loss ratio. `signal_check` runs an exposure-weighted linear regression
of each training row's loss ratio on its flat (`lambda = 1`) exposure-weighted
past average, overall and by exposure band (Morris 2026, Section 3.2).

```python
sig = signal_check(panel_train, training_only=True)
sig_rows = [*sig["by_band"], sig["overall"]]
(GT(pd.DataFrame(sig_rows)[["band", "n_obs", "slope", "intercept", "r_squared", "total_exposure"]],
    rowname_col="band")
 .tab_header("Pre-modelling historical signal check (2021 to 2024)",
             "Weighted OLS of loss ratio on flat past average; total exposure in thousands")
 .cols_label(n_obs="rows", r_squared="R^2", total_exposure="exposure (k)")
 .fmt_integer("n_obs")
 .fmt_number(["slope", "intercept", "r_squared"], decimals=3)
 .fmt_number("total_exposure", decimals=1))
```

```text
         rows  slope  intercept    R^2  exposure (k)
Small      48  0.027      0.830  0.000       4,643.8
Mid        47  0.807      0.187  0.428      21,610.2
Large      48  0.519      0.304  0.201     106,048.2
overall   143  0.579      0.279  0.226     132,302.2
```

The Mid and Large bands show positive slopes and clear `R^2`, while the Small
band carries higher sampling noise and a near-zero slope. That pattern calls
for credibility `Z` that increases with lookback exposure.

## 3. Fitting on earlier periods

On training rows with positive exposure, `LogisticCredibility` models the
expected loss ratio `r_it` as an arithmetic blend of the complement `mu_it` and
the decayed historical loss ratio `f_it(lambda)`:

- `mu_it = exp(alpha + beta * log_exposure_std_it)` by default (or a fixed
  complement supplied from a manual rating plan via `complement="fixed"`).
- `Z_it = 1 / (1 + exp(-(a_Z + b_Z * log_lookback_exposure_std_it)))`, with
  `Z_it = 0` when lookback exposure is zero.
- `lambda_it = 1 / (1 + exp(-d . x_it))` weights lag `k` by
  `lambda_it^(k - 1) * E_{i, t-k}` inside the arithmetic EWMA `f_it`.
- `r_it = (1 - Z_it) * mu_it + Z_it * f_it` for `blend="arithmetic"` (the
  default). Setting `blend="geometric"` gives `mu_it^(1 - Z_it) * f_it^Z_it`
  using the same decayed arithmetic average `f_it`, floored at `1e-8` before
  taking the logarithm.

We fit three models by maximum likelihood (`priors=None`) under the default
exposure-weighted gamma likelihood (`weight_exponent=1.0`, case weights
`E / mean_train(E)`):

1. **Rolling Bühlmann-Straub (`fit_bs`)**: flat complement, no decay
   (`decay_features=None`), and `z.log_lookback_exposure` fixed at the training
   standard deviation `s` of `log(lookback_exposure)`. With `b_Z = s`,
   `Z = E_tilde / (E_tilde + K)` where `K = exp(m - a_Z)`.
2. **Flat-decay logistic credibility (`fit_flat`)**: log-linear complement and
   free `b_Z`, with `lambda = 1`.
3. **Scalar-decay logistic credibility (`fit_scalar`)**: adds a scalar decay
   parameter `decay.intercept` (`logit(lambda)`).

```python
sd_lle = panel_train.standardization.log_lookback_exposure["sd"]
mean_lle = panel_train.standardization.log_lookback_exposure["mean"]

fit_bs = LogisticCredibility(
    complement_features=["intercept"],
    decay_features=None,
    fixed={"z.log_lookback_exposure": sd_lle},
    weight_exponent=1.0,
).fit(panel_train)

fit_flat_bs_slope = LogisticCredibility(
    decay_features=None,
    fixed={"z.log_lookback_exposure": sd_lle},
    weight_exponent=1.0,
).fit(panel_train)

fit_flat = LogisticCredibility(
    decay_features=None,
    weight_exponent=1.0,
).fit(panel_train)

fit_scalar = LogisticCredibility(
    decay_features="scalar",
    weight_exponent=1.0,
).fit(panel_train)

lam_hat = 1.0 / (1.0 + math.exp(-fit_scalar.coefficients["decay.intercept"]))
k_bs = math.exp(mean_lle - fit_bs.coefficients["z.intercept"])
raw_a, raw_b = fit_scalar.raw_z_coefficients

par_rows = [
    {"parameter": name, "estimate": val, "sandwich_se": se}
    for name, val, se in zip(fit_scalar.names, fit_scalar.params, fit_scalar.standard_errors)
]
(GT(pd.DataFrame(par_rows), rowname_col="parameter")
 .tab_header("Scalar-decay gamma fit on 2021 to 2024 (weight_exponent = 1)",
             "Maximum likelihood estimates and account-clustered sandwich SEs")
 .cols_label(sandwich_se="sandwich SE")
 .fmt_number(["estimate", "sandwich_se"], decimals=4))
```

```text
                         estimate  sandwich SE
complement.intercept      -0.1693       0.2356
complement.log_exposure    0.0108       0.2638
z.intercept                0.0838       1.4256
z.log_lookback_exposure    2.2387       0.9114
log_shape                  1.8767       0.1393
decay.intercept           -0.2833       0.6103
```

```python
lrt_slope = fit_flat.likelihood_ratio_test(fit_flat_bs_slope)
print(f"converged: {fit_scalar.converged}; weighted log-likelihood: "
      f"BS {fit_bs.log_likelihood:.3f}, flat {fit_flat.log_likelihood:.3f}, scalar {fit_scalar.log_likelihood:.3f}")
print(f"scalar lambda: {lam_hat:.4f}; implied B-S K: {k_bs:,.1f}k; "
      f"raw Z coeffs on log(E_tilde): a = {raw_a:.3f}, b = {raw_b:.3f}")
print(f"LRT free b_Z vs B-S slope (lambda = 1): stat = {lrt_slope['statistic']:.3f}, "
      f"df = {lrt_slope['df']}, p = {lrt_slope['p_value']:.3f}, weighted = {lrt_slope['weighted']}")
```

```text
converged: True; weighted log-likelihood: BS -11.215, flat -10.535, scalar -5.285
scalar lambda: 0.4297; implied B-S K: 896.8k; raw Z coeffs on log(E_tilde): a = -11.766, b = 1.639
LRT free b_Z vs B-S slope (lambda = 1): stat = 0.242, df = 1, p = 0.623, weighted = True
```

Three facts help you read those numbers:

- `raw_z_coefficients` maps `(a_Z, b_Z)` back from standardized
  `log(lookback_exposure)` to natural `log(E_tilde)`. Here `b = 1.639` is
  steeper than Bühlmann-Straub's `b = 1`, giving small accounts less weight and
  large accounts more weight.
- `likelihood_ratio_test` enforces strict nesting, convergence, identical
  estimation rows, and maximum-likelihood status (`priors=None`). Because
  `weight_exponent = 1.0` uses unequal case weights, the likelihood is a
  quasi-likelihood (`weighted = True`), so its chi-square p-value is
  approximate. Under default finite bounds (`logit(lambda) <= 6`), `lambda = 1`
  is a boundary limit outside the box, so `likelihood_ratio_test` refuses to
  compare `decay_features=None` against bounded scalar decay.
- Sandwich standard errors are `NaN` for fixed parameters and for any parameter
  at a box bound. Section 5 computes a profile-likelihood interval for
  `decay.intercept` on the unweighted exposure-dispersion likelihood, where the
  chi-square(1) reference is exact.

## 4. Predicting the held-out period and checking a blend by hand

To price the 2025 renewal year without leaking 2025 outcomes into training
statistics, score the 2025 accounts through `panel_train.score_new(...)`. Pass
the prior known years (2019 to 2024) alongside the 2025 rows so the panel
builds time-aligned lags from 2024 back to 2020. We also append a brand-new
account `NEW1` (earned premium 350 thousand in 2025, no prior history).

```python
score_accounts = [*accounts, "NEW1"]
score_periods = [*periods, 2025]
score_premium = [*premium, 350.0]
score_losses = [*losses, 210.0]

panel_2025 = panel_train.score_new(score_accounts, score_periods, score_premium, score_losses)
pred_scalar = fit_scalar.predict(panel_2025)
pred_bs = fit_bs.predict(panel_2025)

show_ids = ["A01", "A16", "A20", "A31", "NEW1"]
ex_rows = []
for aid in show_ids:
    k = next(i for i, (a, p) in enumerate(zip(panel_2025.accounts, panel_2025.periods))
             if a == aid and p == 2025)
    ex_rows.append({
        "account": aid,
        "band": panel_2025.exposure_band_labels[k],
        "prem_k": panel_2025.exposure[k],
        "complement": pred_scalar["complement"][k],
        "z": pred_scalar["z"][k],
        "experience": pred_scalar["experience"][k],
        "rate": pred_scalar["rate"][k],
        "implied_k": pred_scalar["implied_k"][k],
    })

(GT(pd.DataFrame(ex_rows), rowname_col="account")
 .tab_header("Held-out 2025 renewal predictions (scalar-decay gamma fit)",
             "Premium and implied K in thousands; rates are dimensionless loss ratios")
 .cols_label(prem_k="prem (k)", implied_k="implied K (k)")
 .fmt_number("prem_k", decimals=1)
 .fmt_number(["complement", "z", "experience", "rate"], decimals=4)
 .fmt_number("implied_k", decimals=1)
 .sub_missing(missing_text="-"))
```

```text
       band  prem (k)  complement       z  experience    rate  implied K (k)
A01   Small      60.0      0.8305  0.0708      0.2449  0.7890        3,578.8
A16     Mid     408.0      0.8436  0.5463      0.4602  0.6342        1,219.8
A20     Mid     533.6      0.8455  0.7431      0.4806  0.5744          866.9
A31   Large   2,487.3      0.8562  0.9715      1.0587  1.0529          331.3
NEW1    Mid     350.0      0.8426  0.0000           -  0.8426              -
```

Notice `NEW1`: with zero lookback exposure, `Z = 0.0000`, `experience` is
absent, and the indicated rate equals its complement (`0.8426`) exactly.

**Hand-checkable blend for account `A16` in 2025.** Account `A16` was absent in
2022 (`lag 3` is missing). Because `ExperiencePanel` aligns lags by calendar
period, 2022 has `lag_present = False` and `lag_exposure = 0`, while 2021 keeps
exponent `k - 1 = 3` (`lambda^3`) and 2020 keeps `k - 1 = 4` (`lambda^4`). The
block below verifies the decayed experience `f_hat`, the arithmetic blend
`(1 - Z) * mu + Z * f_hat`, the implied Bühlmann-Straub constant
`K = E_tilde * (1 - Z) / Z`, the 90% effective lookback
`W*(lambda) = ceil(ln(0.1) / ln(lambda))`, and the mean memory
`1 / (1 - lambda)`.

```python
k16 = next(i for i, (a, p) in enumerate(zip(panel_2025.accounts, panel_2025.periods))
           if a == "A16" and p == 2025)
lam = pred_scalar["decay"][k16]
lag_rows = []
num, den = 0.0, 0.0
for lag in range(1, panel_2025.max_lags + 1):
    present = panel_2025.lag_present[k16][lag - 1]
    e_lag = float(panel_2025.lag_exposures[k16][lag - 1])
    lr_lag = float(panel_2025.lag_ratios[k16][lag - 1])
    decay_wt = lam ** (lag - 1)
    eff_wt = decay_wt * e_lag if present else 0.0
    if present:
        num += eff_wt * lr_lag
        den += eff_wt
    lag_rows.append({
        "lag": f"lag {lag} ({2025 - lag})",
        "present": "yes" if present else "no",
        "prem_k": e_lag,
        "loss_ratio": lr_lag if present else float("nan"),
        "decay_wt": decay_wt,
        "eff_wt": eff_wt,
    })

(GT(pd.DataFrame(lag_rows), rowname_col="lag")
 .tab_header("Lookback lags for account A16 at 2025 renewal",
             "Earned premium and effective weight in thousands; missing 2022 keeps true exponents")
 .cols_label(prem_k="prem (k)", loss_ratio="loss ratio", decay_wt="lambda^(k-1)", eff_wt="weight (k)")
 .fmt_number(["prem_k", "eff_wt"], decimals=1)
 .fmt_number(["loss_ratio", "decay_wt"], decimals=4)
 .sub_missing(missing_text="-"))
```

```text
              present  prem (k)  loss ratio  lambda^(k-1)  weight (k)
lag 1 (2024)      yes     377.4      0.4869        1.0000       377.4
lag 2 (2023)      yes     380.8      0.3466        0.4297       163.6
lag 3 (2022)       no       0.0           -        0.1846         0.0
lag 4 (2021)      yes     353.6      0.6567        0.0793        28.0
lag 5 (2020)      yes     357.0      0.7088        0.0341        12.2
```

```python
f_hand = num / den
z16 = pred_scalar["z"][k16]
mu16 = pred_scalar["complement"][k16]
r_hand = (1.0 - z16) * mu16 + z16 * f_hand
k_hand = panel_2025.lookback_exposure[k16] * (1.0 - z16) / z16
w_star_hand = math.ceil(math.log(0.1) / math.log(lam))
mem_hand = 1.0 / (1.0 - lam)

print(f"decayed experience f_hat: hand {f_hand:.6f}  prospicio {pred_scalar['experience'][k16]:.6f}")
print(f"blended account rate:     hand {r_hand:.6f}  prospicio {pred_scalar['rate'][k16]:.6f}")
print(f"implied K (thousands):    hand {k_hand:.2f}    prospicio {pred_scalar['implied_k'][k16]:.2f}")
print(f"effective lookback W*:    hand {w_star_hand} years   prospicio {pred_scalar['effective_lookback'][k16]:.0f} years")
print(f"mean memory 1/(1-lambda): hand {mem_hand:.4f} years  prospicio {pred_scalar['mean_memory'][k16]:.4f} years")
```

```text
decayed experience f_hat: hand 0.460213  prospicio 0.460213
blended account rate:     hand 0.634163  prospicio 0.634163
implied K (thousands):    hand 1219.83    prospicio 1219.83
effective lookback W*:    hand 3 years   prospicio 3 years
mean memory 1/(1-lambda): hand 1.7533 years  prospicio 1.7533 years
```

Every component matches the formula to the last printed digit. Plotting the
credibility weight `Z` against lookback exposure on 2025 renewals compares the
fitted logistic curve with rolling Bühlmann-Straub (`b = 1`).

```python
hold_existing = [p == 2025 and a != "NEW1" for a, p in zip(panel_2025.accounts, panel_2025.periods)]
e_look = np.array([panel_2025.lookback_exposure[i] for i, h in enumerate(hold_existing) if h])
z_sc = np.array([pred_scalar["z"][i] for i, h in enumerate(hold_existing) if h])
z_bs = np.array([pred_bs["z"][i] for i, h in enumerate(hold_existing) if h])
order = np.argsort(e_look)

fig, ax = plt.subplots()
ax.plot(e_look[order], z_sc[order], marker="o", markersize=4, label="Logistic credibility (scalar decay)")
ax.plot(e_look[order], z_bs[order], linestyle="--", label="Rolling Bühlmann-Straub (b = 1)")
ax.set_xscale("log")
ax.set_xlabel("lookback earned premium, thousands (log scale)")
ax.set_ylabel("credibility weight Z")
ax.set_title("Credibility weight by lookback exposure on 2025 renewals")
ax.legend()
```

## 5. Held-out scoring, dispersion by exposure, and profile likelihood

We score the 36 existing accounts' 2025 renewal predictions against realized
2025 loss ratios with `score_predictions`, using rolling Bühlmann-Straub as
`reference` and 2,000 account-level bootstrap replications (`level=0.90`,
`seed=48`). `wMSE` is exposure-weighted mean squared error on the loss-ratio
scale; `log_wmse` is exposure-weighted MSE on `log(loss ratio)` (Morris 2026,
Table 3).

```python
hold_acc = [a for a, h in zip(panel_2025.accounts, hold_existing) if h]
hold_act = [r for r, h in zip(panel_2025.raw_ratios, hold_existing) if h]
hold_exp = [e for e, h in zip(panel_2025.exposure, hold_existing) if h]
hold_bands = [b for b, h in zip(panel_2025.exposure_band_labels, hold_existing) if h]
hold_pred = [r for r, h in zip(pred_scalar["absolute_rate"], hold_existing) if h]
hold_ref = [r for r, h in zip(pred_bs["absolute_rate"], hold_existing) if h]

scored = score_predictions(
    hold_acc, hold_act, hold_pred, hold_exp,
    bands=hold_bands, reference=hold_ref, n_draws=2000, level=0.90, seed=48,
)
ov = scored["overall"]
metric_rows = [
    {"metric": "wMSE", "estimate": ov["wmse"]["estimate"], "lo90": ov["wmse"]["lower"], "hi90": ov["wmse"]["upper"]},
    {"metric": "log-wMSE", "estimate": ov["log_wmse"]["estimate"], "lo90": ov["log_wmse"]["lower"], "hi90": ov["log_wmse"]["upper"]},
    {"metric": "normalized Gini", "estimate": ov["normalized_gini"]["estimate"], "lo90": ov["normalized_gini"]["lower"], "hi90": ov["normalized_gini"]["upper"]},
    {"metric": "calibration slope", "estimate": ov["calibration_slope"]["estimate"], "lo90": ov["calibration_slope"]["lower"], "hi90": ov["calibration_slope"]["upper"]},
    {"metric": "wMSE change vs B-S", "estimate": ov["wmse_change_vs_reference"]["estimate"], "lo90": ov["wmse_change_vs_reference"]["lower"], "hi90": ov["wmse_change_vs_reference"]["upper"]},
]
(GT(pd.DataFrame(metric_rows), rowname_col="metric")
 .tab_header("Held-out 2025 scoring (36 existing accounts)",
             "Account-level bootstrap 90% intervals from 2,000 draws")
 .cols_label(lo90="5%", hi90="95%")
 .fmt_number(["estimate", "lo90", "hi90"], decimals=4))
```

```text
                    estimate       5%      95%
wMSE                  0.0421   0.0201   0.0715
log-wMSE              0.0623   0.0413   0.0898
normalized Gini       0.8883   0.7802   0.9435
calibration slope     0.9488   0.6469   1.2301
wMSE change vs B-S   -0.2304  -0.3254  -0.0793
```

Scalar decay lowers held-out `wMSE` by 23.0% relative to rolling
Bühlmann-Straub, with the full 90% bootstrap interval below zero (`-32.5%` to
`-7.9%`), a normalized Gini of `0.888`, and an overall calibration slope near
`1.0`. `calibration_slope` also checks calibration within each exposure band:

```python
cal = calibration_slope(hold_act, hold_pred, hold_exp, bands=hold_bands)
cal_rows = [*cal["by_band"], cal["overall"]]
(GT(pd.DataFrame(cal_rows)[["band", "n_obs", "slope", "intercept", "r_squared"]],
    rowname_col="band")
 .tab_header("Held-out 2025 calibration by exposure band",
             "Exposure-weighted OLS of realized loss ratio on predicted rate")
 .cols_label(n_obs="rows", r_squared="R^2")
 .fmt_integer("n_obs")
 .fmt_number(["slope", "intercept", "r_squared"], decimals=3))
```

```text
         rows  slope  intercept    R^2
Small      12  6.370     -4.469  0.318
Mid        12  0.581      0.154  0.695
Large      12  1.067     -0.046  0.719
overall    36  0.949      0.009  0.611
```

In the Small band, strong shrinkage toward the complement compresses predicted
rates into a narrow range, which produces a steep within-band slope (`6.370`)
even when overall calibration (`0.949`) is well balanced. Morris (2026) notes
the same Small-band compression on Commercial Auto.

**Exposure-dependent dispersion and profile likelihood.** Under
`weight_exponent=1.0`, large accounts dominate the single gamma shape
parameter, so plug-in predictive intervals are too narrow for small accounts.
Setting `dispersion="by_exposure"` models `log_shape = phi0 + phi1 * log(E)`
(centred internally at the training mean of `log(E)`), where `phi1 = 1` matches
Bühlmann-Straub variance scaling `Var proportional to 1 / E` (Morris 2026,
Section 2.5.2). Fitting unweighted (`weight_exponent=0.0`) lets us test
`dispersion="by_exposure"` against constant dispersion with an exact
likelihood-ratio test (`weighted=False`) and compute an exact
profile-likelihood interval for `decay.intercept` (preferred over Wald
intervals when decay can approach 0 or 1).

```python
fit_const_w0 = LogisticCredibility(
    decay_features="scalar", weight_exponent=0.0, dispersion="constant"
).fit(panel_train)
fit_disp_w0 = LogisticCredibility(
    decay_features="scalar", weight_exponent=0.0, dispersion="by_exposure"
).fit(panel_train)

lrt_disp = fit_disp_w0.likelihood_ratio_test(fit_const_w0)
phi0, phi1 = fit_disp_w0.dispersion_coefficients
prof_decay = fit_disp_w0.profile_interval(panel_train, "decay.intercept", level=0.95)
lam_w0 = 1.0 / (1.0 + math.exp(-prof_decay["estimate"]))
lam_lo = 1.0 / (1.0 + math.exp(-prof_decay["lower"]))
lam_hi = 1.0 / (1.0 + math.exp(-prof_decay["upper"]))

print(f"dispersion by exposure (w = 0): phi0 = {phi0:.3f}, phi1 = {phi1:.3f}; "
      f"LRT = {lrt_disp['statistic']:.2f}, df = {lrt_disp['df']}, p = {lrt_disp['p_value']:.2e}, "
      f"weighted = {lrt_disp['weighted']}")
print(f"profile 95% CI for decay.intercept: [{prof_decay['lower']:.3f}, {prof_decay['upper']:.3f}] "
      f"(open: {prof_decay['lower_open']}, {prof_decay['upper_open']})")
print(f"profile 95% CI on lambda scale:     {lam_w0:.3f} [{lam_lo:.3f}, {lam_hi:.3f}]")
```

```text
dispersion by exposure (w = 0): phi0 = -0.681, phi1 = 0.355; LRT = 16.74, df = 1, p = 4.29e-05, weighted = False
profile 95% CI for decay.intercept: [-1.320, 3.062] (open: False, False)
profile 95% CI on lambda scale:     0.507 [0.211, 0.955]
```

```python
cov_w1 = fit_scalar.coverage(panel_2025, hold_existing, level=0.90)
cov_c0 = fit_const_w0.coverage(panel_2025, hold_existing, level=0.90)
cov_d0 = fit_disp_w0.coverage(panel_2025, hold_existing, level=0.90)

cov_rows = []
for b1, b0, bd in zip(cov_w1["bands"], cov_c0["bands"], cov_d0["bands"]):
    cov_rows.append({
        "band": b1["band"],
        "const_w1": b1["rate"],
        "const_w0": b0["rate"],
        "by_exp_w0": bd["rate"],
    })
cov_rows.append({
    "band": "overall",
    "const_w1": cov_w1["rate"],
    "const_w0": cov_c0["rate"],
    "by_exp_w0": cov_d0["rate"],
})
(GT(pd.DataFrame(cov_rows), rowname_col="band")
 .tab_header("Held-out 2025 empirical coverage of 90% plug-in intervals",
             "Share of realized 2025 loss ratios inside the equal-tailed 90% interval (12 accounts per band)")
 .cols_label(const_w1="constant (w=1)", const_w0="constant (w=0)", by_exp_w0="by exposure (w=0)")
 .fmt_percent(["const_w1", "const_w0", "by_exp_w0"], decimals=1))
```

```text
         constant (w=1)  constant (w=0)  by exposure (w=0)
Small             75.0%           83.3%              91.7%
Mid              100.0%          100.0%             100.0%
Large            100.0%          100.0%             100.0%
overall           91.7%           94.4%              97.2%
```

At matched unweighted estimation (`weight_exponent=0.0`), allowing shape to
grow with exposure lifts Small-band 90% coverage from `83.3%` to `91.7%` (up
from `75.0%` under the exposure-weighted constant-shape fit).

## 6. Conservative posterior rates versus future outcomes

Plug-in predictive intervals treat fitted parameters as known.
`BayesLogisticCredibility` samples the joint posterior with the No-U-Turn
Sampler (NUTS), starting every chain from the unbounded MAP mode.

**Sampler settings.** To keep this guide well within CI execution limits, we
use 2 chains of 300 warm-up and 300 kept draws (`seed=48`). For production
pricing or reproducing Morris (2026) Listing 2, use
`BayesLogisticCredibility.paper()` (4 chains of 1,000 warm-up and 1,000 kept
draws, `target_accept=0.97`, `seed=48`, tercile decay, `listing_2` priors).

Two distinct actuarial quantities come from the posterior:

1. **Conservative rate `R*(q)`** (`fit.conservative_rate(panel, q=0.95)`): the
   `q` quantile of the account's posterior **expected loss ratio** (Morris
   2026, equation 9). It measures **parameter uncertainty only**. The gap
   `R*(0.95) - E[r_it | data]` is an estimation-risk load on the technical rate.
2. **Posterior predictive outcome** (`fit.predictive` and
   `fit.predictive_intervals`): draws a posterior parameter vector and then
   simulates one future annual loss ratio from the Gamma likelihood. It adds
   **process uncertainty** on top of parameter uncertainty, so its 95% upper
   bound is far wider than `R*(0.95)`.

Because the last bit of `exp` and `log` differs across operating systems, NUTS
trajectories and exact Monte Carlo digits differ slightly between Windows and
Linux. The checked block below verifies the exact MAP log-posterior, MCMC
convergence diagnostics, the ordering among posterior mean rate, `R*(0.95)`,
and the 95% posterior predictive upper bound, and PSIS-LOO model comparison
against a flat-decay Bayesian model. Remember that `loo()` is computed at the
observation level, so PSIS-LOO is optimistic on panel data where accounts
repeat across years.

```python
bayes_spec = LogisticCredibility(
    decay_features="scalar",
    weight_exponent=0.0,
    dispersion="by_exposure",
    priors={"preset": "listing_2", "log_shape_slope": (0.0, 1.0)},
)
bayes_flat_spec = LogisticCredibility(
    decay_features=None,
    weight_exponent=0.0,
    dispersion="by_exposure",
    priors={"preset": "listing_2", "log_shape_slope": (0.0, 1.0)},
)

bfit = BayesLogisticCredibility(
    bayes_spec, chains=2, tune=300, draws=300, seed=48
).fit(panel_train)
bfit_flat = BayesLogisticCredibility(
    bayes_flat_spec, chains=2, tune=300, draws=300, seed=48
).fit(panel_train)

diag = bfit.diagnostics()
acc_post = bfit.account_posterior(panel_2025, rows=hold_existing, level=0.95)
cons_95 = bfit.conservative_rate(panel_2025, q=0.95, rows=hold_existing)
pred_iv = bfit.predictive_intervals(panel_2025, level=0.95, seed=48)
pred_dist = bfit.predictive(panel_2025, rows=hold_existing, n_sims=1000, seed=48)
loo_decay = bfit.loo()
loo_cmp = bfit.compare(bfit_flat)

post_means = acc_post["absolute_rate"]["mean"]
cons_rates = cons_95["absolute_rate"]
pred_uppers = [pred_iv["upper"][i] for i in acc_post["rows"]]
map_rates = [bfit.map.predict(panel_2025)["absolute_rate"][i] for i in acc_post["rows"]]

checks = [
    ("chains and kept draws", diag["n_draws"] == 600 and bfit.chains == 2),
    ("zero divergent transitions", bfit.divergences == 0),
    ("max R-hat < 1.05", diag["max_rhat"] < 1.05),
    ("min bulk ESS > 150", diag["min_ess_bulk"] > 150),
    ("Pareto k < 0.7 on at least 140 of 143 rows",
     sum(k < 0.7 for k in loo_decay.pareto_k) >= 140),
    ("R*(0.95) > posterior mean rate for all 36 accounts",
     all(c > m for c, m in zip(cons_rates, post_means))),
    ("95% predictive upper > R*(0.95) for all 36 accounts",
     all(u > c for u, c in zip(pred_uppers, cons_rates))),
    ("posterior mean agrees with MAP within 0.08",
     all(abs(m - r) < 0.08 for m, r in zip(post_means, map_rates))),
    ("PSIS-LOO favors scalar decay (elpd_diff > 0)", loo_cmp["elpd_diff"] > 0),
    ("joint predictive distribution shape matches 36 accounts",
     pred_dist.n_components == 36 and pred_dist.n_sims == 1000),
]
print(f"unbounded MAP log-posterior: {bfit.map_log_density:.4f}")
for label, ok in checks:
    print(f"{label:55s} {ok}")
```

```text
unbounded MAP log-posterior: -55.2399
chains and kept draws                                   True
zero divergent transitions                              True
max R-hat < 1.05                                        True
min bulk ESS > 150                                      True
Pareto k < 0.7 on at least 140 of 143 rows              True
R*(0.95) > posterior mean rate for all 36 accounts      True
95% predictive upper > R*(0.95) for all 36 accounts     True
posterior mean agrees with MAP within 0.08              True
PSIS-LOO favors scalar decay (elpd_diff > 0)            True
joint predictive distribution shape matches 36 accounts True
```

The figure below displays nine representative held-out accounts (three from
each exposure band): the posterior mean rate, the conservative rate `R*(0.95)`
(parameter uncertainty only), the 95% posterior predictive upper bound
(parameter plus process uncertainty), and the realized 2025 loss ratio in grey.

```python
pick = [0, 3, 8, 12, 15, 20, 24, 28, 30]
x_pos = np.arange(len(pick))
labels = [f"{acc_post['accounts'][j]}\n({panel_2025.exposure_band_labels[acc_post['rows'][j]][0]})" for j in pick]
m_vals = [post_means[j] for j in pick]
c_vals = [cons_rates[j] for j in pick]
u_vals = [pred_uppers[j] for j in pick]
obs_vals = [panel_2025.raw_ratios[acc_post["rows"][j]] for j in pick]

fig, ax = plt.subplots()
ax.scatter(x_pos, obs_vals, color="0.75", s=40, zorder=2, label="realized 2025 loss ratio")
ax.plot(x_pos, m_vals, marker="o", linestyle="-", label="posterior mean rate")
ax.plot(x_pos, c_vals, marker="s", linestyle="--", label="conservative rate R*(0.95)")
ax.plot(x_pos, u_vals, marker="^", linestyle=":", label="95% predictive upper bound")
ax.set_xticks(x_pos)
ax.set_xticklabels(labels)
ax.set_ylabel("loss ratio")
ax.set_title("Parameter uncertainty R*(0.95) vs single-year outcome uncertainty")
ax.legend()
```

For every account, the estimation-risk load from posterior mean to `R*(0.95)`
is modest and shrinks with account size, while the 95% upper bound of a single
future year sits much higher because annual loss volatility dominates
one-period outcomes.

## 7. Choosing the likelihood: gamma, Tweedie, Poisson, and negative binomial

Match the likelihood family to the response scale and the presence of zero
observations:

| Family | Panel `input` | Zeros in training | Exposure role | Case weights | Dispersion |
|---|---|---|---|---|---|
| `"gamma"` | `"amount"` or `"ratio"` | Not allowed (`y > 0`) | Case weight `E^omega` and covariates | `E^omega / mean(E^omega)` | `"constant"` or `"by_exposure"` |
| `"tweedie"` | `"amount"` or `"ratio"` | Allowed (`y >= 0`) | Case weight `E^omega` and covariates | `E^omega / mean(E^omega)` | `"constant"` or `"by_exposure"` (`1 < power < 2`) |
| `"poisson"` | `"count"` | Allowed (`C >= 0`) | Offset (`mean = E * rate`) | Unit weight (`omega` ignored) | None |
| `"negative_binomial"` | `"count"` | Allowed (`C >= 0`) | Offset (`mean = E * rate`) | Unit weight (`omega` ignored) | `"constant"` or `"by_exposure"` |

**Zero-loss account-years with Tweedie.** Suppose small account `A02` had zero
incurred loss in 2023. The gamma likelihood rejects a zero training response,
while `family="tweedie"` with `power=1.5` models the point mass at zero and
positive losses together.

```python
losses_with_zero = list(losses)
idx_zero = next(i for i, (a, p) in enumerate(zip(accounts, periods)) if a == "A02" and p == 2023)
losses_with_zero[idx_zero] = 0.0

panel_zero = ExperiencePanel(
    [a for a, m in zip(accounts, known) if m],
    [p for p, m in zip(periods, known) if m],
    [e for e, m in zip(premium, known) if m],
    [l for l, m in zip(losses_with_zero, known) if m],
    [p >= 2021 for p, m in zip(periods, known) if m],
    input="amount",
    max_lags=5,
)
try:
    LogisticCredibility(family="gamma", decay_features="scalar").fit(panel_zero)
except ValueError as err:
    print("gamma on zero-loss training row refused:", "positive" in str(err))

fit_tw = LogisticCredibility(
    family="tweedie", power=1.5, decay_features="scalar", weight_exponent=0.0, n_starts=2
).fit(panel_zero)
tw_q = fit_tw.predictive_quantiles(panel_zero, [0.05, 0.50, 0.95])
k_a02 = next(i for i, (a, p) in enumerate(zip(panel_zero.accounts, panel_zero.periods))
             if a == "A02" and p == 2024)
print(f"Tweedie (p = 1.5) converged: {fit_tw.converged}; log-likelihood: {fit_tw.log_likelihood:.3f}; "
      f"A02 2024 quantiles [5%, 50%, 95%]: {tw_q[k_a02, 0]:.3f}, {tw_q[k_a02, 1]:.3f}, {tw_q[k_a02, 2]:.3f}")
```

```text
gamma on zero-loss training row refused: True
Tweedie (p = 1.5) converged: True; log-likelihood: -66.192; A02 2024 quantiles [5%, 50%, 95%]: 0.213, 0.726, 1.532
```

**Claim counts with Poisson and negative binomial.** Now price claim frequency
on the same 36 commercial fleets using vehicle-years as exposure and whole
claim counts as response (`input="count"`). Exposure enters as a rate offset
(`expected_count = vehicle_years * rate`), and every estimation row carries
unit weight regardless of `weight_exponent`. When counts are overdispersed
relative to the Poisson, `family="negative_binomial"` widens the predictive
count intervals to match observed variance. For a Bayesian negative binomial
fit, provide a proper prior (normal or `log_shape_gamma`) or a fixed value on
`log_shape`, because a flat prior leaves the posterior improper in the Poisson
limit.

```python
cpanel_train = ExperiencePanel(
    [a for a, m in zip(accounts, known) if m],
    [p for p, m in zip(periods, known) if m],
    [v for v, m in zip(veh_years, known) if m],
    [c for c, m in zip(claims, known) if m],
    [p >= 2021 for p, m in zip(periods, known) if m],
    input="count",
    max_lags=5,
)
cpanel_2025 = cpanel_train.score_new(accounts, periods, veh_years, claims)
chold = [p == 2025 for p in periods]
zero_train = sum(c == 0 and 2021 <= p <= 2024 for c, p in zip(claims, periods))

fit_pois = LogisticCredibility(family="poisson", decay_features="scalar").fit(cpanel_train)
fit_nb = LogisticCredibility(family="negative_binomial", decay_features="scalar").fit(cpanel_train)

cov_pois_90 = fit_pois.coverage(cpanel_2025, chold, level=0.90)
cov_pois_95 = fit_pois.coverage(cpanel_2025, chold, level=0.95)
cov_nb_90 = fit_nb.coverage(cpanel_2025, chold, level=0.90)
cov_nb_95 = fit_nb.coverage(cpanel_2025, chold, level=0.95)

nb_size = math.exp(fit_nb.coefficients["log_shape"])
print(f"training rows with zero claims: {zero_train} of {fit_pois.n_obs}; "
      f"negative binomial size k = {nb_size:.2f}")

count_rows = [
    {
        "family": "poisson",
        "log_lik": fit_pois.log_likelihood,
        "lambda": 1.0 / (1.0 + math.exp(-fit_pois.coefficients["decay.intercept"])),
        "cov90": cov_pois_90["rate"],
        "cov95": cov_pois_95["rate"],
    },
    {
        "family": "negative_binomial",
        "log_lik": fit_nb.log_likelihood,
        "lambda": 1.0 / (1.0 + math.exp(-fit_nb.coefficients["decay.intercept"])),
        "cov90": cov_nb_90["rate"],
        "cov95": cov_nb_95["rate"],
    },
]
(GT(pd.DataFrame(count_rows), rowname_col="family")
 .tab_header("Claim-count models on vehicle-years (2021 to 2024 fit, 2025 held out)",
             "Unit row weights; predictive intervals on the whole-claim count scale")
 .cols_label(log_lik="log-lik", cov90="90% cov", cov95="95% cov")
 .fmt_number("log_lik", decimals=2)
 .fmt_number("lambda", decimals=3)
 .fmt_percent(["cov90", "cov95"], decimals=1))
```

```text
training rows with zero claims: 13 of 143; negative binomial size k = 1.64
                     log-lik  lambda  90% cov  95% cov
poisson            -1,113.18   0.184    52.8%    61.1%
negative_binomial    -479.53   0.303    91.7%    94.4%
```

Because these fleet claim counts are overdispersed, the Poisson predictive
intervals under-cover the 2025 claim counts (`52.8%` at 90% nominal), while the
negative binomial restores held-out coverage (`91.7%` at 90% nominal, `94.4%` at
95% nominal).

## See also

- [`ratemaking-werner-modlin.md`](ratemaking-werner-modlin.md): overall rate
  indications, policy earning, on-leveling, and classic Bühlmann-Straub
  credibility.
- [`experience-and-exposure-rating.md`](experience-and-exposure-rating.md):
  reinsurance layer experience rating, exposure curves, and credibility
  blending.
- [`choosing-a-method.md`](choosing-a-method.md): decision table across
  prospicio's pricing, reserving, and capital methods.
- [`examples/reading_path.ipynb`](../../examples/reading_path.ipynb): worked
  tour of a single synthetic book across the library.
- `docs/design/logistic-credibility.md`: model specification, nesting rules,
  and validation design.
- `knowledge/references/morris-2026-logistic-credibility.md`: conventions and
  comparisons with Morris (2026) and `jakem87/logistic-credibility`.
