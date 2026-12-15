# Logistic credibility with temporal decay

<!-- site: execute -->

## Pricing a fleet renewal

Mid-size commercial fleet `A16` has projected on-level earned premium of 408,000
for its 2025 renewal. It was insured in 2020, 2021, 2023, and 2024 (it left
the book in 2022). Its recent loss ratios were `0.4869` in 2024 and `0.3466` in
2023, well below the portfolio complement of `0.8724` for an account of its
size.

Logistic credibility with temporal decay (Morris, 2026) estimates three
quantities together in one likelihood:

- the **complement** `mu = 0.8724` for an account with no history;
- the **experience decay** `lambda = 0.5075`, which weights lag `k` by
  `lambda^(k - 1)` times lag premium to produce decayed experience
  `f_hat = 0.4650`;
- the **credibility weight** `Z = 0.6489`, a logistic function of log lookback
  exposure.

The indicated 2025 loss ratio is 60.8%:

`(1 - 0.6489) * 0.8724 + 0.6489 * 0.4650 = 0.3063 + 0.3017 = 0.6080`.

Every record below is synthetic. Earned premium and incurred losses are in
thousands of currency units; loss ratios are dimensionless (incurred loss
divided by earned premium).

## 1. Choosing the response and likelihood family

`ExperiencePanel` builds strictly time-aligned lags (`t - 1` through
`t - max_lags`). Match `input` and `family` to the response you price:

| Family | Panel `input` | Training zeros | Exposure role | Dispersion |
|---|---|---|---|---|
| `"gamma"` | `"amount"` or `"ratio"` | Not allowed (`y > 0`) | Case weight `E^omega` and covariates | `"constant"` or `"by_exposure"` |
| `"tweedie"` | `"amount"` or `"ratio"` | Allowed (`y >= 0`) | Case weight `E^omega` and covariates | `"constant"` or `"by_exposure"` (`1 < power < 2`) |
| `"poisson"` | `"count"` | Allowed (`C >= 0`) | Offset (`mean = E * rate`, unit weights) | None |
| `"negative_binomial"` | `"count"` | Allowed (`C >= 0`) | Offset (`mean = E * rate`, unit weights) | `"constant"` or `"by_exposure"` |

Keep `calendar_normalization=False` (the default) when losses and premiums are
already trended and on-level. If you normalize by calendar-year portfolio
means, use `calendar_normalization="training_only"` and pass explicit
`period_means` for warmup and future renewal years so future outcomes cannot
leak into pricing.

## 2. Fit on earlier years and price 2025 renewals

We simulate 36 commercial fleets across 2019 to 2025 (12 Small, 12 Mid, 12
Large; `A16` absent in 2022) and split the history by what is known at renewal:

- **Warmup (`2019` to `2020`, `is_train=False`):** supplies lags for early
  training rows without entering estimation or standardization.
- **Training (`2021` to `2024`, `is_train=True`):** fits standardization
  constants, exposure terciles (`Small`, `Mid`, `Large`), and model parameters.
- **Renewal (`2025`):** priced through `panel_train.score_new(...)` using only
  history through 2024 and 2025 exposure.

Each training row has equal weight. The fleets share a decay rate, and Gamma
dispersion varies with exposure. At quotation, use historical losses valued by
that date and prospective premium available for the renewal. The panel requires
a loss amount for every row. We enter zero for the unknown 2025 losses,
including the new fleet `NEW1`, then replace those entries with 999 to check
that every renewal price stays the same.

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
    score_predictions,
)
from prospicio.distributions import Gamma, Normal

N_ACCOUNTS, YEARS = 36, list(range(2019, 2026))
N_YEARS, NORM = len(YEARS), Normal(0.0, 1.0)
z_perm = list(NORM.sample(N_ACCOUNTS, seed=201))
z_trans = np.array(NORM.sample(N_ACCOUNTS * N_YEARS, seed=202)).reshape(N_ACCOUNTS, N_YEARS)
u_gamma = np.array(NORM.sample(N_ACCOUNTS * N_YEARS, seed=203)).reshape(N_ACCOUNTS, N_YEARS)
base_prem = np.concatenate([
    np.linspace(50.0, 125.0, 12),
    np.linspace(250.0, 580.0, 12),
    np.linspace(1200.0, 2800.0, 12),
])

accounts, periods, premium, realized_losses = [], [], [], []
for i in range(N_ACCOUNTS):
    aid = f"A{i + 1:02d}"
    perm, trans = 0.22 * z_perm[i], 0.32 * float(z_trans[i, 0])
    for j, yr in enumerate(YEARS):
        if j > 0:
            trans = 0.72 * trans + 0.32 * math.sqrt(1.0 - 0.72**2) * float(z_trans[i, j])
        if aid == "A16" and yr == 2022:
            continue
        e = round(float(base_prem[i]) * (1.0 + 0.03 * j + 0.02 * (((i + 1) * 7 + (j + 1) * 3) % 5 - 2)), 1)
        mu = 0.64 * (e / 400.0) ** (-0.06) * math.exp(perm + trans)
        shape = 2.5 * (e / 100.0) ** 0.85
        lr = Gamma(shape, mu / shape).quantile(NORM.cdf(float(u_gamma[i, j])))
        accounts.append(aid)
        periods.append(yr)
        premium.append(e)
        realized_losses.append(round(e * lr, 2))

known = [p <= 2024 for p in periods]
panel_train = ExperiencePanel(
    [a for a, m in zip(accounts, known) if m],
    [p for p, m in zip(periods, known) if m],
    [e for e, m in zip(premium, known) if m],
    [l for l, m in zip(realized_losses, known) if m],
    [p >= 2021 for p, m in zip(periods, known) if m],
    input="amount",
    max_lags=5,
)

fit = LogisticCredibility(
    decay_features="scalar",
    weight_exponent=0.0,
    dispersion="by_exposure",
).fit(panel_train)

# Price 2025 renewals (plus unseen NEW1) with 0.0 placeholders for unknown 2025 losses.
price_acc = [*accounts, "NEW1"]
price_per = [*periods, 2025]
price_prem = [*premium, 350.0]
price_loss_placeholder = [l if p <= 2024 else 0.0 for l, p in zip(realized_losses, periods)] + [0.0]
price_loss_alt = [l if p <= 2024 else 999.0 for l, p in zip(realized_losses, periods)] + [999.0]

panel_price = panel_train.score_new(price_acc, price_per, price_prem, price_loss_placeholder)
panel_alt = panel_train.score_new(price_acc, price_per, price_prem, price_loss_alt)
pred = fit.predict(panel_price)
pred_alt = fit.predict(panel_alt)

is_2025 = [p == 2025 for p in price_per]
max_diff = max(abs(a - b) for a, b, m in zip(pred["rate"], pred_alt["rate"], is_2025) if m)
assert max_diff == 0.0
phi0, phi1 = fit.dispersion_coefficients
lam_hat = 1.0 / (1.0 + math.exp(-fit.coefficients["decay.intercept"]))
print(f"converged: {fit.converged}; log-likelihood: {fit.log_likelihood:.3f}; "
      f"lambda: {lam_hat:.4f}; dispersion phi1: {phi1:.3f}")
print(f"max 2025 rate change when replacing placeholders 0.0 -> 999.0: {max_diff:.1f}")
```

```text
converged: True; log-likelihood: -45.578; lambda: 0.5075; dispersion phi1: 0.355
max 2025 rate change when replacing placeholders 0.0 -> 999.0: 0.0
```

```python
ex_rows = []
for aid in ("A01", "A16", "A31", "NEW1"):
    k = next(i for i, (a, p) in enumerate(zip(price_acc, price_per)) if a == aid and p == 2025)
    ex_rows.append({
        "account": aid,
        "band": panel_price.exposure_band_labels[k],
        "prem_k": panel_price.exposure[k],
        "complement": pred["complement"][k],
        "z": pred["z"][k],
        "experience": pred["experience"][k],
        "rate": pred["rate"][k],
        "implied_k": pred["implied_k"][k],
    })

(GT(pd.DataFrame(ex_rows), rowname_col="account")
 .tab_header("2025 renewal rates from the fitted model",
             "Premium and implied K in thousands; rates are dimensionless loss ratios")
 .cols_label(prem_k="prem (k)", implied_k="implied K (k)")
 .fmt_number("prem_k", decimals=1)
 .fmt_number(["complement", "z", "experience", "rate"], decimals=4)
 .fmt_number("implied_k", decimals=1)
 .sub_missing(missing_text="-"))
```

```text
       band  prem (k)  complement       z  experience    rate  implied K (k)
A01   Small      60.0      0.8483  0.1063      0.2626  0.7860        2,290.5
A16     Mid     408.0      0.8724  0.6489      0.4650  0.6080          794.6
A31   Large   2,487.3      0.8958  0.9809      1.0460  1.0431          220.5
NEW1    Mid     350.0      0.8705  0.0000           -  0.8705              -
```

`Z` rises from `0.1063` on small fleet `A01` to `0.9809` on large fleet `A31`.
Unseen renewal `NEW1` has zero lookback exposure, so `Z = 0.0000` and its
indicated rate equals its complement (`0.8705`) exactly.

## 3. Check the A16 blend and score held-out 2025 outcomes

Because `ExperiencePanel` aligns lags by calendar period, missing year 2022 on
`A16` has `lag_present = False` and zero weight, while 2021 and 2020 keep their
true decay exponents `lambda^3` and `lambda^4`.

```python
k16 = next(i for i, (a, p) in enumerate(zip(price_acc, price_per)) if a == "A16" and p == 2025)
lam = pred["decay"][k16]
lag_rows, num, den = [], 0.0, 0.0
for lag in range(1, panel_price.max_lags + 1):
    present = panel_price.lag_present[k16][lag - 1]
    e_lag = float(panel_price.lag_exposures[k16][lag - 1])
    lr_lag = float(panel_price.lag_ratios[k16][lag - 1])
    d_wt = lam ** (lag - 1)
    eff_wt = d_wt * e_lag if present else 0.0
    if present:
        num += eff_wt * lr_lag
        den += eff_wt
    lag_rows.append({
        "lag": f"lag {lag} ({2025 - lag})",
        "present": "yes" if present else "no",
        "prem_k": e_lag,
        "loss_ratio": lr_lag if present else float("nan"),
        "decay_wt": d_wt,
        "eff_wt": eff_wt,
    })

(GT(pd.DataFrame(lag_rows), rowname_col="lag")
 .tab_header("Lookback lags for account A16 at 2025 renewal",
             "Premium and effective weight in thousands; missing 2022 keeps true exponents")
 .cols_label(prem_k="prem (k)", loss_ratio="loss ratio", decay_wt="lambda^(k-1)", eff_wt="weight (k)")
 .fmt_number(["prem_k", "eff_wt"], decimals=1)
 .fmt_number(["loss_ratio", "decay_wt"], decimals=4)
 .sub_missing(missing_text="-"))
```

```text
              present  prem (k)  loss ratio  lambda^(k-1)  weight (k)
lag 1 (2024)      yes     377.4      0.4869        1.0000       377.4
lag 2 (2023)      yes     380.8      0.3466        0.5075       193.2
lag 3 (2022)       no       0.0           -        0.2575         0.0
lag 4 (2021)      yes     353.6      0.6567        0.1307        46.2
lag 5 (2020)      yes     357.0      0.7088        0.0663        23.7
```

```python
f_hand = num / den
z16, mu16 = pred["z"][k16], pred["complement"][k16]
r_hand = (1.0 - z16) * mu16 + z16 * f_hand
k_hand = panel_price.lookback_exposure[k16] * (1.0 - z16) / z16
mean_lag = sum(k * row["eff_wt"] for k, row in enumerate(lag_rows, start=1)) / den

print(f"decayed experience f_hat: hand {f_hand:.4f}  prospicio {pred['experience'][k16]:.4f}")
print(f"blended account rate:     hand {r_hand:.4f}  prospicio {pred['rate'][k16]:.4f}")
print(f"implied K (thousands):    hand {k_hand:.1f}   prospicio {pred['implied_k'][k16]:.1f}")
print(f"observed premium: {panel_price.lookback_exposure[k16]:,.1f}k; after decay: {den:.2f}k; average lag: {mean_lag:.2f} years")
```

```text
decayed experience f_hat: hand 0.4650  prospicio 0.4650
blended account rate:     hand 0.6080  prospicio 0.6080
implied K (thousands):    hand 794.6   prospicio 794.6
observed premium: 1,468.8k; after decay: 640.54k; average lag: 1.67 years
```

The credibility weight uses all 1,468.8 thousand of observed premium. That
amount and `Z` give the implied Bühlmann-Straub `K` of 794.6 thousand.
The historical loss ratio uses the premium after decay, 640.54 thousand.
With those weights A16's experience averages 1.67 years old. For comparison,
at the same decay rate with equal premium every year and unlimited history,
the mean lag is 2.03 years and the latest four years carry over 90% of the weight.

Now bring in the realized 2025 loss ratios for the 36 existing accounts and
evaluate out-of-time accuracy with `score_predictions` (2,000 account-level
bootstrap draws, 90% intervals).

```python
hold = [p == 2025 and a != "NEW1" for a, p in zip(price_acc, price_per)]
real_lr = [l / e for l, e, p in zip(realized_losses, premium, periods) if p == 2025]
hold_acc = [a for a, h in zip(price_acc, hold) if h]
hold_exp = [e for e, h in zip(price_prem, hold) if h]
hold_pred = [r for r, h in zip(pred["absolute_rate"], hold) if h]

scored = score_predictions(hold_acc, real_lr, hold_pred, hold_exp, n_draws=2000, level=0.90, seed=48)
ov = scored["overall"]
metric_rows = [
    {"metric": label, "estimate": ov[key]["estimate"], "lo90": ov[key]["lower"], "hi90": ov[key]["upper"]}
    for label, key in (
        ("wMSE", "wmse"),
        ("log-wMSE", "log_wmse"),
        ("normalized Gini", "normalized_gini"),
        ("calibration slope", "calibration_slope"),
    )
]
(GT(pd.DataFrame(metric_rows), rowname_col="metric")
 .tab_header("Out-of-time 2025 evaluation (36 existing accounts)",
             "Exposure-weighted metrics with 90% account-level bootstrap intervals")
 .cols_label(lo90="5%", hi90="95%")
 .fmt_number(["estimate", "lo90", "hi90"], decimals=4))
```

```text
                   estimate      5%     95%
wMSE                 0.0440  0.0207  0.0754
log-wMSE             0.0624  0.0409  0.0905
normalized Gini      0.8895  0.7841  0.9452
calibration slope    0.9271  0.6242  1.2243
```

## 4. Allow for uncertainty at renewal

The Bayesian fit keeps the shared decay rate, equal row weights and
exposure-dependent Gamma dispersion. We use two NUTS chains with 300 warmup
and 300 retained draws per chain. For a longer run of this model, increase
`chains`, `tune` and `draws`. To reproduce Morris's specification, use
`BayesLogisticCredibility.paper()`. It uses exposure weights, separate decay rates for
three exposure bands, and constant Gamma shape.

Two 95th-percentile quantities answer different pricing questions:

- **Conservative rate `R*(0.95)`** (`conservative_rate(q=0.95)`): the 95th
  percentile of the account's posterior **expected loss ratio** (Morris 2026,
  equation 9). It reflects parameter uncertainty only.
- **Future 95th percentile** (upper endpoint of the **90% equal-tailed
  posterior predictive interval** from `predictive_intervals(level=0.90)`): the
  95th percentile of a single future annual loss ratio, combining parameter
  uncertainty with Gamma process volatility.

Check how well the chains agree using R-hat. The bulk and tail effective
sample sizes describe the information in the draws about the centre and tails
of the posterior. In one run, the maximum R-hat was 1.023, the smallest bulk
and tail effective sample sizes were 241 and 250, and there were zero
divergences. Use longer chains and recheck these diagnostics before relying
on a tail estimate for pricing. Individual runs can give different estimates.

```python
bfit = BayesLogisticCredibility(
    LogisticCredibility(
        decay_features="scalar",
        weight_exponent=0.0,
        dispersion="by_exposure",
        priors={"preset": "listing_2", "log_shape_slope": (0.0, 1.0)},
    ),
    chains=2, tune=300, draws=300, seed=48,
).fit(panel_train)

diag = bfit.diagnostics()
acc_post = bfit.account_posterior(panel_price, rows=hold, level=0.90)
cons_95 = bfit.conservative_rate(panel_price, q=0.95, rows=hold)
pred_90 = bfit.predictive_intervals(panel_price, level=0.90, seed=48)

post_means = acc_post["absolute_rate"]["mean"]
cons_rates = cons_95["absolute_rate"]
future_q95 = [pred_90["upper"][i] for i in acc_post["rows"]]

print(f"Maximum R-hat: {diag['max_rhat']:.3f}; divergences: {bfit.divergences}")
print(f"Minimum effective sample sizes: bulk {diag['min_ess_bulk']:.0f}, tail {diag['min_ess_tail']:.0f}")
j = acc_post["accounts"].index("A16")
print(f"A16: mean {post_means[j]:.1%}, conservative {cons_rates[j]:.1%}, future 95th percentile {future_q95[j]:.1%}")
```

The figure compares those three quantities across nine held-out accounts (three
Small, three Mid, three Large), with realized 2025 loss ratios shown in grey.

```python
pick = [0, 3, 8, 12, 15, 20, 24, 28, 30]
x_pos = np.arange(len(pick))
labels = [f"{acc_post['accounts'][j]}\n({panel_price.exposure_band_labels[acc_post['rows'][j]][0]})" for j in pick]

fig, ax = plt.subplots()
ax.scatter(x_pos, [real_lr[j] for j in pick], color="0.75", s=40, zorder=2, label="realized 2025 loss ratio")
ax.plot(x_pos, [post_means[j] for j in pick], marker="o", linestyle="-", label="posterior mean rate")
ax.plot(x_pos, [cons_rates[j] for j in pick], marker="s", linestyle="--", label="conservative rate R*(0.95)")
ax.plot(x_pos, [future_q95[j] for j in pick], marker="^", linestyle=":", label="future 95th pct (90% PI upper)")
ax.set_xticks(x_pos)
ax.set_xticklabels(labels)
ax.set_ylabel("loss ratio")
ax.set_title("95th percentile of expected rate R*(0.95) vs 95th percentile of future outcome")
ax.legend()
```

For A16, the posterior mean expected loss ratio was about 62.2%. Allowing for
uncertainty in that expected ratio gave a conservative estimate of 69.0%.
For one future year, annual loss volatility brought the 95th percentile to
122.5%. The gap between the mean and conservative estimates varies by fleet,
including among fleets in the same size band.

## Further reading

- Morris (2026), *Logistic Credibility with Temporal Decay: Extending
  Bühlmann-Straub for Commercial Lines*
  ([arXiv:2606.08692](https://arxiv.org/abs/2606.08692); companion code
  [jakem87/logistic-credibility](https://github.com/jakem87/logistic-credibility)).
- Rust API reference for
  [`LogisticCredibility`](https://docs.rs/prospicio-glm/latest/prospicio_glm/logistic_credibility/struct.LogisticCredibility.html)
  (nested Bühlmann-Straub tests, profile likelihood, Tweedie and count
  families) and
  [`BayesLogisticCredibility`](https://docs.rs/prospicio-bayes/latest/prospicio_bayes/credibility/struct.BayesLogisticCredibility.html)
  (PSIS-LOO and joint posterior predictive draws).
- [`ratemaking-werner-modlin.md`](ratemaking-werner-modlin.md): classic
  Bühlmann-Straub and limited-fluctuation credibility on overall rate
  indications.
- `docs/design/logistic-credibility.md` and
  `knowledge/references/morris-2026-logistic-credibility.md`: full model
  specification and validation notes.
