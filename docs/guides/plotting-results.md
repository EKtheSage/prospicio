# Plot loss development and check model results

<!-- site: execute -->

How much could the loss ratio for accident year 2007 rise after the
first year? In [Friedland's U.S. Industry Auto example](https://ekthesage.github.io/prospicio/python/user-guide/reserving-friedland.html),
reported losses equal 51.3% of earned premium. The development method puts
ultimate losses at 66.3%. The difference is 15.0 percentage points.

The [Python examples](https://github.com/EKtheSage/prospicio/blob/main/examples/reserving_plots.py)
prepare pandas tables from public results. Only the plot functions need
Matplotlib. Each returns an `Axes`. You can supply an existing `ax` or
change the chart after you draw it. Run the blocks from `docs/guides`
in a copy of the repository.

## Which cells support the estimate?

The data file gives cumulative losses and earned premium in thousands of
US dollars. Use one segment with annual accident years. The triangle
supplies the valuation date and the development ages in months.

```python
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from prospicio.reserving import BornhuetterFerguson, ChainLadder, Triangle

root = Path("../..").resolve()
sys.path.insert(0, str(root / "examples"))
from reserving_plots import triangle_data, plot_triangle, loss_ratio_data, plot_loss_ratios
del sys.path[0]

us = Triangle.read_csv(root / "validation/data/friedland_us_auto.csv", "origin", "development",
                       ["reported", "paid", "premium"], comment="#")
observed = triangle_data(us, "reported")
print(us.valuation, "observed", observed.value.count(), "blank", observed.value.isna().sum())
```

```text
2007-12-31 observed 55 blank 45
```

A blank cell has no observation. A zero is an observation. Change
`"reported"` to `"paid"` for the payment history. The chart divides
each amount by one million to show billions. The table keeps the
original amounts.

```python
ax = plot_triangle(observed, unit="USD billions", divisor=1e6)
```

Now apply the factors to ultimate from chapter 7, Exhibit I, sheet 3.
The last observed amount for 2007 is 48,853,563. Its factor is 1.292.

```python
cdf = dict(zip(us.development, [1.292, 1.110, 1.051, 1.023, 1.011, 1.006, 1.003, 1.001, 1, 1]))
dev = ChainLadder(ldf=cdf, ldf_kind="cdf").fit(us, "reported")
completed = triangle_data(us, "reported", fit=dev)
print("Projected cells", (completed.status == "projected").sum(),
      "| 2007 ultimate", f"{dev.ultimate[-1]:,.0f}")
```

```text
Projected cells 45 | 2007 ultimate 63,118,803
```

An asterisk marks each projection. The fit supplies each cell's status.
A gap in the history stays blank. A separate tail column, when present,
has the label **Tail**.

```python
ax = plot_triangle(completed, unit="USD billions", divisor=1e6)
```

## How much does the method change the ratio?

Compare development with Bornhuetter-Ferguson (BF). Use Friedland's
expected ratios of 75% through 2002 and 65% after 2002. For this example,
assume a gross basis. The file omits the reinsurance basis. Choose
`"gross"` or `"net"` to match both losses and premium in your data.

```python
prior = {int(y): .75 if int(y) <= 2002 else .65 for y in us.origins}
bf = BornhuetterFerguson(apriori=prior, ldf=cdf, ldf_kind="cdf").fit(us, "reported", "premium")
ratios = loss_ratio_data(us, {"Development": dev, "BF": bf}, basis="gross", reported="reported")
for year in ("2007", "All"):
    row = ratios[ratios.origin == year]
    print(year, " / ".join(f"{r.series} {r.ratio:.1%}" for r in row.itertuples()))
```

```text
2007 Development ultimate 66.3% / BF ultimate 66.0% / Reported to date 51.3%
All Development ultimate 69.3% / BF ultimate 69.3% / Reported to date 66.2%
```

The three series use the same 2007 premium of 95,176,240. **All**
divides total losses by total premium. Count each year's premium once,
even when the input repeats it at every age. The ratio table requires
a positive premium and a finite loss for each year. Supply fits for the
same book and valuation date. Omit `reported` to compare ultimates alone.

```python
ax = plot_loss_ratios(ratios)
_ = ax.set_ylabel("Share of earned premium")
```

The choice of method changes the 2007 estimate by 0.3 percentage points.
Both methods allow for substantial development after 12 months.

## What supports the selected trend?

[Werner and Modlin](https://ekthesage.github.io/prospicio/python/user-guide/ratemaking-werner-modlin.html) give 23 quarterly
observations of average written premium at current rates. Each observation
covers 12 months. Use its average written date. A quarter is 0.25 years,
so the fit gives an annual rate.

```python
import matplotlib.pyplot as plt
from prospicio.pricing import TrendFit, trend_factor

premium = [103.05, 103.58, 104.15, 104.72, 105.29, 105.84, 106.39, 106.92,
           107.42, 107.96, 108.55, 109.16, 109.75, 110.32, 110.87, 111.40,
           111.95, 112.54, 113.10, 113.69, 114.25, 114.79, 115.35]
dates = pd.date_range(end="2015-06-30", periods=len(premium), freq=pd.offsets.QuarterEnd())
history = pd.DataFrame({"date": dates, "premium": premium})
t = np.arange(20) / 4
trend = TrendFit.exponential(t, premium[-20:])
short = TrendFit.exponential(t[:4], premium[-4:])
history.loc[3:, "fit"] = [trend.fitted(year) for year in t]
selected = .02
future = pd.DataFrame({
    "date": pd.date_range(start=dates[-1], periods=9, freq=pd.offsets.QuarterEnd()),
    "premium": [premium[-1] * trend_factor(selected, i / 4) for i in range(9)],
})
print(f"20 quarters {trend.annual_change:.1%} / 4 quarters {short.annual_change:.1%}",
      f"/ selected {selected:.1%} / projected premium {future.premium.iloc[-1]:.2f}")
```

```text
20 quarters 2.1% / 4 quarters 1.9% / selected 2.0% / projected premium 120.01
```

The grey points show the observations. The solid line uses the latest
20 quarters. The dashed line starts at the last observation on
30 June 2015. It uses the selected rate for two years through 30 June 2017.

```python
fig, ax = plt.subplots(layout="constrained")
ax.plot(history.date, history.premium, "o", color="0.6", label="Observed")
ax.plot(history.date, history.fit, label=f"20-quarter fit {trend.annual_change:.1%} per year")
ax.plot(future.date, future.premium, "--", label=f"Selected {selected:.1%} per year")
ax.set(title="Average written premium at current rates", xlabel="Average written date",
       ylabel="Average premium (USD)")
_ = ax.legend()
```

## Which regions does the model underpredict?

Use the 600 synthetic policies from the [GLM validation guide](https://ekthesage.github.io/prospicio/python/user-guide/glm-ratemaking-goldburd-validation.html).
Reserve the first of five folds for testing. Fit the Poisson model
on the other four. The offset makes each prediction a claim count.
Within each region, divide the sum of counts by total exposure.

```python
from prospicio.models import Glm, Terms, k_fold

policies = pd.read_csv(root / "validation/data/glm_policies.csv")
train, test = k_fold(len(policies), 5, 2025)[0]
seen, held = policies.iloc[train], policies.iloc[test].copy()
terms = Terms().intercept().numeric("age").fit({"age": seen.age.tolist()})

def design(frame):
    return terms.design({"age": frame.age.tolist()}, offset=np.log(frame.exposure).tolist())

model = Glm("poisson", "log").fit(design(seen), seen.wavy_claims.tolist())
held["predicted"] = model.predict(design(held))
groups = held.groupby("region")[["wavy_claims", "predicted", "exposure"]].sum()
groups["actual_rate"] = groups.wavy_claims / groups.exposure
groups["fitted_rate"] = groups.predicted / groups.exposure
groups["residual"] = groups.actual_rate - groups.fitted_rate
print(len(held), "held out /", f"{groups.exposure.sum():.3f} policy-years /",
      int(groups.wavy_claims.sum()), "claims /", f"{groups.predicted.sum():.2f} predicted")
print("Underpredicted", *groups.index[groups.residual > 0])
```

```text
120 held out / 69.989 policy-years / 119 claims / 140.41 predicted
Underpredicted C D
```

```python
fig, ax = plt.subplots(layout="constrained")
labels = [f"{region}\n{r.exposure:.1f}" for region, r in groups.iterrows()]
ax.plot(labels, groups.actual_rate, "o", label="Observed")
ax.plot(labels, groups.fitted_rate, "^", label="Predicted")
ax.set(title="Held-out claim frequency", xlabel="Region and exposure (policy-years)",
       ylabel="Claims per policy-year")
_ = ax.legend()
```

A positive residual means the observed frequency exceeds the prediction.
Region D has the largest positive residual and the least exposure.
One additional claim raises the rate by about 0.10 in D and 0.05 in A.

```python
fig, ax = plt.subplots(layout="constrained")
ax.axhline(0, color="0.6", lw=1)
ax.scatter(groups.fitted_rate, groups.residual)
for region, r in groups.iterrows():
    ax.annotate(region, (r.fitted_rate, r.residual), xytext=(6, 0), textcoords="offset points")
ax.set(title="Held-out frequency residuals by region", xlabel="Predicted claims per policy-year",
       ylabel="Observed minus predicted")
ax.margins(.12)
```

## Can we interpret the Bayesian fit?

Fit [Meyers' cross-classified model](https://ekthesage.github.io/prospicio/python/user-guide/reserving-meyers.html) to the
[synthetic seven-year paid triangle](https://ekthesage.github.io/prospicio/python/user-guide/reserving-methods.html). Amounts are in
thousands of a synthetic currency. This small fit illustrates the checks.
Check R-hat and both effective sample sizes (ESS) for each parameter.
Look for R-hat close to one and enough independent draws for the bulk
and tails of the distribution. The divergence count applies to the
whole fit.

```python
import warnings

from prospicio.reserving import Meyers

paid = [
    [203, 374, 508, 583, 644, 656, 667], [232, 432, 555, 659, 711, 754],
    [219, 407, 550, 664, 720], [246, 434, 601, 678], [267, 470, 632], [305, 539], [323],
]
premium = [1000, 1050, 1100, 1160, 1220, 1280, 1350]
sizes = list(map(len, paid))
tri = Triangle.from_long(
    np.repeat(range(2018, 2025), sizes).tolist(),
    [12 * (j + 1) for row in paid for j in range(len(row))],
    {"paid": sum(paid, []), "premium": np.repeat(premium, sizes).tolist()},
)
with warnings.catch_warnings(record=True):
    crc = Meyers("crc", chains=3, tune=600, draws=1000, n_sims=3000, seed=1).fit(tri, "paid", "premium")
summary = crc.summary().set_index("parameter")[["rhat", "ess_bulk", "ess_tail"]]
diagnostics = crc.diagnostics
draws = np.asarray(crc.draws)
print(len(draws) // crc.chains, "kept draws per chain /", crc.chains, "chains")
```

```text
1000 kept draws per chain / 3 chains
```

The fit stores draws in chain order. Keep each chain separate.
Use the parameter with the smallest bulk ESS to start the review.
A chain that stays in one range for many draws warrants a closer look.

```python
parameter = summary.ess_bulk.idxmin()
stats = summary.loc[parameter]
values = draws[:, crc.parameter_names.index(parameter)].reshape(crc.chains, -1).T
traces = pd.DataFrame(values, index=range(1, len(values) + 1), columns=range(1, crc.chains + 1))
fig, ax = plt.subplots(layout="constrained")
for chain in traces:
    ax.plot(traces.index, traces[chain], lw=.65, alpha=.75, label=f"Chain {chain}")
ax.set(title=f"{parameter}   R-hat {stats.rhat:.3f}   ESS (bulk / tail) "
             f"{stats.ess_bulk:.0f} / {stats.ess_tail:.0f}\n"
             f"Fit divergences {diagnostics['divergences']}   Diagnostic warnings {len(diagnostics['warnings'])}",
       xlabel="Kept draw within chain", ylabel="Parameter value")
_ = ax.legend(ncol=3, fontsize=8)
```

Read the messages in `diagnostics["warnings"]`. The parameter with the
lowest ESS can vary across runs. If any diagnostic fails, investigate
the fit before you use its estimates. Treat the intervals below as an
illustration.

The separate chart answers a different question. How much will the
insurer pay by 84 months? The dots show predictive medians. The bars
span the 5th to 95th percentiles for each accident year. The 2018
amount is already known. Its interval has zero width.

```python
intervals = pd.DataFrame(
    np.quantile(crc.ultimates.draw_matrix(), [.05, .50, .95], axis=0).T,
    columns=["low", "median", "high"], index=crc.origins,
)
fig, ax = plt.subplots(layout="constrained")
ax.vlines(intervals.index, intervals.low, intervals.high)
ax.plot(intervals.index, intervals["median"], "o")
ax.set(title="Paid losses at 84 months with 90% predictive intervals",
       xlabel="Accident year", ylabel="Cumulative paid (thousands)")
print("2018 paid at 84 months", int(intervals.loc["2018", "median"]))
```

```text
2018 paid at 84 months 667
```
