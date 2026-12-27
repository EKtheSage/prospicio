# prospicio<img src="prospicio.svg" class="logo" alt="" width="144" height="144">

Actuarial and risk modeling on a Rust core, for R and Python.

- **Reserving**: triangles, Chain Ladder, Mack, Bornhuetter–Ferguson,
  Benktander, Cape Cod, Clark, tails, the ODP and Mack bootstraps, Bayesian
  MCMC models (`bayes_odp()`, `meyers()`) and the Merz–Wüthrich one-year
  view, checked against R ChainLadder and chainladder-python.
- **Distributions**: parametric, discretized and sampled distributions,
  predictive distributions, risk measures, distortions, copulas and extreme
  values.
- **Aggregate loss and reinsurance**: Panjer, FFT and Monte Carlo
  compound distributions, layers and towers, reinstatements.
- **Pricing and ratemaking**: policy-level earned exposure, parallelogram
  premium on-leveling, trend fits, loss-ratio and pure-premium rate
  indications, credibility, layer rating, exposure curves, tower matching
  and risk-loaded pricing.
- **Models**: GLMs, GAMs, elastic nets, Bayesian GLMs with NUTS and MCMC
  diagnostics, Burn neural networks enabled by default (`cann_fit()`,
  `attention_cann_fit()`, `tabular_net_fit()`, `onnx_model()`), and
  adapters over LightGBM and XGBoost (`booster_fit()`).

## Install

Requires R >= 4.2.0, `S7` >= 1.0.0, GNU make and Rust (`cargo`, `rustc` >=
1.101; on Windows, Rtools matching your R version and
`rustup target add x86_64-pc-windows-gnu`). The default build includes
`nn`, `bayes` and triangle file `io`.

```r
install.packages(c("remotes", "pkgbuild", "S7"))
remotes::install_github("EKtheSage/prospicio", subdir = "R/prospicio")
```

## P&C task map

See the [method chooser](https://ekthesage.github.io/prospicio/python/user-guide/choosing-a-method.html) or start from a worked R article:

| Actuarial task | Entry points | Guides & articles |
|---|---|---|
| Chain ladder & Mack | `triangle()`, `chain_ladder()`, `mack()`, `odp_bootstrap()` | [Reserving methods](articles/reserving-methods.html), [Friedland](articles/reserving-friedland.html) |
| Bornhuetter–Ferguson & Cape Cod | `bornhuetter_ferguson()`, `benktander()`, `cape_cod()` | [Reserving methods](articles/reserving-methods.html), [Friedland](articles/reserving-friedland.html) |
| Premium on-leveling & policy earning | `rate_level()`, `earned_exposure()` | [Werner–Modlin workflow](articles/ratemaking-werner-modlin.html) |
| Premium & loss trend | `trend_fit()`, `trend_factor()`, `schedule_trend()` | [Werner–Modlin workflow](articles/ratemaking-werner-modlin.html) |
| Loss-ratio & pure-premium indications | `loss_ratio_experience()`, `pure_premium_experience()`, `indicated_change()`, `indicated_rate()` | [Werner–Modlin workflow](articles/ratemaking-werner-modlin.html), [Worked indications](articles/ratemaking-werner-modlin-indications.html) |
| Bayesian MCMC & diagnostics (NUTS) | `bayes_odp()`, `meyers()`, `bayes_glm_fit()`, `mcmc_diagnostics()` | [Reserving methods](articles/reserving-methods.html), [Meyers MCMC](articles/reserving-meyers.html) |
| Aggregate loss & reinsurance pricing | `compound_distribution()`, `xol_layer()`, `reinsurance_tower()`, `risk_loaded_price()` | [Reinsurance pricing](articles/reinsurance_pricing.html), [Counts & aggregates](articles/distributions-for-actuaries-counts-aggregates.html), [Aggregate distributions (Python)](https://ekthesage.github.io/prospicio/python/user-guide/aggregate-distributions.html) |

The package is pre-alpha: the API will change before v1.0.

The same library for Python and Rust: <https://ekthesage.github.io/prospicio/>.
Source: <https://github.com/EKtheSage/prospicio>.
