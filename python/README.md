# prospicio

Actuarial and risk modeling on a Rust core, for Python and R.

- **Reserving**: triangles, Chain Ladder, Mack, Bornhuetter–Ferguson,
  Benktander, Cape Cod, Clark, tails, the ODP and Mack bootstraps, Bayesian
  MCMC models (`BayesOdp`, `Meyers`) and the Merz–Wüthrich one-year view,
  checked against R ChainLadder and chainladder-python.
- **Distributions**: parametric, discretized and sampled distributions,
  `PredictiveDistribution`, risk measures, distortions, copulas and
  extreme values.
- **Aggregate loss and reinsurance**: Panjer, FFT and Monte Carlo
  compound distributions, layers and towers, reinstatements.
- **Pricing and ratemaking**: policy-level earned exposure, parallelogram
  premium on-leveling, trend fits, loss-ratio and pure-premium rate
  indications, credibility, layer rating, exposure curves, tower matching
  and risk-loaded pricing.
- **Models**: GLM, GAM, elastic net and Tweedie (statsmodels parity),
  Bayesian GLMs with NUTS and MCMC diagnostics, Burn neural networks enabled
  by default (`Cann`, `AttentionCann`, `TabularNet`, `OnnxModel`), and
  adapters over LightGBM and XGBoost.

## Install

```bash
pip install prospicio
```

Prebuilt wheels require Python >= 3.9 and install `numpy >= 1.22` (no Rust
toolchain needed; `nn`, `bayes` and triangle file `io` are included by
default). Building from source requires Rust (`rustc >= 1.101`).

## P&C task map

Start with the [method chooser](https://ekthesage.github.io/prospicio/python/user-guide/choosing-a-method.html) or go straight to a worked guide:

| Actuarial task | Entry points | Guides |
|---|---|---|
| Chain ladder & Mack | `Triangle`, `ChainLadder`, `Mack`, `OdpBootstrap` | [Reserving methods](https://ekthesage.github.io/prospicio/python/user-guide/reserving-methods.html), [Friedland](https://ekthesage.github.io/prospicio/python/user-guide/reserving-friedland.html) |
| Bornhuetter–Ferguson & Cape Cod | `BornhuetterFerguson`, `Benktander`, `CapeCod` | [Reserving methods](https://ekthesage.github.io/prospicio/python/user-guide/reserving-methods.html), [Friedland](https://ekthesage.github.io/prospicio/python/user-guide/reserving-friedland.html) |
| Premium on-leveling & policy earning | `RateHistory`, `Period`, `earned_exposure` | [Werner–Modlin workflow](https://ekthesage.github.io/prospicio/python/user-guide/ratemaking-werner-modlin.html) |
| Premium & loss trend | `TrendFit`, `trend_factor`, `schedule_trend` | [Werner–Modlin workflow](https://ekthesage.github.io/prospicio/python/user-guide/ratemaking-werner-modlin.html) |
| Loss-ratio & pure-premium indications | `LossRatioExperience`, `PurePremiumExperience`, `Provisions`, `LimitedFluctuation` | [Werner–Modlin workflow](https://ekthesage.github.io/prospicio/python/user-guide/ratemaking-werner-modlin.html), [Worked indications](https://ekthesage.github.io/prospicio/python/user-guide/ratemaking-werner-modlin-indications.html) |
| Bayesian MCMC & diagnostics (NUTS) | `BayesOdp`, `Meyers`, `BayesGlm`, `mcmc_diagnostics` | [Reserving methods](https://ekthesage.github.io/prospicio/python/user-guide/reserving-methods.html), [Meyers MCMC](https://ekthesage.github.io/prospicio/python/user-guide/reserving-meyers.html) |
| Aggregate loss & reinsurance pricing | `fft_auto`, `panjer`, `Layer`, `Tower`, `price` | [Aggregate distributions](https://ekthesage.github.io/prospicio/python/user-guide/aggregate-distributions.html), [Reinsurance price](https://ekthesage.github.io/prospicio/python/user-guide/reinsurance-price.html), [Reinsurance pricing](https://ekthesage.github.io/prospicio/python/user-guide/reinsurance_pricing.html) |

The package is pre-alpha: the API will change before v1.0.

Documentation: <https://ekthesage.github.io/prospicio/>.
Source, and the same library for R and Rust:
<https://github.com/EKtheSage/prospicio>.

Licensed under either of MIT or Apache-2.0, at your option.
