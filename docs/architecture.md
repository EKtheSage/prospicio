# Actuarial Modeling Platform — Architecture v2

2026-09-26 · @Ethan

> Snapshot of the [Architecture v2 doc](https://claude.ai/code/artifact/355749a6-b01b-4cc4-92d2-b6d458fb6b76) as of 2026-09-27. Update this file when the plan changes.

## Vision and core principle

Build a composable actuarial modeling runtime: a Rust core that owns the numerical algorithms, exposed through Python and R, with one shared set of primitives feeding reserving, aggregate risk, reinsurance, capital, pricing and claim-level modeling.

**Core principle:** implement mathematical and modeling capabilities once, then compose them into actuarial applications.

**Rust earns its place in three ways, and the plan is prioritized around them:**

1. **Simulation speed** — bootstrap, Monte Carlo, FFT aggregation, towers applied to millions of events, claim-level models. Deterministic methods on small triangles gain nothing from Rust.
2. **One kernel, many front ends** — Python, R, a native XLL add-in for desktop Excel on Windows (`docs/design/xll.md`), and a WASM build that can run inside the browser and an Office.js Excel add-in with no server.
3. **Reproducibility** — deterministic parallel results, which model governance requires.

**Rust for the math we own, protocols for everything else.** Where a mature engine exists (samplers, gradient boosting, deep learning), the platform defines the interface and delegates the engine.

## What changed from v1

v2 keeps the v1 layering, principle and target scope; it changes priorities, build-vs-integrate choices, and makes the load-bearing abstractions explicit.

| Area | v1 | v2 |
| --- | --- | --- |
| First release | Triangle + deterministic Chain Ladder | Triangle + Chain Ladder + Mack + ODP bootstrap returning a joint `PredictiveDistribution` |
| Phase order | GLM, GAM, pricing before capital | Aggregate, reinsurance, risk measures and capital pulled forward; GLM/GAM/pricing after |
| Bayesian | Native Gibbs, MH, HMC, NUTS | Own model specs and diagnostics; sampling via nutpie |
| GAM | Aim at mgcv's useful portion | P-splines, tensor smooths, GCV/REML for Tweedie/Poisson/Gamma only |
| Tree boosting | Rust adapters for LightGBM/XGBoost | Adapters in the Python/R layer, emitting shared prediction objects |
| Neural | Burn-native training | Burn in Rust behind the shared model interface (decided 2026-10-03, `docs/design/models.md`); PyTorch models imported for inference through ONNX, parsed at run time by Burn's `onnx-ir` (done, Rust) |
| Crates | ~25 crates planned | ~5 crates at start; split when compile time or dependency weight forces it |
| Core abstractions | Named, not designed | Distribution representations, joint predictive distributions, Triangle model, RNG streams designed in Phase 0 |
| Front ends | Python + R | Python first; R skeleton in Phase 0, parity later; WASM target added |
| Reserving scope | Ultimate-view methods | Adds one-year view / CDR (Merz–Wüthrich) |
| Validation | "Testing framework" | Parity tests against reference packages on standard datasets as a release gate |
| Relationship to chainladder-python | Unstated | Decided (2026-09-29): standalone Rust implementation, exposed to Python and R through our own bindings. chainladder-python and R ChainLadder are parity references only, never a backend target |

## Layered architecture

Five layers, each depending only on the layers below it; the three-way split from v1 (math primitives, modeling engines, actuarial applications) is unchanged. Applications that an organisation builds for its own users sit above the front ends and outside this repository.

```text
Applications        Outside this repository: screens, stored runs, sign-off, user accounts, databases
                    Call a front end and keep their own records
        │
        ▼
Front ends          Python (PyO3 + maturin) · R (extendr) · Excel XLL (C API) · WASM (browser, Excel add-in)
                    Thin wrappers only: no algorithms live here
        │
        ▼
Actuarial domains   Reserving · Aggregate · Reinsurance · Capital · Credibility · Pricing · Claim-level · EVT
                    Compose engines and risk math; hold no numerical code of their own
        │
        ▼
Modeling engines    Native in Rust: GLM · GAM · Survival
                    Delegated behind shared protocols: Bayesian samplers · GBDT · Neural nets
        │
        ▼
Risk mathematics    Distributions · PredictiveDistribution · Dependence · Risk measures · Transforms · Processes
  (the hub)         Every domain reads and writes these objects
        │
        ▼
Numerical engine    Linear algebra (prospicio-math, hand-written) · Optimization · Integration · FFT · Special functions
                    Stream-indexed RNG · Rayon outer-loop parallelism
```

A shared evaluation subsystem (Section: Evaluation and validation) sits beside the stack and scores any model that emits the common prediction objects, native or delegated.

**Rule:** domain crates never implement their own numerics. Chain Ladder bootstrap produces a `PredictiveDistribution`; quantiles and TVaR come from the shared risk engine, not reserving code.

## Build vs integrate policy

Build natively where the math is actuarial, the implementation is tractable, and Rust delivers speed or portability; integrate everywhere else.

| Capability | Decision | Rationale |
| --- | --- | --- |
| Distributions, LEV, stop-loss, limited/excess | Build | Core of everything; small, well-specified |
| FFT aggregation, Panjer, Monte Carlo | Build | Simulation-heavy; clear Rust win |
| Reinsurance contract algebra, towers | Build | Domain logic applied to millions of events |
| Copulas, risk measures, distortions, allocation | Build | Actuarial core; no coherent existing library |
| Triangle, deterministic and stochastic reserving | Build | Needed for the shared kernel and WASM target |
| GLM (IRLS, Tweedie, offsets, regularization) | Build | Tractable; foundation for GAM and GLM reserving |
| GAM | Build, scoped | P-splines, tensor smooths, GCV/REML for Tweedie/Poisson/Gamma; not mgcv parity |
| MCMC samplers (NUTS/HMC) | Integrate | nutpie (its Rust core, `nuts-rs`, for native models); own model specs and diagnostics |
| Gradient boosting | Integrate | LightGBM/XGBoost via their Python/R bindings; adapters emit shared objects |
| Neural networks | Build, scoped | Burn in `prospicio-nn`, CPU (`ndarray`) by default and GPU opt-in: one network for Python, R and WASM, reproducible under our RNG streams. Actuarial networks (tabular MLPs, CANN) are small |
| Dataframes | Integrate | Arrow as interchange; Polars optional at the edges, never the numerical core |

**Test for any new build decision:** does a mature, well-maintained engine already exist, and would owning it change what users can do? If yes and no, integrate.

## Core abstractions

Four designs are load-bearing and get written up and reviewed in Phase 0, before domain code: distribution representations, the joint predictive distribution, the Triangle, and RNG streams.

### Distribution representations

One trait family, three concrete representations, each closed under different operations:

| Representation | Examples | Exact operations | Converts to |
| --- | --- | --- | --- |
| Parametric | Lognormal, Pareto, GPD, mixtures | CDF, quantile, moments, LEV, limit/excess, scaling | Discretized (grid), Sampled |
| Discretized | FFT grids, Panjer output | Convolution (sum), layer, stop-loss, quantile on grid | Sampled |
| Sampled | Bootstrap draws, posterior draws, simulation output | Any operation, approximately; empirical quantile/TVaR | Discretized (histogram) |

Operations that are not exact for a representation must convert explicitly, never silently. Discretization carries its grid step and truncation point as metadata so error is auditable.

### PredictiveDistribution (joint by default)

The object every model returns and every risk measure consumes.

- Stores **joint** draws or a joint structure across its components (origin years, LOBs, layers). The 99.5% of a total reserve is not the sum of per-origin 99.5%s.
- Exposes `mean`, `variance`, `cdf`, `quantile`, `sample`, `var`, `tvar`, plus `marginal(key)` and `aggregate(keys)`.
- Carries provenance: model, parameters, seed, stream scheme, sampler versions, package version and input hash.

```text
Bootstrap Chain Ladder ─┐
Bayesian reserve ───────┤
Freq-sev aggregate ─────┼──► PredictiveDistribution ──► risk measures, towers, capital
Claim-level model ──────┘
```

### Triangle

Designed as its own note before Phase 2, matching the semantics users know from chainladder-python:

- Four axes: index × column × origin × development.
- Grain and valuation date as first-class metadata; partial periods and irregular shapes supported.
- Transformations: incremental ↔ cumulative, accident ↔ calendar view, grain changes, long ↔ wide.
- Arrow in, Arrow out; internal storage is a dense Rust array with a mask, not a dataframe.

### RNG streams

Counter-based or stream-indexed generators (e.g. Philox, or ChaCha with stream ids), one stream per simulation index. Results are bit-identical regardless of thread count on one platform (not between platforms, see "Parallelism and reproducibility"), and any single simulation can be replayed from `(seed, stream id)`.

## Language boundary

The fast path is a closed set of Rust-native objects; user-defined Python/R callbacks are a supported but explicitly slow path.

### Python (primary)

- PyO3 + maturin; wheels for Linux, macOS and Windows from day one.
- Python accepts lists and NumPy arrays. `EventSet.to_numpy()` exposes read-only views of the losses and offsets (#978).
- Rust, Python and R read and write Arrow IPC files and JSON documents for `PredictiveDistribution` and `EventSet` (#1389). The bindings enable the Rust `arrow` feature. It stays off by default in the Rust libraries and WASM builds.
- Release the GIL inside every Rust call; parallel work never calls back into Python.
- Custom distributions or losses defined in Python run single-threaded and are flagged as such in diagnostics.
- Objects pickle (for multiprocessing and caching) and follow sklearn estimator conventions where they fit (`fit`, `predict`; no binding has `get_params` yet).

### R (skeleton first, parity later)

- extendr, with vendored crates and offline builds to meet CRAN policy; pin a minimum rustc.
- Phase 0 proves the same kernel serves both languages; feature parity waits until the Python API is stable (targeted around v0.5).
- R wrappers stay idiomatic and contain no algorithms. They use S7: each distribution is an S7 class under an abstract `distribution` parent, parameters are read-only properties, and package-specific operations (`cdf`, `variance`, `draws`) are S7 generics, with methods on base generics such as `mean` and `quantile`.

### WASM

- The core crates avoid OS-dependent dependencies so reserving, distributions and aggregate build for `wasm32`.
- Target use: client-side calculation in browser tools and Office.js custom functions, removing the need for a hosted service for standard methods.
- Rayon-parallel paths fall back to single-threaded under WASM.
- The JavaScript API is `crates/prospicio-wasm` (`wasm-bindgen`), built into an npm package by `cargo xtask wasm`: thin wrappers, tables as objects of `Float64Array` columns, the same draws for a seed as the other front ends (`docs/design/wasm.md`).

## Workspace and crate plan

Start with five crates plus bindings; split a crate only when compile time, dependency weight, or independent release cadence forces it.

```text
prospicio/
├── Cargo.toml
├── crates/
│   ├── prospicio-core/          errors, traits, arrays, masks, periods, RNG streams
│   ├── prospicio-math/          linear algebra, optimization, integration, FFT,
│   │                      special functions, root finding
│   ├── prospicio-prob/          distributions (3 representations), PredictiveDistribution,
│   │                      dependence, risk measures, distortions, transforms
│   ├── prospicio-reserving/     Triangle, deterministic + stochastic methods, CDR
│   ├── prospicio-aggregate/     freq-sev, FFT/Panjer/MC, reinsurance contracts, towers
│   ├── prospicio-esg/           economic scenarios: short-rate models, the Svensson curve
│   │                      (see docs/design/esg-dfa.md)
│   ├── prospicio-pricing/       layer and limit rating (ILF, deductibles, extrapolation),
│   │                      reinsurance tower matching (see docs/design/pareto.md)
│   ├── prospicio-models/        model interface and life cycle: specs, designs, families,
│   │                      resampling, metrics, tuning, comparison, artifacts
│   │                      (see docs/design/models.md)
│   ├── prospicio-glm/           GLM, and GAM as a penalized GLM
│   ├── prospicio-nn/            neural networks on Burn (opt-in)
│   ├── prospicio-bayes/         Bayesian specs and diagnostics; samplers delegated (opt-in)
│   ├── prospicio-python/        PyO3 bindings
│   └── prospicio-r/             extendr bindings
├── python/
├── R/
└── validation/            reference datasets + parity suites
```

**Model crates** (`docs/design/models.md`) split by dependency weight: the light `prospicio-models` holds the interface and life cycle, and each heavy engine (`prospicio-nn` on Burn, `prospicio-bayes` with its samplers) is an opt-in feature. **Expected later splits** (not created until needed): `prospicio-capital`, `prospicio-claims`, `prospicio-survival`, `prospicio-credibility`, `prospicio-evt`, `prospicio-stochastic`. Delegated and heavy engines (samplers, GBDT, Burn) never become required Rust dependencies.

**Feature flags** keep heavy paths optional: `default = ["reserving", "aggregate"]`, with `glm`, `nn`, `capital`, `claims`, `bayes-bridge`, `polars`, `wasm` opt-in.

**Prefix:** internal crates use `prospicio-*` until the public name is chosen; see Open decisions.

## Domain scope

The v1 target scope stands; domains are listed here in build order, with v2 additions marked.

| Domain | Scope | Added in v2 |
| --- | --- | --- |
| Reserving, classical | Chain Ladder, Mack, BF, Cape Cod, Benktander, ELR, Clark, Munich CL, paid-incurred, tails | — |
| Reserving, stochastic | ODP bootstrap, Mack uncertainty, GLM reserving, Bayesian reserving, simulation | One-year view: CDR, Merz–Wüthrich |
| Aggregate | Freq-sev; FFT, Panjer, Monte Carlo, importance sampling; full distribution, layers, stop-loss | Discretization error reported with results |
| Reinsurance | QS, surplus, per-risk/per-occurrence XOL, agg XOL, stop loss, corridors, AAD/AAL, reinstatements; layers, towers, inuring, gross/ceded/net | Contract terms as data, so towers serialize and replay |
| Risk measures and transforms | VaR, TVaR, CoVaR, CoTVaR, MES, spectral, entropic, distortion (Wang, PH, dual power); Esscher, exponential tilt | — |
| Dependence | Gaussian, t, Clayton, Gumbel, Frank, Joe; later vines, empirical, factor; Iman-Conover, comonotonic | — |
| Capital | Portfolio aggregation, diversification, allocation (Euler, TVaR, covariance, Shapley, Merton-Perold, Bodoff) | Reserve-risk input from one-year view |
| Claim-level reserving | Event-based histories; reporting delay, payment, severity, closure, reopen, ultimate | Aggregates to joint PredictiveDistribution |
| Credibility | Limited fluctuation, Bühlmann, Bühlmann-Straub, empirical Bayes, hierarchical | — |
| Pricing | Rate indication, trend, on-level, ILF, deductibles, MBBEFD and exposure curves, predictive models | — |
| Extreme value | GEV, GPD, POT, Hill, threshold diagnostics | — |
| Stochastic processes | Poisson family, renewal, marked point, Hawkes, Brownian, jump diffusion; martingale reserve diagnostic | Diagnostic tied to CDR literature |

**Martingale diagnostic:** a well-calibrated reserve estimate M_t = E[U | F_t] should satisfy E[M_{t+1} | F_t] = M_t. This is the same property the claims development result tests, so it is built alongside the one-year view rather than as a separate idea.

## Modeling engines

Every engine, native or delegated, implements one model protocol so comparison is uniform:

```python
model.fit(X, y, exposure=..., offset=..., weight=...)
model.predict(X)
model.predict_distribution(X)   # -> PredictiveDistribution
model.score(X, y)
model.diagnostics()
```

| Engine | Where it lives | Scope |
| --- | --- | --- |
| GLM | Rust | Gaussian, Poisson, Gamma, Tweedie, NB, Binomial, Inverse Gaussian; identity/log/logit/probit/inverse/power links; IRLS, weights, offsets, exposure, elastic net, robust covariance |
| GAM | Rust (on GLM) | B/P-splines, tensor, cyclic, monotone; penalized IRLS; GCV and REML smoothing selection; Tweedie/Poisson/Gamma families first |
| Survival | Rust | Kaplan-Meier, Cox, parametric, competing risks, multi-state |
| Bayesian | Specs + diagnostics in Rust; sampling via nutpie | Hierarchical severity, Bayesian CL, compartmental reserving, credibility; R-hat, ESS, divergences, PPC, ELPD (LOO, WAIC) |
| Gradient boosting | Python/R adapters over LightGBM, XGBoost | Poisson/Gamma/Tweedie/quantile objectives, monotone constraints, exposure via offsets |
| Neural | Rust (`prospicio-nn`, Burn) behind the protocol; PyTorch models via ONNX import (`prospicio_nn::onnx`; in Rust, Python and R) | CANN (GLM offset plus a network correction), tabular networks with embeddings and several claim heads (`TabularNet`); sequence models for claim trajectories next |

Delegated engines are thin: they convert inputs, call the engine, and wrap outputs in shared objects. They add no evaluation logic of their own.

## Evaluation and validation

No release ships unless its methods reproduce reference implementations on standard datasets within stated tolerances.

### Shared evaluation subsystem

| Family | Metrics |
| --- | --- |
| Regression | RMSE, MAE, deviance, log-likelihood |
| Pricing | Gini, Lorenz, lift, double lift, calibration, actual vs expected |
| Probabilistic | Log score, CRPS, PIT, coverage, quantile calibration |
| Survival | Concordance, Brier score, calibration |
| Bayesian | ELPD (PSIS-LOO, WAIC), posterior predictive checks |
| Reserving | Back-testing on held-out diagonals, CDR distribution checks, martingale diagnostic |
| Capital | VaR backtests, ES calibration, tail exceedance tests |

`compare(models, validation)` produces one table across GLM, GAM, GBDT, neural and Bayesian models.

### Parity suite (release gate)

| Area | Reference implementations | Datasets |
| --- | --- | --- |
| Reserving | chainladder-python, ChainLadder (R) | RAA, GenIns, ABC, CAS Loss Reserve Database |
| Distributions | SciPy, actuar | Analytic moments and quantiles |
| Aggregate | aggregate (Python), actuar | Published examples; analytic compound Poisson cases |
| GLM/GAM | statsmodels, glum, mgcv | freMTPL2 and similar open pricing data |
| Bayesian | Stan / PyMC outputs of the same spec | Meyers monograph models |

Tolerances are recorded per test; bootstrap and simulation tests compare distributions (moments, quantiles, KS) under fixed seeds rather than exact values.

## Parallelism and reproducibility

Parallelize the outermost loop only, and make every result reproducible from a seed regardless of thread count.

- **Rayon on the outer loop:** bootstrap replicates, Monte Carlo paths, MCMC chains, CV folds, hyperparameter search, portfolio scenarios.
- **Inner math single-threaded:** no Polars or BLAS thread pools inside a Rayon task. The linear algebra is `prospicio-math`'s own and single-threaded, so there is none to configure today; a BLAS or faer behind it (#974) would be set to one thread within parallel regions.
- **Deterministic streams:** simulation i always draws from stream i (see RNG streams), so 1 thread and 64 threads give identical output.
- **Per platform:** identical output holds on one platform. A seeded sampler's draws can differ between platforms in the last bits, since `exp` and `ln` come from the system's math library, which is why the Bayesian fits' pins are asserted on Linux x86_64 alone (#841).
- **Provenance on every result:** seed, stream scheme, sampler versions (recorded apart from the stream scheme, `rng.md`), package version and input hash travel with the PredictiveDistribution for audit and model-governance documentation.
- **Random number seeds in documents (#1322):** a saved document (the `risk_rs.*` formats) writes a random number seed as a JSON string of its decimal digits (`"seed": "9007199254740993"`), and a reader takes either that string, exactly as the writer gives it (no sign, no leading zeros), or a JSON number that is an integer fitting a `u64`. A number above 2^53 loses precision in a JavaScript `JSON.parse` and in any reader that parses JSON numbers as doubles, so writers never write one, while a reader accepts a large number as the parser gives it, for documents written before the rule. The provenance object (`risk_rs.provenance` and the predictive distribution document) and the event set document from its version 2 follow the rule, and so do, from their version 2, the Bayesian fit documents (`risk_rs.posterior_draws`, `risk_rs.bayes_glm_fit` and `risk_rs.bayes_glmm_fit`, the last through its sampler and its embedded draws) and the neural network fits (`risk_rs.cann_fit`, `risk_rs.attention_cann_fit` and `risk_rs.tabular_net_fit`), whose readers share `prospicio_models::artifact::seed`. A format that starts writing the seed as a string bumps its version, since an older reader refuses the string.

## User-facing API surface

Users see seven namespaces regardless of how many internal crates exist; each object has exactly one home.

| Namespace | Contents |
| --- | --- |
| `distributions` | Parametric, discretized, sampled; `PredictiveDistribution` |
| `models` | GLM, GAM, survival, Bayesian specs, GBDT and neural adapters, `compare` |
| `reserving` | Triangle, deterministic and stochastic methods, CDR |
| `aggregate` | Freq-sev models, FFT/Panjer/MC |
| `reinsurance` | Contracts, layers, towers, gross/ceded/net |
| `risk` | Risk measures, distortions, transforms, copulas and dependence |
| `capital` | Portfolio models, diversification, allocation |

Pricing and credibility join as `pricing` and `credibility` when those phases land. Copulas live in `risk` only (v1 listed a separate `dependence` namespace); Wang lives in `risk` only.

```python
import prospicio as ar

tri = ar.reserving.Triangle.from_arrow(df)
boot = ar.reserving.ODPBootstrap(n_sims=10_000, seed=42).fit(tri)

reserve = boot.predict_distribution()      # joint across origins
reserve.aggregate().quantile(0.995)

losses = ar.aggregate.FreqSev(
    frequency=ar.distributions.Poisson(3.0),
    severity=ar.distributions.Pareto(alpha=1.8, scale=1e6),
).simulate(n_sims=100_000, seed=42)        # event-level losses

tower = ar.reinsurance.Tower([
    ar.reinsurance.XOL(5e6, excess=5e6),
    ar.reinsurance.XOL(15e6, excess=10e6),
])
result = tower.apply(losses)               # gross / ceded / net
ar.risk.TVaR(0.99)(result.net)
```

```r
library(prospicio)

tri  <- triangle(df)
boot <- odp_bootstrap(tri, n_sims = 10000, seed = 42)
quantile(aggregate(boot), 0.995)
```

## Documentation

Each front end's docs are generated from the code that defines its API, and building a binding regenerates them, so docs cannot drift from the code.

| Front end | Written in | Generated by `cargo xtask <task>` | Committed | Rendered site |
| --- | --- | --- | --- | --- |
| Rust crates | `///` doc comments, examples run as doctests | `rust`: rustdoc, warnings denied | — | `target/doc` |
| Python | `///` numpydoc comments on the PyO3 wrappers in `crates/prospicio-python`; they are the docstrings | `python`: maturin `--generate-stubs` writes typed stubs carrying the docstrings; great-docs renders them | `prospicio_native.pyi` | great-docs (Quarto) |
| R | roxygen2 `#'` comments on the wrappers in `R/prospicio/R` | `r`: roxygen2 writes `man/` and `NAMESPACE`; pkgdown renders them | `man/`, `NAMESPACE` | pkgdown |

- **One command per binding.** `cargo xtask python` and `cargo xtask r` build, test and regenerate docs in one step; `cargo xtask docs` runs all three and collects the sites into `target/docs-site`, under a landing page (`xtask/site/index.html`). Each site links back to the landing page: the Python site through `python/great-docs.yml`, the R site through `R/prospicio/_pkgdown.yml`.
- **Generated files that ship in a package are committed** (the stub, `man/`, `NAMESPACE`) so reviewers see API changes in the diff. `--check` fails when a build changes one; CI runs `cargo xtask docs --check`.
- **Documentation is tested:** Python requires a docstring on every public object and runs docstring examples; R runs `tools::undoc` and `tools::codoc`, and pkgdown runs every `@examples` block.
- **Semantics are documented once, in Rust.** Binding docs describe the language API; definitions, formulas and references live in the Rust crate docs, and binding docs link to them instead of restating them.
- **The guides and examples are pages of each site.** `cargo xtask python` stages `docs/guides/*.md` and the executed notebooks in `examples/` as the great-docs User Guide; `cargo xtask r` stages their R twins (`docs/guides/*.qmd`, `examples/*.qmd`) into `R/prospicio/vignettes/articles` (gitignored) as pkgdown articles, grouped by xtask from `docs/guides/toc.yml`, which also orders the Python User Guide. The sources stay in `docs/guides` and `examples`; the staging rewrites links between them to site pages. A guide is shown as written, with the output that `test_guides.py` and `test-guides.R` check, unless it holds the line `<!-- site: execute -->`; then the site build runs it (its Python blocks as Quarto cells, its R twin as a running pkgdown article) and shows the results in place of the checked output. An example's notebook or R document runs in full, and the build fails if `reinsurance_pricing.qmd` reports a comparison outside its tolerance.
- **Figures and tables follow the site's light and dark modes.** An executed guide draws with plain matplotlib or ggplot2 and lays out tables with great_tables or gt. `docs/guides/site/figures.py` and `figures.R` run first in each executed guide: they draw in placeholder colours, write each figure into the page as SVG and replace the placeholders with the site's CSS variables (`python/docs-site.css`, `R/prospicio/pkgdown/extra.css`), so a figure changes with the reader's mode. The same CSS clears the tables' own colours. The guides' authoring rules are in `docs/guides/README.md`, "Figures and tables".
- **Rendered sites are not committed.** CI uploads them as a build artifact on PRs; `.github/workflows/pages.yml` publishes them to GitHub Pages from `main`.

## Roadmap and releases

The first release is v0.1 reserving core with a joint bootstrap distribution; aggregate, reinsurance and capital follow before GLM, GAM and pricing.

Progress against these stages, and the plan for each crate, is in [`roadmap.md`](roadmap.md).

Reserving and risk ship before pricing, with four gates on the way to v1.0.

| Stage | Scope |
| --- | --- |
| **Phase 0 — Foundation** | Workspace, core traits, four design notes, RNG streams, PyO3 + extendr skeletons, parity harness |
| ◆ *Gate* | One Rust distribution object called from both Python and R |
| **v0.1 — Reserving core (first release)** | Distributions, Triangle, Chain Ladder, Mack, ODP bootstrap returning a joint PredictiveDistribution |
| ◆ *Gate* | Parity with chainladder-python and ChainLadder (R) on RAA, GenIns, ABC |
| **v0.2 — Reserving breadth** | BF, Cape Cod, Benktander, ELR, Clark, tails, one-year view (CDR, Merz–Wüthrich) |
| **v0.3 — Aggregate and reinsurance** | Freq-sev, FFT, Panjer, Monte Carlo; XOL, stop loss, reinstatements, towers, gross/ceded/net |
| **v0.4 — Risk and capital** | VaR, TVaR, CoTVaR, distortions, copulas, Iman-Conover, capital allocation, EVT tails |
| ◆ *Gate* | Bootstrap reserve and tower results feed capital allocation end to end |
| **v0.5 — GLM** | IRLS, Tweedie, NB, regularization, GLM reserving; R feature parity |
| **v0.6 — GAM and pricing** | P-splines, tensor, cyclic and monotone smooths, GCV/REML; rate indication, ILF, MBBEFD, credibility |
| **v0.7 — Bayesian** | Model specs and diagnostics; nutpie sampling; Bayesian reserving and credibility |
| **v0.8 — Claim-level reserving** | Event histories, payment and closure hazards, severity, ultimate; aggregate to a joint distribution. *Parked 2026-10-06 until the design is thought through (`roadmap.md`)* |
| **v0.9 — Integrations** | LightGBM / XGBoost and PyTorch adapters on the shared protocol; WASM build |
| ◆ *Gate* | API review and deprecation pass |
| **v1.0 — Stable core APIs** | Semver guarantees for distributions, reserving, aggregate, reinsurance, risk, capital |
| **v1.x — Advanced** | Hawkes, renewal processes, vines, QMC, importance sampling, spectral measures, ILS structures |

Each release is a vertical slice exposed in Python the same day it lands in Rust. A gate is passed only when its criterion is demonstrated in the parity suite or an end-to-end example, not by inspection.

**What stays outside this repository (decided 2026-12-08):** the software an organisation builds around the library for its own users: screens for entering assumptions, stored runs and their history, sign-off, user accounts, databases and schedulers. Such an application calls the library through a front end, the Python package most often, and keeps its own records. This repository holds the modelling and the thin front ends, and takes no feature whose only purpose is one application's screen or workflow; a calculation an application needs goes to the lane that owns it, as for the Excel and JavaScript lanes. The library owes an application two things. Every model input saves and reloads as a versioned document (the `risk_rs.*` formats), so that an application can store what it ran and run it again: severity and counting distributions, copulas, towers and panels, payment patterns, monthly patterns, cash flow terms and cat bonds do today, and the inputs that do not yet (vine copulas, event and year loss tables) are issues #1318 and #1319. Every simulated result carries its provenance, so that an application can tell two results apart (#1321, #1322). The provenance identifies a result; it does not hold enough to run the model again, which is what the saved inputs are for.

**Why this order:** v0.1 proves the language bridge, RNG streams, parallelism and the joint PredictiveDistribution at once, and is visibly faster than existing tools. v0.3–v0.4 cover the simulation-heavy work where Rust wins most and where casualty ILS portfolio work needs support first.

## Failure modes to avoid

- **Building everything at once.** The architecture anticipates the full scope; implementation stays one vertical slice at a time.
- **Domain code with its own numerics.** Reserving never implements its own quantiles; everything routes through shared risk math.
- **Marginal-only distributions.** Any object that will be aggregated keeps joint draws or joint structure.
- **Rebuilding mature engines.** No home-grown NUTS, boosting library or deep-learning framework.
- **Polars as the numerical core.** Arrow/Polars at the boundary; dense Rust arrays inside.
- **Required heavy dependencies.** Chain Ladder never compiles ML infrastructure.
- **Nested parallelism.** One Rayon pool, outer loop only.
- **Separate Python and R implementations.** Rust owns every algorithm.
- **Over-splitting crates early.** Five crates until the pain of one crate is real.
- **Namespace drift.** Every object has exactly one user-facing home.
- **Application features in the library.** A screen, a run database or a sign-off workflow belongs to the application that calls the library; the library gives it saved documents and provenance (Layered architecture).

## Open decisions

| Decision | Options | Needed by |
| --- | --- | --- |
| ~~Public name~~ | Decided 2026-10-07: **prospicio** (Latin, "I look ahead": the library quantifies future uncertainty and risk) for everything: the repository (renamed from `risk-rs`), the Python and R packages (renamed from `actuarialrs`), and the Rust crates `prospicio-core`, `prospicio-prob`, ... (renamed from `act-*`). Free on PyPI, CRAN and crates.io on that date; reserve `prospicio` on PyPI and crates.io before the first publish. The umbrella crate `prospicio` re-exports the others, as polars does; `.github/workflows/release.yml` publishes it, the other crates and the Python wheels from a version tag (`docs/release.md`). (`actuate` was considered: free on CRAN only.) | Before v0.1 publish |
| ~~Format tags~~ | Kept on the rename: saved files and IPC metadata keep their `risk_rs.*` tags (`risk_rs.distribution`, `risk_rs.tower`, `risk_rs.glm_fit`, the Arrow keys `risk_rs.format`, ...) and the input-hash context `"risk-rs 2026-09-30 input-hash v1"`. They are wire identifiers, pinned by golden files; renaming them would break saved files for no gain | — |
| ~~License~~ | Decided 2026-10-07: MIT OR Apache-2.0 at the user's option (`LICENSE-MIT`, `LICENSE-APACHE`; R `MIT + file LICENSE \| Apache License (== 2.0)`, which CRAN accepts). No contributor licence agreement for now: contributions come in under the same licence (inbound = outbound); a CLA can be added before outside contributions start if relicensing rights are needed | — |
| ~~IP ownership~~ | Decided 2026-10-07: Ethan Kang owns the project's IP; it is built on his own time and resources | — |
| ~~Bayesian backend~~ | Decided 2026-10-04: nutpie. Native models sample with its Rust core `nuts-rs` (from R too); Python users can hand nutpie traces of PyMC or Stan models to the shared diagnostics (`docs/design/models.md`) | — |
| ~~Neural backend~~ | Decided 2026-10-03: Burn, with PyTorch models imported through ONNX (`docs/design/models.md`); the import parses files at run time with Burn's `onnx-ir` (2026-10-16) | — |
| ~~WASM scope~~ | Decided 2026-10-07: `prospicio-core`, `prospicio-math`, `prospicio-prob`, `prospicio-aggregate` (with reinsurance), `prospicio-pricing` and `prospicio-reserving` must build for `wasm32-unknown-unknown`; CI checks it. Without threads Rayon's global pool runs on the calling thread, so results are the same, only slower; an explicit multi-thread pool fails there | — |
| ~~Docs hosting~~ | Decided 2026-10-07: GitHub Pages, now that the repository is public. `.github/workflows/pages.yml` builds the site (`cargo xtask docs`: Python, R and Rust API docs) and deploys it on each merge to `main` that touches code or docs, and on demand | — |

**Next step:** write the distribution-representation and PredictiveDistribution design note; the Triangle and RNG notes depend on it.
