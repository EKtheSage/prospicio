# Roadmap: milestones and the plan for each crate

2026-10-09. Where the project stands against the release plan in
[`architecture.md`](architecture.md#roadmap-and-releases), and what each
crate should do next. Lanes and owners are in the lane files, [`docs/lanes/`](lanes/);
each lane's details are in its note under `docs/design/`. Update this file
when a milestone closes or the plan changes.

For an end-to-end use of the library, see
the notebook [`examples/one_year_view.ipynb`](../examples/one_year_view.ipynb),
saved with its results and charts. It covers
reserve risk, premium risk from GLMs and property per-risk reinsurance,
then joins them and sets and allocates capital. The notebook
[`examples/reinsurance_pricing.ipynb`](../examples/reinsurance_pricing.ipynb)
prices towers, aggregate limits, reinstatements, stop losses, variable
premiums and commissions, and risk-adjusted premiums, each beside the
numbers of Mildenhall's `aggregate`. The notebook
[`examples/submission_evaluation.ipynb`](../examples/submission_evaluation.ipynb)
evaluates a synthetic per-risk excess of loss submission end to end, from
the broker's raw files to a decision on each layer, and compares its
estimates with the generator's true parameters. The [guides](guides/README.md) explain
the ideas in prose for actuaries, starting with
[what a reinsurance price is](guides/reinsurance-price.md); CI runs their code.
The [plotting examples](guides/plotting-results.md) compare cumulative
triangles and ultimate loss ratios in Python and R. The
[design note](design/plotting.md) assesses trend and model diagnostics.
Next for the guides, waiting on the user: when to price with a distortion
and when with a capital standard, when to rate with an exposure curve and
when from experience, and which pricing method fits which scenario.

## Milestones

| Stage | Scope (from `architecture.md`) | Status |
|---|---|---|
| Phase 0: Foundation | Workspace, core traits, design notes, RNG streams, Python and R skeletons, parity harness | Done |
| v0.1: Reserving core | Distributions, `Triangle`, Chain Ladder, Mack, ODP bootstrap with a joint `PredictiveDistribution` | Done; parity on RAA, GenIns and ABC |
| v0.2: Reserving breadth | BF, Cape Cod, Benktander, ELR, Clark, tails, one-year view (Merz–Wüthrich) | Done (#131–#136); selected development patterns (`reserving-v02.md` decision 12, in Rust, Python and R); latest diagonals, a development applied to another book, in Rust, Python and R (decisions 15 to 19) |
| v0.3: Aggregate and reinsurance | Frequency-severity; FFT, Panjer, Monte Carlo; XOL, stop loss, reinstatements, towers, gross/ceded/net | Done, and more: surplus treaties, inuring stages, exact towers on the grid, risk profiles, exposure curves, reinstatements pro rata as to time, loss corridors, contract terms (ceding, sliding-scale and profit commissions, swing and retro rating), reinsurer default and the Solvency II counterparty default charge (#980) |
| v0.4: Risk and capital | VaR, TVaR, CoTVaR, distortions, copulas, Iman–Conover, allocation, EVT tails | Done, with nested Archimedean and C-, D- and R-vine copulas, pair copulas and vines fitted to data (#261, #262, #568) |
| ◆ Gate | Bootstrap reserve and tower results feed capital allocation end to end | Shown by `examples/one_year_view.ipynb`, whose code CI runs (`python/tests/test_examples.py`) |
| v0.5: GLM | IRLS, Tweedie, NB, regularization, GLM reserving, R parity | Done (statsmodels and glmnet parity, freMTPL2) |
| v0.6: GAM and pricing | P-splines, tensor smooths, GCV/REML; rate indication, ILF, MBBEFD, credibility | Done: P-splines, tensor product, cyclic and monotone smooths with GCV, UBRE or REML (#263), ILF, layer rating, MBBEFD and exposure curves, classical credibility (limited fluctuation, Bühlmann–Straub), rate indication with trend and on-level premium |
| v0.7: Bayesian | Specs and diagnostics, sampling with `nuts-rs` (nutpie's Rust core), Bayesian reserving and credibility | Part done: NUTS (nuts-rs), Bayesian GLM, stacking, ELPD, the Bayesian ODP chain ladder (`BayesOdp`, Rust, Python and R), Meyers' CRC, CSR and CAY (`Meyers`, Rust, Python and R), `BayesOdp` and `Meyers` over segments (Rust, Python and R) and in the diagonal backtest (Rust, Python and R, with each fit's sampler diagnostics), the Bayesian Bornhuetter–Ferguson (`BayesBf`, Rust, Python and R), its twin with a normalised pattern and the prior on the ultimate (`BayesBfNormalised`, Rust, Python and R) and a hierarchical one pooling several programs (`HierarchicalBf`, with its one-year view over all programs, Rust, Python and R), Bayesian hierarchical credibility (Rust, Python and R), Gesmann and Morris' compartmental models 1 and 2 (`Compartmental`, Rust, Python and R, also fitted to paid and incurred, or to paid or incurred alone, and on development finer than the origins) over segments (Rust, Python and R) and in the diagonal backtest with a held-out outstanding table (Rust, Python and R), the one-year view of `BayesOdp`, `BayesBf`, `BayesBfNormalised`, `HierarchicalBf`, `Meyers` and `Compartmental` by PSIS reweighting with moment matching by default (reweighting only for `Compartmental` model 2) and a refit budget, one generic engine with a conformance suite that every Bayesian model with a one-year view passes (`BayesOdp`, `BayesBf`, `BayesBfNormalised`, `HierarchicalBf`, `Meyers`, `Compartmental`; Rust, Python and R). Still to do: the rest of Bayesian reserving (`docs/design/reserving-bayes.md`) |
| v0.8: Claim-level reserving | Event histories, payment and closure hazards, severity, ultimate | **Parked** (2026-10-06): large, and the design needs the user's thinking first. Kept parked on 2026-10-29, with the survival models, until the user has researched the approach. No lane works on it until the user picks it up |
| v0.9: Integrations | LightGBM and XGBoost adapters, PyTorch through ONNX, WASM build | Done: the boosting adapters (Python and R), ONNX import (`prospicio_nn::onnx`, Rust) and the JavaScript package over the WASM scope (`crates/prospicio-wasm`, `docs/design/wasm.md`, #576); publishing it to npm is open |
| ◆ Gate | API review and deprecation pass | — |
| v1.0: Stable core APIs | Semver for distributions, reserving, aggregate, reinsurance, risk, capital | — |

Work ran ahead of the plan's order: models (v0.5–v0.7) moved in parallel
with aggregate (v0.3–v0.4), because each has its own session. The rest of
the plan keeps the order above.

## Plan by crate

Each row lists what the crate holds now, what comes next in order, and
what it is aiming for by v1.0.

### `prospicio-core` (shared)

- **Now:** errors, periods and grains, `StreamRng` (ChaCha20 streams).
- **Next:** nothing planned. Changes come only as small PRs on their own
  (AGENTS.md, "Shared files"), for example if WASM needs a change to the
  RNG.
- **v1.0:** frozen; the stream scheme is part of reproducibility, so it
  changes only with a version bump.

### `prospicio-math` (Probability lane)

- **Now:** quadrature, linear algebra, one-dimensional minimizers (Brent,
  golden section), Nelder–Mead, root finding, special functions (with the
  incomplete beta and gamma past their usual domain, the exponential
  integral and the Mills ratio), splines, symmetric eigenvalues (Jacobi,
  for REML's penalty determinants), Sobol sequences for quasi-Monte Carlo
  and the multivariate normal distribution function by Genz's method in
  any dimension (#565).
- **v1.0:** only the numerics other crates use. No general-purpose
  library.

### `prospicio-prob` (Probability lane)

- **Now:**
  - Distributions in three representations (parametric, `Grid` with a
    zero or negative origin, `Sampled`), plus counts, the Pareto family, the inverse gamma,
    inverse Gaussian, Burr, scaled beta, Kumaraswamy and Hosking's kappa, mixtures, truncation and
    splicing, a severity under a mix of policy limits, `Custom`, frozen
    continuous SciPy laws in Python (`from_scipy`, #1369) and the
    `Dist` enum with JSON save and load for native families. Standard errors of the Pareto
    fits, and maximum likelihood fits of the lognormal, gamma, Weibull and
    Burr with reporting thresholds and censoring.
    Third raw moments on `Severity` and `Counting`; `aggregate`'s named
    fixed, Bernoulli and geometric counts.
  - `PredictiveDistribution`: join, reorder, blend, select (one part of a
    result, such as a tower's cession, before joining it), Arrow IPC and
    JSON in Rust, Python and R (#1389). Provenance
    records the stream scheme and, apart from it, the sampler versions
    (`docs/design/rng.md`).
  - Risk measures and distortions, copulas (Gaussian, t, Archimedean,
    nested Archimedean, C-, D- and R-vines, fitted to data)
    with their distribution functions, Iman–Conover (normal, Student t or
    given scores), capital allocation (Euler, covariance, Shapley and
    others), EVT (GPD, POT, Hill, and threshold diagnostics: the mean
    excess and the GPD's shape and modified scale at each threshold with
    standard errors, as R's `ismev`); TVaR of a grid and `tvar_threshold`,
    and of every parametric severity.
  - `Discrete`, a distribution on finitely many values of either sign,
    for the P&L ledger's rows (`docs/design/pnl.md`).
  - The Guides lane's issues of 2026-10-17 and 18: the worst VaR by the
    rearrangement algorithm, a normal and an ogive (#366), the covariance
    allocation of the margin, Shapley, haircut and equal risk allocations
    (#369), the normal power and Wilson–Hilferty approximations (#329),
    shifted and scaled severities (#318).
  - Fits to grouped and truncated data (#328): the Lomax family in
    `fit_severity`, truncation from above, and grouped losses by maximum
    likelihood or minimum chi-square with the minimum limited-mean
    distance (`grouped_fit`; Bahnemann's printed fits).
  - A severity fitted to target statistics (`fit_targets`, #1315): a mean,
    standard deviation, coefficient of variation, skewness, excess kurtosis
    or quantiles, each weighted, for the body families, also under a fixed
    truncation, scale and shift or policy limits (`fit_targets_wrapped`,
    #1339), with the skewness and the excess kurtosis of any severity.
  - A severity from a size-of-loss table (`SizeOfLoss`, #338).
  - The loglogistic and exponential fits and the Pareto families scored on
    the body likelihood, for one AIC ranking (#800).
  - Every fit's survival beside the plotting positions, in AIC order, for
    a chart on a log axis (`fit_curves`, #804).
  - The classical KS p-value and the tail mean and CV of every fit
    (`kolmogorov_sf`, `tail_moments`, #805).
  - The KS p-value of a fit by the parametric bootstrap, under truncation,
    censoring and policy limits too (`ks_bootstrap`).
  - A law's distribution on a grid from its characteristic function, with
    exponential tilting for a power tail (#779), and the laws that need it:
    alpha-stable with its algebra, normal inverse Gaussian, variance gamma,
    CGMY tempered stable and Tweedie at any power (#780).
- **Next:** nothing planned; the Guides lane's issues for this lane
  (#328 to #331, #365 to #369, #373 and #375) are closed.
- **v1.0:** a stable distribution and `PredictiveDistribution` API that
  every other crate builds on.

### `prospicio-aggregate` (Aggregate lane)

- **Now:**
  - Exact rational compound probabilities on a bounded integer lattice for checking FFT and Panjer tails (#1370).
  - Panjer and FFT with moment checks on every compound report. FFT grids
    can be sized automatically and audited as `aggregate`'s `sharpen` does,
    Monte Carlo event sets (with sums insured and times), the collective
    model. Saved event sets in Arrow IPC and JSON reopen in Rust, Python
    and R with occurrence ids, labels, aggregate amounts and provenance.
    R displays all digits of an imported 64-bit random number key (#1389).
  - Layers on the loss or surplus basis, with annual terms and
    reinstatements pro rata as to amount and time.
  - Compound outcomes on either side of zero, with two-sided FFT sizing
    and validation and reflected Panjer recursion for nonpositive claims.
    Grid audits in Python and R keep the existing columns in order.
    R reports append new fields after the original entries.
  - Named inuring pairs for programmes with independent branches.
    A programme saves the graph as well as the order of its layers.
  - Joint gross, ceded and net annual losses from one bivariate FFT,
    with conditional means and correlations (#1372).
  - Inuring towers, applied to events, to aggregates, or exactly on the
    grid.
  - Contract terms on a layer, with `aggregate`'s definitions: premium
    as a rate on line, a rate or a deposit; flat and sliding-scale ceding
    commissions, profit commissions, swing rating; retro premiums.
    Over a multi-year term (`Tower::apply_term`), profit commission
    deficits and sliding scale deficits and credits carried forward,
    to extinction or for a number of years. Franchise deductibles,
    nth-event and top-and-drop covers (#591). (Also done: towers saved
    as JSON, seasonal event times, loss corridors.)
  - The investor after outwards cover (`Tower::investor_columns`, #1384).
    Each simulation has its own premium after deposits and reinstatements,
    retained loss and commission credits.
  - The occurrence exceedance (OEP) curve and occurrence PMLs for any
    count, exact and simulated; compound moments to third order and the
    moment approximations (normal, gamma, lognormal, shifted gamma and
    lognormal); per-occurrence layer statistics and each view of a tower
    priced under a distortion, the grid towers checked against
    `aggregate` point by point; the senior and junior priority ladder
    for capital, exact under any dependence from scenarios; eventual ruin
    by Pollaczeck–Khinchine; a severity reshaped to layer loss picks;
    pricing bounds for other risks and the envelope of the distortions;
    the total cession of a stage with several layers, priced, and
    statistics of total cessions and aggregate covers; each unit priced
    alone against the book, the comonotonic allocation, and the expected
    reinstatement premium checked against `aggregate` (tier 2 complete);
    a tower on an annual loss grid and risk-loaded prices on a grid at any
    capital standard (the Guides lane's #206 and #204); a cover's quote,
    from risk premium to technical premium and back from a market quote
    (#197); experience rating from large losses, trend to the burning
    cost, with each claim developed to ultimate, count IBNR, FX and an
    index clause (#190, `docs/design/experience-rating.md`), and as-if
    history under each year's program (#191); the time value of money in
    a price, with capital held over the payout (#195,
    `docs/design/time-value.md`); catastrophe event loss tables with
    secondary uncertainty, year loss tables, merged event sets and the
    hours clause (#196, `docs/design/cat-inputs.md`), and one cat event
    across several classes as one occurrence, its recovery split back by
    class (#1383); two lines hit by the
    same events, by a 2-D compound FFT, `aggregate`'s clash model, and
    the two lines' losses in an event coupled by a copula; renewal claim
    counts, with any law for the waits between claims, and their eventual
    ruin by Wiener–Hopf; self-exciting (Hawkes) event times for clustered
    catastrophe years, simulated, fitted and as event sets (#567); an
    event loss table as the severity of a compound Poisson on a grid, for
    the FFT and towers on the grid (#781); reinsurer default on a
    tower's result, one year, a multi-year term or a long payout, with a
    one-factor wrong-way model ranked on the gross loss (Gaussian, or
    Student t or Clayton for tail dependence), collateral per reinsurer
    and premiums owed set off against recoveries, the Solvency II
    counterparty default module for type 1 exposures (#980,
    `docs/design/reinsurer-default.md`), and a structural default model,
    a reinsurer failing when its share of an industry loss exceeds its
    capital (`docs/design/reinsurer-default-structural.md`).
- **Next:** open. (Done: deficit and credit carry-forward in profit
  commissions and sliding scales over multi-year terms,
  `Tower::apply_term`, `docs/design/aggregate.md`; the P&L ledger, the
  last large item parked from `aggregate` parity: `docs/design/pnl.md`,
  PRs 1 to 6b and follow-ups 7a to 7c.)
- **v1.0:** a reinsurance programme described once and applied to any
  loss source.

### `prospicio-pricing` (Aggregate lane)

- **Now:**
  - Layer rating, ILFs and Pareto extrapolation, tower matching.
  - A deal's collateral and monthly investor flows at each simulation's
    own premium and rates (`CashflowTerms::run_deal`, #1384, Rust,
    Python and R).
  - Exposure curves (MBBEFD, tabulated, from a severity, with the Swiss
    Re `c` calibrated to a mean rate or a layer's share) and risk
    profiles with spread sums insured.
  - Risk-loaded prices from simulated losses, and the efficient frontier
    of a layer's retention and limit (#569).
  - Classical credibility: limited fluctuation standards and the
    Bühlmann–Straub model (`docs/design/credibility.md`). Its Bayesian,
    hierarchical side is in `prospicio-bayes`; no `prospicio-credibility`
    crate is needed yet.
  - Ratemaking: premium at the current rate level by the parallelogram
    method, trend fits, factors and lengths, and the overall rate
    indication by the loss ratio and pure premium methods with credibility
    against a complement (`docs/design/ratemaking.md`). This finishes the
    v0.6 pricing scope.
  - Log-log interpolation of tabulated exposure curves, where it keeps
    the curve concave.
  - Casualty exposure rating over a table of policies (attachment, limit,
    share, premium, ELR, and a severity, ILF or ELF curve each), in the
    ILF and frequency forms with an explicit ALAE treatment
    (`docs/design/casualty-exposure.md`, PR 1; Clark's workers
    compensation example exact), with the sweep over the Pareto alpha, the
    censored anchor, the count test and the burning cost with and without
    a segment (PR 2), in Python and R (PR 3).
  - The natural allocation under the books' conventions as settings: the
    outcome at the assets lumped with the defaults (*Pricing Insurance
    Risk*) and no capital in the bottom layer (Monograph 15's equation
    8.5), `PriceSettings` (#379, #368), and the capital per unit of
    margin computed without cancellation near `S = 1` (#330), and
    calibration that merges the totals capped at the assets (#331), and
    pricing bounds on a large book from convex hulls (#368).
  - The natural allocation set's range by unit and Bodoff's percentile
    layers priced by any distortion (#368).
  - Increased limits and deductibles from size-of-loss tables, with the
    censored layer-by-layer LAS over several policy limits (#338).
  - Trend factors to a treaty period from a calendar-year rate schedule
    (`ScheduleTrend`, #801) and the running premium-weighted loss ratio
    (`cumulative_loss_ratio`, #806).
- **Next:** nothing planned beyond the open issues in the Aggregate
  lane's milestone (the grid audit, #317, and shared mixing, #316, are
  done).
- **v1.0:** treaty and primary pricing from data to a priced programme.

### `prospicio-reserving` (Reserving lane, local session)

- **Now:**
  - `Triangle`, Chain Ladder, Mack, ODP bootstrap and ODP GLM (its
    analytic prediction error, residuals, custom designs and gamma or
    Tweedie errors, #333), segment fits, the diagonal backtest.
  - An intake report for a triangle (#1386, `triangle.md` decision 7):
    every finding listed before a user accepts it, summed duplicate rows
    included, in Rust, Python and R.
  - v0.2 methods: expected loss, BF, Benktander, Cape Cod, tails, Clark,
    Merz–Wüthrich.
  - The completed triangle of a fit (`reserving-v02.md` decision 38,
    #1245, with its Python and R bindings, #1253): the observed cells and
    the projected ones below the diagonal for the chain ladder, Mack and
    the expected-loss methods, and each projected cell's standard
    deviation and percentiles from the bootstraps, which keep them at
    `cell_levels` by default without the draws (#1246), and from every
    Bayesian model (#1247): `BayesOdp`, `BayesBf`, `BayesBfNormalised`,
    `HierarchicalBf` per program, Meyers' CRC, CSR and CAY, and
    `Compartmental` (paid and its second response), and from the ODP and
    APC GLMs with each cell's analytic prediction error (#1248), and
    Mack's standard error per cell, matching R's `Mack.S.E`, and Clark's
    cells by its growth curve with their standard errors, the Munich chain
    ladder's paid and incurred cells (matching R's `MCLPaid` and
    `MCLIncurred`), the paid-incurred chain's paid and incurred cells as posterior means
    with their prediction errors, and the disposal rate method's and case
    outstanding development's projected cells (#1249). Over segments,
    each segment's completed triangle by label and one long table with the
    key columns, and a fit of a latest diagonal completed on its pattern's
    grid (#1250).
  - The outcome of a new diagonal (`reserving-v02.md` decision 41, #1388):
    from the opening and the refitted completed triangles, per origin the
    expected and actual increments, actual less expected, the opening and
    closing ultimates and the claims development result, in Rust, Python
    and R.
  - The simulated one-year view, re-reserving on the ODP or Mack bootstrap
    for any method, weighting, tail or grain (#150, #156, #157), and
    `MackBootstrap`'s run-off view with centred residuals by default,
    reconciled with Mack and Merz–Wüthrich (#159, #160, #163).
  - Annual and cumulative claims development results over several years
    on a single segment, with successive refits on the same ODP or Mack
    bootstrap path. An average, window and high or low exclusions chosen
    by age apply to the opening and all refits (#1393, #1399, Rust, Python
    and R).
  - Tails in both bootstraps, lifetime and one-year view: an estimated
    tail refitted on each simulation's pseudo factors, a constant one drawn
    from the lognormal with its standard error, and process error past the
    oldest age (Mack's tail sigma, the ODP's scale); reconciled with R's
    `MackChainLadder(tail = ...)` (`reserving-v02.md`, decision 9), and
    combined with every dependence between segments. In the one-year view
    the tail step is one more development period, closing the origins it
    falls on in the coming year, checked against targets built from R's
    `CDR(1)S.E.` (scaled by the tail) and `Mack.S.E` with the tail; R's
    `CDR` has no tail (decision 11).
  - Joint reserves across lines, for capital: `SegmentDependence` on both
    bootstraps' multi-segment fits, lifetime and one-year (synchronized
    residuals, Kirschner, Kerley and Isaacs 2008, or a Spearman rank
    correlation by Iman–Conover), into `capital` (`reserving-v02.md`,
    decision 10).
  - The Bayesian chain ladder, `BayesOdp`, behind the `bayes` feature
    (`reserving-bayes.md`, PR 1): the ODP model with log-linear effects
    and the chain ladder's scale, sampled with NUTS, reserves as a
    `PredictiveDistribution`, at parity with the same model in Stan on
    GenIns and RAA, in Python (`BayesOdp`) and R (`bayes_odp()`).
  - Meyers' CRC and CSR, `Meyers` (`reserving-bayes.md`, PR 3): log-normal
    cumulative values with premium, his priors, at parity with his own
    Stan code and his printed results on group 353 Commercial Auto, in
    Python (`Meyers`) and R (`meyers()`).
  - `BayesOdp` over segments (`fit_segments`, independent or rank
    correlated) and in the diagonal backtest (`reserving-bayes.md`, PR 2;
    `fit_segments` in Python (`BayesOdp.fit_segments`) and R
    (`bayes_odp_segments()`)).
  - The Bayesian Bornhuetter–Ferguson, `BayesBf` (`reserving-bayes.md`,
    PR 4): England, Verrall and Wüthrich's gamma priors on the origins'
    row parameters, at parity with the same model in Stan and with
    their printed totals, in Python (`BayesBf`) and R (`bayes_bf()`).
  - The Bayesian Bornhuetter–Ferguson with a normalised pattern,
    `BayesBfNormalised` (`reserving-bayes.md` PR 13, decision 23, #410):
    the origins' expected ultimates have the gamma prior and the pattern
    is a set of shares summing to 1, so `apriori` is the ultimate loss
    ratio and moves the reserve (`BayesBf`'s barely does). A flat prior
    is the Bayesian chain ladder, a tight one at the chain ladder's
    ultimates the classical Bornhuetter–Ferguson reserve; with its
    one-year view through the generic engine, in Rust, Python
    (`BayesBfNormalised`) and R (`bayes_bf_normalised()`).
  - A new underwriting year's loss ratio (`reserving-bayes.md` decision
    27, #598): `BayesBfNormalisedFit::new_year` and `MeyersFit::new_year`
    give the posterior predictive loss ratio and ultimate of the year after
    the triangle's newest, with each simulation's development pattern for
    the emergence by month; in Rust, Python (`fit.new_year`) and R
    (`bayes_new_year()`).
  - An industry prior for the normalised Bayesian BF from other
    companies' triangles (`reserving-bayes.md` decision 29, #604):
    `IndustryPrior::from_triangles` estimates the mean ultimate loss
    ratio, its spread between and within companies and a pattern prior
    from the companies' chain ladders, with a report and a small-panel
    warning, and `BayesBfNormalised::fit_with_pattern_prior` takes the
    pattern prior; in Rust, Python (`IndustryPrior`, `PatternPrior`) and
    R (`industry_prior()`, `bayes_bf_industry()`). No data ships.
  - Meyers' CAY, `MeyersModel::Cay` (`reserving-bayes.md`, PR 5): CRC
    with the previous origin's residual at the same age in each mean, at
    parity with his own `CAY.R` Stan code and his printed results on
    group 353 incurred, in Rust, Python (`Meyers("cay")`) and R
    (`meyers(model = "cay")`).
  - Meyers' models over segments and in the diagonal backtest
    (`reserving-bayes.md`, PR 6): `Meyers::fit_segments` with
    independent or rank-correlated segments, and `TriangleModel for
    Meyers`, which rebuilds cumulative values and premium from the
    frame and simulates each origin's path jointly; `fit_segments` in
    Python (`Meyers.fit_segments`) and R (`meyers_segments()`).
  - Gesmann and Morris' hierarchical compartmental model with one
    outstanding compartment, model 1 (`reserving-compartmental.md` PR B):
    `Compartmental` fits paid and outstanding jointly with
    NUTS on a density written once over dual numbers, with priors a
    required argument (`CompartmentalPriors::gesmann_morris()` the
    paper's case study), a prior predictive check, the likelihood, scale,
    paid response and fitted pair as settings (other values an error
    until their PR), a warning when a draw's rates are swapped or
    `RateOrder::Ordered`; at parity with the paper's brms code
    reconstructed in Stan and its printed posterior on company 337; in
    Python (`Compartmental`, `CompartmentalPriors.gesmann_morris()`) and
    R (`compartmental()`, `gesmann_morris_priors()`).
  - Gesmann and Morris' model 2 (`reserving-compartmental.md` PR C):
    the log-normal likelihood, loss ratios to premium and incremental
    paid as built settings (any combination), origin effects on the rates
    and development-year effects set in the priors
    (`CompartmentalPriors::gesmann_morris_2()` the paper's preset), new
    development years drawn from the population; at parity with the
    paper's model 2 code reconstructed in Stan and its printed posterior
    on company 337; in Python (`Compartmental.model_2`,
    `CompartmentalPriors.gesmann_morris_2()`) and R
    (`compartmental_model_2()`, `gesmann_morris_2_priors()`).
  - Paid and incurred for `Compartmental` (`reserving-compartmental.md`
    PR G, decision 12, the user's decision of 2026-10-22): incurred
    replaces outstanding as the second response, from an incurred column
    or from outstanding plus paid, at parity with the same model in Stan on
    company 337; with the one-year view, segments and the backtest; in
    Python (`fitted="paid_and_incurred"`) and R (`fitted =
    "paid_and_incurred"`).
  - One response alone for `Compartmental` (`reserving-compartmental.md`
    PR H, decision 12, the user's decision of 2026-10-22): paid alone or
    incurred alone, with ordered rates required (from one response only
    `RLR x RRF` is identified), one sigma, no outstanding cells under paid
    alone and noiseless future paid under incurred alone, at parity with
    the same models in Stan on company 337; with the one-year view,
    segments and the backtest; in Python (`fitted="paid_only"`,
    `"incurred_only"`) and R (`fitted = "paid_only"`, `"incurred_only"`).
  - Unequal origin and development grain for `Compartmental`
    (`reserving-compartmental.md` PR I, decision 13, the user's decision
    of 2026-10-22): a development grain finer than the origin grain
    (annual origins with quarterly or monthly development, quarterly
    origins with monthly development), each cell's time in years, the
    square to as many origin periods as there are origins, the one-year
    view over the next twelve months of calendar time; at parity with the
    same model in Stan on a triangle simulated with known parameters,
    whose posterior holds them; in Rust, Python and R.
  - Sub-annual fits of `Compartmental` (`reserving-compartmental.md`
    decision 14, the user's decision of 2026-11-06): model 2's development
    levels by development year as a setting
    (`DevelopmentLevels::ByYear`; Python `development_levels="by_year"`, R
    `development_levels = "by_year"`; one level for each age by default, as
    before), a warning on a fit with cumulative paid on cells finer than a
    year that asks for a look at the residuals, and the help on rate priors,
    seasonality (no term), what a sub-annual fit promises and earned
    exposure; in Rust, Python and R.
  - The one-year view of `BayesOdp` by Pareto smoothed importance
    sampling (`reserving-bayes.md` PR 8, decision 16): each simulated
    year reweights the posterior draws, and a simulation whose Pareto
    `k` is above 0.7 is refitted with NUTS; one segment or several
    (independent or rank correlated), in Rust, Python and R; its claims development
    result agrees with the ODP bootstrap's one-year view on RAA and
    GenIns.
  - One one-year engine for every Bayesian model (`reserving-bayes.md`
    PR 9, decision 17): a model implements one interface (`YearModel`:
    draw the year, its log likelihood, the reserves before and after it,
    a refit and the log posterior) and gets the view, written once, on
    `prospicio_bayes::elpd::psis`; a conformance suite with no external
    reference runs on every implementor. `BayesBf::one_year` is the
    second model (Python `BayesBf.one_year`, R `bayes_bf_one_year()`):
    under a flat prior it agrees with `BayesOdp`'s view, under a tight
    one with the closed form of the strong-prior limit. Moment matching
    (decision 18, `MomentMatchThenRefit`, in Rust, Python and R; the
    default since PR 10, the user's decision of 2026-10-15) moves the
    posterior draws of a flagged simulation by affine maps before
    falling back to a refit: on RAA and GenIns it rescues nearly every
    flagged simulation, as accurately as a refit, at about a
    twenty-fifth of the cost.
  - The one-year view of Meyers' CRC, CSR and CAY (`reserving-bayes.md`
    PR 10, decision 19; `Meyers::one_year` and `one_year_segments`, in
    Rust, Python and R): reweighted on the unconstrained scale NUTS
    samples, CAY's residual chains carried through the year. On group
    353 nearly every simulation is flagged (each year cell has its
    origin's smallest variance); moment matching rescues 83% to 90% of
    them within about 0.08 sd of their refits, and the rest are
    refitted. By the user's decision of 2026-10-16 the view runs at most
    2,000 simulations by default (`BayesOneYear::n_sims` sets the count
    for any model), and CI's pull requests run only CRC of its
    validation, the nightly and manual runs all of it.
  - The one-year view of Gesmann and Morris' compartmental models 1 and
    2 (`reserving-bayes.md` PR 11, decision 20; `Compartmental::one_year`,
    in Rust, Python and R): the effects of an origin or age with no
    observed cell carried with each posterior draw, every effect stored
    centred so that moment matching can follow the year. On company 337
    about four in five of model 1's simulations are flagged and all of
    model 2's; matching rescues about
    95% of model 1's within about 0.05 sd of their refits, and none
    of model 2's, whose refits each take as long as a fit (about 31 s of
    wall time with 8 side by side). So by the user's decision of
    2026-10-16 (open decision 15) model 2's view reweights only by
    default, with a warning that it is approximate (about 0.4 sd of the
    total off a refit; refits stay a choice), both models run at most
    2,000 one-year simulations by default, and CI's pull requests run
    only model 1 of the compartmental one-year validation. A refit
    budget (`max_refits`) bounds any model's view.
  - A light refit for the compartmental one-year view (`reserving-bayes.md`
    decision 24, #394; `BayesOneYear::light_refit`, in Rust, Python and R):
    a shorter NUTS run scaled by the opening posterior and started at its
    mean brings model 2's totals within about 0.03 sd of full refits on
    company 337 (reweighting only is 0.25 to 0.52 off) at about a thirtieth
    of a full refit's cost, 2,000 simulations in about 31 minutes on 16
    threads. By the user's decision of 2026-10-21 (open decision 17) it is
    model 2's default one-year refit, replacing the reweight-only default of
    open decision 15; `light_refit=False` reweights only, with the
    approximate warning.
  - Gesmann and Morris' compartmental model over segments and in the
    diagonal backtest (`reserving-compartmental.md` PR E, decision 8):
    `Compartmental::fit_segments` with independent or rank-correlated
    segments on their own seeds, each segment's reserves, future paid
    cells and future outstanding cells reordered together, in Rust,
    Python (`Compartmental.fit_segments`) and R
    (`compartmental_segments()`); `CompartmentalCandidate` for the
    diagonal backtest next to the ODP GLM, `BayesOdp` and `Meyers`, with
    a second table scoring the held-out outstanding diagonals, in Rust
    and (`claude/compartmental-backtest-bindings`: the candidate owns its
    data and a clone shares its fits) in Python
    (`Compartmental.candidate`) and R (`compartmental_candidate()`). On
    company 337 model 1 forecasts the outstanding well and the paid
    increments badly. Model 2's arms run only under `RISK_RS_FULL_BAYES`.
  - The one-year view of the compartmental models over segments
    (`reserving-compartmental.md` decision 8; `Compartmental::one_year_segments`,
    in Rust, Python (`Compartmental.one_year_segments`) and R
    (`compartmental_one_year_segments()`)): each segment's view on its
    own seed, the segments' results independent or rank-correlated by
    Iman-Conover with whole simulations reordered, the refit budget
    `max_refits` per segment, and model 2's default reweighting only
    with the same warning that it is approximate.
  - Selected development patterns (`reserving-v02.md`, decision 12;
    branch `claude/selected-patterns`, in Rust, Python and R):
    `SelectedPattern` on `Development` as age-to-age factors, factors
    to ultimate or percents developed, partial or full, blended with
    the estimate by a weight, for the chain ladder, the expected-loss
    family, Mack with Merz–Wüthrich and both bootstraps. Selected ages
    carry no parameter error (a blend `(1 - w)` of it), so a pattern
    lowers the reported uncertainty; a cumulative pattern's level is
    rescaled to the tail. Parity with chainladder-python's
    `DevelopmentConstant` and with R's `MackChainLadder` on the
    triangle's own factors.
  - Averages over the latest periods, excluding high and low, and
    geometric (`reserving-v02.md`, decision 13; branch
    `claude/development-averages`, issues #336 and #339, in Rust, Python
    and R): `n_periods`, `drop_high` and `drop_low` on `Development` for
    the chain ladder, the expected-loss family and Mack, in the factor and
    in sigma alike, and `Average::Geometric` (factors only). Parity with
    chainladder-python's `Development` and R's `MackChainLadder(weights =
    W)`; the bootstraps and the one-year views rejected them until a
    second PR. Factors to ultimate below 1 in selected patterns.
  - The bootstraps and the one-year views under the exclusions
    (`reserving-v02.md`, decision 14; branch `claude/bootstrap-exclusions`,
    issue #401, in Rust, Python and R): `OdpBootstrap` gets `n_periods`,
    `drop_high` and `drop_low` (fitted values back-cast under the
    exclusions, residuals only after kept links, chainladder-python's
    scale rule), Mack's bootstrap follows the settings it already took
    (its standard deviation is Mack's under the same settings), and a
    one-year view takes the re-reserving method's. The drops stay fixed on
    the observed triangle; the mean of the claims development result is
    not zero under the exclusions. Merz and Wüthrich's closed form and the
    geometric average still reject them. Parity with chainladder-python's
    `BootstrapODPSample` on the deterministic steps.
  - Link ratios left out by name (`reserving-v02.md`, decision 40; branch
    `t3/link-exclusions-1387`, issue #1387, in Rust, Python and R):
    `Development::exclude` and `OdpBootstrap::exclude` leave out one
    origin's link, a whole origin or the links that start on a valuation,
    before `n_periods` and the drops, and Mack's standard errors and both
    bootstraps follow them; `Development::kept_links` gives the mask. R's
    `MackChainLadder(weights = W)` to 1e-9 on RAA and GenIns.
  - A latest diagonal with a selected pattern (`reserving-v02.md`,
    decision 15; branch `claude/diagonal-pr1`, issue #544, in Rust): a
    fully selected age with no link ratio is missing instead of an error,
    so one latest value per origin on its own is projected by the chain
    ladder and the expected-loss family; Mack and both bootstraps reject it by
    name. Development fitted on one triangle and applied to another, and
    the bindings, are the issue's next PRs.
  - The latest diagonal as a type of its own (`reserving-v02.md`,
    decision 16; branch `claude/diagonal-pr2`, issue #544, in Rust):
    `LatestDiagonal` and `fit_diagonal` on the chain ladder and the
    expected-loss family, on a grid of the diagonal's and the pattern's
    ages, so off-grid ages are read log-linearly; parity with
    chainladder-python's `DevelopmentConstant` on the latest diagonal.
  - A fitted development applied to another book (`reserving-v02.md`,
    decision 17; branch `claude/diagonal-pr3`, issue #544, in Rust):
    `ChainLadderFit::to_chain_ladder` freezes a fit as a fully selected
    pattern and a constant tail, and `LatestDiagonal::from_triangle` takes
    another triangle's latest diagonal, so a development fitted on one
    book projects another book or a latest diagonal on its own, by the
    chain ladder and the expected-loss family; parity with chainladder-python's
    `fit(source).predict(target)`. `LatestDiagonal` over segments and the
    bindings are the issue's next PRs.
  - A pattern on another origin basis, and ages past its end
    (`reserving-v02.md`, decision 18; branch `claude/diagonal-basis`, issue
    #544, in Rust): `SelectedPattern::averaged_over_origins` turns an
    accident-month pattern into an accident-year or accident-quarter one,
    the plain triangle path reads a pattern off the triangle's ages and
    folds what runs past its oldest age into a constant tail, and
    `LatestDiagonal::with_past_pattern_end` develops an origin older than
    the pattern's end with a factor of 1 or the tail spread from the end;
    no external reference implements these readings, so they are checked
    by hand and on a synthetic book.
  - Latest diagonals over segments, and the bindings (`reserving-v02.md`,
    decision 19; branch `claude/diagonal-bindings`, issue #544, in Rust,
    Python and R): `LatestDiagonals` holds a latest diagonal per segment,
    built from a long table or any triangle, and the chain ladder and the
    expected-loss family fit each segment, with each segment's development
    taken from a source fit by label, by a map, or from a single-segment
    source for every segment; Python's `LatestDiagonal` with
    `fit_diagonal(..., development=)`, R's `latest_valuation()` and
    `as_latest_valuation()` taken by the five functions, `to_chain_ladder` and
    `ldf_origin` in both, reproducing the Rust validation's numbers and
    the chainladder-python parity rows. The Excel functions are the next
    PR.
  - An accident-period pattern on an underwriting basis
    (`reserving-v02.md`, decision 21; branch `claude/uy-pattern`, issue
    #633, in Rust, Python and R): `SelectedPattern::to_underwriting_basis`
    convolves an accident-month or accident-year pattern with an
    underwriting year's exposure over accident months, from a writing
    pattern and a policy term (`UnderwritingBasis`, by default the
    parallelogram), and Python's and R's `ldf_underwriting` apply it beside
    `ldf_origin`; checked by hand, against the pricing crate's
    `MonthlyPatterns::from_annual` and on a simulated book's accident-year
    and underwriting-year triangles.
  - An annual accident-year pattern read at monthly ages before that
    conversion (`reserving-v02.md`, decision 25; branch
    `claude/ay-monthly-reading`, issue #646, in Rust, Python and R): the
    Weibull fitted through the yearly averages and corrected to the nearest
    monotone accident-month pattern that reproduces them, the default since
    the user's decision of 2026-10-27 (`AnnualReading`; decision 18's rule
    kept as `LnLinear`); the simulated book converts within 0.2% at every
    age, against 31% off at 12 months before.
  - Mack's tests of the chain ladder's assumptions (`reserving-v02.md`,
    decision 27; branch `claude/mack-assumption-tests`, issue #551, in
    Rust, Python and R): the calendar-year effect test and the
    development-factor correlation test of Mack (1994), on a triangle or
    on the link ratios a Mack fit averaged; R ChainLadder's `cyEffTest`
    and `dfCorTest` to 1e-12 on RAA, GenIns and ABC, and Mack's printed
    values on RAA.
  - Merz and Wüthrich's paid-incurred chain (`reserving-v02.md`,
    decision 32; branch `claude/paid-incurred-chain`, issue #560, in
    Rust, Python and R): paid and incurred in one log-normal Bayesian
    model with a closed-form posterior; R ChainLadder's
    `PaidIncurredChain` to 1e-9 on USAA and Dahms' data under its own
    convention, the model's posterior by default.
  - Development curves over every age (`reserving-v02.md`, decision 31;
    branch `claude/development-curves`, issue #556, in Rust, Python and R):
    `DevelopmentCurve` fits the exponential, inverse power, Hoerl, Sherman
    or a growth curve to the estimated factors, keeps the observed ones
    before `keep_observed_until`, gives the fitted factors as a selected
    pattern with the curve's tail, and reports residuals, the sum of
    squares and R-squared, with `compare` for a table of shapes; R's `lm`
    and `nls` parity on RAA and GenIns, and `TailCurve` takes every shape.
  - The Munich chain ladder (`reserving-v02.md`, decision 33; branch
    `claude/munich-chain-ladder`, issue #559, in Rust, Python and R): paid
    and incurred developed together, each factor corrected by the origin's
    paid-to-incurred residual, with tails and over segments; R
    ChainLadder's `MunichChainLadder` to 1e-12 on MCL with no tail and
    with log-linear and constant tails, and chainladder-python's
    `MunichAdjustment` under both sigma interpolations.
  - The Munich chain ladder bootstrapped (`reserving-v02.md`, decision 39;
    branch `t3/munich-bootstrap-1`, issue #1275, in Rust, Python and R):
    Liu and Verrall's (2010) resampling of each link's paid, incurred and
    ratio residuals together gives the paid and incurred reserves'
    predictive distributions, their correlation and completed triangles
    with each cell's spread; checked against exact moments enumerated on
    small triangles, a numpy port of the paper, its Table 8 Munich
    reserves and conditional variance bounds for all projected Lloyd's
    cells and both totals. A fixed pair of final link sigmas reproduces
    the numeric R reference on both examples. Table 10's Munich
    percentages are consistent with Tables 8 and 9 after rounding.
    The simulated prediction errors still differ from Table 9.
  - Friedland's exhibits and a weighted selection of ultimates
    (`reserving-v02.md`, decision 34; branch `claude/friedland-exhibits`,
    issue #557, in Rust, Python and R): `DevelopmentExhibit` (link ratios,
    Friedland's six averages, selected factors, factors to ultimate and
    percents developed), `UltimateExhibit` (each method's ultimate, IBNR
    and unpaid beside the claims to date) and `UltimateSelection` with
    weights by origin, by age or one method, summing to 1; Friedland's
    chapter 7 and 15 exhibits to the printed digits and chainladder-python's
    `VotingChainladder` on GenIns to 1e-9.
  - The methods on claim counts (`reserving-v02.md`, decisions 35 and 36,
    #554, #555): frequency-severity, disposal rates, case outstanding
    development and the Berquist-Sherman adjustments, at parity with
    Friedland's chapters 11 to 13 and chainladder-python.
  - Recoveries, ALAE and ULAE (`reserving-v02.md`, decision 37; branch
    `claude/friedland-expenses`, issue #558, in Rust, Python and R):
    `RatioDevelopment` and `Ulae` (classical, Kittel, Conger and Nolibos)
    at parity with Friedland's chapters 14, 16 and 17.
- **Next (from that lane):** Bayesian reserving with `prospicio-bayes`
  (v0.7), by the PRs of `reserving-bayes.md`:
  in the user's order (2026-10-13, open decision 9): the compartmental
  models of `reserving-compartmental.md`, whose PR A (the `Scalar` trait
  and an in-house dual type, checked against every hand-written gradient;
  internal), PR B (`Compartmental`, Gesmann and Morris' model 1, in
  Rust, Python and R) and PR C (model 2, in Rust, Python and R) are
  done (the 200-triangle calibration study, `reserving-calibration.md`, can now use `TriangleModel
  for Meyers`; the study is staged: PR 2, the panel and the harness with
  Mack and the ODP bootstrap, and PR 3, `BayesOdp` on paid and Meyers'
  CRC, CSR and CAY on his bases, and PR 4, Compartmental model 1 on
  paid and model 2 as an optional arm, are built and run by hand, and PR 5
  pinned every arm's D within a tolerance measured from seed noise, after the
  user's review, so the study is done);
  `Compartmental` has its one-year view too (PR 11, with the user's
  defaults of 2026-10-16), and `Compartmental::fit_segments` with the
  backtest in Rust, Python and R is `reserving-compartmental.md` PR E
  (done), and `Compartmental::one_year_segments` gives the one-year view
  over segments (decision 8; Rust, Python and R).
  Claim-level reserving (v0.8) is parked; see the milestones.
  Built: a hierarchical Bornhuetter-Ferguson over several programs with
  an industry hyperprior on the loss ratio (#599, `reserving-bayes.md`
  decision 30, PR 16) and its one-year view over all programs at once
  (PR 17; Rust, Python and R), refitted by default with a warm-started
  light refit (PR 18, #762).
  Also next: excess-layer loss development (#192,
  `reserving-excess.md`, Accepted 2026-10-21): layer factors derived from a ground-up
  incurred triangle and a severity (PR 1, in Rust: `ExcessPattern::from_ground_up`,
  `layer_share` and `layer_exposure`, with Bloom and Patrik's worked example
  reproduced exactly; done), credibility blending with them and the Pareto shape
  drift (PR 2, in Rust: `credibility_weights` with its cap and
  `SeverityByMaturity::ParetoShape`, Pinto and Gogol's and Bear's examples
  reproduced, and a 500-book simulation study that passes the note's
  thresholds where the model holds; done), the Python and R bindings (PR 3:
  `ExcessPattern`, `credibility_weights`, `ParetoShape`, `layer_share` and
  `layer_exposure`, usable in the chain ladder, Mack and the expected-loss
  methods through `ldf`; done) and a BF prior from the layer share's
  uncertainty (PR 4: `LayerSharePrior` over the normalised Bayesian BF, in
  Rust, Python and R; done, which finishes the plan; PR 5, #518: one share
  error common to all origins as a parameter of the model, the default; done).
  The ultimates and loss ratios per simulation of every fit with reserve
  draws, in one simulation order for towers, deal books and the cash-flow
  engine (`UltimateDraws`, `reserving-v02.md` decision 26, #602; Rust,
  Python and R): done. A development pattern per simulation, monthly from
  inception, for the cash-flow engine's paid patterns (`DevelopmentPatterns`,
  decision 28, #600; the bootstraps and `BayesOdp`, `BayesBf` and
  `BayesBfNormalised`, Meyers' CRC, CSR and CAY (#678) and
  `Compartmental`, models 1 and 2 (#679), in Rust, Python and R): done.
  Read month by month in parallel and from the mean pattern's curve,
  2,000 draws at 144 months in about 0.4 s on 16 cores (decision 30,
  #717): done.
  For 0.3.0: calendar-year and superimposed inflation (#979,
  `reserving-inflation.md`, Accepted 2026-11-24): a triangle restated by a
  calendar index and its projection re-inflated (PRs 1 and 2), Taylor's
  separation method, arithmetic and geometric (PRs 3 to 5), an
  age-period-cohort GLM with calendar extrapolation (PRs 6 and 7), and
  stochastic re-inflation of future-cell draws with one index path per
  simulation (PR 8, `IndexPaths`, `Indexation::reinflate_draws`): done.
  The bootstraps' draws by future cell, so they can be re-inflated too
  (`[reinflate-bootstrap-cells]`, in Rust, Python and R): done.
  #979 is done.
- **v1.0:** every reserve as a joint `PredictiveDistribution`, ready for
  capital.

### `prospicio-models` (Models lane)

- **Now:** families, links, `Terms` to `Design`, metrics, resampling,
  tuning, `compare`, stacking, monitoring, simulation from means.
  The model artifact format is decided: versioned JSON with one
  envelope and per-format versions (`docs/design/models.md`).
- **Next:**
  1. Survival models (Kaplan–Meier, Cox, parametric), for lapse and
     claim-closure models. Parked with claim-level reserving by the
     user on 2026-10-29 until the approach is researched.
- **v1.0:** one model protocol for every engine, native or delegated.

### `prospicio-glm` (Models lane)

- **Now:** GLM by IRLS, Tweedie with power profiling, elastic net with a
  cross-validated path, robust covariance, GAM with P-splines, tensor
  product, cyclic and monotone smooths (GCV/UBRE and REML; monotone ones
  GCV/UBRE, as scam). This completes the GAM scope of v0.6. GLMMs with
  random intercepts (Poisson, gamma, Tweedie; one, nested or crossed
  factors; random slopes, correlated or not; Laplace, or adaptive
  quadrature for one factor; glmmTMB and lme4 parity; and a NUTS fit with
  LKJ priors on the correlations, at the exact posterior on one factor;
  Rust, Python and R, #358). Double GLMs (a dispersion
  model on its own design, REML or ML; `dglm` parity, corrected where its
  mean step is wrong; Rust, Python and R, #353). Elastic-net
  coefficient bounds, the relaxed lasso and its cross-validation, and an
  active-set solve for collinear bases (glmnet parity; Rust, Python
  and R, #356). Model-agnostic explanations: permutation importance,
  the interaction screen and partial dependence (Python and R, #355).
  Zero-inflated and hurdle Poisson and negative binomial models with
  Vuong's test (pscl parity; Rust, Python and R, #548).
  Linear quantile regression (kernel and bootstrap standard errors,
  rearrangement) and expectile regression, penalised or not (quantreg and
  expectreg parity; Rust, Python and R, #550).
  ICE curves, accumulated local effects and SHAP values, exact or
  sampled, and tree SHAP on the boosters (ALEPlot and shap parity; Python
  and R, #547).
  Logistic credibility experience panel, held-out scoring on ratio and
  log scales, banded calibration slope, account-level bootstrap intervals
  and historical signal check (`prospicio_glm::logistic_credibility`,
  `docs/design/logistic-credibility.md`; Rust, Python and R, #1233).
  Logistic credibility joint gamma fit by maximum likelihood or MAP,
  with sandwich errors, likelihood-ratio tests, exact rolling
  Bühlmann–Straub nesting, memory measures and new-account prediction
  (Rust, Python and R, #1234). The v0.6.0 S1 gamma validation uses the
  positive-count population intercept of −5.52616 and slope of 1.22980.
  Two of eight panels met both original Bühlmann–Straub tolerances.
  Logistic credibility gamma, Tweedie, Poisson and negative-binomial
  likelihoods, dispersion by exposure, plug-in predictive intervals and
  held-out coverage, and profile-likelihood intervals; the Tweedie
  distribution near power 2 (Rust, Python and R, #1235). For v0.6.0
  the S1 Poisson fit meets the approximate population recovery criterion.
  Its individual-panel result remains a published diagnostic (21 of 50
  panels met both tolerances, below the original target of 40).
  Bayesian logistic credibility by NUTS from the MAP mode, with account
  posteriors of the credibility weight and rate, the conservative rate,
  the posterior predictive and PSIS-LOO comparison (Rust, Python and R,
  #1236).
- **Next:** survival models remain parked with claim-level reserving (the user's
  decision of 2026-10-29).
- **v1.0:** mgcv's useful part for Tweedie, Poisson and gamma.

### `prospicio-nn` (Models lane, opt-in)

- **Now:** CANN and the attention CANN on Burn, with random search and
  early stopping; networks trained elsewhere imported from ONNX for
  inference (`prospicio_nn::onnx`, v0.9); all of it in Python and R,
  behind the bindings' default `nn` feature.
  Fitted networks save, load and pickle like the GLM (`to_json` /
  `from_json`, every weight by its path). Tabular networks with
  embeddings of rating factors and several claim heads on a shared body
  (`TabularNet`, #577; in Python and R).
- **Next:** nothing planned; sequence models for claim trajectories are
  later work (`docs/architecture.md`).
- **v1.0:** networks behind the shared model protocol, in every front
  end.

### `prospicio-bayes` (Models lane, opt-in)

- **Now:** NUTS on nuts-rs, Bayesian GLM, Bayesian and hierarchical
  stacking, ELPD (PSIS-LOO, WAIC), MCMC diagnostics.
- **Next:**
  1. Bayesian reserving, with the Reserving lane, which builds it in
     `prospicio-reserving`'s `bayes` feature on this crate's NUTS
     (`docs/design/reserving-bayes.md`): the Bayesian ODP chain ladder
     (PR 1), Meyers' CRC and CSR (PR 3) and CAY (PR 5) are in, and the
     Bayesian Bornhuetter–Ferguson (PR 4) too, and both `BayesOdp` and
     `Meyers` over segments and in the backtest (PRs 2 and 6), with no
     change here;
     compartmental reserving follows in a later note.
  2. (Done: hierarchical credibility, `prospicio_bayes::credibility`,
     Bühlmann–Straub's model and Jewell's hierarchy sampled with the means
     integrated out; parity with `actuar` at given structure parameters
     and with grid integration of the posterior;
     `docs/design/credibility.md`.)
  3. (Done: posterior predictive checks, `prospicio_bayes::ppc`: test
     statistics with posterior predictive p-values, within groups too,
     and the LOO-PIT at parity with R loo; on `BayesGlmFit` and for any
     model's replicates; `docs/design/models.md`.)
- **v1.0:** our own model specs and diagnostics, with sampling delegated.

### `prospicio-python`, `prospicio-r`, `python/`, `R/` (each lane its own module)

- **Now:** every crate's API in both languages; docs generated from the
  doc comments (great-docs, pkgdown). Both bindings read and write Arrow
  IPC files and JSON documents for event sets and predictive distributions
  (#1389).
- **Next:**
  1. (Done, #576: the JavaScript package over the WASM scope, its own
     section below.)
  2. (Done: the docs sites are published to GitHub Pages from `main`.)
- **v1.0:** API review and deprecation pass, then semver.

### `prospicio-wasm` (JavaScript lane)

- **Now:** `crates/prospicio-wasm` (`wasm-bindgen`, `docs/design/wasm.md`,
  #576): triangles, the chain ladder, Mack, Bornhuetter-Ferguson and the ODP
  bootstrap, and their completed triangles (#1274); distributions and towers from their JSON documents; the FFT
  aggregate, simulated events and the occurrence PML; distortions and the
  price of a cover. `cargo xtask wasm` builds the npm package for bundlers,
  Node and a plain browser page and tests it under Node; CI's `wasm` job
  runs it.
- **Next:** the owner's one-time npm setup (`docs/release.md`, step 4);
  the release workflow publishes the package as `prospicio` from then on.
  Then further functions as the user asks.

### `prospicio-xll` (Excel lane)

- **Now:** a prototype XLL for 64-bit desktop Excel (`docs/design/xll.md`):
  the chain ladder and Mack with standard errors as worksheet functions,
  tested by the user in Excel 365. Pipelines run `cargo xtask xll --strict`
  for the build and smoke test, then `cargo xtask xll bundle` after any
  signing. CI keeps the bundle as an artifact and attaches it to a draft
  release on a version tag. Features include layer pricing (LEV, layer
  loss, layer CV, ILF) on a Pareto or lognormal severity, the ODP
  bootstrap exhibit and draws, Mack's bootstrap, the expected-loss
  methods (expected loss, BF, Benktander, Cape Cod), Mack's sigma rule and
  selected factors; the one-year view (Merz-Wuthrich, both bootstraps);
  Clark's LDF and Cape Cod; triangle helpers; severities over every
  parametric family; the Pareto helpers; the piecewise and generalized
  Pareto, the layer variance; exposure curves (MBBEFD, Swiss Re,
  tabulated) and their calibrations; an exposure-rated risk profile;
  classical credibility; ratemaking (rate level, trend and the
  indication); the burning cost; aggregate distributions and layer
  statistics; the Bayesian ODP chain ladder by MCMC; the Munich chain
  ladder and the paid-incurred chain; completed triangles of the chain ladder, Mack, the expected-loss methods, both bootstraps and the Bayesian ODP and BF (#1251); development curves over every age; Friedland's development exhibit and
  the weighted selection of ultimates; the methods on claim counts and the Berquist-Sherman adjustments; recoveries, ALAE and ULAE; the Bayesian Bornhuetter-Ferguson's new year and pattern prior, and the industry prior; zero-inflated and hurdle counts, quantile and expectile regression; Mack's assumption tests and the diagonal backtest; excess-layer development and the benchmark curve; the occurrence and
  aggregate PML curves; aggregate covers on the annual total; towers
  priced on a grid; severity fits to large losses (body and Pareto
  families, with reporting thresholds and censoring); EVT threshold
  diagnostics, the GPD tail and Hill's estimator; payment patterns,
  discounting and a cost-of-capital price over the payout; a cover's
  quote; distortions, their prices and calibration, with several
  parameters too (bi-TVaR, beta, weighted TVaR); contract terms at a
  loss, in expectation and over a term of several years with deficits
  and credits carried forward; copulas (cdfs, simulated uniforms and
  Iman–Conover); link-ratio exclusions (the latest periods, high and low
  dropped) and the geometric average; the ODP GLM (the analytic
  prediction error, coefficients and residual diagnostics); the Lomax,
  truncation from above, grouped losses and minimum-distance fits; a
  latest diagonal (a bordereau) projected with a selected pattern by the
  chain ladder and the expected-loss methods, patterns averaged over
  origin periods and origins past the pattern's end (#544); the functions
  grouped as reserving, pricing and capital (`PRO.RES.`, `PRO.PRC.`,
  `PRO.CAP.`), each group a category in Insert Function, the old names
  removed in 0.0.9, and the add-in built with LTO (decision 47); the
  simulations and MCMC fits asynchronous, one run per inputs and the last
  results kept (decision 48); trend factors from a calendar-year rate
  schedule, the running loss ratio and a row reversed (decision 59, #803,
  #806); an event loss table's annual total on a grid (decision 66,
  #781); laws from their characteristic function (normal, gamma, inverse
  Gaussian, Tweedie at any power, stable, NIG, variance gamma, tempered
  stable) and the stable law's figures and compound-Pareto limit
  (decision 67, #779, #780); simulated-year towers (`PRO.CAP.TOWER.APPLY`,
  `PRO.CAP.TOWER.SIM`) and counterparty reinsurer `Panel` default
  (`PRO.CAP.PANEL.APPLY`, `PRO.CAP.PANEL.REINSURERS`) via spilled
  year-by-year tables and summary exhibits with explicit `seed` handling
  (decision 69, #1223). `PRO.CAP.TOWER.INVESTOR` gives the investor's
  amounts, rates and monthly flows from a tower's year table
  (decision 71, #1384).
- **Next:**
  1. Parity with the Python and R packages where a function has a sheet
     form (`xll.md`, parity plan): all nine groups done (the eighth,
     what the other lanes had built since; the ninth, the latest
     diagonal of #544); further functions as the user asks, each in its
     group.
  2. Signing, once the owner has a code-signing certificate (`xll.md`,
     decision 16).

## Order of work (set by the user 2026-10-09)

1. Contract terms in `prospicio-aggregate` (done).
2. The R package self-contained, so `remotes::install_github` and
   r-universe can build it without a checkout of the whole repository
   (done for `install_github`: `R/prospicio/bootstrap.R` copies the crates
   into the tarball, and CI installs it that way. r-universe needs a
   registry repository from the user and has not been tried. The CRAN
   tarball vendors the third-party crates and installs offline (#1276,
   #1285). After CRAN's 0.7.1 incoming checks, each `R CMD check --as-cran`
   must build the PDF manual. The five checks use the same source archive
   with released R on Linux, macOS and Windows and R-devel on Linux and
   Windows. Cargo runs offline on all three systems, and Linux also runs
   without a network. See `knowledge/environment/cran-tarball.md` for
   the findings and `docs/release.md` for the maintainer's submission).
3. Rate indication and credibility in `prospicio-pricing` (credibility
   done: limited fluctuation and Bühlmann–Straub; rate indication done,
   with premium at the current rate level and trend).
4. Release v0.0.2 (done 2026-10-12, at the user's call before rate
   indication, which moves to v0.0.3). Its contents are in `CHANGELOG.md`.
   For each later release, coordinated between the sessions (decided
   2026-10-12):
   - One release PR changes the workspace version in the root
     `Cargo.toml` (`workspace.package.version` and the `prospicio-*`
     entries in `[workspace.dependencies]`) and moves `CHANGELOG.md`'s
     "Unreleased" items into the new version's section. Nothing else goes
     in that PR.
   - Each feature PR adds a fragment in `changes/changelog/`, which the
     release PR folds into "Unreleased" in `CHANGELOG.md`, so the changelog
     says which release a feature ships in.
   - Open PRs either merge before the release PR or wait for the next
     version; neither session changes versions or the release workflow
     outside that PR.
   - After the release PR merges, the user (or the local session at the
     user's word) runs the Release workflow by hand on `main` (a dry
     run), then pushes the tag (`docs/release.md`); the cloud session
     cannot push tags.
5. Bayesian reserving (Meyers, compartmental, Clark growth curves,
   Gaussian processes), with `prospicio-bayes`: the local session
   (Reserving lane) takes it, so the cloud session stays out of
   `prospicio-reserving` and `prospicio-bayes`. Credibility in item 3 is
   the classical kind (limited fluctuation, Bühlmann, Bühlmann–Straub);
   hierarchical and Bayesian credibility stay with v0.7.

## Waiting on the user

- Claim-level reserving (v0.8): parked until the user has thought through
  its design.

Decided 2026-10-07 (`architecture.md`, "Open decisions"): the name
(prospicio for the repository, the Rust crates and the Python and R
packages), the licence (MIT OR Apache-2.0), IP ownership (Ethan Kang) and
the WASM scope; the docs are published to GitHub Pages. Still open:

- ~~the first release to PyPI and crates.io~~: done 2026-10-08, v0.0.1
  (PyPI `prospicio` and the 11 crates; `knowledge/environment/publishing.md`).
  CRAN comes later: the release workflow builds and checks the CRAN
  tarball (#1276), and the maintainer submits it.
