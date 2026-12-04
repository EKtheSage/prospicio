---
type: Finding
title: On S1 as the project codes it, the expected Poisson score of logistic credibility vanishes near but not at (-ln K, 1); the gap is far below one panel's noise
description: Integrating the expected Poisson score over Morris (2026) Appendix F S1's lognormal risk and the project's exposure, history and entry rules gives an interior root a* + ln K = +0.0162, b* - 1 = -0.0101 (stable to 1e-12 across quadrature settings). A 40-million-account Monte Carlo agrees with the quadrature and puts the score at (-ln K, 1) about 12 standard errors from zero. Under a gamma risk law with the same variance the root is (-ln K, 1) to 1e-12, as the conjugate theory requires. Per 1,000-account panel the asymptotic sandwich sd is 0.96 for a and 0.30 for b, so the gap is about 0.03 of a panel sd, and the estimated joint Mahalanobis distance reaches 2 at about 836,000 accounts.
tags: [models, credibility, logistic-credibility, poisson, simulation, buhlmann-straub]
status: draft
generated: { by: claude-code/t3-worktree, at: 2026-12-04T12:00:00Z }
sources:
  - id: paper
    resource: https://arxiv.org/html/2606.08692v2#A6
    title: "Morris (2026), Logistic Credibility with Temporal Decay, Appendix F"
  - id: script
    resource: ../validation/scripts/logistic_credibility_s1_population.py
    title: Quadrature of the expected score, gamma control, Monte Carlo check (writes validation/reference/logistic_credibility_s1_population.csv)
  - id: test
    resource: ../validation/tests/models_logistic_credibility_s1_population.rs
    title: The reference's controls and a 20,000-account fit against the root (run in CI); a 1,000,000-account fit (ignored, release)
---

# What was found

* **The question (#1235).** On S1 the paper's relation is `a_Z = -ln K`,
  `b_Z = 1`, `K = 1 / (μ0 (e^(σ_B²) - 1)) = 77.53`. Is `(-ln K, 1)` the
  point where the expected Poisson score is zero, for S1 as
  `validation/tests/models_logistic_credibility_families.rs` codes it? That
  coding uses lognormal risk `θ = e^u`, `u ~ N(-σ²/2, σ²)`, `σ = 0.25`,
  constant over the years, and exposure lognormal with an account log-mean
  of `N(1.5, 0.9²)` and annual noise 0.15, independent of `θ`. Entry is
  uniform on years 3 to 7, years 1 to 7 train, the complement is fixed at
  `μ0 = 0.2`, `λ = 1` and the blend is arithmetic. Appendix F describes
  Bühlmann-Straub as an approximation to the conditional mean under
  lognormal risk. The calculation here uses the project's uniform entry
  distribution and estimates the training coefficients for that exposure
  and history design. Training rows have zero to four earlier years. The
  paper evaluates prediction on held-out year eight.[^paper][^script]
* **Reduction.** With `λ = 1` a row's experience is `C / Ẽ`. Given `θ`, the
  earlier claims `C` are Poisson with mean `μ0 θ Ẽ` and carry all of the
  history's information on `θ`. The expected score of a row with history is
  therefore
  `E[E | B] · z(1-z) Σ_C p(C | Ẽ) (μ0 E[θ | C, Ẽ] / r - 1)(C / Ẽ - μ0) · (1, ln Ẽ)`.
  Entry-year rows have `Z = 0` and add nothing. Under gamma risk the
  Bühlmann-Straub rate equals `μ0 E[θ | C, Ẽ]` for each history, so its
  expected score vanishes. Under lognormal risk, the two components of the
  score could still average to zero across histories. Evaluating them at
  the Bühlmann-Straub coefficients gives the nonzero values below.[^script]
* **The root.** The lognormal root is `a* = -4.33446` and `b* = 0.98987`,
  so `a* + ln K = +0.01616` and `b* - 1 = -0.01013`. It moves by less than
  1e-15 when the quadrature nodes are doubled, the `ln Ẽ` step is halved,
  the design nodes are raised from 10 to 16, or the grid is widened. That is
  invariance under those four changes, not a bound on the error; the Poisson
  truncation was not varied, but each `Ẽ`'s probabilities sum to 1 within
  5e-12. The expected Hessian is negative definite there (asserted). A grid
  scan of the expected log-likelihood over `a ∈ [-10, 1]`,
  `b ∈ [-0.5, 3]` and a multi-start maximisation found no other interior
  maximum; that check was run outside the script and is not repeated by
  it. At the target, the score per account is
  (-2.82e-4, -1.018e-3).[^script]
* **Controls.**
  * With gamma risk of the same mean and variance, the same code gives a
    root equal to `(-ln K, 1)` within 6e-13, a score at the target below
    1e-14, and posterior mean rates that match the closed form
    `(μ0 K + C)/(K + Ẽ)` within 1.1e-13 in absolute rate units.
  * Under lognormal risk the quadrature reproduces the best-linear-predictor
    identity `E[(μ0θ - r)(C/Ẽ - μ0)] = 0` at `Z = Ẽ/(Ẽ + K)` within 4e-17.
    This holds for any risk law with these two moments.
  * A 40-million-account simulation that shares no code with the
    quadrature gives a score at the target of (-2.67e-4 ± 2.3e-5,
    -9.49e-4 ± 7.5e-5). That is within 0.7 and 0.9 standard errors of the
    quadrature, and 11.7 and 12.7 standard errors from zero. The scores
    at the target and at the root come from the same draws, so they are one
    check, not two.[^script]
* **Systematic gap against panel scatter.**
  * The per-account sandwich sd at the root is 30.4 for `a` and 9.44 for
    `b`, with correlation -0.96. That is 0.96 and 0.30 for a panel of
    1,000 accounts. The 50-seed spread of #1235 is wider: 1.24 and 0.38.
  * The gap is 0.03 of one panel's sd in `b`. Across 50 seeds the standard
    error of the mean `b` is about 0.054, so the gap is 0.19 of that.
  * With the estimated covariance, the joint Mahalanobis distance between
    the two coefficient pairs reaches 2 at about 836,000 accounts. The slope
    difference alone reaches two marginal standard errors at about 3.5 million.
    At 836,206 accounts the squared joint distance is 4. For a joint Wald
    test at the 5% level, the two-degree-of-freedom cutoff is 5.99. A
    noncentral chi-squared distribution with noncentrality 4 gives about
    42% asymptotic power under the estimated covariance.
  * An earlier review reported `(-4.2895, 0.9767)` at a simulation size of
    500,000. The archived references do not verify the sampling unit. If
    that size counts independent accounts, the joint squared distances
    under the estimated population covariance are 1.1 from the root and
    4.0 from the target, both within the two-parameter 95% reference ellipse.
  * For v0.6.0 the maintainer accepted approximate S1 population recovery
    for the all-count Poisson fit (#1235). The population slope was 0.98987,
    and the original checks on the mean coefficients across 50 simulated
    panels passed. Only 21 panels met both individual tolerances against
    the original target of 40. The release retains that miss as a diagnostic.
    The population displacement is small relative to variation across
    individual panels.[^script][^test]
* **The fitter.**
  * The fitted rate of every training row of a 20,000-account S1 panel
    matches the formula the script integrates within 1e-12:
    `μ0 + Λ(a + b ln Ẽ)(C/Ẽ - μ0)`, with `Ẽ` and `C` rebuilt from the
    account's earlier rows, and `μ0` on an entry row. This checks the
    transcription. It needs the decay switched off explicitly
    (`decay_features(None)`), since `LogisticCredibility::new()` estimates a
    scalar `λ` by default.
  * The same panel at seed 1235 gives `a = -4.443` (se 0.219) and
    `b = 1.044` (se 0.0679). Both are within one se of the root. The fit's
    own se of `b` matches the predicted 9.44/√20000 = 0.0668.
  * One 1,000,000-account panel at seed 1235, without decay and fitted in
    release in 81 s, gives `a = -4.37589` (se 0.0308) and `b = 1.00065` (se
    0.00955, against a predicted 0.00944), correlation -0.965 from the fit's
    own covariance. That is -1.34 and 1.13 se from the root, joint χ² 2.22
    on 2 degrees of freedom (p ≈ 0.33), and -0.82 and 0.07 se from the
    target, joint χ² 8.25 (p ≈ 0.016). The two Rust panels share their first 20,000 accounts. The joint
    distances are diagnostics from this run. The separate 40-million-account
    simulation checks the population score directly.[^test]

[^paper]: [Morris (2026), Appendix F, S1 simulation and model specifications](https://arxiv.org/html/2606.08692v2#A6).
[^script]: `validation/scripts/logistic_credibility_s1_population.py`, run 2026-12-04 with numpy 2.5.5 and scipy 1.18.1 (about 100 s).
[^test]: `validation/tests/models_logistic_credibility_s1_population.rs`, run 2026-12-04 on Windows; the 1,000,000-account test in release.
