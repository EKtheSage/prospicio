---
type: Finding
title: A Poisson log-likelihood of large cancelling terms stalls constrained refits short of convergence, and a Newton decrement does not bound the rise they leave, so a profile interval needs converged refits
description: Four Poisson accounts give a 95% complement intercept interval of [-0.869152, 0.563787] and a log-exposure slope interval of [-0.651005, 1], open at the upper bound. Loader's Poisson log probability improves precision near the optimum. For one count at mean 100, half the Newton decrement is 49.005 while optimizing the log mean gains 94.39.
tags: [models, credibility, logistic-credibility, profile-likelihood, poisson, numerics]
status: draft
verified: { by: process:ci, at: 2026-12-03T22:00:00Z }
generated: { by: claude-code/t3-worktree, at: 2026-12-03T22:00:00Z }
sources:
  - id: test
    resource: ../validation/tests/models_logistic_credibility_profile.rs
    title: The profile of the four-account Poisson complement slope against a golden-section search, and bounds of ±1e9 on a flat profile (run in CI)
  - id: unit
    resource: ../crates/prospicio-glm/src/logistic_credibility/fit/family_tests.rs
    title: Loader's Poisson form against the direct one, and the profile point rule (run in CI)
---

# What was found

* **Rounding stalls refits.** Four one-period Poisson accounts with counts
  equal to exposures 1, 10000, 1, 10000, the default log-linear complement,
  no decay and `z.intercept` fixed at 0. With the complement slope fixed at
  -0.667 the one free parameter's refit stops after 10 iterations with
  gradient `3.3·10⁻⁴` and log-likelihood -15.088155150, which a
  golden-section search confirms is the optimum: the Poisson terms
  `n ln m - m - ln n!` are near `10⁵`, so the sum rounds by about
  `10⁻¹¹`, more than the last Newton step's gain, and the line search finds
  no decrease. In Loader's form `-½ ln(2πn) - stirlerr(n) - bd0(n, m)` the
  parameter-dependent part is small and the refit converges.[^test][^unit]
* **The two intervals.** With four rows and standardized log exposures
  `z = ±√3/2`, each exposure group occurs twice. For intercept `a` and
  slope `b` the log-likelihood drop from the maximum is
  `2 Σ E [expm1(a + b z) − (a + b z)]`, summing over the two groups.
  Optimizing the slope at each intercept gives closed 95% endpoints
  [-0.869152, 0.563787]. Optimizing the intercept at each slope gives
  [-0.651005, 1]. The upper end is open because the drop at the slope
  bound is 1.817876, below the 1.920729 cutoff. Both profiles agree
  across iteration budgets of 1 and 200 when nuisance refits converge.[^test]
* **A Newton decrement is no bound.** Half the decrement `½ gᵀ H⁻¹ g` is the
  rise of the local quadratic model, not of the likelihood: for one Poisson
  count of 1 at mean 100, in `ln m`, it is 49.005 where the rise to the
  optimum is 94.39. A profile point whose refit stays below the threshold
  is placed outside only when the refit converged; otherwise the interval
  is refused.[^unit]
* **Far finite bounds.** A search that stopped at `10⁶ (1 + |estimate|)`
  reported a flat profile with bounds ±1e9 as ±∞; finite bounds are now
  searched to the bound.[^test]

[^test]: `validation/tests/models_logistic_credibility_profile.rs`, run 2026-12-03 in release on Windows.
[^unit]: `crates/prospicio-glm/src/logistic_credibility/fit/family_tests.rs`, run 2026-12-03 in release on Windows.
