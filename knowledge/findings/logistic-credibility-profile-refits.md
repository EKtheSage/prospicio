---
type: Finding
title: A Poisson log-likelihood of large cancelling terms stalls constrained refits short of convergence, and a Newton decrement does not bound the rise they leave, so a profile interval needs converged refits
description: On four Poisson accounts with counts equal to exposures 1, 10000, 1, 10000, n ln m - m - ln n! sums terms near 1e5 to about -15 and rounds by 1e-11, enough to stop a one-parameter refit short of its optimum; with the Newton decrement as a bound the 95% profile interval of the complement slope was [-0.869, 0.564], while golden-section search gives [-0.651, 1] (open at the bound). Loader's form of the Poisson probability lets the refits converge. For one count of 1 at mean 100 half the Newton decrement is 49.005 against a rise of 94.39.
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
* **The interval.** The 95% profile interval of the complement slope is
  [-0.651005, 1], open at its default bound 1 (the profile there is still
  0.10 above the threshold), by the profile search, by golden-section
  search over the free parameter and by refits with the slope fixed. With
  refits that stalled, and the Newton decrement standing in for
  convergence, it had been [-0.869, 0.564]; at -0.869 the profile is 2.08
  below the threshold.[^test]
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
