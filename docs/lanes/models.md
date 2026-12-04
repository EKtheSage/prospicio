# Models lane

**Session:** Cloud (the Probability session). **Owns:** `crates/prospicio-models/`, `crates/prospicio-glm/`, `crates/prospicio-nn/`, `crates/prospicio-bayes/`, `validation/tests/models.rs`, `validation/tests/fremtpl2.rs`, `docs/design/models.md`

<!-- One bullet per line. A PR edits only the bullets about its own item. This file merges with git's union driver (.gitattributes). -->

Finished items are in [done/models.md](done/models.md), which agents read when they need the lane's history; it is not imported into every session (#846).

## Next

- [survival-models] survival models, parked with claim-level reserving by the user on 2026-10-29 until the user has researched how to approach them; no lane works on them until the user picks them up (`docs/design/models.md`)
- [triangle-design-bridge] The triangle-to-design bridge and the diagonal backtest stay in the Reserving lane
- #1234 Logistic credibility joint fit (gamma, features on Z and decay rate, MAP; `docs/design/logistic-credibility.md`, part of #1232)
- #1235 Logistic credibility count and Tweedie likelihoods, dispersion by exposure and profile intervals (`docs/design/logistic-credibility.md`, part of #1232)
- #1236 Logistic credibility NUTS Bayesian fit with posterior of Z, conservative rate and predictive intervals (`docs/design/logistic-credibility.md`, part of #1232)
- [lc-s1-per-seed] decide whether S1's per-seed Poisson recovery criterion (#1234's thresholds |b - 1| < 0.2 and |a + ln K| < 1, with the share of at least 80% of seeds pre-registered in #1235's PR; 21 of 50 seeds) should be restated as a seed-mean or coverage criterion, or met another way; open for the user (`docs/design/logistic-credibility.md` decision 25)
- [lc-s1-gamma-target] decide whether #1234's S1 recovery bullet (`a_Z` near `-ln K`, `b_Z` near 1 under the gamma on positive outcomes; thresholds |b - 1| < 0.2 and |a + ln K| < 1, met by 2 of 8 seeds) should be restated against the gamma fit's own population target (`a* + ln K = -1.18`, `b* - 1 = +0.23`, outside both thresholds) or left to #1235's Poisson fit; open for the user (`docs/design/logistic-credibility.md` decision 39)
