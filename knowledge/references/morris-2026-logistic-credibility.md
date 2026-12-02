---
type: Reference
title: Morris (2026) logistic credibility paper and jakem87/logistic-credibility companion code
description: "Conventions and measured discrepancies between Morris (2026, arXiv:2606.08692), its MIT companion repository jakem87/logistic-credibility, and prospicio_glm::logistic_credibility: frozen grand-mean B-S comparator vs actuar/prospicio credibility-weighted collective, log-wMSE definition, tie-grouped Gini on Market Mean, and Figure 10 signal-check R-squared."
resource: https://github.com/jakem87/logistic-credibility
tags: [models, credibility, logistic-credibility, buhlmann-straub, parity]
status: draft
generated: { by: gemini-4-neon/t3-worktree, at: 2026-12-02T16:00:00-07:00 }
sources:
  - id: paper
    resource: https://arxiv.org/abs/2606.08692
    title: "Morris (2026), Logistic Credibility with Temporal Decay: Extending Bühlmann-Straub for Commercial Lines (arXiv:2606.08692v2, Nov 2026)"
  - id: repo
    resource: https://github.com/jakem87/logistic-credibility
    title: jakem87/logistic-credibility (MIT), R/01_data.R, R/03_models_ca.R, R/05_evaluate.R and python/credibility.py
  - id: script
    resource: ../validation/scripts/logistic_credibility_comauto.py
    title: Independent Commercial Auto verification script on cas-schedule-p==2026.6.13
---

# B-S comparator difference from prospicio_pricing::credibility

* `prospicio_pricing::credibility::BuhlmannStraub` follows `actuar::cm` and
  sets the collective mean to the credibility-weighted mean
  `Σ Z_i X̄_i / Σ Z_i` (`docs/design/credibility.md` decision 2).
* Morris (2026)'s standard B-S comparator (`fit_bs_standard` in `R/03_models_ca.R`
  and `python/credibility.py`) instead shrinks toward the exposure-weighted
  grand mean `f_bar_rel = Σ w_i f_i / Σ w_i` (which equals `1.0000` on the
  calendar-normalised training panel) and freezes each company's training
  statistics `(w_i, f_i)` across both held-out years 2006 and 2007.[^repo]
* On the 96 Commercial Auto companies (`incurred_loss / earned_prem_net`),
  Morris's comparator yields `K = 17,547.46` (Small `576.98`, Mid `9,162.53`,
  Large `51,359.79`), test `wMSE = 10.972e-3`, `log-wMSE = 48.782e-3`,
  normalised Gini `69.61%`, overall calibration slope `1.085`, and Small
  calibration slope `4.003` (90% account-level bootstrap CI matching the
  paper's `[2.5, 4.9]`).[^paper][^script]

# Measured discrepancies between paper and companion code

* **`log-wMSE` definition.** Paper Table 3 defines `log-wMSE` as exposure-
  weighted MSE on the log loss-ratio scale,
  `Σ E_it (ln pred_it - ln actual_it)² / Σ E_it`, giving `70.82e-3` (Market
  Mean), `49.59e-3` (Last Year) and `48.78e-3` (B-S standard) — reproduced to
  all four printed digits (`70.821e-3`, `49.591e-3`, `48.782e-3`). By contrast,
  `R/05_evaluate.R` line 59 and `python/credibility.py` line 707 compute
  `log(wmse)` (`-4.51` for B-S). `prospicio_glm::logistic_credibility::weighted_mse`
  with `MseScale::Log` implements the paper's definition.[^paper][^repo][^script]
* **Market Mean normalised Gini (`3.67%` vs `0.6%` vs `7.0%`).** Market Mean
  predictions take only two distinct values on AY 2006–2007 (`mu_2006 =
  0.590878`, `mu_2007 = 0.601867`). Proper tie-grouped Lorenz Gini
  (`prospicio_models::metrics::normalized_gini`) gives `3.6655%` (`3.67%`).
  `R/05_evaluate.R` does not group ties (`order(pred_abs)` keeps tied rows in
  ascending `GRCODE` order) and omits the `(0, 0)` origin segment in the
  trapezoid sum, yielding `0.57%` (`0.6%` printed in Table 3); `credibility.py`
  uses unstable `np.argsort`, yielding `7.0%`. On models without massive
  cross-company ties, tie-grouped `normalized_gini` matches Table 3 to the
  printed digit: Last Year `75.13%` (paper `75.1%`) and B-S standard `69.61%`
  (paper `69.6%`).[^paper][^repo][^script]
* **Historical signal check `R²` (Section 3.2, Figure 10).** Using the paper's
  stated exposure-weighted past average `past_lr_rel` (`λ = 1` EWMA) in
  exposure-weighted OLS on training rows (AY 2001–2005) gives `Small`: slope
  `1.2554`, `R² = 0.3669`; `Mid`: slope `0.6099`, `R² = 0.2265`; `Large`: slope
  `0.5566`, `R² = 0.1769` (and lag-1 alone gives `R² = 0.2973 / 0.1481 /
  0.4258`, matching the paper's lag-1 `0.15` for Mid and `0.43` for Large).
  The paper's printed Large pooled `R² = 0.12` (and Small `0.32`) instead
  matches an unweighted simple average of past `lr_rel` (`Small R² = 0.3213`,
  `Mid R² = 0.2391`, `Large R² = 0.1154`). `signal_check` implements the
  exposure-weighted past average (`past_average`) consistent with `λ = 1` EWMA
  and does not coerce to the unweighted figure.[^paper][^script]
* **Positional `lag()` vs time-aligned lags.** `R/01_data.R` and
  `python/credibility.py` shift sorted rows by position and drop rows with fewer
  than 3 lags (`!is.na(lr_lag3)`). `ExperiencePanel` uses strictly time-aligned
  lags (`period - k`) and retains all rows including one-lag observations; on
  the balanced 10-year Commercial Auto panel the two lag constructions agree
  exactly on AY 2001–2007.[^repo][^script]

[^paper]: Morris (2026), Sections 3.1 to 3.3, Table 3 and Figure 10.
[^repo]: `jakem87/logistic-credibility` inspected 2026-12-02.
[^script]: `validation/scripts/logistic_credibility_comauto.py` and `validation/tests/models_logistic_credibility.rs`.
