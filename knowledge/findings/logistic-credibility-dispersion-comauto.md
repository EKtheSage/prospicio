---
type: Finding
title: On Commercial Auto, Table 11's coverage lift from constant to exposure dispersion mixes a change of weights with the dispersion; at matched weights dispersion by exposure lifts the weighted fit from 62.5% to 87.5% and leaves the unweighted one at about 91%
description: Held-out 95% plug-in coverage of logistic credibility on the 192 Commercial Auto rows of 2006 and 2007 (Small, Mid, Large of 64 each) is 51/62/63 (91.67%) for constant shape and 58/59/58 (91.15%) by exposure without weights, and 27/41/52 (62.50%) against 57/54/57 (87.50%) with exposure weights. Table 11's 67.2% to 90.6% compares the weighted constant row with the unweighted dispersion row. phi1 = 0.58 (paper 0.57). Rust matches an independent SciPy port to 1e-6 in log-likelihood with identical coverage counts.
tags: [models, credibility, logistic-credibility, dispersion, coverage, commercial-auto]
status: draft
generated: { by: claude-code/t3-worktree, at: 2026-12-03T12:00:00Z }
sources:
  - id: paper
    resource: https://arxiv.org/abs/2606.08692
    title: "Morris (2026), Logistic Credibility with Temporal Decay, Section 2.5.2 and Table 11"
  - id: script
    resource: ../validation/scripts/logistic_credibility_dispersion_comauto.py
    title: Independent SciPy port of the constant and exposure dispersion fits, writing validation/reference/logistic_credibility_dispersion_comauto.csv
  - id: test
    resource: ../validation/tests/models_logistic_credibility_families.rs
    title: The ignored Commercial Auto dispersion and profile tests
---

# What was found

* **Parity with the port.** For six cases (scalar decay with constant
  shape and by exposure at `ω = 0` and 1; tercile decay by exposure at
  `ω = 0` and 1) the Rust fits match the SciPy port to about `1e-6` in
  log-likelihood and `5e-3` in parameters, and the held-out coverage counts
  are identical. The companion repository does not implement the dispersion
  model (its README lists it as omitted), so the port is an independent one
  of Section 2.5.2, not companion parity.[^script][^test]
* **Coverage at matched weights.** Held-out 95% plug-in coverage on the
  192 rows of 2006 and 2007, hits of 64 in the Small, Mid and Large bands,
  scalar decay:

  | Weights | Shape | Small/Mid/Large | Overall |
  |---|---|---|---|
  | `ω = 0` | constant | 51/62/63 | 176 (91.67%) |
  | `ω = 0` | by exposure | 58/59/58 | 175 (91.15%) |
  | `ω = 1` | constant | 27/41/52 | 120 (62.50%) |
  | `ω = 1` | by exposure | 57/54/57 | 168 (87.50%) |

  Table 11 gives 67.2% (Small 54.7%, 35 of 64) for constant shape weighted
  and 90.6% by exposure unweighted, 88.0% weighted; the tercile decay by
  exposure gives 90.6% and 90.1% here against 90.6% and 89.6%.[^paper][^test]
* **What the lift measures.** Table 11's lift, 67.2% to 90.6%, compares the
  weighted constant row with the unweighted dispersion row; here the same
  pair, 62.5% to 91.1%, measures the change of weights and dispersion
  together. With exposure weights the fit follows the large accounts, so a
  single shape is too high for the small ones (27 of 64 covered); dispersion
  by exposure lifts that fit to 87.5% and balances its bands. Without
  weights the constant shape already covers 91.7%, and dispersion by
  exposure moves coverage from the Mid and Large bands to the Small band
  rather than raising it.[^test]
* **The Small band.** At `ω = 1` the constant shape covers 27 Small rows
  against the paper's 35. A plug-in interval omits parameter uncertainty,
  widest for small accounts, but nothing here shows that this alone
  explains the 8 hits; the posterior predictive (#1236) is the test of
  it.[^paper][^test]
* **The dispersion slope.** `φ1` is 0.582 (scalar, `ω = 0`; `φ0 = -2.478`
  on raw `ln E`), 0.519 (`ω = 1`), 0.593 and 0.505 (tercile), inside the
  paper's 0.57 (0.50 to 0.63). Fitted on raw `ln E` (about 7 to 10) the
  intercept sat on the default bound -2, so prospicio centres the
  predictor at the training mean of `ln E` and reports the paper's `φ0`
  separately.[^script][^test]
* **The test's tolerances** (about three binomial standard errors at
  n = 192) were chosen after the SciPy run had been seen, not fixed in
  advance; the exact counts above are asserted as the reference's.[^test]
* **Profile interval of the decay.** The scalar decay's logit has 95%
  profile interval [-2.156, -0.421] (λ 0.104 to 0.396, estimate 0.251,
  weighted) under constant shape at `ω = 1`, and [-0.776, 0.491] (λ 0.315
  to 0.620, estimate 0.468) by exposure at `ω = 0`.[^test]

[^paper]: Morris (2026), Section 2.5.2 and Table 11.
[^script]: `validation/scripts/logistic_credibility_dispersion_comauto.py`, run 2026-12-03 on the extract with sha256 `6ea2023f...`.
[^test]: `validation/tests/models_logistic_credibility_families.rs`, run 2026-12-03 with `--ignored` in release on Windows.
