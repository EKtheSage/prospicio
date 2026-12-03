---
type: Dataset
title: Morris (2026) 96-company Commercial Auto Schedule P panel (runtime extract, not stored)
description: The 96 US Commercial Auto insurers at development age 10 over accident years 1998 to 2007 (960 rows) used in Morris (2026), extracted at run time from cas-schedule-p==2026.6.13 into gitignored target/ rather than committed because CAS Terms of Use prohibit redistributing the CAS/S&P Schedule P data.
resource: ../validation/scripts/logistic_credibility_comauto.py
tags: [models, credibility, logistic-credibility, schedule-p, clrd, dataset]
status: draft
generated: { by: gemini-4-neon/t3-worktree, at: 2026-12-02T16:00:00-07:00 }
sources:
  - id: paper
    resource: https://arxiv.org/abs/2606.08692
    title: "Morris (2026), Logistic Credibility with Temporal Decay: Extending Bühlmann-Straub for Commercial Lines, Section 3.1"
  - id: package
    resource: https://pypi.org/project/cas-schedule-p/2026.6.13/
    title: cas-schedule-p 2026.6.13 (publish 20260613_041006), mart_reserving_model_training
  - id: cas_terms
    resource: https://www.casact.org/terms-use
    title: Casualty Actuarial Society Terms of Use, Section 3 (Ownership of Copyrights and Intellectual Property)
  - id: cas_page
    resource: https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p
    title: CAS Loss Reserving Data Pulled from NAIC Schedule P with Additional Accident Years (compiled by S&P Global Market Intelligence)
---

# Provenance and redistribution terms

* The 1998 to 2007 NAIC Schedule P triangles were compiled for the Casualty
  Actuarial Society by S&P Global Market Intelligence and published for research
  on `casact.org`.[^cas_page]
* Section 3 of the CAS Terms of Use permits personal, noncommercial research
  use and prohibits reproducing, distributing or transmitting website materials
  without prior written permission from the CAS.[^cas_terms]
* `cas-schedule-p==2026.6.13` explicitly states that its MPL-2.0 licence covers
  code only and does not cover the underlying CAS/NAIC Schedule P
  data.[^package]
* Consequently, the 960-row insurer extract is **not committed** to this
  repository. `validation/scripts/logistic_credibility_comauto.py` extracts it
  at run time into gitignored `target/logistic_credibility/comauto_98_07_ult.csv`
  (sha256 `6ea2023f106fb21470237aa387d057c9e72890abebe24e060d82b080d15768f5` on
  publish `20260613_041006`), and commits only derived aggregate summary metrics
  to `validation/reference/logistic_credibility_comauto.csv`. The Rust parity
  test `logistic_credibility_comauto_matches_morris_2026` is `#[ignore]`d in CI
  and fails loudly if the runtime extract is missing.
* The joint fit's parity (#1234) follows the same rule:
  `validation/scripts/logistic_credibility_fit_comauto.py` reads the runtime
  extract and commits only parameters, objectives and size-band aggregates to
  `validation/reference/logistic_credibility_fit_comauto.csv`, writing
  row-level predictions to the gitignored
  `target/logistic_credibility/fit_rows.csv`; its Rust tests are `#[ignore]`d
  in CI too.

# Selection and measured panel facts

* Filtering `mart_reserving_model_training` to `line_of_business ==
  "commercial_auto"`, `accident_year` in `1998..=2007` and
  `development_age == 10` yields 1,464 rows across 157 companies.[^package]
* Applying Morris's (`R/01_data.R`) selection on total incurred loss
  (`incurred_loss / earned_prem_net`, NOT case incurred `incurred_loss -
  bulk_loss`): `earned_prem_net >= 100` (USD thousands), all 10 accident years
  present, no negative loss ratio in any year and no `lr <= 0` in 2001 to 2007
  leaves **96 companies and 960 rows** (480 training rows in AY 2001 to 2005;
  192 test rows in AY 2006 to 2007; 288 lookback-only rows in AY 1998 to
  2000).[^paper]
* Using `incurred_loss` (not case incurred) reproduces every printed statistic
  in Morris (2026): training-only company mean NEP tercile breaks `[1343.4,
  8658.2]` (32 companies per band), training `log(expo)` mean `8.162507` / sd
  `1.775471`, training `log(expo_used)` mean `9.417424` / sd `1.774579`,
  training `expo_mean = 17465.79375`, pooled B-S `K = 17,547.46` (Small
  `576.98`, Mid `9,162.53`, Large `51,359.79`). Case incurred would shift
  pooled `K` to `17,420.22` and B-S test wMSE from `10.972e-3` to
  `10.946e-3`.[^paper]
* Status remains `draft` because the Commercial Auto parity test is `#[ignore]`d
  in CI (the synthetic panel reference `logistic_credibility_reference.csv` runs
  in CI).

[^paper]: Morris (2026), Section 3.1 and Figure 1.
[^package]: Inspected with `cas-schedule-p==2026.6.13` and `pyarrow` on 2026-12-02.
[^cas_terms]: Read directly from `https://www.casact.org/terms-use` on 2026-12-02.
[^cas_page]: Read directly from `https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p` on 2026-12-02.
