---
type: Reference
title: Liu and Verrall (2010), the bootstrap of the Munich chain ladder, and its Lloyd's example
description: "Liu and Verrall's Section 4.2 bootstrap of the Munich chain ladder (residual quadruples at a link's start, bias factor sqrt((n-j)/(n-j-1)), lambda from the drawn residuals, rho re-estimated over the drawn cells, Normal process); the Lloyd's paid and incurred triangles of Tables 6 and 7 and the Munich point reserves of Table 8, which prospicio reproduces; the bootstrap means and prediction errors of Tables 3, 4, 8 and 9, which no reading of the paper reproduced within Monte Carlo error; and the uncentred bootstrap's upward bias (#1275)."
resource: ../validation/scripts/reserving_munich_bootstrap_python.py
tags: [reserving, munich, bootstrap, paid-incurred, liu-verrall, validation, reference]
status: stable
generated: { by: claude-code/t3-worktree, at: 2026-12-02T18:00:00-07:00 }
verified: { by: process:ci, at: 2026-12-02T18:00:00-07:00 }
sources:
  - id: paper
    resource: https://casact.org/sites/default/files/2021-07/Boostrap-Estimation-Liu-Verrall.pdf
    title: "Liu, H. and Verrall, R. (2010), Bootstrap Estimation of the Predictive Distributions of Reserves Using Paid and Incurred Claims, Variance 4(2), 121-135"
  - id: qm
    resource: https://doi.org/10.1007/BF02808969
    title: "Quarg, G. and Mack, T. (2004), Munich Chain Ladder, Blätter der DGVFM 26, 597-630"
  - id: port
    resource: ../validation/scripts/reserving_munich_bootstrap_python.py
    title: The numpy port of the paper's Section 4.2 and its reference file reference/reserving_munich_bootstrap_python.csv
  - id: tests
    resource: ../validation/tests/reserving_munich_bootstrap.rs
    title: The parity tests, with the module's unit tests in crates/prospicio-reserving/src/munich_bootstrap.rs
  - id: design
    resource: ../docs/design/reserving-v02.md
    title: reserving-v02.md decision 39
---

# Liu and Verrall (2010): the Munich chain ladder bootstrapped

**The method.** Liu and Verrall bootstrap Quarg and Mack's Munich chain
ladder[^paper][^qm] by grouping, for each link, the Pearson residuals of the
paid and incurred link ratios and of the two ratios `I/P` and `P/I`, and
resampling the groups whole, so that the paid-incurred dependence the
model's correction rests on survives. Each residual is scaled by
`sqrt((n - j) / (n - j - 1))`; the slopes lambda are re-estimated from the
drawn residuals (step 4), the ratios' deviations over the `n - j` drawn cells
with divisor `n - j - 1` (step 5), and the projection draws a Normal process
of variance `sigma*^2 C` (step 7). prospicio's `MunichBootstrap` follows
this, with the ratio residuals keyed at the link's starting cell: the reading
under which step 4's lambda over each link's own residuals equals the fit's
lambda to 1e-13[^tests][^design].

**The Lloyd's data.** Tables 6 and 7 are two Lloyd's syndicates' scaled paid
and incurred claims, ten annual origins to 120 months; they are
`validation/data/lloyds_liu_verrall.csv` (origins 2001 to 2010 for 1 to 10).
On them the Munich chain ladder with log-linear sigma (prospicio's and
chainladder-python's default) gives Table 8's MCL point column: paid 16193
against 16192 and incurred (ultimate less latest paid) 17092 against 17092,
each origin within 5 on paid (16 against 19 on 2002, 1322.6 against 1318 on
2008) and 1.1 on incurred[^tests].

**Quarg and Mack's data does not give the paper's point column.** On
`validation/data/mcl.csv` the paper's Table 3 MCL column is paid 6846 and
incurred 7163 in total; R ChainLadder's `MunichChainLadder` with Mack's sigma
rule gives 6596 and 7195, and with log-linear sigma (prospicio) 6919 and
7183. Its separate chain ladders match up to rounding (5911 against 5938 paid,
7540 against 7546 incurred). The paper does not say how it extrapolated sigma
and rho.

**The bootstrap columns are not reproduced within Monte Carlo error.** A
400,000-simulation run of the numpy port[^port] against the paper's
10,000-simulation tables: Lloyd's total means 16382 and 17294 against 16451
and 17218 (within 0.5%), the prediction errors of origins 2004 to 2009 within
about 6%, but the total prediction errors 2191 and 2283 against 1911 and 1994
and the youngest origin's 2052 against 1762; on Quarg and Mack's data the
totals 825 and 849 against 776 and 782. With both lambdas zero the same
resampling gives Liu and Verrall's chain ladder bootstrap, whose total
standard errors, about 987 and 989, match Table 4's Mack columns, 991 and
980, while the origins differ (46 against 53 on origin 3). Variants tried in
the port (rho kept at the fit's, rho over every cell, no bias factor, centred
residuals, a Gamma process) moved the paid total between 732 and 827 on Quarg
and Mack's paid without reproducing the table, so no single convention
explains the gap.

**The uncentred bootstrap's bias.** The paper does not centre the residuals.
The simulated mean then sits above the point estimate: on Quarg and Mack's
paid data 7225 against 6919 (+4.4%), on the Lloyd's data about +1.2% on both
columns. Turning off the resampling of the factors removes about 121 of the
306 and keeping rho at the fit's about 143 of it (the convexity of `sigma* /
rho*`); centring the pool gives 7165. The paper's own Quarg and Mack paid
mean, 6871, sits at its point estimate.

[^paper]: Liu and Verrall (2010), Section 4.2 and Tables 3 to 9.
[^qm]: Quarg and Mack (2004), the Munich chain ladder.
[^port]: The numpy port and its reference file.
[^tests]: `validation/tests/reserving_munich_bootstrap.rs` and the module's unit tests.
[^design]: `reserving-v02.md` decision 39, items 2 and 9.
