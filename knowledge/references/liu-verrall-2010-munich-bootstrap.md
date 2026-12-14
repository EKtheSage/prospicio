---
type: Reference
title: Liu and Verrall (2010), the bootstrap of the Munich chain ladder, and its Lloyd's example
description: "Liu and Verrall's Section 4.2 bootstrap of the Munich chain ladder (residual quadruples at a link's start, bias factor sqrt((n-j)/(n-j-1)), lambda from the drawn residuals, rho re-estimated over the drawn cells, Normal process); the Lloyd's paid and incurred triangles of Tables 6 and 7 and the rounded Munich point reserves in Tables 3 and 8, reproduced by R ChainLadder with both terminal sigmas fixed at 0.1; exact predictive moments on small triangles by enumeration; flat links and the residual process; the bootstrap means and prediction errors of Tables 3, 4, 8 and 9, which differ from the replication results; and the uncentred bootstrap's upward bias (#1275, #1283)."
resource: ../validation/scripts/reserving_munich_bootstrap_python.py
tags: [reserving, munich, bootstrap, paid-incurred, liu-verrall, validation, reference]
status: stable
generated: { by: claude-code/t3-worktree, at: 2026-12-03T12:00:00-07:00 }
verified: { by: process:ci, at: 2026-12-12T18:37:00Z }
sources:
  - id: ratios
    resource: ../validation/scripts/reserving_munich_published_ratios.py
    title: Interval check of the percentages on pages 134 and 135
  - id: paper
    resource: https://casact.org/sites/default/files/2021-07/Boostrap-Estimation-Liu-Verrall.pdf
    title: "Liu, H. and Verrall, R. (2010), Bootstrap Estimation of the Predictive Distributions of Reserves Using Paid and Incurred Claims, Variance 4(2), 121-135"
  - id: manuscript
    resource: https://openaccess.city.ac.uk/id/eprint/12582/1/Bootstrapping%20Paid%20and%20Incurred.pdf
    title: Liu and Verrall, author manuscript, availability of the original spreadsheets (PDF page 3)
  - id: revised
    resource: https://openaccess.city.ac.uk/id/eprint/3845/1/Bootstrapping%20MCL%20revised.pdf
    title: Liu and Verrall, revised manuscript, Tables 8 and 9 (PDF page 22)
  - id: history
    resource: ../validation/scripts/reserving_munich_lloyds_history.py
    title: Sensitivity to fitted historical claims and to feeding mean or simulated claims into the next step
  - id: dependence
    resource: ../validation/scripts/reserving_munich_lloyds_dependence.py
    title: Lower bounds for the 2010 Munich prediction errors with arbitrary within-age process dependence
  - id: last-factor
    resource: ../validation/tests/reserving_munich_terminal_draw.rs
    title: Table 4 chain ladder errors with fixed and resampled final factors
  - id: last-factor-r
    resource: ../validation/scripts/reserving_munich_terminal_draw.R
    title: Independent simulation using the original R ChainLadder data
  - id: controls
    resource: ../validation/tests/reserving_munich_chain_controls.rs
    title: Moments of the two Lloyd's chain ladder controls from the observed pairs
  - id: numeric
    resource: ../validation/tests/reserving_munich_fixed_sigmas.rs
    title: Numeric terminal sigmas in the public Munich fit, the Mack errors and the bootstrap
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
  - id: r
    resource: ../validation/scripts/reserving_munich_terminal_sigma_r.R
    title: R ChainLadder 0.2.21's Munich chain ladder under three conventions for the last sigma, reference/reserving_munich_terminal_sigma_r.csv
  - id: lloyds
    resource: ../validation/tests/reserving_munich_lloyds.rs
    title: The Lloyd's example against Tables 8 and 9, the lloyds rows of reference/reserving_munich_terminal_sigma_r.csv and the opt-in table_9_diagnostic
  - id: sigma
    resource: ../validation/scripts/reserving_munich_lloyds_terminal_sigma.py
    title: The paired study of the Lloyd's prediction errors under the log-linear and the 0.1 last sigma, with its checks of the 0.1 arm
  - id: rho
    resource: ../validation/scripts/reserving_munich_lloyds_terminal_rho.py
    title: The paired study of the Lloyd's prediction errors with the terminal step's rho* refit-filled or held at the fit's, with its checks against R, the data and the committed resampled rows
  - id: bounds
    resource: ../validation/scripts/reserving_munich_lloyds_bounds.py
    title: Conditional covariance bounds on Lloyd's data under four terminal conventions
  - id: bounds-test
    resource: ../validation/tests/reserving_munich_lloyds_bounds.rs
    title: Public bootstrap cell summaries and both total reserves against the bounds
  - id: enum
    resource: ../validation/scripts/reserving_munich_bootstrap_enumeration.py
    title: The exact enumeration of the bootstrap's normal-process moments on two small triangles, reference/reserving_munich_bootstrap_enumeration.csv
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
chainladder-python's default) gives a rounded paid total of 16193
against 16192 and incurred (ultimate less latest paid) 17092 against 17092,
each origin within 5 on paid (16 against 19 on 2002, 1322.6 against 1318 on
2008) and 1.1 on incurred[^tests]. R ChainLadder 0.2.21 with `est.sigmaP = est.sigmaI = 0.1` rounds to the
printed column at every origin and in both totals (paid 16191.75, incurred
17092.32), where log-linear gives 16193.08 and rounds seven paid origins
off it; R's log-linear and Mack arms equal prospicio's to round-off on this
data, with no fallback warning[^lloyds]. The printed precision of Table 8
leaves the authors' terminal sigmas undetermined.

**Quarg and Mack's point column is R's with a last sigma of 0.1.** On
`validation/data/mcl.csv` the paper's Table 3 MCL column, paid 6846 and
incurred 7163 in total, is R ChainLadder 0.2.21's
`MunichChainLadder(MCLpaid, MCLincurred, est.sigmaP = 0.1, est.sigmaI =
0.1)`, the example of its help page: 6846.320 and 7162.567. A number for
`est.sigma` replaces only the last link's sigma (a vector of length k the
last k); the rhos are still filled log-linearly. Mack's rule gives 6596.497
and 7194.513, and R's default, log-linear, falls back to Mack's rule on this
data with a warning (p-value above 5%); prospicio's log-linear, without the
fallback, gives 6918.531 and 7182.824[^r]. With both terminal sigmas set
to 0.1, the public fit agrees with R on the 16 reserve figures for this
example and the 22 for Lloyd's, counting the totals[^numeric]. The
one-ratio link stays outside the residual pool and the supplied pair
also sets its process variance in every bootstrap refit.

In the numpy port the last sigma's convention moves the bootstrap's total
prediction errors by about 1% (a scratch wrapper around the port) (paid 820.8, 823.1 and 811.5 for log-linear,
Mack's rule and 0.1, against the paper's 776), so it does not explain the
bootstrap gap. On the Lloyd's data a paired study of the same port[^sigma]
(400 runs of 10,000 sharing picks and normals; 0.1 at the fit, the refit and
the prediction, the pseudo history having no residual at the one-ratio last
link; the largest default-arm difference from the public bootstrap is
1.81 combined Monte Carlo standard errors on the same SD convention) moves the total paid prediction error from 2190.35 to 2225.12
(paired change +34.77, standard error 1.21) and the total incurred by -0.63
(0.17), against Table 9's 1911 and 1994: within this replication the 0.1
last sigma widens the total paid gap from 279 to 314. The total incurred
gap narrows by 0.63 and rounds to 287 in both arms. For origin 2002 the
paid error moves from 3.39 to 11.47 and incurred from 4.43 to 10.05.
Table 9 gives 10 for each. The terminal step's `rho*` is
filled log-linearly in each refit (paid mean 0.21, compared with 0.467
in the original paid fit), so the paid change holds under that
convention of the port. A second paired study[^rho] holds that slot,
`rho*` at age 108 (the deviation of `I/P` around `q^-1`, and of `P/I`
around `q`, used by the last step's lambda correction), at the fit's
two-cell estimates (paid 0.467111, incurred 0.460005, as R's
`rhoP.sigma` and `rhoI.sigma`) instead, with the log-linear sigma and
everything else shared: the total paid prediction error moves by -0.83
(0.05) to 2189.52, the total incurred by +1.57 (0.09) to 2282.86, and
the youngest origin by -1.44 paid and +0.17 incurred. The total gaps to
Table 9 stay at 278 to 279 paid and 287 to 289 incurred. That
convention does not explain the gap within this replication. The
authors' bootstrap conventions remain unknown. The revised manuscript
also reports 1911 and 1994 in Table 9[^revised]. The authors describe
the spreadsheets as available from them on request[^manuscript]. The
R comparison identifies a way to reproduce the rounded point values.
It does not identify the spreadsheet's simulation settings.

**The two changes together and the process contribution.** With the
final sigmas at 0.1 and the 108-month ratio dispersions held at the fit,
the estimated SDs of origin 2002 are 9.75 and 9.84. Both round to 10 as
in Table 9. The estimated lower and upper bounds for the total paid SD are
2192.75 and 2193.86. For incurred they are 2282.12 and 2283.36. These
remain far from the printed totals even though the oldest open origin
now agrees.

For a fixed refit each conditional mean is a linear transformation of the
paid and incurred pair. Propagating its covariance and bounding the
expected absolute cumulative amounts gives the intervals above without
drawing Normal process errors. The intervals concern integration over
process noise. Refitting still contributes sampling error. Over 40 paired
batches of 10,000 refits the lower endpoints have Monte Carlo SEs of 0.79
and 0.91. At the defaults the total intervals are 2190.47 to 2191.58 and
2281.20 to 2282.45, with lower endpoint SEs of 0.80 and 0.84.
Setting both last sigmas to 0.1 and continuing to refit the ratio
dispersions gives 2228.03 to 2229.18 paid and 2280.37 to 2281.62 incurred
(lower endpoint SEs 3.76 and 0.87). Matching the point reserves in Table 8
therefore leaves a substantial gap to the prediction errors in Table 9.

The first incurred innovation for origin 2010 alone contributes variance
equivalent to SDs of 1758.82 paid and 1829.39 incurred at the defaults.
It propagates into both columns through the later cross terms. This
localises much of the uncertainty but cannot identify how the authors
simulated that innovation. The [calculation](../../validation/scripts/reserving_munich_lloyds_bounds.py)
checks its conditional means against the original ratio recursion. The
[CI test](../../validation/tests/reserving_munich_lloyds_bounds.rs)
compares all 90 projected means and variances and the two reserve totals
under both the defaults and fixed last sigmas of 0.1, allowing for
uncertainty on both sides (#1275).

**Can the process correlation explain 2010?** Even with arbitrary
dependence between paid and incurred innovations at each step, the
Munich refits above give an estimated lower bound of 1861.10 on the
incurred population SD at the defaults. Changing the final sigmas or
ratio dispersions, or both, gives bounds from 1858.88 to 1861.57. Each
estimate has a Monte Carlo SE of 0.96 across 40 batches of 10,000
refits[^dependence]. Table 9 reports 1818. This finding concerns
process dependence only. It keeps the conditional marginal moments
and the resampling of whole quadruples fixed. A finite sample can
have a smaller SD, and the authors' Lloyd's draw count is unknown.

**Do fitted values explain the gap?** Working back from the latest
diagonal preserves each age total. Using these fitted amounts in the
scaling of the sampled residuals, the recovery of pseudo ratios, or
both increases the lower estimates of the total paid and incurred SDs
in the Lloyd's example. Using mean claims instead of simulated claims
for the next prediction leaves only the final process shocks. At the
default terminal settings, that gives 935.75 and 969.11, well below
Table 9's 1911 and 1994. These comparisons use the same 40 batches of
10,000 refits and the original weights for estimating the factors and
variances.[^history][^paper]

**The two chain ladder controls.** Using the same triangle twice removes
the Munich adjustment. With the final factor fixed, the first incurred
process shock of origin 2010 alone implies a lower bound of about 2089.49
on its population SD. Multiply the first process SD (1717.06) by the
product of later mean factors. The bound holds for any final sigma.
Table 9 reports 1963 for CL incurred. With the final sigma at 0.1,
the bounds on total SD, rounded to two decimals, are 2284.11 to 2286.88
for paid and 2519.32 to 2520.89 for incurred. These bounds
use all 44 donors, independent resampling by slot and a shared factor
for all origins at each age. They come from the data without simulation.
A test compares the public bootstrap with these moments for every
unfinished origin and both totals[^controls]. The paper gives neither
the detailed conventions for its CL columns nor the Lloyd's draw count.
A finite sample SD can fall outside the population bounds.

**Exact answers on small triangles.** Five links give 5^5 = 3125
equiprobable resamples, few enough to enumerate: with one future cell the
normal process's predictive distribution is a mixture of 3125 pairs of
normals, and with two steps its moments follow from the second step's mean
being linear in the first step's pair[^enum]. prospicio's simulation
matches both within Monte Carlo error. This settles the parameter step and
a two-step recursion, not the paper's tables.

**Bootstrap means and prediction errors.** The paper specifies 10,000 draws
for Example 1 (p. 131). It gives no draw count for Lloyd's, so its published
Monte Carlo uncertainty is unknown. A run of 400,000 simulations of the
numpy port[^port] gave Lloyd's total means of 16382 and 17294 against 16451
and 17218 (within 0.5%), the prediction errors of origins 2004 to 2009 within
about 6%, but the total prediction errors 2191 and 2283 against 1911 and 1994
and the youngest origin's 2052 against 1762; on Quarg and Mack's data the
totals 825 and 849 against 776 and 782. 100 independent 10,000-simulation
runs of prospicio put the Lloyd's gaps at about 15 between-run standard
deviations; the rerunnable diagnostic[^lloyds] (the public fit at its
defaults, with run numbers 1000 to 1099) gives a total paid
prediction error of 2188.25 (between-run SD 19.28, Monte Carlo error of the
mean 1.93) against 1911, youngest paid 2046.08 (16.10) against 1762 and
total incurred 2279.87 (20.09) against 1994, while origin 2009 is within 2
SDs and the chain ladder paid control on two copies of paid (979.68,
1926.49, 2282.66) is within about one SD of Table 9's CL paid (987, 1940,
2277). Table 9's printed CL incurred column is unconfirmed as labelled: its
2009 value, 973, is 73 SDs from the two-copies control's 625.14 and close
to the CL paid 987. Whether the paper's bootstrap used the 0.1 last sigma
is not established. A recursive oracle written separately to the same reading
(not kept in the repository) reproduces prospicio, and with both lambdas 0
gives the paper's chain ladder paid
column (1941 and 2290 against Table 9's 1940 and 2277), so the paid gap
arises with the Munich correction, whose resampled slope widens the spread
the correction narrows at fixed parameters; its chain ladder incurred
column misses even without the correction (2328 and 2512 against Table 9's
1963 and 2305). With both lambdas zero the total
standard errors on Quarg and Mack's data, about 987 and 989, match Table 4's
Mack columns, 991 and 980, but the origins do not (paid origin 2 at 3
against 15, origins 3 to 5 at 46, 62 and 66 against 53, 68 and 72), so the
totals do not validate the table by origin.

**The single observed final link in Table 4.** Hold the fitted Mack
terminal sigma fixed. Resampling the final factor once per simulation
from the adjusted pool gives paid SDs 14.79, 52.76, 69.49 and 71.57 for
origins 2 to 5. For incurred origin 2 the SD is 8.67. Both origin 2
SDs round to the paper's values. Standardising that last draw gives
exactly Mack's analytic error at origin 2. The raw draw gives total
population SDs between 998.07 and 998.45 paid and between 997.72 and
997.89 incurred, including covariance from the shared factor. The
printed sample SDs are 991 and 980. These are chain ladder controls.
Neither total identifies how the paper generated its Munich results.
The public bootstrap still fixes the last factor.[^last-factor][^last-factor-r]

Variants tried in the port (rho kept at the fit's,
rho over every cell, no bias factor, centred residuals, a Gamma process)
moved the paid total between 732 and 827 on Quarg and Mack's paid without
reproducing the table, so no single convention explains the gap.

**Constant ratios and flat links.** Where every link ratio of a link, or
every ratio of an age, is equal, its deviation is 0 and its residuals are
0/0, or a ratio over 0 where the factor rounds a unit in the last place off
the equal ratios; either is no residual (NaN). The pseudo value there is the
observation, and its re-estimated deviation is a measured 0 rather than
the round-off of re-averaging, so it is no point of the fill. A quadruple
missing a residual that another link needs cannot be drawn whole, so it is
no donor.
Paid equal to incurred is the limit where both ratios are constant: the
correction vanishes and the link residuals are still drawn whole[^tests].

**The residual process.** Drawing the raw bias-adjusted residuals as
innovations gives the pool's mean and variance, not 0 and 1: on unequal
exposures the pool means were -0.29 and -0.49 standard deviations, biasing
the first step's mean by 2 to 4%. Standardised to population mean 0 and
variance 1, each draw has the Munich mean and variance[^tests]. A pool is
needed only where a step's variance is positive: a column flat at every
link has sigma 0 at every step and no residual to standardise, and stays at
its forecast while the other column draws.

**The uncentred bootstrap's bias.** The paper does not centre the residuals.
The simulated mean then sits above the point estimate: on Quarg and Mack's
paid data 7225 against 6919 (+4.4%), on the Lloyd's data about +1.2% on both
columns. Turning off the resampling of the factors removes about 121 of the
306 and keeping rho at the fit's about 143 of it (the convexity of `sigma* /
rho*`); centring the pool gives 7165. The paper's own Quarg and Mack paid
mean, 6871, sits at its point estimate.

The percentage check on pp. 134-135 distinguishes an inconsistency in
the controls from the open question about the Munich errors.[^ratios]
Compare Table 10 with the Table 9 errors divided by the corresponding
Table 8 reserves, using the Bootstrap columns for Munich and the CL
columns for ordinary chain ladder. Allow half a unit in each reserve
and error and half a percentage point in each percentage. All 20 Munich
rows with a percentage and the ten incurred CL rows are compatible.
Three paid CL rows are outside the resulting intervals.

| Origin | Printed percentage | Range from printed reserve and error |
|---|---:|---:|
| 2002 | 69% | 9.68% to 17.24% |
| 2003 | 27% | 16.54% to 18.40% |
| 2009 | 23% | 24.17% to 24.20% |

The comparison assumes the same denominator for each column across the
two tables. Even under that assumption it gives no reason to adjust
the simulated Munich results to the control percentages.

[^ratios]: Run `python validation/scripts/reserving_munich_published_ratios.py`.
[^history]: `validation/scripts/reserving_munich_lloyds_history.py` (opt-in) and decision 39 in the reserving design.
[^dependence]: `validation/scripts/reserving_munich_lloyds_dependence.py` (opt-in) and decision 39 in the reserving design.
[^last-factor]: `validation/tests/reserving_munich_terminal_draw.rs`, including comparisons to the public bootstrap and analytic Mack fit.
[^last-factor-r]: `validation/scripts/reserving_munich_terminal_draw.R`, an optional independent simulation.
[^controls]: `validation/tests/reserving_munich_chain_controls.rs` and decision 39 in the reserving design.
[^paper]: Liu and Verrall (2010), Section 4.2 and Tables 3 to 9.
[^qm]: Quarg and Mack (2004), the Munich chain ladder.
[^port]: The numpy port and its reference file.
[^tests]: `validation/tests/reserving_munich_bootstrap.rs` and the module's unit tests.
[^design]: `reserving-v02.md` decision 39, items 2, 3, 5, 8 and 9.
[^r]: `validation/scripts/reserving_munich_terminal_sigma_r.R` and its reference file, checked by `validation/tests/reserving_munich_terminal_sigma.rs`.
[^lloyds]: `validation/tests/reserving_munich_lloyds.rs` (the `lloyds` rows of the R reference file, and the opt-in `table_9_diagnostic`: `cargo test --release -p prospicio-validation --test validation reserving_munich_lloyds::table_9_diagnostic -- --ignored --nocapture`).
[^sigma]: `validation/scripts/reserving_munich_lloyds_terminal_sigma.py`, the paired default against 0.1 study on the Lloyd's data, with its checks of the 0.1 arm against R and the committed `resampled` rows (`reserving-v02.md` decision 39 item 9).
[^rho]: `validation/scripts/reserving_munich_lloyds_terminal_rho.py`, the paired study of the terminal `rho*` (age 108) refit-filled against held at the fit's on the Lloyd's data (`reserving-v02.md` decision 39 item 9).
[^enum]: `validation/scripts/reserving_munich_bootstrap_enumeration.py` and its reference file, checked by `validation/tests/reserving_munich_bootstrap_exact.rs`.
