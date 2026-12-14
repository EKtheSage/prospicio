---
type: Reference
title: Frozen SciPy severities and aggregate 2.1.0
description: Moment domains of SciPy continuous laws, the severity examples in aggregate and the compound generalized gamma comparison.
tags: [scipy, aggregate, severity, moments, parity]
status: stable
generated: { by: codex/local-session, at: 2026-12-14T08:29:00Z }
verified: { by: process:pytest, at: 2026-12-14T10:18:03Z }
sources:
  - id: scipy
    resource: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_continuous.html
    title: SciPy continuous random variables and frozen distributions
  - id: frechet
    resource: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.invweibull.html
    title: SciPy inverse Weibull density and moments
  - id: generalized
    resource: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gengamma.html
    title: SciPy generalized gamma density
  - id: circle
    resource: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.vonmises.html
    title: SciPy von Mises distributions on the circle and line
  - id: package
    resource: https://pypi.org/project/aggregate/2.1.0/
    title: aggregate 2.1.0, aggregate/agg/library.agg
  - id: actuar
    resource: https://cran.r-project.org/web/packages/actuar/vignettes/distributions.pdf
    title: actuar, Additional Continuous and Discrete Distributions
  - id: venter
    resource: https://www.casact.org/sites/default/files/database/proceed_proceed84_84026.pdf
    title: Gary Venter, Transformed Beta and Gamma Distributions and Aggregate Losses
  - id: loggamma
    resource: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.loggamma.html
    title: SciPy log-gamma density
  - id: actuar-loggamma
    resource: https://cran.r-project.org/web/packages/actuar/refman/actuar.html
    title: R actuar, Loggamma Distribution
  - id: maxima
    resource: https://www.casact.org/sites/default/files/database/astin_vol27no1_117.pdf
    title: Estimating the Tails of Loss Severity Distributions Using Extreme Value Theory
  - id: kappa
    resource: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kappa4.html
    title: SciPy four-parameter kappa law
  - id: kappa-native
    resource: ../crates/prospicio-prob/src/kappa.rs
    title: Hosking parameters and the mean and variance of a kappa
  - id: tukey
    resource: https://www.itl.nist.gov/div898/handbook/eda/section3/eda366f.htm
    title: NIST Tukey lambda quantile
  - id: nct
    resource: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nct.html
    title: SciPy noncentral t distribution
  - id: landau
    resource: https://www.boost.org/doc/libs/latest/libs/math/doc/html/math_toolkit/dist_ref/dists/landau_dist.html
    title: Boost Math Landau distribution
  - id: generator
    resource: ../validation/scripts/aggregate_scipy_severity.py
    title: Pinned aggregate reference generator
  - id: tests
    resource: ../python/tests/test_probability_scipy.py
    title: Python adapter tests
---

# Moments and tails

SciPy freezes a continuous law by fixing its shapes, location and scale.
The resulting `support()` can extend below zero. Its `sf` can still be
positive when `cdf` has rounded to one. An exponential of scale 2 at 80
has survival `exp(-40)` but `1 - cdf(80)` is zero.[^scipy][^tests]

With SciPy 1.18.1, `pareto(2.5).moment(3)` can give about -5 with an
integration warning. The standardized skewness from `stats(moments="mvsk")`
is NaN, consistent with a divergent third moment. The inverse Weibull
needs a separate existence check. The density of `invweibull(c)` falls
as `c x^(-c-1)`, so moment `j` exists only for `j < c`. SciPy's
`invweibull_gen._munp` evaluates `Gamma(1 - j/c)` on both sides of
that boundary. At `c = 2.5` the result for `j = 3` is about -5.821
and even `stats` reports a finite skewness. A bounded layer still has
finite moments on either side of the boundary.[^frechet][^tests]

For `gengamma(a, c)` with negative `c` the same calculation gives
`j < -a c`. For example, `gengamma(2, -0.75)` has a finite mean and
divergent variance, where SciPy 1.18.1 returns a negative variance.
The right tail can also have finite moments even when the left tail
diverges. A reflected Lévy loss supported on the negative half-line
pays nothing to a layer attached at zero.[^generalized][^tests]

A Landau has a heavy right tail and a rapidly decaying left tail.
Its mean is positive infinity but a right cap gives a finite limited
mean. At a cap of 1, integrating the standard density below 1 and
adding the probability above 1 gives 0.26304741842.[^landau][^tests]

For the t and noncentral t laws, moment `j` requires `j < df`. A Tukey
lambda with negative shape has quantiles of order `p^lambda` near zero
and a symmetric upper tail. Its moment condition is `j < -1/lambda`.
SciPy 1.18.1 reports zero mean even at shape -1.2, where the two parts
of the mean both diverge.[^nct][^tukey][^tests]

SciPy 1.18.1 leaves all statistics of `kappa4(h=-0.5, k=0.3, loc=2,
scale=3)` as NaN. Integrating its density gives mean 1.96030495049
and variance 19.36808327856. Hosking's parameter order for the same
law is `Kappa(2, 3, 0.3, -0.5)`.[^kappa][^kappa-native][^tests]

The circular `vonmises` adds one to its cdf for each full turn. Its
real-line counterpart `vonmises_line` has a cdf in [0, 1].[^circle]

# Examples for native families

* The transformed beta (GB2) covers the beta prime and both Burr forms
  in aggregate's `CurveBetaPrime`, `CurveBurrIII` and `CurveBurr12`.
  Paralogistic and inverse paralogistic are restrictions of the same
  family. Venter develops the transformed beta for aggregate
  losses.[^package][^actuar][^venter]
* `CurveFrechet` uses `invweibull 3` and `CurveGumbel` uses `gumbel_r`
  with location 20000 and scale 5000. These are the heavy-tailed and
  light-tailed maxima cases in extreme value modelling of large claims.
  The Gumbel still has support on the whole real line.[^package][^maxima]

For a gamma variate `G`, SciPy's `loggamma` gives the law of `log(G)`.
R actuar's `dlgamma` gives the density of `exp(G)`, supported above
one.[^loggamma][^actuar-loggamma]

# Compound reference

`CurveGenGamma` uses `gengamma 2 1.5`. The reference sets its scale to 2
and combines it with Poisson(2). The nearest-point grid has 1024 buckets
of width 0.125. The generator records aggregate's `density_df.p_total`
at 17 buckets from zero to 50. The test also compares all 1024 buckets
with the first 32 terms of the Poisson mixture of repeated convolutions
of the SciPy bucket masses. Both checks use absolute tolerance
`1e-14`.[^package][^generator][^tests]
