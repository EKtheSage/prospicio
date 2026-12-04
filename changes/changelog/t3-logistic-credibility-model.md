### Models

- Logistic credibility likelihoods and predictive intervals (Morris 2026):
  `LogisticCredibility` now takes a family, the gamma (the default,
  unchanged), the Tweedie with a given power for loss ratios with zero
  years, or the Poisson or negative binomial on a count panel, with
  exposure as an offset and unit weights; dispersion constant or linear in
  log exposure; and a fit gives each row's plug-in predictive distribution,
  quantiles and interval, held-out coverage overall and by exposure band,
  and profile-likelihood intervals for any free parameter, with open
  infinite ends where the likelihood does not bound it. The
  likelihood-ratio test refuses count fits on different counts or
  calendar offsets and a free dispersion slope that no exposure
  identifies. Rust
  `prospicio_glm::logistic_credibility`, Python
  `prospicio.credibility.LogisticCredibility`, R `logistic_credibility()`,
  `logistic_credibility_predictive()`, `logistic_credibility_quantiles()`,
  `logistic_credibility_coverage()` and `logistic_credibility_profile()`
  (#1235).

### Fixes

- Excel triangle imports use Calamine 0.39.0, which fixes denial-of-service issues in the XLS, XLSB and ODS readers. [RUSTSEC-2026-0628](https://rustsec.org/advisories/RUSTSEC-2026-0628.html)
- The Tweedie distribution with power near 2 (a Poisson mean above
  10 million expected claims, as at mean 1, dispersion 0.05 and power
  1.999999) gave a distribution and survival function of 0 and a quantile
  that never returned. Above a Poisson mean of 1,000 the mixture is now
  summed from its mode with saddle-point Poisson weights, above 1e6 by a
  quadrature over real claim counts (so the largest power below 2 works),
  and the quantile is a root search from a bounded bracket, in log scale
  for lower quantiles near 0 (the 2.5% quantile at mean 1, dispersion 20,
  power 1.99999 is 1.04e-31, not 2.9e-16); smaller means are unchanged.
  The density keeps its value at subnormal totals (y = 1e-310 at mean 1,
  dispersion 20, power 1.99999) and with severity shapes near 1e9 (power
  1 + 1e-9), where it had been NaN and +inf. Every mean, dispersion and
  power in range still constructs, with its moments, provided the derived
  gamma scale and shape are positive finite doubles; where the sums are
  not computed (an infinite Poisson mean, a Poisson mean beyond about
  1e30, or more than the chosen budget of ten million terms for nearly
  degenerate severities, a cost limit and not an impossibility), the
  distribution function, survival function and layer moments are now NaN
  and the quantile an error, with the reason from the new
  `Tweedie::unresolved()`. Before, they returned wrong values or did not
  return. The boundary values stay exact everywhere: the distribution and
  survival functions at +inf are 1 and 0, an empty layer (limit 0 or
  attachment +inf) is 0, and an unlimited layer from 0 or below returns
  the mean, second moment, variance and third moment analytically
  rather than by the sums (the variance as the variance, not as the
  difference of two rounded moments); a shifted
  distribution's unlimited third moment still pays only positive losses.
  Extreme means and dispersions retain representable compound parameters
  and moments. The 100th percentile is infinite even when the probability
  of zero rounds to one.
  The density is checked on its own at each point: near power 1 it is now
  NaN where the gamma shapes are so large that the double parameters do
  not determine it (mean 1, dispersion 1e-18, power 1 + 1e-13 returned a
  log density of -1621.8 against +19.80 from a 90-digit sum), where it
  had fallen back on Laplace's approximation; with it the logistic
  credibility Tweedie fit's log-likelihood and score are NaN, and a fit
  with no finite start is an error. The fit's Tweedie dispersion score no
  longer loses precision near power 1: it comes from the new
  `Tweedie::ln_pdf_with_dispersion_score`, formed about the series'
  central count with the rounding remainders of y / theta, alpha and
  theta, and matches 90-digit sums at the exact parameters to 1e-14
  (1e-8 at power 1 + 1e-7, dispersion 1e-9, where the posterior spans
  about ten counts; it
  had been 4 against 2.857 at mean 1, dispersion 0.7, power 1 + 2^-52,
  y = 3.5, and 4.25 against 4.50 at power 1 + 1e-7, dispersion 1e-9).
  Near power 1 the score is ill-conditioned in its inputs: y one unit in
  the last place lower or higher gives 0 or 5.71 there. The density and
  score take y / theta at the exact parameters, not from the stored gamma
  scale, which when subnormal is rounded far beyond double precision
  (mean and dispersion 2^-1022 or 1e-300 at power 1 + 2^-52 gave scores of
  -707 and 37,233,230.5 against 1.396 and 691.78). A gamma scale or Poisson
  mean near the subnormal range is now rounded once, to nearest with ties
  to even, deciding a value at or near a rounding midpoint by an exact
  integer comparison where every power has a small binary denominator
  (as p - 1 = 0.5 or 0.25), stepping past further midpoints where the
  computed value is more than one away (mean bits 0x49384f03e93ff9f5,
  dispersion 9 smallest subnormals, power 1.515625 now gives scale bits
  0x01bc999d82c41fe7, one unit higher than before); the same rounding
  applies to the variance and third moment, and a product far below the
  smallest subnormal is zero. A variance close to a power of two uses the
  spacing on each side. This also preserves the largest finite variance
  at the overflow threshold. A scale of exactly half the smallest subnormal
  is refused, one just above it is the smallest subnormal, and at
  dispersion 2^-1074, power 1.5, mean 225 the scale of 7.5 units rounds to
  8. Rust
  `prospicio_prob::Tweedie` (and `Tweedie::ln_pdf_with_claim_excess`,
  `Tweedie::ln_pdf_with_dispersion_score`, `Tweedie::unresolved`), Python
  `prospicio.distributions.Tweedie`, R `tweedie()` (#1235).
- The regularised incomplete gamma function summed its power series and
  continued fraction for at most 1e5 terms without checking convergence,
  so above shapes of about 1e8 it returned a truncated sum: at power 1.5
  and dispersion 1e-12 the Tweedie's distribution function at its mean
  was 0.386 against 0.5000000997, and its 95% interval held 88.7%. Above
  shape 1e4 it now uses Temme's uniform asymptotic expansion, and a series
  that does not converge gives NaN. Every gamma-based distribution function
  is affected at those shapes (gamma, inverse gamma, Weibull and
  exponential layers, Tweedie, chi-square p-values): Rust
  `prospicio_math::special::gamma_inc`, through every binding (#1235).
