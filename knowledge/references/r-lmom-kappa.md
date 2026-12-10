---
type: Reference Implementation
title: R lmom and lmomco, the four-parameter kappa distribution
description: "The R packages lmom 3.3 (quakap, cdfkap, lmrkap) and lmomco 2.5.8, the two implementations of Hosking's four-parameter kappa distribution that prospicio_prob::Kappa was compared with. On nine parameter sets, one for each sign of k and of h, they agree with forms written in logarithms to 2.4e-14 in the quantile and 1.2e-15 in the distribution function. Both lose digits in the quantile as a shape tends to zero (5e-5 to 2.5e-4 relative at h of 1e-10 in size, 2e-6 at k of 1e-10 in size), lmom returns Inf for the quantile at F = 2/3 with k = h = -1, where the value is 1, and Table 1 of Hosking's report RC 20525 misprints the quantile function. The reference file therefore holds values from the forms in logarithms, not from the packages."
resource: https://cran.r-project.org/package=lmom
tags: [prospicio-prob, kappa, hosking, lmom, lmomco, quantile, parity, r]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T23:50:00Z }
sources:
  - id: script
    resource: ../validation/scripts/kappa_reference.R
    title: the generator of the reference table, which prints both packages beside each value
  - id: table
    resource: ../validation/reference/kappa_reference.csv
    title: quantiles, distribution function, ends of the support and moments on nine parameter sets, and shapes of 1e-10 in size
  - id: tests
    resource: ../validation/tests/probability_kappa.rs
    title: the reference table and the mpmath table against prospicio_prob::Kappa
  - id: design
    resource: ../docs/design/distributions.md
    title: Design note, the kappa distribution and its numerical rules (#1338)
---

# Use

`lmom` 3.3 is under the Common Public License 1.0 and `lmomco` 2.5.8 under
the GPL: neither is translated, and neither is the source of a value in
`validation/reference/kappa_reference.csv`. The values come from the
forms that `validation/scripts/kappa_reference.R` writes out (the quantile
from `ln F` through `expm1` and `log`, the distribution function through
`log1p` and `exp`), and the script prints both packages beside each one as
a check. Both packages export `quakap` and `cdfkap` with different
argument conventions (`lmom` takes the parameter vector, `lmomco` an
object from `vec2par(para, type = "kap")`), so the script calls each with
its namespace.[^script]

Everything below was measured on 2026-12-09 with R 4.5.3, `lmom` 3.3 and
`lmomco` 2.5.8. No test that CI runs calls either package, so this concept
is not marked verified; the tests assert what `prospicio_prob::Kappa`
returns at the same points.[^tests]

# What was measured

* **Agreement on ordinary parameters.** On nine parameter sets, one for
  each sign of `k` and of `h` (shapes of 0, 0.2 to 1 in size), at six
  probabilities from 0.01 to 0.999 and three arguments each, both packages
  agree with the forms in logarithms to `2.4e-14` relative in the quantile
  and `1.2e-15` in the distribution function, and with each other to
  `5.3e-16` and `1.2e-16`. The L-moments of `lmom::lmrkap` are within
  `8.7e-14` of a quadrature of the quantile function and those of
  `lmomco::lmomkap` within `3.7e-14`.[^script]
* **Digits lost as a shape tends to zero.** The largest relative
  difference of the quantile from the forms in logarithms, over the same
  six probabilities, is the same for both packages: `5.1e-5` at
  `k = -0.2`, `h = 1e-10`; `2.5e-4` at `h = -1e-10`; `1.7e-7` at
  `h = 1e-8`; `4.3e-9` at `h = 1e-6`; and, at `h = 0.5`, `1.6e-6` at
  `k = 1e-10`, `2.1e-6` at `k = -1e-10` and `2.9e-10` at `k = 1e-6`. The
  quantity `(1 - F^h) / h` taken directly is a difference of two numbers
  that agree to `|h ln F|`, divided by `h`.
* **An infinite quantile at one point.** `lmom::quakap(2/3, c(0, 1, -1, -1))`
  returns `Inf`. The value is 1: with `k = h = -1`,
  `y = (1 - F^-1) / -1 = 1/2` and `x = (1 - y^-1) / -1 = 1`. At
  `2/3 - 1e-9` and `2/3 + 1e-9` it returns `0.999999991` and
  `1.000000009`. `lmomco` gives no value there:
  `vec2par(c(0, 1, -1, -1), type = "kap")` does not return a parameter
  object, and `quakap` then stops with "argument is of length zero". The
  cause in `lmom` was not looked for.
* **A misprint in the report.** Hosking's "Fortran routines for use with
  the method of L-moments", IBM Research Report RC 20525 (version 3.04,
  revised 25 July 2005), Table 1 on page 5, prints the kappa quantile as
  `x = xi + alpha [1 - {(1 - F)^h / h}^k] / k`. The paper (Hosking 1994,
  IBM Journal of Research and Development 38(3)) and the distribution
  function in the same table give `{(1 - F^h) / h}^k`.

# What prospicio does

`prospicio_prob::Kappa` takes a shape of exactly zero as the limit and
uses the forms in logarithms for every other value, with no threshold
below which a shape is called small. Against the reference table it
agrees to `1e-12` at shapes of `1e-10` in size, its quantile at `F = 2/3`
with `k = h = -1` is 1, and against mpmath its distribution function and
its quantile agree to `1e-13` beside the rounding of the argument at
shapes down to `1e-300` (and, near the lower end of a positive `h`,
beside that of `ln h + ln w`, which cancels there).[^tests] The design
note lists the four places where the forms in logarithms needed more
(a difference that cancels near a lower end, the logarithm of a quotient
near 1, a product that leaves the floats' range, and one below the
smallest normal number).[^design]

[^script]: `validation/scripts/kappa_reference.R`, whose printed table
    holds the differences.
[^tests]: `validation/tests/probability_kappa.rs`.
[^design]: `docs/design/distributions.md`, "What exists", the kappa
    distribution.
