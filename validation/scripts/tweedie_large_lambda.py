# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "scipy",
# ]
# [tool.uv]
# exclude-newer = "2026-11-30T00:00:00Z"
# ///
"""Independent reference values for the Tweedie distribution as its power
nears 2 (#1235), in three parts.

    uv run validation/scripts/tweedie_large_lambda.py

1. The distribution function, survival function and quantiles of the
   compound Poisson-gamma with mean 1 and dispersion 1/20, at powers from
   1.5 to 1 - 1e-6 from 2 (Poisson mean lambda from 40 to 2e7), and at
   1 - 1e-8 from 2 (lambda = 2e9).
2. A tiny lower tail: mean 1, dispersion 20, power 1.99999 (lambda = 5000,
   gamma severity shape 1e-5), whose 2.5% quantile is about 1e-31, found
   by a root search in log y.
3. The limit as the power reaches 2: at 2 - 2^-52 (the largest double
   below 2), 2 - 2^-50, 2 - 2^-45 and 2 - 2^-40, mean 1, dispersion 1/20
   (lambda from 1.8e13 to 9e16), against the gamma distribution with shape
   lambda alpha and scale theta.

Parts 1 and 2 are Poisson mixtures of regularised incomplete gamma
functions, summed over the Poisson counts within 40 standard deviations of
the mode (plus 40 terms above it), with the Poisson log-weights in the
saddle-point form -n g(u) - log(2 pi n)/2 - stirlerr(n), u = (lambda - n)/n,
so that they keep their precision at large lambda, where
n log(lambda) - lambda - log(n!) loses about 1e-9 to cancellation at
lambda = 2e7. The omitted Poisson mass is below 1e-180, so it bounds the
truncation error; the gamma functions carry about 1e-15. Quantiles are Brent
roots of the distribution function (or of the survival function above
0.5); in part 2, of the log distribution function in log y. At powers 1.5
and 1.9 the windowed sums equal sums over every count up to 20 lambda + 400.

Part 3 cannot be summed count by count (lambda up to 9e16). Conditional on N
claims the total is Gamma(N alpha, theta); expanding the gamma distribution
function in its shape about lambda alpha, the term linear in N - lambda has
mean 0 and the quadratic term is of order alpha / 2 (alpha = (2 - p) /
(p - 1) is at most 1e-12 here), so Gamma(lambda alpha, theta) gives the
mixture's distribution function to within about alpha and its density to
within about alpha relative. Part 3 prints the gap between the two at
2 - 1e-6, where both are computable, as a check of that order.

This script does not use prospicio. The unit tests of
crates/prospicio-prob/src/tweedie.rs and the logistic credibility tests
carry the printed values; nothing is written under validation/reference/.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, special, stats

MU, PHI = 1.0, 0.05
POINTS = (0.05, 0.5, 1.0, 1.5, 5.0)
POWERS = (1.5, 1.9, 1.99, 1.999, 1.99999, 1.999999)


def log_poisson(n: np.ndarray, lam: float) -> np.ndarray:
    out = -lam + n * math.log(lam) - special.gammaln(n + 1)
    big = n >= 50
    nb = n[big]
    u = (lam - nb) / nb
    small = np.abs(u) < 0.1
    g = np.empty_like(u)
    series = np.zeros(small.sum())
    for k in range(2, 40):
        series += (-1) ** k * u[small] ** k / k
    g[small] = series
    g[~small] = u[~small] - np.log1p(u[~small])
    inv = 1 / nb
    stirlerr = inv * (1 / 12 - inv * inv * (1 / 360 - inv * inv * (1 / 1260 - inv * inv / 1680)))
    out[big] = -nb * g - 0.5 * np.log(2 * math.pi * nb) - stirlerr
    return out


def parameters(p: float, mu: float = MU, phi: float = PHI) -> tuple[float, float, float]:
    lam = mu ** (2 - p) / (phi * (2 - p))
    return lam, (2 - p) / (p - 1), phi * (p - 1) * mu ** (p - 1)


def window(lam: float, every: bool = False) -> np.ndarray:
    sd = math.sqrt(lam)
    lo, hi = (1, int(20 * lam + 400)) if every else (max(1, int(lam - 40 * sd)), int(lam + 40 * sd + 40))
    return np.arange(lo, hi + 1, dtype=float)


def cdf_sf(y: float, p: float, every: bool = False, mu: float = MU, phi: float = PHI) -> tuple[float, float]:
    lam, alpha, theta = parameters(p, mu, phi)
    n = window(lam, every)
    w = np.exp(log_poisson(n, lam))
    atom = math.exp(-lam)
    cdf = atom + math.fsum(w * special.gammainc(n * alpha, y / theta))
    sf = math.fsum(w * special.gammaincc(n * alpha, y / theta))
    return cdf, sf


def quantile(q: float, p: float) -> float:
    lam = parameters(p)[0]
    if q <= math.exp(-lam):
        return 0.0
    if q <= 0.5:
        f = lambda y: cdf_sf(y, p)[0] - q  # noqa: E731
    else:
        f = lambda y: (1 - q) - cdf_sf(y, p)[1]  # noqa: E731
    hi = MU + 10 * math.sqrt(PHI * MU**p)
    while f(hi) < 0:
        hi *= 2
    return optimize.brentq(f, 0.0, hi, xtol=1e-15, rtol=1e-14, maxiter=500)


def tiny_tail(p: float) -> None:
    """Part 2: mean 1, dispersion 20, power p."""
    mu, phi = 1.0, 20.0
    lam, alpha, theta = parameters(p, mu, phi)
    n = window(lam)
    w = np.exp(log_poisson(n, lam))
    atom = math.exp(-lam)

    def cdf(y: float) -> float:
        return atom + math.fsum(w * special.gammainc(n * alpha, y / theta))

    def sf(y: float) -> float:
        return math.fsum(w * special.gammaincc(n * alpha, y / theta))

    def q_low(q: float) -> float:
        g = lambda t: math.log(cdf(math.exp(t))) - math.log(q)  # noqa: E731
        lo, hi = -700.0, 0.0
        while g(hi) < 0:
            hi += 10.0
        return math.exp(optimize.brentq(g, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=500))

    def q_high(q: float) -> float:
        g = lambda y: (1 - q) - sf(y)  # noqa: E731
        hi = 1.0
        while g(hi) < 0:
            hi *= 2
        return optimize.brentq(g, 0.0, hi, xtol=1e-15, rtol=1e-14, maxiter=500)

    print(f"mu = {mu}, phi = {phi}, p = {p} (lambda = {lam:.6g}, alpha = {alpha:.6g}, theta = {theta:.6g})")
    print("  quantiles 0.025, 0.5, 0.975: " + ", ".join(f"{v:.10e}" for v in (q_low(0.025), q_low(0.5), q_high(0.975))))
    for y in (1e-31, 1e-10, 1.0, 50.0):
        print(f"  cdf({y:g}) = {cdf(y):.12e}, sf({y:g}) = {sf(y):.12e}")


def gamma_limit() -> None:
    """Part 3: the power at and next to the largest double below 2."""
    # The gap between the mixture and its gamma limit, where both are computable.
    p = 1.999999
    lam, alpha, theta = parameters(p)
    gap = max(abs(cdf_sf(y, p)[0] - stats.gamma.cdf(y, lam * alpha, scale=theta)) for y in (0.5, 1.0, 1.5))
    print(f"p = {p}: |mixture - Gamma(lambda alpha, theta)| = {gap:.2e} (alpha = {alpha:.1e})")
    for k in (52, 50, 45, 40):
        p = 2.0 - 2.0**-k
        lam, alpha, theta = parameters(p)
        g = stats.gamma(lam * alpha, scale=theta)
        print(f"p = 2 - 2^-{k} (lambda = {lam:.6g}, alpha = {alpha:.3e})")
        print("  cdf at 0.05, 0.5, 1, 1.5, 5: " + ", ".join(f"{g.cdf(y):.12e}" for y in POINTS))
        print("  sf at 0.05, 0.5, 1, 1.5, 5: " + ", ".join(f"{g.sf(y):.12e}" for y in POINTS))
        print("  ln pdf at 0.05, 0.5, 1, 1.5, 5: " + ", ".join(f"{g.logpdf(y):.12f}" for y in POINTS))
        print("  quantiles 0.025, 0.5, 0.975: " + ", ".join(f"{g.ppf(q):.12g}" for q in (0.025, 0.5, 0.975)))


def main() -> None:
    for p in (*POWERS, 1.99999999):
        lam = parameters(p)[0]
        values = [cdf_sf(y, p) for y in (0.5, 1.0, 1.5)]
        print(f"p = {p} (lambda = {lam:.6g})")
        print("  cdf at 0.5, 1, 1.5: " + ", ".join(f"{c:.10e}" for c, _ in values))
        print("  sf at 0.5, 1, 1.5:  " + ", ".join(f"{s:.10e}" for _, s in values))
        if p in POWERS:
            print("  quantiles 0.025, 0.5, 0.975: " + ", ".join(f"{quantile(q, p):.11g}" for q in (0.025, 0.5, 0.975)))
    for p in (1.5, 1.9):
        for y in (0.5, 1.0):
            a, b = cdf_sf(y, p)[0], cdf_sf(y, p, every=True)[0]
            print(f"p = {p}, y = {y}: windowed - every count = {a - b:.1e}")
    tiny_tail(1.99999)
    tiny_tail(1.9999)
    gamma_limit()


if __name__ == "__main__":
    main()
