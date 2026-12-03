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
nears 2 (#1235): the distribution function, survival function and quantiles
of the compound Poisson-gamma with mean 1 and dispersion 1/20, at powers
from 1.5 to 1 - 1e-6 from 2 (Poisson mean lambda from 40 to 2e7).

    uv run validation/scripts/tweedie_large_lambda.py

Each value is the Poisson mixture of regularised incomplete gamma functions,
summed over the Poisson counts within 40 standard deviations of the mode
(plus 40 terms above it), with the Poisson log-weights in the saddle-point
form -n g(u) - log(2 pi n)/2 - stirlerr(n), u = (lambda - n)/n, so that they
keep their precision at lambda = 2e7, where n log(lambda) - lambda - log(n!)
loses about 1e-9 to cancellation. The omitted Poisson mass is below 1e-180
at every power, so it bounds the truncation error; the gamma functions carry
about 1e-15. Quantiles are Brent roots of the distribution function (or of
the survival function above 0.5). At powers 1.5 and 1.9 the windowed sums
equal sums over every count up to 20 lambda + 400.

This script does not use prospicio. The unit tests of
crates/prospicio-prob/src/tweedie.rs and the logistic credibility tests
carry the printed values; nothing is written under validation/reference/.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, special

MU, PHI = 1.0, 0.05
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


def parameters(p: float) -> tuple[float, float, float]:
    lam = MU ** (2 - p) / (PHI * (2 - p))
    return lam, (2 - p) / (p - 1), PHI * (p - 1) * MU ** (p - 1)


def cdf_sf(y: float, p: float, every: bool = False) -> tuple[float, float]:
    lam, alpha, theta = parameters(p)
    sd = math.sqrt(lam)
    lo, hi = (1, int(20 * lam + 400)) if every else (max(1, int(lam - 40 * sd)), int(lam + 40 * sd + 40))
    n = np.arange(lo, hi + 1, dtype=float)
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


def main() -> None:
    for p in POWERS:
        lam = parameters(p)[0]
        values = [cdf_sf(y, p) for y in (0.5, 1.0, 1.5)]
        print(f"p = {p} (lambda = {lam:.6g})")
        print("  cdf at 0.5, 1, 1.5: " + ", ".join(f"{c:.10e}" for c, _ in values))
        print("  sf at 0.5, 1, 1.5:  " + ", ".join(f"{s:.10e}" for _, s in values))
        print("  quantiles 0.025, 0.5, 0.975: " + ", ".join(f"{quantile(q, p):.11g}" for q in (0.025, 0.5, 0.975)))
    for p in (1.5, 1.9):
        for y in (0.5, 1.0):
            a, b = cdf_sf(y, p)[0], cdf_sf(y, p, every=True)[0]
            print(f"p = {p}, y = {y}: windowed - every count = {a - b:.1e}")


if __name__ == "__main__":
    main()
