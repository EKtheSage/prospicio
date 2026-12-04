# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mpmath",
# ]
# [tool.uv]
# exclude-newer = "2026-11-30T00:00:00Z"
# ///
"""Independent reference values for the Tweedie distribution where the
mixture's terms are extreme (#1235), in five parts.

    uv run validation/scripts/tweedie_extremes.py

The density is the Poisson mixture
    f(y) = sum_n Pois(n; lambda) Gamma(y; n alpha, theta),
    lambda = mu^(2-p) / (phi (2-p)), alpha = (2-p)/(p-1), theta = phi (p-1) mu^(p-1),
computed here in 60-digit arithmetic, term by term in log space over every
count whose term is within 200 of the largest, from the parameters as
doubles (so lambda, alpha and theta are those of the doubles mu, phi and p,
not rounded). It also gives the posterior claim excess E[N | Y = y] - lambda,
from which a GLM score is formed.

1. Subnormal and tiny y at mean 1, dispersion 20, power 1.99999 (lambda =
   5000, severity shape 1e-5): the gamma density's Poisson mean y / theta
   underflows below the smallest double.
2. A severity shape near 1e9 (mean 1, dispersion 0.00090909091, power
   1 + 1e-9, lambda about 1100): neighbouring counts' terms differ by
   thousands in log, so a reference count rounded from the real peak can
   be far below the largest.
3. Power 1.5, mean 1, dispersions 2e-4 to 1e-12 (lambda = 1e4 to 2e12
   claims of shape 1, so gamma shapes on both sides of 1e4 and up to 2e12).
   With shape 1 each Gamma(n, theta) is an Erlang distribution,
   P(Gamma(n, theta) <= y) = P(M >= n) for M ~ Poisson(y / theta), so
   F(y) = P(M >= N) for independent N ~ Poisson(lambda): the distribution
   function of a difference of Poissons (a Skellam). It is computed by
   Fourier inversion on the lattice,
       F(y) = 1/2 + p0/2 + (1/2pi) int_0^pi Im phi(t) cot(t/2) dt,
   phi(t) = exp((m + lambda)(cos t - 1) + i (m - lambda) sin t), m = y / theta,
   p0 = e^-(m + lambda) I_0(2 sqrt(m lambda)), with no gamma function at
   all; at y = 1 (m = lambda) the integral vanishes and
   F(1) = (1 + e^(-2 lambda) I_0(2 lambda)) / 2 exactly. The quantiles are
   roots of that F, and the probability between the 2.5% and 97.5% points
   that c1631eec returned at dispersion 1e-12 is printed.
4. Powers within 1e-7 to 1e-13 of 1 (severity shapes 1e7 to 1e13): the
   log density and claim excess by the same sum as parts 1 and 2, in
   90-digit arithmetic. Where the gamma shapes n alpha near the peak reach
   1e30 (mean 1, dispersions 1e-17 and 1e-18, power 1 + 1e-13), a change of
   theta in its last bit moves y / theta by about a standard deviation, so
   prospicio gives NaN there; the values are printed for the record.
5. The dispersion score d ln f / d ln phi at fixed mean and power,
   sum_n w_n (lambda + y / theta - n (1 + alpha)) under the posterior
   weights w_n of the claim count, at powers from 1 + 2^-52 (alpha =
   4.5e15, one count carries the posterior and the score moves by 2.86 per
   unit in the last place of y) to 1.5, once from the parameters derived
   exactly from the doubles and once from lambda, alpha and theta rounded
   to doubles as prospicio holds them (its score is the derivative of the
   density as computed from those).

This script does not use prospicio. The unit tests of
crates/prospicio-prob/src/tweedie.rs carry the printed values.
"""

import math

import mpmath as mp

mp.mp.dps = 90


def parameters(mu, phi, p):
    mu, phi, p = mp.mpf(mu), mp.mpf(phi), mp.mpf(p)
    lam = mu ** (2 - p) / (phi * (2 - p))
    alpha = (2 - p) / (p - 1)
    theta = phi * (p - 1) * mu ** (p - 1)
    return lam, alpha, theta


def rounded_parameters(mu, phi, p):
    """lambda, alpha and theta rounded to doubles, as prospicio forms them."""
    lam = mu ** (2 - p) / (phi * (2 - p))
    alpha = (2 - p) / (p - 1)
    theta = phi * (p - 1) * mu ** (p - 1)
    return mp.mpf(lam), mp.mpf(alpha), mp.mpf(theta)


def log_density(y, mu, phi, p, params=None, with_score=False):
    lam, alpha, theta = params or parameters(mu, phi, p)
    y = mp.mpf(y)
    ln_y, ln_lam, ln_theta = mp.log(y), mp.log(lam), mp.log(theta)

    def term(n):
        a = n * alpha
        return (n * ln_lam - lam - mp.loggamma(n + 1)
                + (a - 1) * ln_y - y / theta - mp.loggamma(a) - a * ln_theta)

    # The terms are log-concave in n: find the largest by scanning outward.
    guess = max(1, int(min(lam, y / (alpha * theta)) if y / (alpha * theta) > 1 else 1))
    lo = 1
    hi = int(4 * max(lam, y / (alpha * theta)) + 50)
    while hi - lo > 2:
        m1 = lo + (hi - lo) // 3
        m2 = hi - (hi - lo) // 3
        if term(m1) < term(m2):
            lo = m1 + 1
        else:
            hi = m2
    best = max(range(lo, hi + 1), key=term)
    top = term(best)
    total, total_n, total_s = mp.mpf(0), mp.mpf(0), mp.mpf(0)
    for direction in (1, -1):
        n = best if direction == 1 else best - 1
        while n >= 1:
            t = term(n)
            if t < top - 200:
                break
            w = mp.exp(t - top)
            total += w
            total_n += w * n
            total_s += w * (lam + y / theta - n * (1 + alpha))
            n += direction
    if with_score:
        return top + mp.log(total), total_n / total - lam, total_s / total
    return top + mp.log(total), total_n / total - lam


def skellam_cdf(y, phi):
    """F(y) at power 1.5, mean 1, by Fourier inversion (part 3)."""
    lam = 1 / (mp.mpf(phi) / 2)
    m = mp.mpf(y) / (mp.mpf(phi) / 2)
    s = m + lam
    p0 = mp.besseli(0, 2 * mp.sqrt(m * lam)) * mp.exp(-s)
    w = 1 / mp.sqrt(s)

    def integrand(t):
        return mp.exp(s * (mp.cos(t) - 1)) * mp.sin((m - lam) * mp.sin(t)) * mp.cot(t / 2)

    points = [0] + [w * k for k in (0.5, 1, 2, 4, 8, 16, 32, 64)] + [mp.pi]
    return mp.mpf(1) / 2 + p0 / 2 + mp.quad(integrand, points) / (2 * mp.pi)


def bisect_root(f, lo, hi):
    """The root of an increasing f in [lo, hi], by bisection to 1e-20."""
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    while hi - lo > mp.mpf(10) ** -20:
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    import sys
    if sys.argv[1:] == ["5"]:
        return part5()
    print("1. mean 1, dispersion 20, power 1.99999")
    for y in (1e-300, 1e-310, 1e-320, 5e-324, 1e-5, 0.3):
        ln_f, excess = log_density(y, 1.0, 20.0, 1.99999)
        print(f"  y = {y!r}: ln f = {mp.nstr(ln_f, 20)}, excess = {mp.nstr(excess, 17)}")
    print("2. mean 1, dispersion 0.0009090909100000001, power 1.000000001")
    for y in (1.004, 1.005, 1.005009090909091, 1.006):
        ln_f, excess = log_density(y, 1.0, 0.0009090909100000001, 1.000000001)
        print(f"  y = {y!r}: ln f = {mp.nstr(ln_f, 20)}, excess = {mp.nstr(excess, 17)}")
    print("3. power 1.5, mean 1")
    for phi in (2e-4, 1e-6, 1e-10, 1e-12):
        sd = mp.sqrt(phi)
        at = [1.0 + k * float(sd) for k in (-3.0, -1.0, 0.0, 0.5, 3.0)]
        print(f"  dispersion {phi!r} (lambda = {2 / phi:.6g})")
        print("    F at 1 + (-3, -1, 0, 0.5, 3) sd: " + ", ".join(f"({y!r}, {mp.nstr(skellam_cdf(y, phi), 17)}, {mp.nstr(1 - skellam_cdf(y, phi), 17)})" for y in at))
        qs = [bisect_root(lambda y, q=q: skellam_cdf(y, phi) - q, 1 - 6 * sd, 1 + 6 * sd) for q in (0.025, 0.975)]
        print("    quantiles 0.025, 0.975: " + ", ".join(mp.nstr(q, 17) for q in qs))
    old = (0.9999986524165004, 1.000001976924511)
    lo, hi = (skellam_cdf(y, 1e-12) for y in old)
    print(f"  c1631eec's 95% interval at dispersion 1e-12, {old}: F = {mp.nstr(lo, 11)}, {mp.nstr(hi, 11)}, mass {mp.nstr(hi - lo, 11)}")
    print("4. powers near 1")
    for mu, phi, p, ys in (
        (1.0, 1e-9, 1.0000001, (0.9999, 1.0, 1.0002)),
        (1.0, 0.5, 1.0000000000001, (0.4, 1.0, 2.5)),
        (1.0, 1e-17, 1.0000000000001, (1.0,)),
        (1.0, 1e-18, 1.0000000000001, (1.0,)),
    ):
        for y in ys:
            ln_f, excess = log_density(y, mu, phi, p)
            print(f"  ({mu!r}, {phi!r}, {p!r}) y = {y!r}: ln f = {mp.nstr(ln_f, 20)}, excess = {mp.nstr(excess, 17)}")
    part5()


def part5():
    print("5. dispersion score: exact parameters, then rounded lambda, alpha, theta")
    p52 = 1 + 2.0 ** -52
    for mu, phi, p, ys in (
        (1.0, 0.7, p52, (3.5, 3.4999999999999996, 3.5000000000000004, 0.7, 2.8, 4.2, 7.0)),
        (1.0, 0.7, 1 + 2.0 ** -40, (3.5,)),
        (2.5, 0.3, 1.000000000001, (3.0, 1.2)),
        (1.0, 1e-9, 1.0000001, (0.9999, 1.0, 1.0002)),
        (1.0, 0.5, 1.0000000000001, (1.0, 2.5)),
        (1.0, 2.0, 1.5, (0.3, 1.0, 4.0)),
        # Subnormal theta (2^-1074 and about 2.2e-316), y / theta near 4.5e15.
        (2.0 ** -1022, 2.0 ** -1022, p52, (2.2250738585068516e-308, 2.225073858506851e-308,
                                            2.225073858506852e-308, 2.0 ** -1022, 1.1125369292536007e-308)),
        (1e-300, 1e-300, p52, (1e-300, math.nextafter(1e-300, 0), math.nextafter(1e-300, 1), 2e-300)),
        (1e-300, math.nextafter(1e-300, 1), p52, (1e-300,)),
    ):
        for y in ys:
            ln_f, _, exact = log_density(y, mu, phi, p, with_score=True)
            _, _, rounded = log_density(y, mu, phi, p, rounded_parameters(mu, phi, p), with_score=True)
            print(f"  ({mu!r}, {phi!r}, {p!r}) y = {y!r}: ln f = {mp.nstr(ln_f, 17)}, score = {mp.nstr(exact, 17)}, rounded = {mp.nstr(rounded, 17)}")


if __name__ == "__main__":
    main()
