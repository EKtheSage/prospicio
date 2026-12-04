# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mpmath",
# ]
# [tool.uv]
# exclude-newer = "2026-11-30T00:00:00Z"
# ///
"""Independent reference values for the regularised incomplete gamma
function at large shapes (#1235).

    uv run validation/scripts/gamma_large_shape.py

prospicio_math::special::gamma_inc summed its power series for at most 1e5
terms without checking convergence, and near x = a the series needs about
9 sqrt(a) terms, so above shapes of about 1e8 it returned a truncated sum.
Above shape 1e4 it now uses Temme's uniform expansion. These values come
from mpmath alone, by the power series
    P(a, x) = x^a e^(-x) / Gamma(a + 1) * sum_n x^n / ((a + 1) ... (a + n))
summed in arbitrary precision until the terms stop mattering, with the
working precision raised so that Q = 1 - P keeps 25 digits however small
it is. Each line gives the shape, the standardised distance
z = (x - a) / sqrt(a), x, and the smaller of P and Q (P below the mean,
Q above), at 20 significant digits.

At shape 2e12 the series would need about 1e8 terms; there the check is
the exact identity of the Tweedie distribution at power 1.5 in
tweedie_large_lambda.py, part 4.
"""

import mpmath as mp

SHAPES = (2000.0, 9999.5, 10000.5, 1e5, 1e6, 1e7)
DISTANCES = (-37.0, -20.0, -8.0, -2.0, -0.3, 0.0, 0.3, 2.0, 8.0, 20.0, 37.0)


def lower_series(a, x):
    """P(a, x) by the power series, in the current mpmath precision."""
    term = mp.mpf(1)
    total = mp.mpf(1)
    n = 0
    eps = mp.mpf(10) ** (-mp.mp.dps - 5)
    while True:
        n += 1
        term *= x / (a + n)
        total += term
        if term < eps * total and x < a + n:
            break
    return mp.exp(a * mp.log(x) - x - mp.loggamma(a + 1)) * total


def main():
    for a in SHAPES:
        for z in DISTANCES:
            x = a + z * a**0.5  # the double the Rust test passes
            if x <= 0.0:
                continue
            mp.mp.dps = 30 + int(z * z / 2 / 2.3) + 5
            am, xm = mp.mpf(a), mp.mpf(x)
            p = lower_series(am, xm)
            small = p if x < a else 1 - p
            print(f"{a!r:>10} {z:>6} {x!r:>24} {mp.nstr(small, 20)}")


if __name__ == "__main__":
    main()
