# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mpmath==1.4.1",
# ]
# [tool.uv]
# exclude-newer = "2026-12-09T00:00:00Z"
# ///
"""Reference values for Hosking's four-parameter kappa distribution at the
ends of the range of parameters that `prospicio_prob::Kappa` covers, from
mpmath at 80 to 1580 digits (issue #1338).

Writes `validation/reference/kappa_mpmath.csv`. Run from the repository root:

    uv run validation/scripts/mpmath_kappa.py

The formulas are those of Hosking (1994), "The four-parameter kappa
distribution", IBM Journal of Research and Development 38(3): with
`z = (x - xi) / alpha`,

    F(x) = (1 - h (1 - k z)^(1/k))^(1/h),
    x(F) = xi + alpha (1 - ((1 - F^h) / h)^k) / k,
    f(x) = (1 - k z)^(1/k - 1) F^(1 - h) / alpha,

each read as its limit at `k = 0` and at `h = 0`, and, for the moments,
`m_r = E[(1 - k z)^r]`:

    h > 0:  m_r = h^-(1 + rk) G(1 + rk) G(1/h) / G(1 + rk + 1/h)
    h = 0:  m_r = G(1 + rk)
    h < 0:  m_r = (-h)^-(1 + rk) G(1 + rk) G(-rk - 1/h) / G(1 - 1/h)

(`G` the gamma function), which exist for `rk > -1` and, when `h < 0`, for
`rk < -1/h`. At `k = 0` the cumulants of `z` are those of `-ln y` with
`y = (1 - F^h) / h`: polygamma functions.

Each row carries its own tolerance, `abs_tol`, in the units of the value
(the harness accepts a row within `abs_tol` or within `rel_tol` of the
expected value, and an infinite expected value when it is returned). For the distribution
function, the survival function and the log density they allow for the
rounding of `z` (32 times the change at `z (1 +- 2^-52)`) and, far in a
tail, for that of the exponent (8 units in the last place of `ln F` or of
`ln S`), and for a quantile for the rounding of `ln F`; a row that this rounding moves by more than `1e-9` is
left out, as is one whose value is below the smallest normal number.

Near the lower end of a positive `h` the distribution function is
`(1 - e^l)^(1/h)` with `l = ln h + ln w` and `w = (1 - k z)^(1/k)`, and the
two logarithms cancel: their own rounding, `2^-51 (|ln h| + |ln w|)` at
most, moves `ln F` by that times `e^l / ((1 - e^l) h)`, whatever the
rounding of `z` does (under a large `k` it does little). Where `l` is above
`-ln 2` the rows carry that allowance too (`cancelling`), and the last rows
of the table (`NEAR_END`) are placed where it is the larger part: a shape
`k` of 50 or 12 under an `h` of 0.01 to 0.3, from a probability of `1e-300`.
Those rows are kept up to an allowance of `1e-2` of the value, so that the
table holds the stated bound where it is large (`2e-3` at most).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[1] / "reference" / "kappa_mpmath.csv"
ULP = mp.mpf(2) ** -52
TINY = mp.mpf("2.2250738585072014e-308")
HUGE = mp.mpf("1.7976931348623157e308")


def digits(k: float, h: float) -> int:
    """Working precision: the raw moments cancel as `k^4`, and a shape of
    `1e-300` puts gamma functions at `1e300`."""
    small = min((abs(v) for v in (k, h) if v != 0.0), default=1.0)
    lost = 0 if small >= 1.0 else int(-mp.log10(small)) + 1
    return 80 + 5 * lost


def ln_cdf_z(z, k, h):
    """ln F at the reduced variable `z`: -inf where F is 0. Through `log1p`
    and `expm1`, so that a survival probability of `1e-300` keeps its
    digits at any working precision."""
    if k == 0:
        w = mp.exp(-z)
    else:
        t = 1 - k * z
        if t <= 0:
            return mp.mpf(0) if k > 0 else -mp.inf
        w = mp.exp(mp.log(t) / k)
    if h == 0:
        return -w
    if 1 - h * w <= 0:
        return -mp.inf
    return mp.log1p(-h * w) / h


def ln_pdf_z(z, k, h):
    """ln f at the reduced variable `z` for scale 1, or None outside the
    open support."""
    ln_f = ln_cdf_z(z, k, h)
    if ln_f == -mp.inf:
        return None
    if k == 0:
        first = -z
    else:
        t = 1 - k * z
        if t <= 0:
            return None
        first = (1 / k - 1) * mp.log(t)
    return first + (1 - h) * ln_f


def z_of_ln_f(ln_f, k, h):
    """The reduced quantile at `F = exp(ln_f)`; `ln_f` is -inf for `F = 0`."""
    if ln_f == -mp.inf:
        if h > 0:
            y = 1 / h
        else:
            return -mp.inf if k >= 0 else 1 / k
    elif h == 0:
        y = -ln_f
    else:
        y = -mp.expm1(h * ln_f) / h
    if y == 0:
        return mp.inf if k <= 0 else 1 / k
    if k == 0:
        return -mp.log(y)
    return -mp.expm1(k * mp.log(y)) / k


def cancelling(z, k, h):
    """How far the rounding of `ln h` and of `ln w` moves `ln F` where their
    sum `l` is above `-ln 2` and `h` is positive; zero elsewhere."""
    if h <= 0:
        return mp.mpf(0)
    ln_w = -z if k == 0 else mp.log(1 - k * z) / k
    l = mp.log(h) + ln_w
    if l >= 0 or l <= -mp.log(2):
        return mp.mpf(0)
    return 2 * ULP * (abs(mp.log(h)) + abs(ln_w)) * mp.exp(l) / (-mp.expm1(l) * h)


def exists(r, k, h):
    s = r * k
    return s > -1 and (h >= 0 or s < -1 / h)


def ln_m(s, h):
    """ln E[y^s]."""
    if h == 0:
        return mp.loggamma(1 + s)
    if h > 0:
        return (
            -(1 + s) * mp.log(h)
            + mp.loggamma(1 + s)
            + mp.loggamma(1 / h)
            - mp.loggamma(1 + s + 1 / h)
        )
    return (
        -(1 + s) * mp.log(-h)
        + mp.loggamma(1 + s)
        + mp.loggamma(-s - 1 / h)
        - mp.loggamma(1 - 1 / h)
    )


def cumulants_k0(h):
    """The first four cumulants of `z = -ln y` at `k = 0`."""
    euler = mp.euler

    def psi(n, x):
        return mp.polygamma(n, x)

    if h > 0:
        k1 = euler + mp.log(h) + psi(0, 1 + 1 / h)
        kn = lambda n: (-1) ** n * (psi(n - 1, 1) - psi(n - 1, 1 + 1 / h))
    elif h == 0:
        k1 = euler
        kn = lambda n: (-1) ** n * psi(n - 1, 1)
    else:
        k1 = euler + mp.log(-h) + psi(0, -1 / h)
        kn = lambda n: (-1) ** n * psi(n - 1, 1) + psi(n - 1, -1 / h)
    return k1, kn(2), kn(3), kn(4)


def standard_moments(k, h):
    """(mean, sd, skewness, excess kurtosis) of `z`, each None where its
    moment does not exist."""
    out = [None, None, None, None]
    if k == 0:
        k1, k2, k3, k4 = cumulants_k0(h)
        return [k1, mp.sqrt(k2), k3 / k2 ** mp.mpf(1.5), k4 / k2**2]
    m = [mp.exp(ln_m(r * k, h)) if exists(r, k, h) else None for r in range(1, 5)]
    if m[0] is not None:
        out[0] = (1 - m[0]) / k
    if m[1] is not None:
        v = m[1] - m[0] ** 2
        out[1] = mp.sqrt(v) / abs(k)
        if m[2] is not None:
            c3 = m[2] - 3 * m[0] * m[1] + 2 * m[0] ** 3
            out[2] = -mp.sign(k) * c3 / v ** mp.mpf(1.5)
        if m[3] is not None:
            c4 = m[3] - 4 * m[0] * m[2] + 6 * m[0] ** 2 * m[1] - 3 * m[0] ** 4
            out[3] = c4 / v**2 - 3
    return out


def as_float(v) -> float:
    if v == mp.inf:
        return float("inf")
    if v == -mp.inf:
        return float("-inf")
    return float(v)


def text(v: float) -> str:
    return repr(float(v))


SHAPES = [-50.0, -0.2, -1e-4, -1e-12, -1e-300, 0.0, 1e-300, 1e-12, 1e-4, 0.3, 50.0]
PROBS = [1e-300, 1e-20, 1e-6, 0.01, 0.3, 0.5, 0.9, 0.999, 1 - 1e-12]
UPPER = [1e-300, 1e-20, 1e-6]
# Shapes on both sides of each switch of the moments: an argument `r k`
# that is short (a fifth of the distance to the nearest pole of the moment
# function, which is at -1, and at -1/h for a negative h), the step `1/h`
# that is short (h above 4), the tails that are light for the quadrature of
# the quantile function (`r k` from -0.9 to `-0.9/h`), `|k|` times the
# standard deviation of `ln y` at 1, and the orders at which a moment
# ceases to exist (`r k = -1`, and `r k = -1/h`, here for h = -4).
MOMENT_K = [
    -0.9999, -0.4999, -0.3333, -0.31, -0.29, -0.2499, -0.24, -0.23, -0.22, -0.15, -0.11, -0.09,
    -0.06, -0.04, -0.01, 0.01, 0.04, 0.045, 0.06, 0.06249375, 0.07, 0.083325, 0.09, 0.11,
    0.1249875, 0.15, 0.249975, 0.5, 0.7, 0.85, 1.5, 4.0, 5.0, 12.0,
]
MOMENT_H = [-50.0, -4.0, -1.0, -0.5, -0.05, 0.0, 0.05, 0.5, 1.0, 3.5, 4.5, 12.0, 50.0]
# Location and scale at the ends of the covered range, on four shapes.
PLACES = [(1e300, 1e300), (-1e300, 1e-300), (3.0, 1e-300), (-2.0, 1e300), (-1e300, 1.0)]
PLACED_SHAPES = [(-0.2, -1.0), (0.3, 0.5), (0.0, 0.0), (-1e-12, 50.0)]
# Near the lower end of a positive h under a large k, where the rounding of
# `ln h + ln w` is the larger part of the error of the distribution
# function (`cancelling`): the shapes, the probabilities, and one point
# found by a comparison on random parameters.
NEAR_END = [(50.0, 0.03347946804298164), (50.0, 0.0737), (50.0, 0.3), (12.0, 0.01)]
NEAR_END_PROBS = [1e-300, 1e-100, 1e-30, 1e-6]
NEAR_END_POINT = (50.0, 0.03347946804298164, -1.1537256584298796e72)


def rows_for(
    xi: float,
    alpha: float,
    k: float,
    h: float,
    moments_only: bool,
    probs=None,
    extra=(),
):
    mp.mp.dps = digits(k, h)
    mxi, ma, mk, mh = (mp.mpf(v) for v in (xi, alpha, k, h))
    head = [text(xi), text(alpha), text(k), text(h)]
    source = f"mpmath {mp.__version__}"
    out = []

    def emit(quantity, arg, expected, rel_tol, abs_tol):
        value = as_float(expected)
        if value != 0.0 and abs(value) < float(TINY):
            return
        if rel_tol > (1e-9 if probs is None else 1e-2):
            return
        allowed = 0.0 if abs(value) == float("inf") else float(abs_tol + rel_tol * abs(expected))
        out.append(head + [quantity, arg, text(value), f"{allowed:.3e}", "0", source])

    # Moments, in the units of x; not for the rows near a lower end, whose
    # shapes add nothing to those of the grids.
    mean, sd, skew, kurt = (None,) * 4 if probs is not None else standard_moments(mk, mh)
    if mean is not None:
        value = mxi + ma * mean
        emit("mean", "", value, 0.0, ma * 1e-12 * max(1, abs(mean)) + 4 * ULP * abs(value))
    if sd is not None:
        emit("sd", "", ma * sd, 1e-12, 0.0)
    if skew is not None:
        emit("skewness", "", skew, 0.0, 1e-10 * max(1, abs(skew)))
    if kurt is not None:
        emit("excess_kurtosis", "", kurt, 0.0, 1e-10 * max(1, abs(kurt)))
    if moments_only:
        return out

    # The ends of the support.
    lower = z_of_ln_f(-mp.inf, mk, mh)
    upper = z_of_ln_f(mp.mpf(0), mk, mh)
    for name, z in (("lower", lower), ("upper", upper)):
        if probs is not None:
            break
        value = mxi + ma * z if abs(z) != mp.inf else z
        emit(name, "", value, 1e-13, ma * 1e-13 * (abs(z) if abs(z) != mp.inf else 0))

    points = list(extra)
    sets = (("quantile", PROBS), ("quantile_upper", UPPER)) if probs is None else (("quantile", probs),)
    for quantity, levels in sets:
        for p in levels:
            mpp = mp.mpf(p)
            ln_f = mp.log(mpp) if quantity == "quantile" else mp.log1p(-mpp)
            z = z_of_ln_f(ln_f, mk, mh)
            if abs(z) == mp.inf:
                emit(quantity, text(p), z, 0.0, 0.0)
                continue
            moved = max(abs(z_of_ln_f(ln_f * (1 + s * ULP), mk, mh) - z) for s in (-1, 1))
            value = mxi + ma * z
            abs_tol = ma * (8 * moved + 1e-13 * abs(z)) + 4 * ULP * abs(value)
            if abs(value) > HUGE:
                emit(quantity, text(p), mp.sign(value) * mp.inf, 0.0, 0.0)
                continue
            emit(quantity, text(p), value, 0.0, abs_tol)
            points.append(float(value))

    for x in sorted(set(points)):
        z = (mp.mpf(x) - mxi) / ma
        ln_f = ln_cdf_z(z, mk, mh)
        moved_ln = [ln_cdf_z(z * (1 + sign * ULP), mk, mh) for sign in (-1, 1)]
        # At an end of the support the value is 0 or 1 on one side of a
        # rounded number and not on the other: no row there.
        if any((v == -mp.inf) != (ln_f == -mp.inf) or (v == 0) != (ln_f == 0) for v in moved_ln):
            continue
        f, s = mp.exp(ln_f), -mp.expm1(ln_f)
        # What the rounding of `ln h + ln w` moves `ln F` by.
        cancel = cancelling(z, mk, mh)
        # A value far in a tail is the exponential of a large number, whose
        # own rounding moves it by that many units in the last place.
        if f > 0:
            rel = max(abs(mp.expm1(v - ln_f)) for v in moved_ln)
            emit("cdf", text(x), f, 1e-13 + 32 * rel + 8 * ULP * abs(ln_f) + cancel, 0.0)
        else:
            emit("cdf", text(x), f, 0.0, 0.0)
        if s > 0:
            rel = max(abs(mp.expm1(v) / mp.expm1(ln_f) - 1) for v in moved_ln)
            rel += cancel * f / s
            emit("survival", text(x), s, 1e-13 + 32 * rel + 8 * ULP * abs(mp.log(s)), 0.0)
        else:
            emit("survival", text(x), s, 0.0, 0.0)
        d = ln_pdf_z(z, mk, mh)
        if d is not None and ln_f < 0:
            moved = [ln_pdf_z(z * (1 + sign * ULP), mk, mh) for sign in (-1, 1)]
            if all(v is not None for v in moved):
                shift = max(abs(v - d) for v in moved)
                value = d - mp.log(ma)
                if shift <= 1e-9:
                    slack = abs(1 - mh) * cancel
                    emit("ln_pdf", text(x), value, 0.0, 32 * shift + 1e-13 * max(1, abs(value)) + slack)
    return out


def main() -> int:
    rows = []
    for k in SHAPES:
        for h in SHAPES:
            rows += rows_for(0.0, 1.0, k, h, moments_only=False)
    for xi, alpha in PLACES:
        for k, h in PLACED_SHAPES:
            rows += rows_for(xi, alpha, k, h, moments_only=False)
    for k in MOMENT_K:
        for h in MOMENT_H:
            rows += rows_for(0.0, 1.0, k, h, moments_only=True)
    for k, h in NEAR_END:
        extra = [NEAR_END_POINT[2]] if (k, h) == NEAR_END_POINT[:2] else []
        rows += rows_for(0.0, 1.0, k, h, moments_only=False, probs=NEAR_END_PROBS, extra=extra)
    with OUT.open("w", newline="\n", encoding="utf-8") as handle:
        handle.write(f"# Generated by validation/scripts/mpmath_kappa.py with mpmath {mp.__version__},\n")
        handle.write("# at 80 to 1580 digits: Hosking's kappa distribution at the ends of the\n")
        handle.write("# covered range of parameters, each row with the tolerance its rounding allows.\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["xi", "alpha", "k", "h", "quantity", "arg", "expected", "abs_tol", "rel_tol", "source"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
