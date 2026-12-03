# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regenerate validation/reference/reserving_munich_bootstrap_enumeration.csv.

The exact predictive distribution of Liu and Verrall's (2010) bootstrap of
the Munich chain ladder (Section 4.2, normal process) on two small
triangles, by enumerating every resample instead of simulating. Written from
the paper and reserving-v02.md decision 39, independently of prospicio's
code and of the numpy port (reserving_munich_bootstrap_python.py). Run from
the repository root:

    uv run validation/scripts/reserving_munich_bootstrap_enumeration.py

The triangles (ages 1 to 3):

    one_cell  paid     [80, 100, 120], [75, 100, 180], [90, 100]
              incurred [100, 100, 130], [170, 200, 240], [165, 180]
    two_step  the same plus a fourth origin, paid [95], incurred [250]

Each has five links at factors with two or more link ratios (three from age
1, two from age 2), so five quadruples of residuals and 5^5 = 3125
equiprobable resamples. one_cell has a single future cell (the third
origin at age 3); two_step adds an origin with two future steps, whose
age-1 cell (latest diagonal, no link, no residual) enters q, q^-1 and rho
at age 1 as an observed cell.

Conventions (decision 39): volume-weighted factors, Mack's sigma (divisor
n - 1), q^-1 = sum I / sum P and q = sum P / sum I over every cell of an
age, rho_P^2 = sum P (I/P - q^-1)^2 / (m - 1) and rho_I likewise. Each link
gives the quadruple (paid link ratio, I/P at its start, incurred link
ratio, P/I at its start) of Pearson residuals, each times sqrt(n / (n - 1)),
uncentred. Every link draws one quadruple; the pseudo link ratios and
ratios at the drawn cells come from it, the latest diagonal keeps its
observed ratios, the weights are the observed cells; f*, sigma* over the
pseudo link ratios, q*^-1 and q* over every cell of the age, rho* over the
drawn cells (divisor one less), lambda* the regressions through the origin
of the drawn residuals. Projection: given the parameters, the next paid is
normal with mean P (f* + lambda* sigma* / rho* (I/P - q*^-1)) and variance
sigma*^2 |P|, incurred alike with P/I and q*, independently. No estimate
here needs a sigma or rho fill: every age has two or more cells.

Given one resample's parameters:
  - one step from (P, I) is two independent normals;
  - the second step's conditional mean is linear in the first step's pair,
    E[P2 | P1, I1] = (f* - c q*^-1) P1 + c I1 with c = lambda* sigma* /
    rho*, so its mean and variance follow from the first step's, with
    E[sigma*^2 |P1|] from E|N(m, v)|;
  - origins are independent given the parameters, which are shared across
    origins and between paid and incurred.
The moments over the resamples follow by the laws of total expectation,
variance and covariance; the probabilities average the normal CDFs.

Reserves (as MunichBootstrapFit's): paid ultimate less latest paid, and
incurred ultimate less latest **paid**, so a fully developed origin adds
its case reserve, a constant (10 and 60 here), to the incurred total.

Rows: one_cell's quantities are of the third origin (2003), the only one
with a future cell, with P(paid reserve <= 65) and P(incurred reserve <=
110); two_step's are of the totals over all four origins, with the
covariance of the paid and incurred totals.
"""

import csv
import itertools
import math
import sys

OUT = "validation/reference/reserving_munich_bootstrap_enumeration.csv"

PAID = [[80.0, 100.0, 120.0], [75.0, 100.0, 180.0], [90.0, 100.0]]
INCURRED = [[100.0, 100.0, 130.0], [170.0, 200.0, 240.0], [165.0, 180.0]]
FIXTURES = {
    "one_cell": (PAID, INCURRED),
    "two_step": (PAID + [[95.0]], INCURRED + [[250.0]]),
}


def cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def abs_mean(m, v):
    """E|N(m, v)|."""
    if v <= 0.0:
        return abs(m)
    s = math.sqrt(v)
    return s * math.sqrt(2.0 / math.pi) * math.exp(-m * m / (2.0 * v)) + m * (1.0 - 2.0 * cdf(-m / s))


def at(rows, o, k):
    return rows[o][k] if k < len(rows[o]) else None


def enumerate_fixture(paid, incurred):
    n_o, n_dev = len(paid), 3
    col = {"P": paid, "I": incurred}
    origins_at = {k: [o for o in range(n_o) if at(paid, o, k) is not None] for k in range(n_dev)}
    linked = {k: [o for o in origins_at[k] if at(paid, o, k + 1) is not None] for k in range(n_dev - 1)}

    # The fit.
    f, sigma = {}, {}
    for c in "PI":
        x = col[c]
        for k in range(n_dev - 1):
            os_ = linked[k]
            f[c, k] = sum(x[o][k + 1] for o in os_) / sum(x[o][k] for o in os_)
            ss = sum(x[o][k] * (x[o][k + 1] / x[o][k] - f[c, k]) ** 2 for o in os_)
            sigma[c, k] = math.sqrt(ss / (len(os_) - 1))
    q_inv, q, rho = {}, {}, {}
    for k in range(n_dev):
        os_ = origins_at[k]
        if len(os_) < 2:
            continue
        q_inv[k] = sum(incurred[o][k] for o in os_) / sum(paid[o][k] for o in os_)
        q[k] = sum(paid[o][k] for o in os_) / sum(incurred[o][k] for o in os_)
        m = len(os_)
        rho["P", k] = math.sqrt(sum(paid[o][k] * (incurred[o][k] / paid[o][k] - q_inv[k]) ** 2 for o in os_) / (m - 1))
        rho["I", k] = math.sqrt(sum(incurred[o][k] * (paid[o][k] / incurred[o][k] - q[k]) ** 2 for o in os_) / (m - 1))

    # The quadruples, link by link, within a link by origin.
    links = [(o, k) for k in range(n_dev - 1) for o in linked[k] if len(linked[k]) >= 2]
    quads = []
    for o, k in links:
        b = math.sqrt(len(linked[k]) / (len(linked[k]) - 1))
        p0, p1, i0, i1 = paid[o][k], paid[o][k + 1], incurred[o][k], incurred[o][k + 1]
        quads.append(
            (
                b * (p1 / p0 - f["P", k]) / sigma["P", k] * math.sqrt(p0),
                b * (i0 / p0 - q_inv[k]) / rho["P", k] * math.sqrt(p0),
                b * (i1 / i0 - f["I", k]) / sigma["I", k] * math.sqrt(i0),
                b * (p0 / i0 - q[k]) / rho["I", k] * math.sqrt(i0),
            )
        )

    # Per resample: the mean, variance and covariance of the reserves.
    future = [o for o in range(n_o) if len(paid[o]) < n_dev]
    case = sum(incurred[o][-1] - paid[o][-1] for o in range(n_o) if o not in future)
    moments = []
    for alloc in itertools.product(range(len(quads)), repeat=len(quads)):
        drawn = {link: quads[a] for link, a in zip(links, alloc)}
        par = {}
        for k in range(n_dev - 1):
            fp, fi, qi_s, q_s = {}, {}, {}, {}
            for o in origins_at[k]:
                if (o, k) in drawn:
                    rp, rqi, ri, rq = drawn[o, k]
                    fp[o] = f["P", k] + rp * sigma["P", k] / math.sqrt(paid[o][k])
                    fi[o] = f["I", k] + ri * sigma["I", k] / math.sqrt(incurred[o][k])
                    qi_s[o] = q_inv[k] + rqi * rho["P", k] / math.sqrt(paid[o][k])
                    q_s[o] = q[k] + rq * rho["I", k] / math.sqrt(incurred[o][k])
                else:
                    qi_s[o] = incurred[o][k] / paid[o][k]
                    q_s[o] = paid[o][k] / incurred[o][k]
            os_, every = list(fp), origins_at[k]
            fP = sum(paid[o][k] * fp[o] for o in os_) / sum(paid[o][k] for o in os_)
            fI = sum(incurred[o][k] * fi[o] for o in os_) / sum(incurred[o][k] for o in os_)
            sP = math.sqrt(sum(paid[o][k] * (fp[o] - fP) ** 2 for o in os_) / (len(os_) - 1))
            sI = math.sqrt(sum(incurred[o][k] * (fi[o] - fI) ** 2 for o in os_) / (len(os_) - 1))
            qiS = sum(paid[o][k] * qi_s[o] for o in every) / sum(paid[o][k] for o in every)
            qS = sum(incurred[o][k] * q_s[o] for o in every) / sum(incurred[o][k] for o in every)
            rP = math.sqrt(sum(paid[o][k] * (qi_s[o] - qiS) ** 2 for o in os_) / (len(os_) - 1))
            rI = math.sqrt(sum(incurred[o][k] * (q_s[o] - qS) ** 2 for o in os_) / (len(os_) - 1))
            par[k] = (fP, fI, sP, sI, qiS, qS, rP, rI)
        d = [drawn[link] for link in links]
        lam_p = sum(r[0] * r[1] for r in d) / sum(r[1] ** 2 for r in d)
        lam_i = sum(r[2] * r[3] for r in d) / sum(r[3] ** 2 for r in d)

        def slopes(k):
            _, _, sP, sI, _, _, rP, rI = par[k]
            cp = lam_p * sP / rP if rP > 0 else 0.0
            ci = lam_i * sI / rI if rI > 0 else 0.0
            return cp, ci

        mean_p, mean_i, var_p, var_i, cov = 0.0, case, 0.0, 0.0, 0.0
        for o in future:
            k0 = len(paid[o]) - 1
            # First step: two independent normals around the Munich means.
            fP, fI, sP, sI, qiS, qS, _, _ = par[k0]
            cp, ci = slopes(k0)
            p0, i0 = paid[o][k0], incurred[o][k0]
            mp = p0 * (fP + cp * (i0 / p0 - qiS))
            mi = i0 * (fI + ci * (p0 / i0 - qS))
            vp, vi, c = sP**2 * abs(p0), sI**2 * abs(i0), 0.0
            # At most one later step (three ages), from a normal pair, so
            # that E|P1| is the normal's.
            assert n_dev - 1 - k0 <= 2
            for k in range(k0 + 1, n_dev - 1):
                # A later step: its mean is linear in the current pair.
                fP, fI, sP, sI, qiS, qS, _, _ = par[k]
                cp, ci = slopes(k)
                ap, ai = fP - cp * qiS, fI - ci * qS
                mp, mi, vp, vi, c = (
                    ap * mp + cp * mi,
                    ai * mi + ci * mp,
                    ap**2 * vp + cp**2 * vi + 2 * ap * cp * c + sP**2 * abs_mean(mp, vp),
                    ai**2 * vi + ci**2 * vp + 2 * ai * ci * c + sI**2 * abs_mean(mi, vi),
                    ap * ci * vp + cp * ai * vi + (ap * ai + cp * ci) * c,
                )
            mean_p += mp - p0
            mean_i += mi - p0
            var_p += vp
            var_i += vi
            cov += c
        moments.append((mean_p, var_p, mean_i, var_i, cov))
    return moments, case


def summarise(moments):
    n = len(moments)
    mp = sum(m[0] for m in moments) / n
    mi = sum(m[2] for m in moments) / n
    return {
        "mean_paid": mp,
        "std_dev_paid": math.sqrt(sum(m[1] + m[0] ** 2 for m in moments) / n - mp**2),
        "mean_incurred": mi,
        "std_dev_incurred": math.sqrt(sum(m[3] + m[2] ** 2 for m in moments) / n - mi**2),
        "covariance": sum(m[4] + m[0] * m[2] for m in moments) / n - mp * mi,
    }


def probability(moments, paid_at, incurred_at):
    """P(paid reserve <= paid_at) and P(incurred reserve <= incurred_at) of a
    single future cell, averaged over the resamples."""

    def p(x, m, v):
        return cdf((x - m) / math.sqrt(v)) if v > 0 else float(m <= x)

    n = len(moments)
    return (
        sum(p(paid_at, m[0], m[1]) for m in moments) / n,
        sum(p(incurred_at, m[2], m[3]) for m in moments) / n,
    )


def main():
    rows = []
    for name, (paid, incurred) in FIXTURES.items():
        moments, case = enumerate_fixture(paid, incurred)
        out = summarise(moments)
        if name == "one_cell":
            # The only future cell's origin, without the developed origins'
            # case reserves.
            single = [(m[0], m[1], m[2] - case, m[3], m[4]) for m in moments]
            out = summarise(single)
            out["cdf_paid_65"], out["cdf_incurred_110"] = probability(single, 65.0, 110.0)
        print(name, len(moments), "resamples")
        for quantity, value in out.items():
            print(f"  {quantity} = {value!r}")
            rows.append([name, quantity, repr(value)])
    with open(OUT, "w", newline="\n") as f:
        f.write(
            "# Generated by validation/scripts/reserving_munich_bootstrap_enumeration.py with Python "
            f"{sys.version.split()[0]}.\n"
            "# The exact predictive moments of Liu and Verrall's (2010) Munich bootstrap with a normal\n"
            "# process on two small triangles, by enumerating all 3125 resamples.\n"
        )
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "quantity", "expected"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
