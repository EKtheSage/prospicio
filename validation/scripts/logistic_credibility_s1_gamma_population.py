# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "scipy",
# ]
# [tool.uv]
# exclude-newer = "2026-12-01T00:00:00Z"
# ///
"""Regenerate validation/reference/logistic_credibility_s1_gamma_population.csv.

    uv run validation/scripts/logistic_credibility_s1_gamma_population.py

The population (expected) score of the GAMMA logistic-credibility fit on S1
of Morris (2026), Appendix F, as `validation/tests/models_logistic_credibility_fit.rs`
codes it for #1234 (`s1_panel`, `logistic_credibility_s1_appendix_f_under_the_gamma`):
the same S1 law as `logistic_credibility_s1_population.py` (#1235, whose
helpers this script imports and does not change), but

* the estimation rows are the training years (1 to 7) with a POSITIVE count
  (`is_train = n > 0 && t < 8`); zero-count years stay in the panel as
  history, so `C` and `E~` still count them;
* the likelihood is the gamma on the rate `y = N / E` with one common shape
  `alpha` (`Dispersion::Constant`, the default), case weights
  `w = E^omega / mean(E^omega)` over the estimation rows at the default
  `omega = 1`;
* fixed complement `mu0`, no decay (`lambda = 1`), arithmetic blend,
  `Z = logistic(a + b ln E~)` (the fit's standardised `ln E~` is a
  reparameterisation), `Z = 0` on a row without history.

The gamma log-density's derivative in the mean `r` is
`alpha (y - r) / r^2`, so the shape factors out of the `(a, b)` score: the
root in `(a, b)` does not depend on `alpha`, and the weight normalisation is
one positive constant. With `w = E` the row score is

    1{N > 0} (N - E r) (C / E~ - mu0) z (1 - z) / r^2 * (1, ln E~),

and its expectation given `(theta, B)` (account log-mean exposure `B`,
current `E = exp(B + 0.15 eps)`) is

    E[N - E r 1{N > 0}] = e^(B + 0.15^2/2) (mu0 theta - r) + r e^B q(B + ln mu0 + u),
    q(t) = E_eps[e^(0.15 eps) exp(-e^(t + 0.15 eps))],   theta = e^u.

The first term is the all-count term (#1289's structure, weighted by
`1 / r^2` instead of `1 / r`); the second is the selection: it ties the
current exposure to the risk, so `B` must be integrated jointly with `theta`
and cannot be replaced by `E[E | B]`. Given `(C, E~)`, `theta` is independent
of `B`, so per `ln E~` cell

    T = sum_C p(C | E~) [A (m - r) + r Dbar(C)] d / r^2,   d = C / E~ - mu0,
    A = (design weight of #1289, E[E | B] included) * dx,
    Dbar(C) = dx * E[ D_x(ln mu0 + u) | C, E~ ],
    D_x(v) = sum over the design's (B, h) nodes at ln E~ = x of
             share_h phi(B) w_node e^B q(B + v),

and the expected objective in `(a, b)` (per unit `alpha`) is
`L = sum_cells sum_C p [-(A - Dbar) ln r - A m / r]`, whose gradient is the
score above. `q` is a cubic spline on a fine grid of a 60-node
Gauss-Hermite rule; `D_x` is a cubic spline in `v`. Each grid gets its own
refinement check.

Controls, all asserted here:

* gamma latent risk without selection (every row's score, the quasi-gamma
  estimating equation): rolling B-S is the posterior mean, so the root is
  `(-ln K, 1)` (the same control as #1289's, under the gamma weighting);
* the local posterior rule reproduces #1289's `posterior` (log-pmf and mean);
* convergence: the root moves by less than 1e-8 when the quadrature nodes,
  the `ln E~` step, the design nodes, the `v` and `q` grids or the range
  change;
* no other maximum: the expected objective, scanned on a 0.25-step grid over the whole box
  the fit's default bounds (`a_Z` in [-6, 3], `b_Z` in [-3, 5] on the
  standardised scale) imply, peaks at the Newton root, and an ascent from
  the centre of each of the box's quadrants, polished by Newton, reaches
  the same root (plain Newton from the corners, where `Z` is saturated and
  the objective flat, diverges);
* Monte Carlo: an independent simulation of 40 million accounts (numpy
  `default_rng`), scored from the gamma density's derivative on the rows
  with `N > 0`, gives the expected score at the target and at the root within
  three standard errors of the quadrature. The same simulation gives the
  standardisation of `ln E~` over the estimation rows (to map the root to the
  fit's `(a_Z, b_Z)` and check the bounds) and the pseudo-true shape at the
  root (`ln alpha - digamma(alpha) = E_w[y / r - ln(y / r)] - 1`).

The account-clustered sandwich per account `H^-1 J H^-1` (`H` from the
quadrature, `J` from the Monte Carlo) gives the per-account standard
deviations of `(a, b)`.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import digamma, expit, gammaln, roots_hermite
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
from logistic_credibility_s1_population import (  # noqa: E402  (#1289, unchanged)
    H_SHARE,
    LNK,
    MU0,
    SIG,
    V,
    design_density,
    posterior,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "reference" / "logistic_credibility_s1_gamma_population.csv"
NOISE = 0.15
LNMU0 = float(np.log(MU0))
# The fit's default bounds on the standardised scale (`fit.rs`, companion code).
AZ_BOUNDS, BZ_BOUNDS, LOG_SHAPE_BOUNDS = (-6.0, 3.0), (-3.0, 5.0), (-2.0, 5.0)


def q_spline(nq=60, step=0.002, lo=-40.0, hi=8.0):
    """`q(t) = E[e^(0.15 eps) exp(-e^(t + 0.15 eps))]` as a cubic spline."""
    x, w = roots_hermite(nq)
    e, w = np.sqrt(2) * x, w / np.sqrt(np.pi)
    t = np.arange(lo, hi + step / 2, step)
    vals = np.exp(NOISE * e)[None, :] * np.exp(-np.exp(t[:, None] + NOISE * e[None, :]))
    return CubicSpline(t, vals @ w), lo, hi


def posterior_nodes(C, lam, prior, nq):
    """#1289's adaptive Gauss-Hermite rule in `u = ln theta`, returning the
    nodes and normalised weights (the same algorithm as `posterior`)."""
    C = C.astype(float)
    if prior == "lognormal":
        m, s2 = -0.5 * SIG**2, SIG**2

        def logprior(u):
            return -0.5 * (u - m) ** 2 / s2 - 0.5 * np.log(2 * np.pi * s2)

        def d1(u):
            return -(u - m) / s2

        def d2(u):
            return -1.0 / s2 + 0 * u
    else:
        al = 1.0 / V

        def logprior(u):
            return al * np.log(al) - gammaln(al) + al * u - al * np.exp(u)

        def d1(u):
            return al - al * np.exp(u)

        def d2(u):
            return -al * np.exp(u)

    u = np.clip(np.log((C + 0.5) / lam), -5, 5)
    for _ in range(100):
        g = C - lam * np.exp(u) + d1(u)
        h = -lam * np.exp(u) + d2(u)
        step = np.clip(g / h, -2, 2)
        u = u - step
        if np.max(np.abs(step)) < 1e-13:
            break
    sd = 1.0 / np.sqrt(lam * np.exp(u) - d2(u))
    x, w = roots_hermite(nq)
    uu = u[:, None] + np.sqrt(2) * sd[:, None] * x[None, :]
    lw = (
        C[:, None] * uu
        - lam * np.exp(uu)
        + logprior(uu)
        + x[None, :] ** 2
        + np.log(w)[None, :]
        + np.log(np.sqrt(2) * sd)[:, None]
    )
    mx = lw.max(axis=1, keepdims=True)
    ww = np.exp(lw - mx)
    tot = ww.sum(axis=1)
    logp = mx[:, 0] + np.log(tot) + C * np.log(lam) - gammaln(C + 1)
    return logp, uu, ww / tot[:, None]


def design_nodes(nh):
    """The `(ln S_h, weight)` nodes of #1289's tensor rule, by history length."""
    xh, wh = roots_hermite(nh)
    e, wh = np.sqrt(2) * xh, wh / np.sqrt(np.pi)
    out = []
    for h, share in H_SHARE.items():
        grids = np.meshgrid(*([e] * h), indexing="ij")
        wgrids = np.meshgrid(*([wh] * h), indexing="ij")
        ws = np.prod(wgrids, axis=0).ravel()
        ls = np.log(sum(np.exp(NOISE * g) for g in grids)).ravel()
        keep = ws > 1e-300
        out.append((ls[keep], share * ws[keep]))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


class Cell:
    """The `(a, b)`-free quantities at one `ln E~`, with and without selection."""

    def __init__(self, x, dx, A, prior, nq, nodes, qs, dv):
        et = np.exp(x)
        lam = MU0 * et
        hi = poisson.isf(1e-16, lam * np.exp(-0.5 * SIG**2 + 9 * SIG)) + 5
        lo = max(0, poisson.ppf(1e-16, lam * np.exp(-0.5 * SIG**2 - 9 * SIG)) - 5)
        C = np.arange(int(lo), int(hi) + 1)
        logp, uu, pw = posterior_nodes(C, lam, prior, nq)
        self.p = np.exp(logp)
        self.m = MU0 * (pw * np.exp(uu)).sum(axis=1)
        self.d = C / et - MU0
        self.x = x
        self.A = A
        # D_x(v) on a v grid covering the posterior nodes, then E[D | C].
        q, qlo, qhi = qs
        ls, wn = nodes
        B = x - ls
        wB = wn * np.exp(-0.5 * ((B - 1.5) / 0.9) ** 2) / (0.9 * np.sqrt(2 * np.pi)) * np.exp(B)
        # Nodes below 1e-17 of the largest add less than about 1e-13 in all.
        keep = wB > 1e-17 * wB.max()
        B, wB = B[keep], wB[keep]
        v_need = LNMU0 + uu
        vlo, vhi = float(v_need.min()) - 2 * dv, float(v_need.max()) + 2 * dv
        vg = np.arange(vlo, vhi + dv, dv)
        t = B[None, :] + vg[:, None]
        if t.min() < qlo:
            raise ValueError(f"q grid too short: {t.min()}")
        qt = np.where(t > qhi, 0.0, q(np.clip(t, qlo, qhi)))
        Dv = qt @ wB
        self.Dbar = dx * (pw * CubicSpline(vg, Dv)(v_need)).sum(axis=1)
        self.ctx = (C, logp)

    def terms(self, z, selection):
        r = MU0 + z * self.d
        Db = self.Dbar if selection else 0.0
        f = (self.A * (self.m - r) + r * Db) / r**2
        fp = -self.A / r**2 - 2 * self.A * (self.m - r) / r**3 - Db / r**2
        T = np.sum(self.p * f * self.d)
        dT = np.sum(self.p * fp * self.d * self.d)
        L = np.sum(self.p * (-(self.A - Db) * np.log(r) - self.A * self.m / r))
        return T, dT, L


class Population:
    def __init__(self, prior, nq=30, dx=0.05, nh=10, lo=-6.0, hi=10.5, dv=0.01, qstep=0.002):
        self.x = np.arange(lo, hi + dx / 2, dx)
        dxs = np.gradient(self.x)
        A = design_density(self.x, nh) * dxs
        nodes = design_nodes(nh)
        qs = q_spline(step=qstep)
        self.cells = [
            Cell(x, d, a, prior, nq, nodes, qs, dv) for x, d, a in zip(self.x, dxs, A)
        ]

    def score(self, a, b, selection=True):
        S, H, L = np.zeros(2), np.zeros((2, 2)), 0.0
        for c in self.cells:
            z = expit(a + b * c.x)
            z1 = z * (1 - z)
            T, dT, l = c.terms(z, selection)
            g = np.array([1.0, c.x])
            S += T * z1 * g
            H += (dT * z1 * z1 + T * z1 * (1 - 2 * z)) * np.outer(g, g)
            L += l
        return S, H, L

    def ascend(self, a, b, selection=True, iters=400):
        """Maximise the expected objective from `(a, b)`: a Newton step when
        the Hessian is negative definite, else the gradient, halved until the
        objective rises."""
        S, H, L = self.score(a, b, selection)
        for _ in range(iters):
            if np.all(np.linalg.eigvalsh(H) < 0):
                step = -np.linalg.solve(H, S)
            else:
                step = S / max(np.linalg.norm(S), 1e-300)
            step = step / max(1.0, np.max(np.abs(step)))
            for _ in range(60):
                S2, H2, L2 = self.score(a + step[0], b + step[1], selection)
                if L2 >= L:
                    break
                step = step / 2
            a, b, S, H, L = a + step[0], b + step[1], S2, H2, L2
            if np.max(np.abs(step)) < 1e-13:
                break
        return a, b

    def root(self, a=-LNK, b=1.0, selection=True):
        for _ in range(80):
            S, H, _ = self.score(a, b, selection)
            step = np.linalg.solve(H, S)
            lim = np.max(np.abs(step))
            if lim > 1.0:
                step = step / lim
            a, b = a - step[0], b - step[1]
            if np.max(np.abs(step)) < 1e-13:
                break
        return a, b, self.score(a, b, selection)


def monte_carlo(points, n_accounts, chunk, seed):
    """Independent simulation of S1: per-account gamma score at each point
    from the density's derivative on the `N > 0` training rows, its
    covariance, the standardisation of `ln E~` over the estimation rows with
    history, and the shape moment at each point."""
    rng = np.random.default_rng(seed)
    sums = {k: np.zeros(2) for k in points}
    cross = {k: np.zeros((2, 2)) for k in points}
    shape = {k: np.zeros(2) for k in points}  # sum w (y/r - ln(y/r)), sum w
    lx = np.zeros(3)  # count, sum, sum of squares of ln E~ on estimation rows with history
    n_rows = np.zeros(3)  # training rows, estimation rows, estimation rows with history
    for _ in range(n_accounts // chunk):
        n = chunk
        B = 1.5 + 0.9 * rng.standard_normal(n)
        th = np.exp(-0.5 * SIG**2 + SIG * rng.standard_normal(n))
        entry = rng.integers(3, 8, n)
        out = {k: np.zeros((n, 2)) for k in points}
        ecum, ccum = np.zeros(n), np.zeros(n)
        for t in range(3, 8):
            active = entry <= t
            E = np.exp(B + NOISE * rng.standard_normal(n))
            N = rng.poisson(MU0 * E * th).astype(float)
            est = active & (N > 0)
            hist = est & (ecum > 0)
            x = np.log(np.where(hist, ecum, 1.0))
            f = np.where(hist, ccum / np.where(hist, ecum, 1.0), MU0)
            y = np.where(est, N / E, 1.0)
            n_rows += [active.sum(), est.sum(), hist.sum()]
            lx += [hist.sum(), x[hist].sum(), (x[hist] ** 2).sum()]
            for k, (a, b) in points.items():
                z = np.where(hist, expit(a + b * x), 0.0)
                r = MU0 + z * (f - MU0)
                # d/dr of the gamma log-density over alpha, times dr/da.
                s = np.where(hist, E * (y / r**2 - 1.0 / r) * (f - MU0) * z * (1 - z), 0.0)
                out[k][:, 0] += s
                out[k][:, 1] += s * x
                yr = y[est] / r[est]
                shape[k] += [np.sum(E[est] * (yr - np.log(yr))), np.sum(E[est])]
            ecum += np.where(active, E, 0.0)
            ccum += np.where(active, N, 0.0)
        for k in points:
            sums[k] += out[k].sum(axis=0)
            cross[k] += out[k].T @ out[k]
    res = {}
    for k in points:
        m = sums[k] / n_accounts
        J = cross[k] / n_accounts - np.outer(m, m)
        res[k] = (m, J, np.sqrt(np.diag(J) / n_accounts), shape[k][0] / shape[k][1] - 1.0)
    mean = lx[1] / lx[0]
    sd = np.sqrt((lx[2] - lx[0] * mean**2) / (lx[0] - 1))
    return res, mean, sd, n_rows / n_accounts


def shape_from_moment(c):
    """The pseudo-true gamma shape: `ln alpha - digamma(alpha) = c`."""
    return brentq(lambda la: la - digamma(np.exp(la)) - c, -20.0, 30.0, xtol=1e-14)


def main():
    rows = []
    src = f"quadrature and Monte Carlo (numpy {np.__version__}, scipy {scipy.__version__})"

    def add(case, quantity, arg, value, abs_tol=1e-9, rel_tol=0.0):
        rows.append([case, quantity, arg, repr(float(value)), abs_tol, rel_tol, src])

    add("s1", "ln_k", "", LNK, 1e-12, 1e-12)

    # The local posterior rule is #1289's.
    for prior in ("lognormal", "gamma"):
        for lam in (0.05, 3.0, 400.0):
            C = np.arange(0, int(lam * 4) + 30)
            lp0, m0 = posterior(C, lam, prior, 30)
            lp1, uu, pw = posterior_nodes(C, lam, prior, 30)
            assert np.max(np.abs(lp1 - lp0)) < 1e-12
            assert np.max(np.abs((pw * np.exp(uu)).sum(axis=1) - m0)) < 1e-13

    # Gamma latent risk without selection: the root is rolling B-S exactly.
    gam = Population("gamma")
    s_g, _, _ = gam.score(-LNK, 1.0, selection=False)
    ga, gb, _ = gam.root(selection=False)
    print("gamma control, no selection:", s_g, ga + LNK, gb - 1)
    assert np.max(np.abs(s_g)) < 1e-11, s_g
    assert abs(ga + LNK) < 1e-9 and abs(gb - 1) < 1e-9, (ga, gb)
    add("gamma_all_rows", "score_at_target", "a", s_g[0], 1e-11)
    add("gamma_all_rows", "score_at_target", "b", s_g[1], 1e-11)
    add("gamma_all_rows", "root_minus_target", "a", ga + LNK)
    add("gamma_all_rows", "root_minus_target", "b", gb - 1)
    # Gamma latent risk with the selection: selection alone moves the root.
    gsa, gsb, _ = gam.root(selection=True)
    print("gamma risk, positive rows:", gsa + LNK, gsb - 1)
    add("gamma_positive", "root_minus_target", "a", gsa + LNK, 1e-8)
    add("gamma_positive", "root_minus_target", "b", gsb - 1, 1e-8)

    # S1's lognormal risk: all rows (no selection), then the fit's positive rows.
    pop = Population("lognormal")
    la, lb, _ = pop.root(selection=False)
    print("lognormal, all rows:", la + LNK, lb - 1)
    add("lognormal_all_rows", "root_minus_target", "a", la + LNK, 1e-8)
    add("lognormal_all_rows", "root_minus_target", "b", lb - 1, 1e-8)
    s_t, _, _ = pop.score(-LNK, 1.0)
    a1, b1, (s_r, H, L1) = pop.root()
    eig = np.linalg.eigvalsh(H)
    print("lognormal, positive rows (the fit):", a1, b1, a1 + LNK, b1 - 1, "H eig", eig)
    assert np.all(eig < 0), H
    add("lognormal", "score_at_target", "a", s_t[0], 1e-12)
    add("lognormal", "score_at_target", "b", s_t[1], 1e-12)
    add("lognormal", "root", "a", a1, 1e-8)
    add("lognormal", "root", "b", b1, 1e-8)
    add("lognormal", "root_minus_target", "a", a1 + LNK, 1e-8)
    add("lognormal", "root_minus_target", "b", b1 - 1, 1e-8)
    add("lognormal", "hessian_max_eigenvalue", "", eig.max(), 0.0)

    # Convergence: each setting changed on its own.
    drift = 0.0
    for kw in [
        dict(nq=60),
        dict(dx=0.025),
        dict(nh=12),
        dict(lo=-8.0, hi=12.0),
        dict(dv=0.005),
        dict(qstep=0.001),
    ]:
        a2, b2, _ = Population("lognormal", **kw).root()
        drift = max(drift, abs(a2 - a1), abs(b2 - b1))
        print("convergence", kw, a2 - a1, b2 - b1)
    assert drift < 1e-8, drift
    add("lognormal", "root_convergence_max_change", "", drift, 1e-8)

    # Independent Monte Carlo of the expected score, the standardisation and the shape.
    pts = {"target": (-LNK, 1.0), "root": (a1, b1)}
    mc, m_x, s_x, per_account = monte_carlo(pts, 40_000_000, 1_000_000, 20261205)
    for k, s_q in [("target", s_t), ("root", s_r)]:
        m, _, se, _ = mc[k]
        zs = (m - s_q) / se
        print("Monte Carlo", k, m, "SE", se, "quadrature", s_q, "z", zs)
        assert np.all(np.abs(zs) < 3), (k, zs)
        for i, p in enumerate("ab"):
            add("lognormal_mc", f"score_at_{k}", p, m[i], 0.0)
            add("lognormal_mc", f"score_at_{k}_se", p, se[i], 0.0)
    m, _, se, _ = mc["target"]
    print("Monte Carlo score at target over its SE", m / se)
    add("lognormal_mc", "log_lookback_mean", "", m_x, 0.0)
    add("lognormal_mc", "log_lookback_sd", "", s_x, 0.0)
    for i, q in enumerate(["training_rows", "estimation_rows", "estimation_rows_with_history"]):
        add("lognormal_mc", f"{q}_per_account", "", per_account[i], 0.0)

    # The root on the fit's standardised scale, against the default bounds.
    az, bz = a1 + b1 * m_x, b1 * s_x
    log_shape = shape_from_moment(mc["root"][3])
    print("root on the standardised scale", az, bz, "log shape", log_shape)
    assert AZ_BOUNDS[0] < az < AZ_BOUNDS[1] and BZ_BOUNDS[0] < bz < BZ_BOUNDS[1]
    assert LOG_SHAPE_BOUNDS[0] < log_shape < LOG_SHAPE_BOUNDS[1]
    add("lognormal", "root_standardised", "a_z", az, 0.0)
    add("lognormal", "root_standardised", "b_z", bz, 0.0)
    add("lognormal_mc", "log_shape_at_root", "", log_shape, 0.0)

    # Uniqueness: the expected objective over the box the bounds imply.
    best = (-np.inf, None)
    for azg in np.linspace(*AZ_BOUNDS, 37):
        for bzg in np.linspace(*BZ_BOUNDS, 33):
            bb = bzg / s_x
            aa = azg - bb * m_x
            L = pop.score(aa, bb)[2]
            if L > best[0]:
                best = (L, (azg, bzg))
    print("grid maximum", best, "root objective", L1)
    assert L1 >= best[0], (L1, best)
    gaz, gbz = best[1]
    assert abs(gaz - az) <= 0.25 + 1e-9 and abs(gbz - bz) <= 0.25 + 1e-9, (best, az, bz)
    # Ascent from the centres of the box's four quadrants. (Plain Newton from
    # the corners diverges: there `Z` is saturated and the objective flat.)
    worst = 0.0
    for azg in (AZ_BOUNDS[0] + 0.25 * 9.0, AZ_BOUNDS[0] + 0.75 * 9.0):
        for bzg in (BZ_BOUNDS[0] + 0.25 * 8.0, BZ_BOUNDS[0] + 0.75 * 8.0):
            bb = bzg / s_x
            a3, b3 = pop.ascend(azg - bb * m_x, bb)
            print("ascent from", (azg, bzg), a3 - a1, b3 - b1)
            # Newton polishes the point the ascent reached.
            a3, b3, _ = pop.root(a3, b3)
            worst = max(worst, abs(a3 - a1), abs(b3 - b1))
    assert worst < 1e-9, worst
    add("lognormal", "quadrant_starts_max_distance", "", worst, 1e-9)
    add("lognormal", "grid_maximum_objective_below_root", "", L1 - best[0], 0.0)

    # Account-clustered sandwich per account.
    J = mc["root"][1]
    Hi = np.linalg.inv(H)
    sig = Hi @ J @ Hi
    add("lognormal", "sandwich_sd_per_account", "a", np.sqrt(sig[0, 0]), 0.0)
    add("lognormal", "sandwich_sd_per_account", "b", np.sqrt(sig[1, 1]), 0.0)
    add("lognormal", "sandwich_corr", "", sig[0, 1] / np.sqrt(sig[0, 0] * sig[1, 1]), 0.0)
    gap = np.array([a1 + LNK, b1 - 1])
    add("lognormal", "accounts_for_joint_2se", "", 4.0 / (gap @ np.linalg.solve(sig, gap)), 0.0)

    with OUT.open("w", newline="") as fh:
        fh.write(
            f"# Generated by validation/scripts/logistic_credibility_s1_gamma_population.py with numpy {np.__version__}, scipy {scipy.__version__}.\n"
            "# Population score of the positive-count, exposure-weighted gamma logistic-credibility fit on Morris (2026) Appendix F S1 as the project codes it (#1234); abs_tol = 0 marks a Monte Carlo or descriptive output.\n"
        )
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["case", "quantity", "arg", "expected", "abs_tol", "rel_tol", "source"])
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
