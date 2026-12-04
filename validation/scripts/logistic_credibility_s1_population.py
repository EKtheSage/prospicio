# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "scipy",
# ]
# [tool.uv]
# exclude-newer = "2026-12-01T00:00:00Z"
# ///
"""Regenerate validation/reference/logistic_credibility_s1_population.csv.

    uv run validation/scripts/logistic_credibility_s1_population.py

The population (expected) Poisson score of the logistic-credibility fit on
S1 of Morris (2026), Appendix F, as the project codes it
(`validation/tests/models_logistic_credibility_families.rs`, #1235): risk
`theta = exp(u)`, `u ~ N(-sigma^2/2, sigma^2)`, `sigma = 0.25`, constant over
the years; base frequency `mu0 = 0.2`; account exposure log-mean
`B ~ N(1.5, 0.9^2)` with annual log-noise 0.15, independent of `theta`; entry
uniform on years 3 to 7; years 1 to 7 train, all counts kept; fixed
complement `mu0`, no decay (`lambda = 1`), arithmetic blend,
`Z = logistic(a + b ln E~)` with `E~` the sum of the account's earlier
exposures (at most four, within the seven-lag window), Poisson likelihood at
weight 1. The question (#1235): is `(a, b) = (-ln K, 1)`,
`K = 1 / (mu0 (e^(sigma^2) - 1))`, the root of the expected score?

With lambda = 1 the history enters through `C` (the earlier claims) and `E~`
alone, `C | theta ~ Poisson(mu0 theta E~)` is sufficient for `theta`, and the
current exposure `E` is independent of `(theta, C)` given `B`, so the expected
score of a row with history is

    E[ E | B ] * g(E~) * (1, ln E~),
    g(E~) = z (1 - z) sum_C p(C | E~) (m(C, E~) / r(C) - 1) (C / E~ - mu0),

with `m = mu0 E[theta | C, E~]`, `r = mu0 + z (C / E~ - mu0)`. Rows without
history (the entry year) have `Z = 0` and add nothing. `p` and `m` come from
adaptive Gauss-Hermite quadrature in `ln theta` centred at each posterior
mode. We sum over a finite count range selected using Poisson tail
probabilities at log risks nine standard deviations from their mean.
The exposure design is a grid in `ln E~` with the density of
`B + ln S_h`, `S_h` a sum of `h` lognormal noise factors (tensor
Gauss-Hermite), weighted by the share of rows with `h` earlier years
(4/5, 3/5, 2/5, 1/5 per account) and by `E[E | B] = exp(B + 0.15^2 / 2)`.

Controls, all asserted here:

* gamma control: the same code with `theta ~ Gamma(mean 1, variance
  e^(sigma^2) - 1)`, under which the posterior mean is linear in `C` and
  rolling Buhlmann-Straub is exactly the posterior mean, so the score at
  `(-ln K, 1)` is zero and the root is `(-ln K, 1)`;
* the lognormal quadrature reproduces the best-linear-predictor identity
  `E[(mu0 theta - r)(C / E~ - mu0)] = 0` at `Z = E~ / (E~ + K)` at every `E~`;
* convergence: the root moves by less than 1e-9 when the quadrature nodes,
  the `ln E~` step, the design nodes or the grid range change;
* Monte Carlo: an independent simulation of 40 million accounts (numpy
  `default_rng`, not the quadrature) gives the expected score at the target
  and at the root within three standard errors of the quadrature.

The account-clustered sandwich covariance per account, `H^-1 J H^-1`, with
`H` from the quadrature and `J` from the Monte Carlo, gives the panel size at
which the gap between the root and the target would reach two standard
errors.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import scipy
from scipy.special import expit, gammaln, roots_hermite
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "reference" / "logistic_credibility_s1_population.csv"

MU0, SIG = 0.2, 0.25
V = np.exp(SIG**2) - 1.0
K = 1.0 / (MU0 * V)
LNK = float(np.log(K))
H_SHARE = {1: 4 / 5, 2: 3 / 5, 3: 2 / 5, 4: 1 / 5}


def posterior(C, lam, prior, nq):
    """Log marginal pmf of `C ~ Poisson(lam theta)` and `E[theta | C]`."""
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
    return logp, (ww * np.exp(uu)).sum(axis=1) / tot


class Cell:
    """The `(a, b)`-free quantities at one `ln E~`."""

    def __init__(self, x, prior, nq):
        et = np.exp(x)
        lam = MU0 * et
        hi = poisson.isf(1e-16, lam * np.exp(-0.5 * SIG**2 + 9 * SIG)) + 5
        lo = max(0, poisson.ppf(1e-16, lam * np.exp(-0.5 * SIG**2 - 9 * SIG)) - 5)
        C = np.arange(int(lo), int(hi) + 1)
        logp, mean = posterior(C, lam, prior, nq)
        self.p = np.exp(logp)
        self.m = MU0 * mean
        self.f = C / et
        self.x = x


def design_density(xg, nh):
    xh, wh = roots_hermite(nh)
    e, wh = np.sqrt(2) * xh, wh / np.sqrt(np.pi)
    rho = np.zeros_like(xg)
    for h, share in H_SHARE.items():
        grids = np.meshgrid(*([e] * h), indexing="ij")
        wgrids = np.meshgrid(*([wh] * h), indexing="ij")
        ws = np.prod(wgrids, axis=0).ravel()
        ls = np.log(sum(np.exp(0.15 * g) for g in grids)).ravel()
        b = xg[:, None] - ls[None, :]
        dens = np.exp(-0.5 * ((b - 1.5) / 0.9) ** 2) / (0.9 * np.sqrt(2 * np.pi))
        rho += share * (dens * np.exp(b + 0.15**2 / 2)) @ ws
    return rho


class Population:
    def __init__(self, prior, nq=30, dx=0.05, nh=10, lo=-6.0, hi=10.5):
        self.x = np.arange(lo, hi + dx / 2, dx)
        self.w = design_density(self.x, nh) * np.gradient(self.x)
        self.cells = [Cell(x, prior, nq) for x in self.x]

    def score(self, a, b):
        s, ds, blp = [], [], []
        for c in self.cells:
            z = expit(a + b * c.x)
            dz = z * (1 - z)
            d = c.f - MU0
            r = MU0 + z * d
            t = np.sum(c.p * (c.m / r - 1.0) * d)
            s.append(t * dz)
            ds.append(-np.sum(c.p * c.m / r**2 * d * d) * dz * dz + t * dz * (1 - 2 * z))
            blp.append(np.sum(c.p * (c.m - r) * d))
        s, ds, x, w = np.array(s), np.array(ds), self.x, self.w
        S = np.array([np.sum(w * s), np.sum(w * s * x)])
        H = np.array(
            [[np.sum(w * ds), np.sum(w * ds * x)], [np.sum(w * ds * x), np.sum(w * ds * x * x)]]
        )
        return S, H, np.array(blp)

    def root(self):
        a, b = -LNK, 1.0
        for _ in range(60):
            S, H, _ = self.score(a, b)
            step = np.linalg.solve(H, S)
            a, b = a - step[0], b - step[1]
            if np.max(np.abs(step)) < 1e-13:
                break
        return a, b, self.score(a, b)


def monte_carlo(points, prior, n_accounts, chunk, seed):
    """Mean per-account score at each point and its covariance, simulated."""
    rng = np.random.default_rng(seed)
    sums = {k: np.zeros(2) for k in points}
    cross = {k: np.zeros((2, 2)) for k in points}
    for _ in range(n_accounts // chunk):
        n = chunk
        B = 1.5 + 0.9 * rng.standard_normal(n)
        if prior == "lognormal":
            th = np.exp(-0.5 * SIG**2 + SIG * rng.standard_normal(n))
        else:
            th = rng.gamma(1 / V, V, n)
        entry = rng.integers(3, 8, n)
        out = {k: np.zeros((n, 2)) for k in points}
        ecum, ccum = np.zeros(n), np.zeros(n)
        for t in range(3, 8):
            active = entry <= t
            E = np.exp(B + 0.15 * rng.standard_normal(n))
            N = rng.poisson(MU0 * E * th)
            hist = active & (ecum > 0)
            x = np.log(np.where(hist, ecum, 1.0))
            f = np.where(hist, ccum / np.where(hist, ecum, 1.0), MU0)
            for k, (a, b) in points.items():
                z = expit(a + b * x)
                r = MU0 + z * (f - MU0)
                s = np.where(hist, (N / r - E) * (f - MU0) * z * (1 - z), 0.0)
                out[k][:, 0] += s
                out[k][:, 1] += s * x
            ecum += np.where(active, E, 0.0)
            ccum += np.where(active, N, 0.0)
        for k in points:
            sums[k] += out[k].sum(axis=0)
            cross[k] += out[k].T @ out[k]
    res = {}
    for k in points:
        m = sums[k] / n_accounts
        J = cross[k] / n_accounts - np.outer(m, m)
        res[k] = (m, J, np.sqrt(np.diag(J) / n_accounts))
    return res


def main():
    rows = []
    src = f"quadrature and Monte Carlo (numpy {np.__version__}, scipy {scipy.__version__})"

    def add(case, quantity, arg, value, abs_tol=1e-9, rel_tol=0.0):
        rows.append([case, quantity, arg, repr(float(value)), abs_tol, rel_tol, src])

    add("s1", "ln_k", "", LNK, 1e-12, 1e-12)

    # Gamma control: rolling B-S is the posterior mean, so the root is the target.
    gam = Population("gamma")
    s_t, _, blp_g = gam.score(-LNK, 1.0)
    ga, gb, _ = gam.root()
    assert np.max(np.abs(s_t)) < 1e-12, s_t
    assert abs(ga + LNK) < 1e-9 and abs(gb - 1) < 1e-9, (ga, gb)
    gmax = max(
        np.max(np.abs(c.m - (MU0 / V + MU0 * c.f * np.exp(c.x)) / (1 / V + MU0 * np.exp(c.x))))
        for c in gam.cells
    )
    assert gmax < 1e-10, gmax
    add("gamma", "score_at_target", "a", s_t[0], 1e-12)
    add("gamma", "score_at_target", "b", s_t[1], 1e-12)
    add("gamma", "root_minus_target", "a", ga + LNK)
    add("gamma", "root_minus_target", "b", gb - 1)
    add("gamma", "posterior_mean_max_error", "", gmax, 1e-10)

    # The lognormal law of S1.
    pop = Population("lognormal")
    s_t, _, blp = pop.score(-LNK, 1.0)
    assert np.max(np.abs(blp)) < 1e-12, np.max(np.abs(blp))
    a1, b1, (s_r, H, _) = pop.root()
    assert np.all(np.linalg.eigvalsh(H) < 0), H
    add("lognormal", "blp_moment_max_abs", "", np.max(np.abs(blp)), 1e-12)
    add("lognormal", "score_at_target", "a", s_t[0], 1e-12)
    add("lognormal", "score_at_target", "b", s_t[1], 1e-12)
    add("lognormal", "root", "a", a1)
    add("lognormal", "root", "b", b1)
    add("lognormal", "root_minus_target", "a", a1 + LNK)
    add("lognormal", "root_minus_target", "b", b1 - 1)

    # Convergence: each setting changed on its own.
    drift = 0.0
    for kw in [dict(nq=60), dict(dx=0.025), dict(nh=16), dict(lo=-8.0, hi=12.0)]:
        a2, b2, _ = Population("lognormal", **kw).root()
        drift = max(drift, abs(a2 - a1), abs(b2 - b1))
        print("convergence", kw, a2 - a1, b2 - b1)
    assert drift < 1e-9, drift
    add("lognormal", "root_convergence_max_change", "", drift, 1e-9)

    # Independent Monte Carlo of the expected score.
    pts = {"target": (-LNK, 1.0), "root": (a1, b1)}
    mc = monte_carlo(pts, "lognormal", 40_000_000, 1_000_000, 20261204)
    for k, s_q in [("target", s_t), ("root", s_r)]:
        m, _, se = mc[k]
        zs = (m - s_q) / se
        print("Monte Carlo", k, m, "SE", se, "quadrature", s_q, "z", zs)
        assert np.all(np.abs(zs) < 3), (k, zs)
        for i, p in enumerate("ab"):
            add("lognormal_mc", f"score_at_{k}", p, m[i], 0.0)
            add("lognormal_mc", f"score_at_{k}_se", p, se[i], 0.0)
    m, J, se = mc["target"]
    z_target = m / se
    print("Monte Carlo score at target over its SE", z_target)

    # Account-clustered sandwich per account, and the panel size at which the
    # gap reaches two standard errors.
    J = mc["root"][1]
    Hi = np.linalg.inv(H)
    sig = Hi @ J @ Hi
    gap = np.array([a1 + LNK, b1 - 1])
    add("lognormal", "sandwich_sd_per_account", "a", np.sqrt(sig[0, 0]), 0.0)
    add("lognormal", "sandwich_sd_per_account", "b", np.sqrt(sig[1, 1]), 0.0)
    add("lognormal", "sandwich_corr", "", sig[0, 1] / np.sqrt(sig[0, 0] * sig[1, 1]), 0.0)
    add("lognormal", "accounts_for_joint_2se", "", 4.0 / (gap @ np.linalg.solve(sig, gap)), 0.0)
    add("lognormal", "accounts_for_slope_2se", "", (2 * np.sqrt(sig[1, 1]) / abs(gap[1])) ** 2, 0.0)

    with OUT.open("w", newline="") as fh:
        fh.write(
            f"# Generated by validation/scripts/logistic_credibility_s1_population.py with numpy {np.__version__}, scipy {scipy.__version__}.\n"
            "# Population Poisson score of logistic credibility on Morris (2026) Appendix F S1 as the project codes it (#1235); abs_tol = 0 marks a Monte Carlo output.\n"
        )
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["case", "quantity", "arg", "expected", "abs_tol", "rel_tol", "source"])
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
