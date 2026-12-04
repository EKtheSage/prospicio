# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy==2.3.4",
# ]
# [tool.uv]
# exclude-newer = "2026-11-05T00:00:00Z"
# ///
"""Regenerate validation/reference/reserving_munich_bootstrap_python.csv.

A second implementation of Liu and Verrall's (2010) bootstrap of the
Munich chain ladder, written in numpy from the paper's Section 4.2 (not
from prospicio's code), on Quarg and Mack's example (validation/data/mcl.csv)
and Liu and Verrall's Lloyd's example (validation/data/lloyds_liu_verrall.csv).
Run from the repository root:

    uv run validation/scripts/reserving_munich_bootstrap_python.py

The Munich fit is the volume-weighted one with log-linear sigma
interpolation (prospicio's default). The conventions where the paper leaves
a choice are those of reserving-v02.md decision 39: quadruples at the
link's starting cell over the factors with two or more link ratios, each
residual times sqrt(n_k / (n_k - 1)); pseudo link ratios and ratios from
the drawn quadruples, the latest diagonal's ratios and single-ratio links
observed; q* over every cell of an age, rho* over the cells that drew a
residual (divisor one less); unestimable sigma* and rho* filled
log-linearly; lambda* from the drawn residuals; a normal process with
variance sigma*^2 C, paid and incurred independently.

Two kinds of rows:

* `resampled`: for three fixed vectors of picks (`identity`, `stride` and
  `reverse`), the parameters a simulation estimates and the projection
  without process error, which `MunichBootstrapFit::resampled` must
  reproduce to round-off.
* `simulated`: the mean and standard deviation of each origin's and the
  total paid and incurred reserves over N_PY simulations, with an absolute
  tolerance of four combined Monte Carlo standard errors (this run's and
  a prospicio run of N_RS simulations, the standard error of a standard
  deviation from the sample kurtosis).

and, typed in from the paper rather than computed, `liu_verrall_2010;munich`:
the Munich chain ladder's point reserves on the Lloyd's data, Table 8's
MCL column (paid and incurred, each less the latest paid), which the
deterministic fit reproduces within the paper's integer rounding plus
gaps on the paid side (up to 4.6 on 2008's 1318), hence an absolute
tolerance of 5 per paid origin and 1.5 otherwise. The gaps are the last
link's sigma: the paper's column is R's Munich chain ladder with that sigma
fixed at 0.1, to the unit at every origin (reserving_munich_lloyds.rs). The paper's
bootstrap means and prediction errors (Tables 3, 4, 8 and 9) are not
reference rows: they differ from this port by more than their Monte Carlo
error (reserving-v02.md decision 39 lists the comparison).
"""

import csv
import math

import numpy as np

OUT = "validation/reference/reserving_munich_bootstrap_python.csv"
N_PY = 400_000
N_RS = 50_000
SEED = 20101


def load(path):
    paid, incurred = {}, {}
    with open(path, newline="") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        for r in rows:
            o, d = int(r["origin"]), int(r["development"])
            paid.setdefault(o, {})[d] = float(r["paid"])
            incurred.setdefault(o, {})[d] = float(r["incurred"])
    origins = sorted(paid)
    ages = sorted({d for row in paid.values() for d in row})
    P = [[paid[o][a] for a in ages if a in paid[o]] for o in origins]
    I = [[incurred[o][a] for a in ages if a in incurred[o]] for o in origins]
    return origins, P, I


def loglinear(values):
    """Fills the None entries by regressing log value on position over the
    positive ones."""
    pts = [(k, math.log(v)) for k, v in enumerate(values) if v is not None and v > 0]
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts])
    b = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    a = y.mean() - b * x.mean()
    return [v if v is not None else math.exp(a + b * k) for k, v in enumerate(values)]


def loglinear_rows(arr, ok):
    """loglinear for every row of arr (simulations x positions), the
    positions where ok is False filled."""
    out = arr.copy()
    idx = np.where(ok)[0]
    x = idx.astype(float)
    y = np.log(arr[:, idx])
    xm = x.mean()
    b = ((x - xm) * (y - y.mean(axis=1, keepdims=True))).sum(1) / ((x - xm) ** 2).sum()
    a = y.mean(1) - b * xm
    for k in np.where(~ok)[0]:
        out[:, k] = np.exp(a + b * k)
    return out


class Munich:
    """Quarg and Mack's fit, and Liu and Verrall's grouped residuals."""

    def __init__(self, P, I):
        n = self.n = len(P[0])
        self.P, self.I = P, I
        self.nl = [sum(1 for r in P if len(r) > j + 1) for j in range(n - 1)]
        self.f, self.s = self.chain(P)
        self.fI, self.sI = self.chain(I)
        self.q, self.qi, rp, ri = [], [], [], []
        for j in range(n):
            cells = [(r[j], s[j]) for r, s in zip(P, I) if len(r) > j]
            sp, si = sum(a for a, _ in cells), sum(b for _, b in cells)
            self.q.append(sp / si)
            self.qi.append(si / sp)
            df = len(cells) - 1
            ri.append(math.sqrt(sum(b * (a / b - sp / si) ** 2 for a, b in cells) / df) if df else None)
            rp.append(math.sqrt(sum(a * (b / a - si / sp) ** 2 for a, b in cells) / df) if df else None)
        self.rhoP, self.rhoI = loglinear(rp), loglinear(ri)
        self.pos, self.quad = [], []
        for j in range(n - 1):
            if self.nl[j] < 2:
                continue
            c = math.sqrt(self.nl[j] / (self.nl[j] - 1))
            for i, (r, s) in enumerate(zip(P, I)):
                if len(r) > j + 1:
                    p0, p1, i0, i1 = r[j], r[j + 1], s[j], s[j + 1]
                    self.pos.append((i, j))
                    self.quad.append([
                        c * (p1 / p0 - self.f[j]) / self.s[j] * math.sqrt(p0),
                        c * (i0 / p0 - 1 / self.q[j]) / self.rhoP[j] * math.sqrt(p0),
                        c * (i1 / i0 - self.fI[j]) / self.sI[j] * math.sqrt(i0),
                        c * (p0 / i0 - self.q[j]) / self.rhoI[j] * math.sqrt(i0),
                    ])
        self.quad = np.array(self.quad)

    def chain(self, T):
        f, s = [], []
        for j in range(self.n - 1):
            rows = [r for r in T if len(r) > j + 1]
            fj = sum(r[j + 1] for r in rows) / sum(r[j] for r in rows)
            f.append(fj)
            df = len(rows) - 1
            s.append(math.sqrt(sum(r[j] * (r[j + 1] / r[j] - fj) ** 2 for r in rows) / df) if df else None)
        return f, loglinear(s)

    def params(self, U):
        """Steps 2 to 5 for the drawn quadruples U (simulations x slots x 4)."""
        S, n, P, I = U.shape[0], self.n, self.P, self.I
        FP, FI, QI, QQ = {}, {}, {}, {}
        for k, (i, j) in enumerate(self.pos):
            p0, i0 = P[i][j], I[i][j]
            FP[i, j] = self.f[j] + U[:, k, 0] * self.s[j] / math.sqrt(p0)
            QI[i, j] = self.qi[j] + U[:, k, 1] * self.rhoP[j] / math.sqrt(p0)
            FI[i, j] = self.fI[j] + U[:, k, 2] * self.sI[j] / math.sqrt(i0)
            QQ[i, j] = self.q[j] + U[:, k, 3] * self.rhoI[j] / math.sqrt(i0)
        one = np.ones(S)
        f = np.zeros((S, n - 1))
        fI = np.zeros((S, n - 1))
        s = np.zeros((S, n - 1))
        sI = np.zeros((S, n - 1))
        for j in range(n - 1):
            rows = [i for i in range(len(P)) if len(P[i]) > j + 1]
            for T, D, fo, so in ((P, FP, f, s), (I, FI, fI, sI)):
                link = {i: D.get((i, j), one * T[i][j + 1] / T[i][j]) for i in rows}
                w = sum(T[i][j] for i in rows)
                fo[:, j] = sum(T[i][j] * link[i] for i in rows) / w
                if len(rows) > 1:
                    so[:, j] = np.sqrt(sum(T[i][j] * (link[i] - fo[:, j]) ** 2 for i in rows) / (len(rows) - 1))
        ok = np.array([m > 1 for m in self.nl])
        s, sI = loglinear_rows(s, ok), loglinear_rows(sI, ok)
        q = np.zeros((S, n))
        qi = np.zeros((S, n))
        tP = np.zeros((S, n))
        tI = np.zeros((S, n))
        okT = np.zeros(n, bool)
        for j in range(n):
            cells = [i for i in range(len(P)) if len(P[i]) > j]
            inv = {i: QI.get((i, j), one * I[i][j] / P[i][j]) for i in cells}
            dir_ = {i: QQ.get((i, j), one * P[i][j] / I[i][j]) for i in cells}
            qi[:, j] = sum(P[i][j] * inv[i] for i in cells) / sum(P[i][j] for i in cells)
            q[:, j] = sum(I[i][j] * dir_[i] for i in cells) / sum(I[i][j] for i in cells)
            drew = [i for i in cells if (i, j) in QI]
            if len(drew) >= 2:
                okT[j] = True
                tP[:, j] = np.sqrt(sum(P[i][j] * (QI[i, j] - qi[:, j]) ** 2 for i in drew) / (len(drew) - 1))
                tI[:, j] = np.sqrt(sum(I[i][j] * (QQ[i, j] - q[:, j]) ** 2 for i in drew) / (len(drew) - 1))
        tP, tI = loglinear_rows(tP, okT), loglinear_rows(tI, okT)
        lP = (U[:, :, 1] * U[:, :, 0]).sum(1) / (U[:, :, 1] ** 2).sum(1)
        lI = (U[:, :, 3] * U[:, :, 2]).sum(1) / (U[:, :, 3] ** 2).sum(1)
        return dict(f=f, s=s, fI=fI, sI=sI, q=q, qi=qi, tP=tP, tI=tI, lP=lP, lI=lI)

    def project(self, th, rng=None):
        """Step 7: each origin from its latest pair to the oldest age; with
        rng a normal process, else none. Returns paid and incurred there."""
        S = th["f"].shape[0]
        n, P, I = self.n, self.P, self.I
        up = np.zeros((S, len(P)))
        ui = np.zeros((S, len(P)))
        for i in range(len(P)):
            pv = np.full(S, P[i][-1], float)
            iv = np.full(S, I[i][-1], float)
            for k in range(len(P[i]) - 1, n - 1):
                mp = pv * (th["f"][:, k] + th["lP"] * th["s"][:, k] / th["tP"][:, k] * (iv / pv - th["qi"][:, k]))
                mi = iv * (th["fI"][:, k] + th["lI"] * th["sI"][:, k] / th["tI"][:, k] * (pv / iv - th["q"][:, k]))
                if rng is None:
                    pv, iv = mp, mi
                else:
                    zp = rng.standard_normal(S)
                    zi = rng.standard_normal(S)
                    pv = mp + th["s"][:, k] * np.sqrt(np.abs(pv)) * zp
                    iv = mi + th["sI"][:, k] * np.sqrt(np.abs(iv)) * zi
            up[:, i], ui[:, i] = pv, iv
        return up, ui


def picks(name, n):
    if name == "identity":
        return list(range(n))
    if name == "stride":
        return [(7 * s + 3) % n for s in range(n)]
    return list(reversed(range(n)))


def main():
    rows = []
    rng = np.random.default_rng(SEED)
    for dataset, path in [("mcl", "validation/data/mcl.csv"), ("lloyds", "validation/data/lloyds_liu_verrall.csv")]:
        origins, P, I = load(path)
        m = Munich(P, I)
        N = len(m.quad)
        for scheme in ["identity", "stride", "reverse"]:
            U = m.quad[np.array(picks(scheme, N))][None, :, :]
            th = m.params(U)
            up, ui = m.project(th)
            src = f"numpy Liu-Verrall port, picks={scheme}"

            def add(quantity, arg, value):
                rows.append([dataset, f"resampled;{scheme}", quantity, arg, repr(float(value)), "1e-9", "1e-10", src])

            for k in range(m.n - 1):
                add("ldf_paid", k, th["f"][0, k])
                add("sigma_paid", k, th["s"][0, k])
                add("ldf_incurred", k, th["fI"][0, k])
                add("sigma_incurred", k, th["sI"][0, k])
            for k in range(m.n):
                add("q", k, th["q"][0, k])
                add("q_inverse", k, th["qi"][0, k])
                add("rho_paid", k, th["tP"][0, k])
                add("rho_incurred", k, th["tI"][0, k])
            add("lambda_paid", "", th["lP"][0])
            add("lambda_incurred", "", th["lI"][0])
            for o, year in enumerate(origins):
                add("ultimate_paid", year, up[0, o])
                add("ultimate_incurred", year, ui[0, o])

        # The simulation, in batches.
        parts_p, parts_i = [], []
        for _ in range(N_PY // 20_000):
            U = m.quad[rng.integers(0, N, (20_000, N))]
            th = m.params(U)
            up, ui = m.project(th, rng)
            latest_paid = np.array([r[-1] for r in P])
            parts_p.append(up - latest_paid)
            parts_i.append(ui - latest_paid)
        rp, ri = np.vstack(parts_p), np.vstack(parts_i)
        for response, draws in [("paid", rp), ("incurred", ri)]:
            columns = [(str(year), draws[:, o]) for o, year in enumerate(origins)]
            columns.append(("total", draws.sum(1)))
            for arg, x in columns:
                mean, sd = x.mean(), x.std()
                if sd == 0.0:
                    se_mean = se_sd = 0.0
                else:
                    kurt = ((x - mean) ** 4).mean() / sd**4
                    se_mean = sd * math.sqrt(1 / N_PY + 1 / N_RS)
                    se_sd = sd * math.sqrt((kurt - 1) / 4 * (1 / N_PY + 1 / N_RS))
                src = f"numpy Liu-Verrall port, {N_PY} simulations, seed {SEED}"
                rows.append([dataset, "simulated", f"mean_{response}", arg, repr(float(mean)), repr(float(max(4 * se_mean, 1e-9))), "0", src])
                rows.append([dataset, "simulated", f"std_dev_{response}", arg, repr(float(sd)), repr(float(max(4 * se_sd, 1e-9))), "0", src])

    # Liu and Verrall (2010), Table 8, MCL columns: reserves on the Lloyd's data.
    years = list(range(2001, 2011))
    table8 = {
        "reserve_paid": [0, 19, 71, 139, 246, 373, 579, 1318, 3707, 9740],
        "reserve_incurred": [45, 139, 245, 237, 354, 454, 624, 1366, 3787, 9840],
    }
    totals = {"reserve_paid": 16192, "reserve_incurred": 17092}
    src = "Liu and Verrall (2010), Variance 4(2), Table 8, MCL column"
    for quantity, values in table8.items():
        tol = "5" if quantity == "reserve_paid" else "1.5"
        for year, value in zip(years, values):
            rows.append(["lloyds", "liu_verrall_2010;munich", quantity, year, str(value), tol, "0", src])
        rows.append(["lloyds", "liu_verrall_2010;munich", quantity, "total", str(totals[quantity]), "1.5", "0", src])

    with open(OUT, "w", newline="\n") as f:
        f.write(
            "# Generated by validation/scripts/reserving_munich_bootstrap_python.py with numpy "
            f"{np.__version__}.\n"
            "# Liu and Verrall's (2010) bootstrap of the Munich chain ladder, a numpy port from the paper.\n"
        )
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "test", "quantity", "arg", "expected", "abs_tol", "rel_tol", "source"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
