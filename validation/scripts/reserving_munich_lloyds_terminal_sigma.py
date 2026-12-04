# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy==2.3.4",
# ]
# [tool.uv]
# exclude-newer = "2026-11-05T00:00:00Z"
# ///
"""Paired sensitivity of Liu and Verrall's (2010) Lloyd's Table 9 to the
terminal sigmas (reserving-v02.md decision 39, item 9; #1275).

A diagnostic, not a reference generator: it writes nothing and nothing in
CI reads it. Run from the repository root:

    uv run validation/scripts/reserving_munich_lloyds_terminal_sigma.py [runs] [sims]

(defaults 400 paired runs of 10,000 simulations, the draws per run of
reserving_munich_lloyds.rs's table_9_diagnostic; about a minute).

It reuses the numpy port of the bootstrap (reserving_munich_bootstrap_python.py,
whose resampled parameters prospicio's `MunichBootstrapFit::resampled`
reproduces to round-off in CI) on the Lloyd's triangle and compares two
arms that differ only in the sigma of the single-ratio last link (108 to
120 months), paid and incurred:

* default: log-linear extrapolation, prospicio's default and the port's;
* fixed: 0.1 in both columns, R ChainLadder's
  `MunichChainLadder(est.sigmaP = 0.1, est.sigmaI = 0.1)`, which rounds to
  every Table 8 MCL point estimate (reserving_munich_lloyds.rs).

Where the terminal sigma enters, stage by stage:

1. Fit: the fixed arm's fit has the last sigma 0.1. It moves the point
   estimate only (checked here against R's est.sigma=0.1 rows): no residual
   is formed at a link with one ratio, so the fit's terminal sigma reaches
   neither the residual pool nor the pseudo history.
2. Pseudo history: not applicable. The last link keeps its observed ratio.
3. Refit: each simulation's last sigma* is 0.1 in the fixed arm, and
   log-linear from that simulation's re-estimated sigmas in the default arm.
4. Prediction: the terminal step's sigma* enters the lambda correction
   (lambda* sigma* / rho*) and the process variance sigma*^2 |C|.

Everything else is held fixed in both arms, including the terminal step's rho*
(age 108), which each refit fills log-linearly (no residual is drawn at the
last link) where the fit estimates it from two cells. The paid change runs
through 0.1 over that filled rho* and holds under this convention only.
Each pair shares one set of residual picks. Both projections start from the
same generator state and draw process normals in the same order. The script
also checks that the generators end in the same state and that the refitted
parameters agree outside the terminal sigmas.

Before the study the script checks the fixed arm three ways:

* the fit at 0.1, projected without process error, against R ChainLadder's
  est.sigma=0.1 rows on the Lloyd's and Quarg-Mack data
  (validation/reference/reserving_munich_terminal_sigma_r.csv);
* the refit: for the three fixed pick vectors, the 2002 origin (one step,
  the last link) projected without process error, recomputed by hand from
  the port's committed `resampled` rows (which CI checks against
  `MunichBootstrapFit::resampled`) with the last sigma overwritten by 0.1;
* the process: on the 2002 origin the fixed arm's projection with process
  less its projection without, on the same picks, has mean square 0.01
  times the latest paid (incurred), within Monte Carlo error.
"""

import csv
import math
import sys

import numpy as np

from reserving_munich_bootstrap_python import Munich, load

DATA = "validation/data/lloyds_liu_verrall.csv"
R_REFERENCE = "validation/reference/reserving_munich_terminal_sigma_r.csv"
PORT_REFERENCE = "validation/reference/reserving_munich_bootstrap_python.csv"
FIXED = 0.1
SEED = 1275

# Liu and Verrall (2010), Table 9, MCL prediction errors for these origins and the total.
REPORT_YEARS = (2002, 2009, 2010)
TABLE_9 = {"paid": (10, 573, 1762, 1911), "incurred": (10, 592, 1818, 1994)}
# prospicio's public bootstrap at its defaults: reserving_munich_lloyds.rs's
# table_9_diagnostic with LLOYDS_RUNS=400 (seeds 1000 to 1399, 10,000 draws
# each; reserving-v02.md decision 39 item 9), the mean over runs and the
# between-run SD.
PROSPICIO_RUNS = 400
PROSPICIO_SIMS = 10_000
PROSPICIO = {
    "paid": {"2009": (572.08, 4.52), "2010": (2048.31, 17.11), "total": (2190.68, 18.22)},
    "incurred": {"2009": (600.70, 4.91), "2010": (2119.62, 17.63), "total": (2281.69, 19.14)},
}


def terminal(m):
    return np.array([k for k in range(m.n - 1) if m.nl[k] < 2])


def fixed_fit_chain(m):
    """The fit's factors and sigmas with the single-ratio links' sigma at FIXED."""
    s, sI = list(m.s), list(m.sI)
    for k in terminal(m):
        s[k] = sI[k] = FIXED
    return s, sI


def fit_theta(m, s, sI):
    """The fit's parameters as a one-simulation theta for Munich.project.

    The lambdas are the regressions through the origin of the fit's Pearson
    residuals (the port's quadruples without their bias factor)."""
    c = np.array([math.sqrt(m.nl[j] / (m.nl[j] - 1)) for _, j in m.pos])
    u = m.quad / c[:, None]
    one = lambda v: np.array(v, float)[None, :]
    return dict(
        f=one(m.f), s=one(s), fI=one(m.fI), sI=one(sI), q=one(m.q), qi=one(m.qi),
        tP=one(m.rhoP), tI=one(m.rhoI),
        lP=np.array([(u[:, 1] * u[:, 0]).sum() / (u[:, 1] ** 2).sum()]),
        lI=np.array([(u[:, 3] * u[:, 2]).sum() / (u[:, 3] ** 2).sum()]),
    )


def fix(m, th):
    out = dict(th)
    out["s"], out["sI"] = th["s"].copy(), th["sI"].copy()
    out["s"][:, terminal(m)] = FIXED
    out["sI"][:, terminal(m)] = FIXED
    return out


def check(label, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"  {'ok ' if ok else 'BAD'} {label}: {got:.10g} against {want:.10g}")
    if not ok:
        sys.exit(f"check failed: {label}")


def check_fit_against_r():
    print("Fit at 0.1 against R ChainLadder est.sigma=0.1 (no process error):")
    rows = {}
    with open(R_REFERENCE, newline="") as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if r["test"] == "est.sigma=0.1":
                rows[r["dataset"], r["quantity"], r["arg"]] = float(r["expected"])
    for dataset, path in [("lloyds", DATA), ("mcl", "validation/data/mcl.csv")]:
        origins, P, I = load(path)
        m = Munich(P, I)
        s, sI = fixed_fit_chain(m)
        th = fit_theta(m, s, sI)
        check(f"{dataset} lambda_paid", th["lP"][0], rows[dataset, "lambda_paid", ""], 1e-9)
        check(f"{dataset} lambda_incurred", th["lI"][0], rows[dataset, "lambda_incurred", ""], 1e-9)
        up, ui = m.project(th)
        latest = np.array([r[-1] for r in P])
        rp, ri = up[0] - latest, ui[0] - latest
        for o, year in enumerate(origins):
            for name, x in (("reserve_paid", rp), ("reserve_incurred", ri)):
                key = (dataset, name, str(year))
                if key in rows:
                    check(f"{dataset} {name} {year}", x[o], rows[key], 1e-6)
        check(f"{dataset} reserve_paid total", rp.sum(), rows[dataset, "reserve_paid", "total"], 1e-6)
        check(f"{dataset} reserve_incurred total", ri.sum(), rows[dataset, "reserve_incurred", "total"], 1e-6)


def check_refit_by_hand(m, P, I):
    print("Refit at 0.1, origin 2002 by hand from the port's committed resampled rows:")
    port = {}
    with open(PORT_REFERENCE, newline="") as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if r["dataset"] == "lloyds" and r["test"].startswith("resampled;"):
                port[r["test"].split(";")[1], r["quantity"], r["arg"]] = float(r["expected"])
    k = m.n - 2
    o = 1  # 2002: latest at age n - 1, one step left, over the last link
    assert len(P[o]) == m.n - 1 and list(terminal(m)) == [k]
    N = len(m.quad)
    for scheme, pick in [
        ("identity", list(range(N))),
        ("stride", [(7 * s + 3) % N for s in range(N)]),
        ("reverse", list(reversed(range(N)))),
    ]:
        g = lambda q, a: port[scheme, q, str(a)]
        p0, i0 = P[o][-1], I[o][-1]
        lam_p, lam_i = port[scheme, "lambda_paid", ""], port[scheme, "lambda_incurred", ""]
        for sig, label in ((g("sigma_paid", k), "default"), (FIXED, "fixed")):
            want = p0 * (g("ldf_paid", k) + lam_p * sig / g("rho_paid", k) * (i0 / p0 - g("q_inverse", k)))
            th = m.params(m.quad[np.array(pick)][None, :, :])
            if label == "fixed":
                th = fix(m, th)
            up, _ = m.project(th)
            check(f"{scheme} {label} ultimate_paid 2002", up[0, o], want, 1e-9 * abs(want))
        sig_i = FIXED
        want = i0 * (g("ldf_incurred", k) + lam_i * sig_i / g("rho_incurred", k) * (p0 / i0 - g("q", k)))
        _, ui = m.project(fix(m, m.params(m.quad[np.array(pick)][None, :, :])))
        check(f"{scheme} fixed ultimate_incurred 2002", ui[0, o], want, 1e-9 * abs(want))


def check_process(m, P, I, sims=400_000):
    print("Process at 0.1 on origin 2002 (one step): mean squared process noise:")
    rng = np.random.default_rng([SEED, 10**6])
    N = len(m.quad)
    U = m.quad[rng.integers(0, N, (sims, N))]
    th = fix(m, m.params(U))
    a, b = m.project(th)
    c, d = m.project(th, rng)
    o = 1
    for name, x, y, latest in (("paid", c, a, P[o][-1]), ("incurred", d, b, I[o][-1])):
        # With process less without, on the same picks: sigma* sqrt(|C|) Z,
        # C the latest observed, so its mean square is sigma*^2 C = 0.01 C.
        z2 = (x[:, o] - y[:, o]) ** 2
        se = z2.std() / math.sqrt(sims)
        check(f"2002 {name} process variance (4 MC SE {4 * se:.3g})", z2.mean(), FIXED**2 * latest, 4 * se)


def study(m, origins, P, runs, sims):
    N = len(m.quad)
    latest = np.array([r[-1] for r in P])
    cols = [origins.index(year) for year in REPORT_YEARS]
    term = terminal(m)
    sd = {arm: {"paid": [], "incurred": []} for arm in ("default", "fixed")}
    mean = {arm: {"paid": [], "incurred": []} for arm in ("default", "fixed")}
    for run in range(runs):
        rng = np.random.default_rng([SEED, run])
        U = m.quad[rng.integers(0, N, (sims, N))]
        after_picks = rng.bit_generator.state
        th = m.params(U)
        out, ends = {}, []
        for arm in ("default", "fixed"):
            g = np.random.default_rng()
            g.bit_generator.state = after_picks
            t = th if arm == "default" else fix(m, th)
            out[arm] = m.project(t, g)
            ends.append(g.bit_generator.state)
        assert ends[0] == ends[1], "the arms drew different numbers of normals"
        t = fix(m, th)
        for key in th:
            if key in ("s", "sI"):
                rest = np.setdiff1d(np.arange(m.n - 1), term)
                assert np.array_equal(th[key][:, rest], t[key][:, rest])
                assert np.all(t[key][:, term] == FIXED)
            else:
                assert th[key] is t[key]
        for arm in ("default", "fixed"):
            for name, ult in zip(("paid", "incurred"), out[arm]):
                r = ult - latest
                x = np.column_stack((r[:, cols], r.sum(axis=1)))
                sd[arm][name].append(x.std(0, ddof=1))
                mean[arm][name].append(x.mean(0))
    return {a: {n: np.array(v) for n, v in d.items()} for a, d in sd.items()}, {
        a: {n: np.array(v) for n, v in d.items()} for a, d in mean.items()
    }


def report(sd, mean, runs, sims):
    labels = [str(year) for year in REPORT_YEARS] + ["total"]
    print(f"\nMCL prediction errors (within-run SD), {runs} paired runs of {sims}, seeds [{SEED}, run]:")
    print("  column    origin  default (MC se)     fixed 0.1 (MC se)   fixed-default (paired se)  median  max  paper  default-paper  fixed-paper")
    for name in ("paid", "incurred"):
        for j, label in enumerate(labels):
            d, f = sd["default"][name][:, j], sd["fixed"][name][:, j]
            diff = f - d
            sq = math.sqrt(runs)
            paper = TABLE_9[name][j]
            gap = d.mean() - paper
            print(
                f"  {name:9s} {label:6s}  {d.mean():8.2f} ({d.std(ddof=1) / sq:.3g})  "
                f"{f.mean():8.2f} ({f.std(ddof=1) / sq:.3g})  "
                f"{diff.mean():+8.2f} ({diff.std(ddof=1) / sq:.3g})  "
                f"{np.median(diff):+7.2f} {diff.max():+7.2f}  "
                f"{paper:5.0f}  {gap:+8.2f}       {f.mean() - paper:+8.2f}"
            )
    print("\nMean reserves over runs (fixed - default, paired se):")
    for name in ("paid", "incurred"):
        for j, label in enumerate(labels):
            d, f = mean["default"][name][:, j], mean["fixed"][name][:, j]
            diff = f - d
            print(f"  {name:9s} {label:6s}  {d.mean():9.2f}  {f.mean():9.2f}  {diff.mean():+7.2f} ({diff.std(ddof=1) / math.sqrt(runs):.3g})")
    if sims != PROSPICIO_SIMS:
        print(f"\nThe public bootstrap reference uses {PROSPICIO_SIMS:,} simulations per run. "
              f"The comparison was skipped for {sims:,} simulations per run.")
        return
    # The port reports sample SD. Rust uses the empirical distribution's SD
    # with divisor n, so put the port on that scale for this comparison.
    to_empirical_sd = math.sqrt((sims - 1) / sims)
    print(f"\nDefault arm against prospicio's public bootstrap "
          f"({PROSPICIO_RUNS} runs of {PROSPICIO_SIMS:,}, within-run SD with divisor n):")
    for name in ("paid", "incurred"):
        for label, (rs, between) in PROSPICIO[name].items():
            d = sd["default"][name][:, labels.index(label)] * to_empirical_sd
            se = math.sqrt(d.var(ddof=1) / runs + between**2 / PROSPICIO_RUNS)
            print(f"  {name:9s} {label:6s}  port {d.mean():8.2f}  prospicio {rs:8.2f}  z {(d.mean() - rs) / se:+5.2f}")


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    sims = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
    if runs < 2 or sims < 2:
        sys.exit("Use at least two runs and two simulations per run to estimate both standard deviations.")
    check_fit_against_r()
    origins, P, I = load(DATA)
    m = Munich(P, I)
    check_refit_by_hand(m, P, I)
    check_process(m, P, I)
    sd, mean = study(m, origins, P, runs, sims)
    report(sd, mean, runs, sims)


if __name__ == "__main__":
    main()
