# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy==2.3.4",
# ]
# [tool.uv]
# exclude-newer = "2026-11-05T00:00:00Z"
# ///
"""Paired sensitivity of Liu and Verrall's (2010) Lloyd's Table 9 to the
terminal step's rho* (reserving-v02.md decision 39, item 9; #1275).

A diagnostic, not a reference generator: it writes nothing and nothing in
CI reads it. Run from the repository root:

    uv run validation/scripts/reserving_munich_lloyds_terminal_rho.py [runs] [sims]

(defaults 400 paired runs of 10,000 simulations, as the terminal sigma
study, reserving_munich_lloyds_terminal_sigma.py, whose seeds, checks and
references it reuses; about a minute).

What rho denotes. In Quarg and Mack's Munich chain ladder, rho_P(s) is the
standard deviation of the ratios I/P at age s around their weighted mean
q^-1(s) (weights P), and rho_I(s) that of P/I around q(s) (weights I). It
scales the ratio residuals and enters each projection step through the
lambda correction, lambda * sigma / rho * (ratio - centre). It is not the
lambda slope.

Which slot. The prediction's last step, from 108 to 120 months (link
k = n - 2), uses rho_P and rho_I at age 108 (index n - 2). On Lloyd's two
origins (2001 and 2002) are observed at 108 months, so the fit estimates
rho there from two cells; the link from 108 to 120 has a single ratio, so
no residual quadruple is formed there and the bootstrap draws no pseudo
ratio at age 108. Each refit therefore fills rho*(108) log-linearly from the
ages that drew residuals (the port's convention and prospicio's,
munich_bootstrap.rs). Age 120 (index n - 1) enters no projection.

The two arms differ only in that slot, paid and incurred, at prediction:

* default: the refit's log-linear fill (as built, the #1293 default arm);
* fixed: the fit's own estimate at age 108 on the original triangle,
  rho_P(108) and rho_I(108), identical in every simulation.

Stage by stage: the fit is identical in both arms (its rho at 108 already
is the two-cell estimate, and it enters no residual, since the terminal
link forms none); the pseudo history is identical (no pseudo ratio at age
108); the refit is identical except the one replaced slot; the prediction's
terminal lambda correction differs; the process variance does not (sigma*
is unchanged, log-linear in both arms). Every other resampled parameter,
the picks and the process normals are shared, and checked to be.

Checks before the study:

* the fit's rho_P(108) and rho_I(108) recomputed by hand from the two cells
  of the data file, and against R ChainLadder's rhoP.sigma and rhoI.sigma
  (validation/reference/reserving_munich_terminal_sigma_r.csv);
* that no refit draws a pseudo ratio at age 108 (the slot is filled);
* the refit: for the three fixed pick vectors, origin 2002's one-step
  projection (the last link) without process error, recomputed by hand from
  the committed `resampled` rows (which CI checks against
  `MunichBootstrapFit::resampled`) with rho at 108 overwritten by the fit's,
  paid and incurred, and the default arm equal to those rows unchanged.
"""

import csv
import math
import sys

import numpy as np
from reserving_munich_bootstrap_python import Munich, load
from reserving_munich_lloyds_terminal_sigma import (
    DATA,
    PORT_REFERENCE,
    PROSPICIO,
    PROSPICIO_RUNS,
    PROSPICIO_SIMS,
    R_REFERENCE,
    SEED,
    TABLE_9,
    check,
)

REPORT_YEARS = (2002, 2009, 2010)
AGE = 108
# Liu and Verrall (2010), Table 9 (Variance 4(2), p. 134), the MCL columns for
# origins i = 1 to 10 (2001 to 2010), read from the CAS PDF; TABLE_9 holds
# 2002, 2009, 2010 and the total.
TABLE_9_BY_ORIGIN = {
    "paid": (0, 10, 16, 32, 47, 78, 204, 324, 573, 1762),
    "incurred": (0, 10, 32, 27, 62, 97, 249, 372, 592, 1818),
}
for _n, _v in TABLE_9_BY_ORIGIN.items():
    assert (_v[1], _v[8], _v[9]) == TABLE_9[_n][:3]


def slot(m):
    """The index of the rho used by the last projection step (age 108)."""
    k = m.n - 2
    assert m.nl[k] < 2, "the last link must have a single ratio"
    return k


def fix(m, th):
    """th with rho* at age 108 held at the original fit's, paid and incurred."""
    k = slot(m)
    out = dict(th)
    out["tP"], out["tI"] = th["tP"].copy(), th["tI"].copy()
    out["tP"][:, k] = m.rhoP[k]
    out["tI"][:, k] = m.rhoI[k]
    return out


def check_fit_rho(m, P, I):
    print(f"The fit's rho at age {AGE}, by hand from the data and against R ChainLadder:")
    k = slot(m)
    cells = [(r[k], s[k]) for r, s in zip(P, I) if len(r) > k]
    assert len(cells) == 2, "two origins are observed at age 108 on Lloyd's"
    sp, si = sum(a for a, _ in cells), sum(b for _, b in cells)
    hand_p = math.sqrt(sum(a * (b / a - si / sp) ** 2 for a, b in cells))
    hand_i = math.sqrt(sum(b * (a / b - sp / si) ** 2 for a, b in cells))
    check(f"rho_paid({AGE}) port against hand", m.rhoP[k], hand_p, 1e-12 * hand_p)
    check(f"rho_incurred({AGE}) port against hand", m.rhoI[k], hand_i, 1e-12 * hand_i)
    r = {}
    with open(R_REFERENCE, newline="") as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            if row["dataset"] == "lloyds" and row["quantity"] in ("rho_paid", "rho_incurred") and row["arg"] == str(AGE):
                r.setdefault(row["quantity"], set()).add(float(row["expected"]))
    for q, got in (("rho_paid", m.rhoP[k]), ("rho_incurred", m.rhoI[k])):
        assert len(r[q]) == 1, f"R's {q} at {AGE} is the same under every sigma convention"
        check(f"{q}({AGE}) port against R", got, r[q].pop(), 1e-9)


def check_slot_is_filled(m):
    k = slot(m)
    assert all(j != k for _, j in m.pos), "no residual quadruple starts at age 108"
    print(f"  ok  no pseudo ratio at age {AGE}: the refit fills rho*({AGE}) log-linearly")


def check_refit_by_hand(m, P, I):
    print("Refit, origin 2002 by hand from the port's committed resampled rows:")
    port = {}
    with open(PORT_REFERENCE, newline="") as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if r["dataset"] == "lloyds" and r["test"].startswith("resampled;"):
                port[r["test"].split(";")[1], r["quantity"], r["arg"]] = float(r["expected"])
    k = slot(m)
    o = 1  # 2002: latest at age 108, one step left, over the last link
    assert len(P[o]) == m.n - 1
    N = len(m.quad)
    for scheme, pick in [
        ("identity", list(range(N))),
        ("stride", [(7 * s + 3) % N for s in range(N)]),
        ("reverse", list(reversed(range(N)))),
    ]:
        g = lambda q, a, s=scheme: port[s, q, str(a)]
        p0, i0 = P[o][-1], I[o][-1]
        lam_p, lam_i = port[scheme, "lambda_paid", ""], port[scheme, "lambda_incurred", ""]
        th = m.params(m.quad[np.array(pick)][None, :, :])
        check(f"{scheme} refit rho_paid({AGE}) against committed", th["tP"][0, k], g("rho_paid", k), 1e-9 * g("rho_paid", k))
        for label, rho_p, rho_i in (
            ("default", g("rho_paid", k), g("rho_incurred", k)),
            ("fixed", m.rhoP[k], m.rhoI[k]),
        ):
            want_p = p0 * (g("ldf_paid", k) + lam_p * g("sigma_paid", k) / rho_p * (i0 / p0 - g("q_inverse", k)))
            want_i = i0 * (g("ldf_incurred", k) + lam_i * g("sigma_incurred", k) / rho_i * (p0 / i0 - g("q", k)))
            up, ui = m.project(th if label == "default" else fix(m, th))
            check(f"{scheme} {label} ultimate_paid 2002", up[0, o], want_p, 1e-9 * abs(want_p))
            check(f"{scheme} {label} ultimate_incurred 2002", ui[0, o], want_i, 1e-9 * abs(want_i))


def robust_sd(x):
    q1, q3 = np.percentile(x, [25, 75], axis=0)
    return (q3 - q1) / 1.3489795


def study(m, origins, P, runs, sims):
    N = len(m.quad)
    k = slot(m)
    latest = np.array([r[-1] for r in P])
    others = [j for j in range(m.n) if j != k]
    arms = ("default", "fixed")
    sd = {a: {"paid": [], "incurred": []} for a in arms}
    rsd = {a: {"paid": [], "incurred": []} for a in arms}
    mean = {a: {"paid": [], "incurred": []} for a in arms}
    filled = {"paid": [], "incurred": []}
    mult = {a: {"paid": [], "incurred": []} for a in arms}
    for run in range(runs):
        rng = np.random.default_rng([SEED, run])
        U = m.quad[rng.integers(0, N, (sims, N))]
        after_picks = rng.bit_generator.state
        th = m.params(U)
        t = fix(m, th)
        for key in th:
            if key in ("tP", "tI"):
                assert np.array_equal(th[key][:, others], t[key][:, others])
                assert np.all(t[key][:, k] == (m.rhoP[k] if key == "tP" else m.rhoI[k]))
            else:
                assert th[key] is t[key]
        out, ends = {}, []
        for arm, x in (("default", th), ("fixed", t)):
            g = np.random.default_rng()
            g.bit_generator.state = after_picks
            out[arm] = m.project(x, g)
            ends.append(g.bit_generator.state)
            mult[arm]["paid"].append(np.percentile(x["lP"] * x["s"][:, k] / x["tP"][:, k], [1, 50, 99]))
            mult[arm]["incurred"].append(np.percentile(x["lI"] * x["sI"][:, k] / x["tI"][:, k], [1, 50, 99]))
        assert ends[0] == ends[1], "the arms drew different numbers of normals"
        filled["paid"].append(np.percentile(th["tP"][:, k], [1, 50, 99]).tolist() + [th["tP"][:, k].mean()])
        filled["incurred"].append(np.percentile(th["tI"][:, k], [1, 50, 99]).tolist() + [th["tI"][:, k].mean()])
        for arm in arms:
            for name, ult in zip(("paid", "incurred"), out[arm]):
                r = ult - latest
                x = np.column_stack((r, r.sum(axis=1)))
                sd[arm][name].append(x.std(0, ddof=1))
                rsd[arm][name].append(robust_sd(x))
                mean[arm][name].append(x.mean(0))
    A = lambda d: {a: {n: np.array(v) for n, v in e.items()} for a, e in d.items()}
    return A(sd), A(rsd), A(mean), {n: np.array(v) for n, v in filled.items()}, A(mult)


def report(m, origins, sd, rsd, mean, filled, mult, runs, sims):
    k = slot(m)
    sq = math.sqrt(runs)
    labels = [str(o) for o in origins] + ["total"]
    show = [labels.index(str(y)) for y in REPORT_YEARS] + [len(labels) - 1]
    print(f"\nrho at age {AGE}: fit (fixed arm) paid {m.rhoP[k]:.6f}, incurred {m.rhoI[k]:.6f}")
    for name in ("paid", "incurred"):
        f = filled[name]
        print(f"  refit fill (default arm), {name}: mean {f[:, 3].mean():.4f}, "
              f"1st/50th/99th percentiles (mean over runs) {f[:, 0].mean():.4f} / {f[:, 1].mean():.4f} / {f[:, 2].mean():.4f}")
    print(f"Terminal correction multiplier lambda* sigma*({AGE}) / rho*({AGE}), 1st/50th/99th percentiles (mean over runs):")
    for name in ("paid", "incurred"):
        for arm in ("default", "fixed"):
            v = mult[arm][name].mean(0)
            print(f"  {name:9s} {arm:8s} {v[0]:+.4f} / {v[1]:+.4f} / {v[2]:+.4f}")

    print(f"\nMCL prediction errors (within-run SD, divisor sims-1), {runs} paired runs of {sims}, seeds [{SEED}, run]:")
    print("  column    origin  default (MC se)     fixed rho (MC se)   fixed-default (paired se)  median     min     max  paper  default-paper  fixed-paper")
    for name in ("paid", "incurred"):
        for j in show:
            label = labels[j]
            d, f = sd["default"][name][:, j], sd["fixed"][name][:, j]
            diff = f - d
            paper = TABLE_9[name][show.index(j)]
            print(
                f"  {name:9s} {label:6s}  {d.mean():8.2f} ({d.std(ddof=1) / sq:.3g})  "
                f"{f.mean():8.2f} ({f.std(ddof=1) / sq:.3g})  "
                f"{diff.mean():+8.2f} ({diff.std(ddof=1) / sq:.3g})  "
                f"{np.median(diff):+7.2f} {diff.min():+7.2f} {diff.max():+7.2f}  "
                f"{paper:5.0f}  {d.mean() - paper:+8.2f}       {f.mean() - paper:+8.2f}"
            )

    print("\nEvery open origin: mean within-run SD, default -> fixed, paired change (paired se, z), paper:")
    for name in ("paid", "incurred"):
        tot = (sd["fixed"][name][:, -1] - sd["default"][name][:, -1]).mean()
        for j, label in enumerate(labels):
            if np.all(sd["default"][name][:, j] == 0):
                continue
            paper = TABLE_9_BY_ORIGIN[name][j] if label != "total" else TABLE_9[name][3]
            d, f = sd["default"][name][:, j], sd["fixed"][name][:, j]
            diff = f - d
            se = diff.std(ddof=1) / sq
            z = diff.mean() / se if se > 0 else float("nan")
            flag = "  opposite to the total" if label != "total" and abs(z) > 3 and np.sign(diff.mean()) != np.sign(tot) else ""
            print(f"  {name:9s} {label:6s} {d.mean():8.2f} -> {f.mean():8.2f}  {diff.mean():+8.2f} ({se:.3g}) z {z:+7.1f}  {paper:5d}{flag}")

    print("\nRobust spread (within-run IQR / 1.349), mean over runs (paired change, paired se):")
    for name in ("paid", "incurred"):
        for j in show:
            d, f = rsd["default"][name][:, j], rsd["fixed"][name][:, j]
            diff = f - d
            print(f"  {name:9s} {labels[j]:6s}  {d.mean():8.2f}  {f.mean():8.2f}  {diff.mean():+8.2f} ({diff.std(ddof=1) / sq:.3g})")

    print("\nMean reserves over runs (fixed - default, paired se):")
    for name in ("paid", "incurred"):
        for j in show:
            d, f = mean["default"][name][:, j], mean["fixed"][name][:, j]
            diff = f - d
            print(f"  {name:9s} {labels[j]:6s}  {d.mean():9.2f}  {f.mean():9.2f}  {diff.mean():+7.2f} ({diff.std(ddof=1) / sq:.3g})")

    if sims != PROSPICIO_SIMS:
        print(f"\nThe public bootstrap reference uses {PROSPICIO_SIMS:,} simulations per run. "
              f"The comparison was skipped for {sims:,} simulations per run.")
        return
    # The port reports sample SD. Rust uses the empirical distribution's SD
    # with divisor n, so put both arms on that scale for this comparison.
    scale = math.sqrt((sims - 1) / sims)
    print(f"\nBoth arms on Rust's divisor n against prospicio's public bootstrap "
          f"({PROSPICIO_RUNS} runs of {PROSPICIO_SIMS:,}, default arm; z on the combined MC se):")
    for name in ("paid", "incurred"):
        for label, (rs, between) in PROSPICIO[name].items():
            j = labels.index(label)
            d = sd["default"][name][:, j] * scale
            f = sd["fixed"][name][:, j] * scale
            se = math.sqrt(d.var(ddof=1) / runs + between**2 / PROSPICIO_RUNS)
            paper = TABLE_9[name][REPORT_YEARS.index(int(label)) if label != "total" else 3]
            print(f"  {name:9s} {label:6s}  default {d.mean():8.2f}  fixed {f.mean():8.2f}  "
                  f"change {f.mean() - d.mean():+6.2f}  paper {paper:5d}  gap {d.mean() - paper:+7.2f} -> {f.mean() - paper:+7.2f}  "
                  f"prospicio {rs:8.2f}  default z {(d.mean() - rs) / se:+5.2f}")


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    sims = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
    if runs < 2 or sims < 2:
        sys.exit("Use at least two runs and two simulations per run to estimate both standard deviations.")
    origins, P, I = load(DATA)
    m = Munich(P, I)
    check_fit_rho(m, P, I)
    check_slot_is_filled(m)
    check_refit_by_hand(m, P, I)
    sd, rsd, mean, filled, mult = study(m, origins, P, runs, sims)
    report(m, origins, sd, rsd, mean, filled, mult, runs, sims)


if __name__ == "__main__":
    main()
