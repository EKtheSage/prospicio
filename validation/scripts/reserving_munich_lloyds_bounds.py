# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.3.4"]
# [tool.uv]
# exclude-newer = "2026-12-12T00:00:00Z"
# ///
"""Lloyd's Munich bootstrap prediction errors without sampling process noise.

From the repository root, run
    uv run validation/scripts/reserving_munich_lloyds_bounds.py

The default sample writes reserving_munich_lloyds_bounds.csv and
reserving_munich_lloyds_fixed_bounds.csv under validation/reference/.
A different sample only prints the sensitivity results.

The quadruple resampling and parameter refit are the NumPy port of steps
1 to 5. Step 7 is replaced by propagation of means and covariance bounds.
For fixed parameters, the update is X' = A X + e, X = (paid, incurred).
The innovations have conditional mean zero with diagonal conditional
covariance sigma^2 * abs(X). Consequently

    V' = A V A.T + diag(sigma^2 * E abs(X)).

Use abs(E X) <= E abs(X) <= sqrt((E X)^2 + diag(V)) componentwise.
Congruence by A preserves the positive semidefinite order, so using the
current upper variance on the right keeps an upper bound. The first step
is exact. A separate covariance tracks only the first incurred innovation
of the youngest origin through all subsequent A matrices.

Origins have independent innovations given the refit. Add their process
variances but take parameter variance AFTER summing their conditional
means. Average the variance estimates over independent batches, then take
square roots. The intervals bound process integration for the parameters
drawn. Their endpoints still have Monte Carlo error from refitting.

The sensitivity arms change the final sigma and/or rho at 108 months as
in the two earlier paired studies. No calibration to the paper's table.
"""

import argparse
import csv

import numpy as np

from reserving_munich_bootstrap_python import Munich, load
from reserving_munich_lloyds_terminal_rho import fix as fix_rho
from reserving_munich_lloyds_terminal_sigma import DATA, fix as fix_sigma


def update_covariance(cov, a, b, c, d, noise_p, noise_i):
    """A V A.T plus diagonal innovation variance, in symmetric storage."""
    pp, pi, ii = cov
    return (
        a * a * pp + 2 * a * b * pi + b * b * ii + noise_p,
        a * c * pp + (a * d + b * c) * pi + b * d * ii,
        c * c * pp + 2 * c * d * pi + d * d * ii + noise_i,
    )


def bounds(model, params):
    """Return means, parameter variance, total variance bounds and first shock."""
    size, steps = params["f"].shape
    b = params["lP"][:, None] * params["s"] / params["tP"][:, :steps]
    c = params["lI"][:, None] * params["sI"] / params["tI"][:, :steps]
    a = params["f"] - b * params["qi"][:, :steps]
    d = params["fI"] - c * params["q"][:, :steps]
    total = np.zeros((2, size))
    proc_lo = np.zeros_like(total)
    proc_hi = np.zeros_like(total)
    first = np.zeros_like(total)
    results = {}

    def record(key, mean, low, high, shock):
        parameter = np.var(mean, axis=1, ddof=1)
        results[key] = np.array([
            np.mean(mean, axis=1),
            parameter,
            parameter + np.mean(low, axis=1),
            parameter + np.mean(high, axis=1),
            np.mean(shock, axis=1),
        ])

    # The oldest origin has no future movements. Its incurred reserve can
    # still include a deterministic case reserve.
    for o, (paid, incurred) in enumerate(zip(model.P, model.I)):
        p = np.full(size, paid[-1], dtype=float)
        i = np.full(size, incurred[-1], dtype=float)
        lo = hi = shock = (np.zeros(size),) * 3
        for j in range(len(paid) - 1, steps):
            coeff = a[:, j], b[:, j], c[:, j], d[:, j]
            sp2, si2 = params["s"][:, j] ** 2, params["sI"][:, j] ** 2
            lo = update_covariance(lo, *coeff, sp2 * abs(p), si2 * abs(i))
            hi = update_covariance(
                hi, *coeff, sp2 * np.sqrt(p * p + hi[0]), si2 * np.sqrt(i * i + hi[2])
            )
            shock = update_covariance(shock, *coeff, 0, si2 * abs(i) if j == 0 else 0)
            p, i = a[:, j] * p + b[:, j] * i, c[:, j] * p + d[:, j] * i
            record((o, j + 1), (p, i), lo[::2], hi[::2], shock[::2])
        total += np.array([p, i]) - paid[-1]
        proc_lo += lo[::2]
        proc_hi += hi[::2]
        first += shock[::2]
    record("total", total, proc_lo, proc_hi, first)

    # Cross-check the linearised mean against the original ratio recursion.
    expected = np.array(model.project(params)) - [row[-1] for row in model.P]
    np.testing.assert_allclose(total, expected.sum(axis=2), rtol=2e-11, atol=1e-7)
    result = np.stack(list(results.values()))
    assert np.isfinite(result).all() and np.all(result[:, 2] <= result[:, 3] + 1e-7)
    assert np.all(result[:, 4] <= result[:, 2] - result[:, 1] + 1e-7)
    return list(results), result


def study(runs, sims):
    origins, paid, incurred = load(DATA)
    model = Munich(paid, incurred)
    arms = {"default": [], "sigma": [], "rho": [], "both": []}
    for batch in range(runs):
        rng = np.random.default_rng([1275, batch])
        draws = rng.integers(len(model.quad), size=(sims, len(model.quad)))
        refit = model.params(model.quad[draws])
        fixed = fix_sigma(model, refit)
        for name, params in zip(arms, (refit, fixed, fix_rho(model, refit), fix_rho(model, fixed))):
            keys, result = bounds(model, params)
            arms[name].append(result)
    print(f"{runs} paired batches of {sims} refits. Columns are paid, incurred.")
    print("SD bounds, Monte Carlo SE of lower SD, SD from first incurred innovation")
    for name, data in arms.items():
        values = np.array(data)
        for key in ((1, 9), (8, 9), (9, 9), "total"):
            rows = values[:, keys.index(key)]
            _, _, lower, upper, shock = rows.mean(axis=0)
            se = rows[:, 2].std(axis=0, ddof=1) / (2 * np.sqrt(runs * lower))
            label = key if key == "total" else str(origins[key[0]])
            print(f"{name:7} {label:5}", *(
                np.round(x, 2) for x in (np.sqrt(lower), np.sqrt(upper), se, np.sqrt(shock))
            ))
    return keys, np.array(arms["default"]), np.array(arms["sigma"])


def write_reference(keys, batches, *, fixed=False):
    # The CI comparison works on variances, so no delta method is needed.
    # Record a separate Monte Carlo SE for each endpoint of the bound.
    result = batches.mean(axis=0)
    errors = batches.std(axis=0, ddof=1) / np.sqrt(len(batches))
    name = "fixed_bounds" if fixed else "bounds"
    path = f"validation/reference/reserving_munich_lloyds_{name}.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        print(f"# Generated by validation/scripts/reserving_munich_lloyds_bounds.py with numpy {np.__version__}.", file=f)
        print("# Lloyd's conditional means and variance bounds from 40 batches of 10000 Munich refits.", file=f)
        if fixed:
            print("# Both final link sigmas are 0.1 in every refit. Ratio dispersions are re-estimated.", file=f)
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["column", "origin", "age", "mean", "lower", "upper", "se_mean", "se_lower", "se_upper"])
        for key, values, se in zip(keys, result, errors):
            origin, age = ("total", 120) if key == "total" else (2001 + key[0], 12 * (1 + key[1]))
            for col, label in enumerate(("paid", "incurred")):
                numbers = [v[j, col] for v in (values, se) for j in (0, 2, 3)]
                writer.writerow([label, origin, age, *(f"{x:.10g}" for x in numbers)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--sims", type=int, default=10000)
    args = parser.parse_args()
    if min(args.runs, args.sims) < 2:
        parser.error("both runs and sims must be at least two")
    keys, default, fixed = study(args.runs, args.sims)
    if (args.runs, args.sims) == (40, 10000):
        write_reference(keys, default)
        write_reference(keys, fixed, fixed=True)
