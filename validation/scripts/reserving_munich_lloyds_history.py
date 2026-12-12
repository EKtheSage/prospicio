# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.3.4"]
# [tool.uv]
# exclude-newer = "2026-12-12T00:00:00Z"
# ///
"""Test two readings of the Lloyd's Munich bootstrap, decision 39 (#1275).

    uv run validation/scripts/reserving_munich_lloyds_history.py

Liu and Verrall (2010), pp. 129-130, mention fitted claims obtained by
working back from the latest diagonal. Compare using observed claims
with substituting those fitted claims under the square root in the
donor residuals, the pseudo ratios (step 2), or both. In every case keep
the original link and ratio observations, the point fit, the step 3 and
5 weights, the held diagonal, and the regression on the draws (step 4).

Separately, what if the previous predictions in step 7 are conditional
means instead of simulated values? That leaves the parameter variance
and only the last process innovation in each unfinished origin.

The study reuses the conditional covariance bounds, with common random
picks for every comparison. The fixed case sets both final sigmas to
0.1 and keeps the last ratio dispersions at their fitted values.
The study writes no reference files.
"""

import argparse

import numpy as np

from reserving_munich_bootstrap_python import Munich, load
from reserving_munich_lloyds_bounds import bounds
from reserving_munich_lloyds_terminal_rho import fix as fix_rho
from reserving_munich_lloyds_terminal_sigma import DATA, fix as fix_sigma


def scale(model):
    """Square root of fitted / observed claims for each donor and destination."""
    columns = []
    for rows, factors in ((model.P, model.f), (model.I, model.fI)):
        fitted = []
        for row in rows:
            back = row.copy()
            for j in reversed(range(len(row) - 1)):
                back[j] = back[j + 1] / factors[j]
            fitted.append(back)
        # The chain ladder preserves each age total, even though individual
        # cells change. Check this and the direct product for each link.
        for j in range(model.n):
            observed_sum = sum(row[j] for row in rows if len(row) > j)
            fitted_sum = sum(row[j] for row in fitted if len(row) > j)
            np.testing.assert_allclose(fitted_sum, observed_sum, rtol=1e-13)
        weights = []
        for i, j in model.pos:
            expected = rows[i][-1] / np.prod(factors[j : len(rows[i]) - 1])
            np.testing.assert_allclose(fitted[i][j], expected, rtol=1e-13)
            weights.append(np.sqrt(fitted[i][j] / rows[i][j]))
        columns.extend([weights, weights])
    return np.array(columns).T


def refit(model, draws, divisor):
    """Change only the denominator used to recover the pseudo observations."""
    if divisor is None:
        return model.params(draws)
    refitted = model.params(draws / divisor)
    # The division is just a way to use fitted destination claims in step
    # 2. Step 4 still estimates the slopes from the sampled residuals.
    for key, j in (("lP", 0), ("lI", 2)):
        x, y = draws[:, :, j + 1], draws[:, :, j]
        refitted[key] = (x * y).sum(axis=1) / (x * x).sum(axis=1)
    return refitted


def mean_history(model, params, parameter_variance):
    """Total variance when only the final innovation reaches each ultimate."""
    # Make the last transition the identity to recover the previous mean.
    before = dict(params)
    for key in ("f", "fI", "s", "sI"):
        before[key] = params[key].copy()
        before[key][:, -1] = 1 if key.startswith("f") else 0
    prior = model.project(before)
    assert len(model.P[0]) == model.n and all(len(r) < model.n for r in model.P[1:])
    # The oldest origin is complete. The others have independent last
    # shocks given their shared refit. Add the variance of the total mean.
    noise = [
        np.mean(params[key][:, -1] ** 2 * np.abs(x[:, 1:]).sum(axis=1))
        for key, x in zip(("s", "sI"), prior, strict=True)
    ]
    return parameter_variance + noise


def check_scaling(model, weights):
    # Returning each residual to its own cell cancels the two substitutions.
    # The slopes may still differ since the donors have different weights.
    identity = model.quad[None, :, :]
    original = model.params(identity)
    both = refit(model, identity * weights, weights)
    for key in original.keys() - {"lP", "lI"}:
        np.testing.assert_allclose(both[key], original[key], rtol=1e-10, atol=1e-12)
    # Moving each donor to another slot tests the direction of the scaling.
    moved = np.roll(identity, 1, axis=1)
    result = refit(model, moved, weights)
    unscaled = model.params(moved)
    for key in ("lP", "lI"):
        np.testing.assert_allclose(result[key], unscaled[key])
    for j, rows, factor, sigma, key in (
        (0, model.P, model.f, model.s, "f"),
        (2, model.I, model.fI, model.sI, "fI"),
    ):
        assert model.pos[: len(rows) - 1] == [(i, 0) for i in range(len(rows) - 1)]
        w = np.array([row[0] for row in rows[:-1]])
        fitted = np.array([row[-1] / np.prod(factor[: len(row) - 1]) for row in rows[:-1]])
        pseudo = factor[0] + moved[0, : len(w), j] * sigma[0] / np.sqrt(fitted)
        np.testing.assert_allclose(result[key][0, 0], np.average(pseudo, weights=w))


def study(runs, sims):
    _, paid, incurred = load(DATA)
    model = Munich(paid, incurred)
    weights = scale(model)
    check_scaling(model, weights)
    results = {}
    for index in range(runs):
        rng = np.random.default_rng([1275, index])
        picks = rng.integers(len(model.quad), size=(sims, len(model.quad)))
        for name, pool, divisor in (
            ("observed", model.quad, None),
            ("step 2", model.quad, weights),
            ("donors", model.quad * weights, None),
            ("both", model.quad * weights, weights),
        ):
            raw = refit(model, pool[picks], divisor)
            for terminal, params in (("default", raw), ("fixed", fix_rho(model, fix_sigma(model, raw)))):
                keys, rows = bounds(model, params)
                total = rows[keys.index("total")]
                results.setdefault((terminal, name), []).append(total[2:4])
                if name == "observed":
                    variance = mean_history(model, params, total[1])
                    assert (total[1] <= variance).all() and (variance <= total[2]).all()
                    results.setdefault((terminal, "means"), []).append([variance, variance])

    print(f"{runs} batches of {sims} refits. Total SD bounds and Monte Carlo SE of lower SD.")
    print("Final settings, history, paid, incurred. 'means' has no process integration gap.")
    for (terminal, name), values in results.items():
        low, high = np.sqrt(np.mean(values, axis=0))
        se = np.std(np.array(values)[:, 0], axis=0, ddof=1) / (2 * np.sqrt(runs) * low)
        print(f"{terminal:7} {name:8}", *(
            f"{a:.2f}..{b:.2f} ({e:.2f})" for a, b, e in zip(low, high, se, strict=True)
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--sims", type=int, default=10000)
    args = parser.parse_args()
    if min(args.runs, args.sims) < 2:
        parser.error("both runs and sims must be at least two")
    study(args.runs, args.sims)
