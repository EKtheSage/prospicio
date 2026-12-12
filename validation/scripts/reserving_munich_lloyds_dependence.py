# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.3.4"]
# [tool.uv]
# exclude-newer = "2026-12-12T00:00:00Z"
# ///
"""Can process dependence alone explain the Lloyd's 2010 Munich errors?

    uv run validation/scripts/reserving_munich_lloyds_dependence.py

Only the 2010 origin is needed. Keep the refits and conditional marginal
moments of reserving_munich_lloyds_bounds.py but allow any contemporaneous
correlation between the paid and incurred innovations. It can change
with the refit, age and all preceding observations. No draws are made
for the process. The refits still introduce Monte Carlo uncertainty.

The bounds apply to population SDs under these conventions. A finite
sample SD can be smaller. The authors' spreadsheet settings are unknown.
"""

import argparse

import numpy as np

from reserving_munich_lloyds_bounds import DATA, Munich, bounds, fix_rho, fix_sigma, load


def process_floor(start, matrices, scales):
    """Lower variances for both ultimates, separately, conditional on each refit.

    The axes are step, refit, output and (for matrices) input. Each step
    gives X' = A X + e. Conditional on the history and refit, e has mean
    zero and marginal variances s^2 |X|. No normality assumption is needed.
    """
    # A shock at step j passes through all matrices AFTER j. Its
    # contribution is orthogonal to shocks at every other step.
    gain = np.broadcast_to(np.eye(2), matrices.shape[1:])
    weights = []
    for matrix in matrices[::-1]:
        weights.append(abs(gain))
        gain = gain @ matrix

    mean = np.broadcast_to(start, scales.shape[1:])
    upper_sd = np.zeros_like(mean)
    minimum = np.zeros_like(mean)
    independent = np.zeros_like(mean)
    for matrix, scale, weight in zip(matrices, scales, reversed(weights), strict=True):
        # Jensen and Cauchy-Schwarz bound E|X|. Thus each of the two
        # contributions to a final coordinate has an L2 norm in [lo, hi].
        lo = scale * np.sqrt(abs(mean))
        hi = scale * np.sqrt(np.hypot(mean, upper_sd))
        small = weight * lo[:, None, :]
        large = weight * hi[:, None, :]
        # Reverse triangle inequality: the distance between those
        # intervals bounds the norm of their sum, even under cancellation.
        gap = np.maximum(small[:, :, 0] - large[:, :, 1], small[:, :, 1] - large[:, :, 0])
        minimum += np.maximum(0.0, gap) ** 2
        independent += np.sum(small**2, axis=2)

        # For each row of A, sd(A X) <= |A| sd(X) by the triangle
        # inequality. The new innovation is orthogonal to A X.
        upper_sd = np.hypot((abs(matrix) @ upper_sd[..., None])[..., 0], hi)
        mean = (matrix @ mean[..., None])[..., 0]
    return mean, minimum, independent


def batch(model, refit):
    steps = model.n - 1
    b = refit["lP"][:, None] * refit["s"] / refit["tP"][:, :steps]
    c = refit["lI"][:, None] * refit["sI"] / refit["tI"][:, :steps]
    a = refit["f"] - b * refit["qi"][:, :steps]
    d = refit["fI"] - c * refit["q"][:, :steps]
    matrices = np.array([[a, b], [c, d]]).transpose(3, 2, 0, 1)
    scales = np.array([refit["s"], refit["sI"]]).transpose(2, 1, 0)
    start = model.P[-1][0], model.I[-1][0]
    mean, minimum, independent = process_floor(start, matrices, scales)
    # Subtracting the observed paid amount from either ultimate leaves
    # its variance unchanged. Keep the full variance of the fitted means.
    parameter = mean.var(axis=0, ddof=1)
    assert np.all(minimum <= independent + 1e-7)
    return parameter + minimum.mean(axis=0), parameter + independent.mean(axis=0)


def check_cancellation():
    # A first innovation with marginal SDs 2 and 3, then no more
    # noise. Opposite signs cancel the first coordinate (6 - 6).
    # Equal signs minimise the second (2 - 6). Each minimum is exact.
    matrices = np.array([[np.eye(2)], [[[3.0, 2.0], [1.0, -2.0]]]])
    scales = np.array([[[1.0, 1.0]], [[0.0, 0.0]]])
    mean, floor, uncorrelated = process_floor((4.0, -9.0), matrices, scales)
    np.testing.assert_allclose(mean, [[-6.0, 22.0]])
    np.testing.assert_allclose(floor, [[0.0, 16.0]])
    np.testing.assert_allclose(uncorrelated, [[72.0, 40.0]])


def study(runs, sims):
    origins, paid, incurred = load(DATA)
    assert origins[-1] == 2010 and len(paid[-1]) == len(incurred[-1]) == 1
    model = Munich(paid, incurred)
    arms = {"default": [], "sigma": [], "rho": [], "both": []}
    for index in range(runs):
        rng = np.random.default_rng([1275, index])
        picks = rng.integers(len(model.quad), size=(sims, len(model.quad)))
        refit = model.params(model.quad[picks])
        fixed = fix_sigma(model, refit)
        for name, arm in zip(arms, (refit, fixed, fix_rho(model, refit), fix_rho(model, fixed)), strict=True):
            floor, independent = batch(model, arm)
            if not index:
                # Check both backward products against the forward
                # covariance calculation from the independent study.
                keys, reference = bounds(model, arm)
                row = keys.index((len(origins) - 1, model.n - 1))
                np.testing.assert_allclose(independent, reference[row, 2], rtol=1e-11)
            arms[name].append(floor)
    print(f"{runs} batches of {sims} refits, origin 2010. Lower SD estimates and Monte Carlo SE.")
    for name, values in arms.items():
        sd = np.sqrt(np.mean(values, axis=0))
        se = np.std(values, axis=0, ddof=1) / (2 * np.sqrt(runs) * sd)
        print(f"{name:7} paid {sd[0]:.2f} ({se[0]:.2f}), incurred {sd[1]:.2f} ({se[1]:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--sims", type=int, default=10000)
    args = parser.parse_args()
    if min(args.runs, args.sims) < 2:
        parser.error("both runs and sims must be at least two")
    check_cancellation()
    study(args.runs, args.sims)
