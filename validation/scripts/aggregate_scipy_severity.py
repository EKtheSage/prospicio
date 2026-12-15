# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "aggregate==2.1.0",
#     "scipy==1.18.1",
# ]
# [tool.uv]
# exclude-newer = "2026-12-14T00:00:00Z"
# ///
"""Regenerate validation/reference/scipy_severity_aggregate.csv.

Run from the repository root with uv run validation/scripts/aggregate_scipy_severity.py.
The generalized gamma is the CurveGenGamma example in aggregate's library
with scale 2. Use a Poisson(2) count and nearest-bucket rounding. The grid
extends to 127.875 so neither end-of-grid convention affects the comparison.
"""

import csv

import aggregate

OUT = "validation/reference/scipy_severity_aggregate.csv"


def main():
    law = aggregate.build("agg Adapter 2 claims sev 2 * gengamma 2 1.5 poisson", log2=10, bs=0.125)
    p = law.density_df.p_total
    assert abs(p.sum() - 1.0) < 1e-13
    with open(OUT, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["bucket", "expected", "abs_tol", "rel_tol", "source"])
        for j in (0, 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 200, 256, 320, 400):
            writer.writerow(
                [j, repr(float(p.iloc[j])), "1e-14", "0", f"aggregate {aggregate.__version__}"]
            )


if __name__ == "__main__":
    main()
