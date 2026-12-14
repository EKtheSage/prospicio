"""Guide prototypes for a single cumulative triangle with annual accident years.

Prepare a pandas table first. Only the two plot functions need Matplotlib.
See docs/guides/plotting-results.md for units, examples and checks.
"""

import numpy as np
import pandas as pd


def _check_triangle(triangle):
    if triangle.shape[0] != 1 or triangle.origin_grain != "Y" or not triangle.is_cumulative:
        raise ValueError("Select one segment of a cumulative triangle with annual origins")


def triangle_data(triangle, column, *, fit=None):
    """All cells in calendar order, including gaps. Supply a fit to show projections."""
    _check_triangle(triangle)
    ages = triangle.development
    tail = False
    if fit is None:
        values = np.asarray(triangle.values[0][triangle.columns.index(column)])
        status = np.where(np.isnan(values), "missing", "observed")
    else:
        full = fit.completed(triangle, column)
        ages, tail = full.development, full.has_tail_age
        values, status = np.asarray(full.values), np.asarray(full.status)
    cells = pd.DataFrame(
        {
            "origin": np.repeat(triangle.origins, len(ages)),
            "development": np.tile(ages, len(triangle.origins)),
            "value": values.ravel(),
            "status": status.ravel(),
            "column": column,
            "valuation": triangle.valuation,
        }
    )
    cells["tail"] = tail & (cells.development == ages[-1])
    return cells


def plot_triangle(cells, *, unit, divisor=1, digits=1, ax=None):
    """Draw amounts divided by divisor in the named unit. Keep the input values intact."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if not np.isfinite(divisor) or divisor <= 0:
        raise ValueError("Use a finite positive divisor")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ages = sorted(cells.development.unique())
    years = sorted(cells.origin.unique())
    projected = (cells.status == "projected").any()
    for row in cells.itertuples():
        if row.status == "missing":
            continue
        x, y = ages.index(row.development), years.index(row.origin)
        future = row.status == "projected"
        ax.add_patch(
            Rectangle((x - 0.48, y - 0.47), 0.96, 0.94, lw=0, facecolor="C1" if future else "C0", alpha=0.16)
        )
        label = f"{row.value / divisor:.{digits}f}" + ("*" if future else "")
        ax.text(x, y, label, ha="center", va="center", fontsize=9)
    labels = [str(a) for a in ages]
    if cells["tail"].any():
        labels[-1] = "Tail"
    ax.set_xticks(range(len(ages)), labels)
    ax.set_yticks(range(len(years)), years)
    ax.set(
        xlim=(-0.5, len(ages) - 0.5),
        ylim=(len(years) - 0.5, -0.5),
        xlabel="Development age (months)",
        ylabel="Accident year",
    )
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    title = f"Cumulative {cells.column.iloc[0]} losses ({unit})"
    ax.set_title(f"{title} as of {cells.valuation.iloc[0]}" + ("   * projected" if projected else ""))
    return ax


def loss_ratio_data(triangle, methods, *, basis, premium="premium", reported=None):
    """Divide each fit's ultimate and optional reported losses by the same earned premium."""
    _check_triangle(triangle)
    if basis not in ("gross", "net"):
        raise ValueError("Specify gross or net basis")
    if not methods or not all(isinstance(name, str) and name.strip() for name in methods):
        raise ValueError("Name at least one method")
    years = triangle.origins
    latest = triangle.latest_diagonal()[0]
    earned = np.asarray(latest[triangle.columns.index(premium)])
    if not np.all(np.isfinite(earned) & (earned > 0)):
        raise ValueError("Earned premium must be finite and positive in every year")

    series = {}
    for name, fit in methods.items():
        if fit.origins != years:
            raise ValueError(f"{name} origins differ from the triangle")
        series[f"{name} ultimate"] = fit.ultimate
    if reported is not None:
        series["Reported to date"] = latest[triangle.columns.index(reported)]

    rows = []
    for name, losses in series.items():
        if len(losses) != len(years) or not np.isfinite(losses).all():
            raise ValueError(f"{name} needs one finite loss per year")
        rows.append(
            pd.DataFrame(
                {
                    "origin": [*years, "All"],
                    "series": name,
                    "loss": [*losses, sum(losses)],
                    "premium": [*earned, sum(earned)],
                    "basis": basis,
                    "valuation": triangle.valuation,
                }
            )
        )
    data = pd.concat(rows, ignore_index=True)
    data["ratio"] = data.loss / data.premium
    return data


def plot_loss_ratios(data, *, ax=None):
    """Compare up to three series. The last group is the ratio of the totals."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = data.series.unique()
    if len(labels) > 3:
        raise ValueError("Show at most three series per panel")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    years = sorted(set(data.origin) - {"All"}) + ["All"]
    x = np.arange(len(years))
    for i, label in enumerate(labels):
        values = data[data.series == label].set_index("origin").loc[years, "ratio"]
        offset = 0.6 * ((i + 0.5) / len(labels) - 0.5)
        ax.plot(x + offset, values, ("o", "^", "s")[i], label=label, markersize=5)
    ax.axvline(x[-1] - 0.5, color="0.7", lw=1)
    ax.set_xticks(x, years)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set(
        xlabel="Accident year",
        ylabel="Losses / earned premium",
        title=f"{data.basis.iloc[0].capitalize()} loss ratios as of {data.valuation.iloc[0]}",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=len(labels),
        fontsize=9,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1,
    )
    return ax
