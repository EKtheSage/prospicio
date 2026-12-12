"""Aggregate loss: compound distributions by Panjer and FFT, and simulated
events, the occurrence exceedance (OEP) curve, compound moments to third
order with the approximations fitted to them, eventual ruin by the
Pollaczeck–Khinchine formula and, for renewal claims, by Wiener–Hopf
(wiener_hopf), ruin within a finite horizon (finite_horizon_ruin), a severity reshaped to layer loss picks, and a catastrophe model's
event loss table with secondary uncertainty (EventLossTable), and two lines hit by
the same events: their joint loss by a 2-D FFT (fft_bivariate, JointGrid) and the
clash model (Clash), a vendor's year loss table read and expanded to a run's
simulations (read_ylt, EventSet.from_ylt), and the P&L ledger (Ledger, Group, Leg, and stack to set
ledgers' results side by side; Book, Expense and derive_premium build the ledger of
a book and its annual covers, and occurrence_source the joint gross and ceded loss
its occurrence covers are walked over; pnl_program prices a book and its covers from
target combined ratios), and a term of accident months shared by its underwriting
years (Timeline, Exposure), and self-exciting (Hawkes) event times for
clustered catastrophe years (Hawkes, HawkesFit), and attritional losses by class
from a premium and a loss ratio distribution each (attritional_losses). Layers and
towers are in ``prospicio.reinsurance``."""

import math
from decimal import Decimal, InvalidOperation

from .prospicio_native import (
    Approximation,
    BivariateReport,
    Book,
    Clash,
    CompoundMoments,
    CompoundReport,
    EventLossTable,
    UnitEventLossTables,
    EventSet,
    Expense,
    Exposure,
    FiniteRuin,
    GridAudit,
    GridSize,
    Hawkes,
    HawkesFit,
    Group,
    JointGrid,
    Ledger,
    Leg,
    OccurrencePml,
    Picks,
    RenewalRuin,
    Ruin,
    Timeline,
    attritional_losses,
    audit_grid,
    Validation,
    validate_grid,

    LatticeBucket,
    dyadic_lattice_step,
    lattice_bucket,
    lattice_candidates,
    audit_portfolio_grid,
    compound_moments,
    derive_premium,
    eventual_ruin,
    fft,
    fft_auto,
    fft_bivariate,
    finite_horizon_ruin,
    layer_loss_picks,
    occurrence_exceedance,
    occurrence_pml,
    occurrence_source,
    panjer,
    pnl_program,
    pnl_program_stated,
    recommend_grid,
    recommend_portfolio_grid,
    round_bucket,
    round_premium,
    simulate_events,
    simulate_events_weighted,
    size_premium,
    stack,
    wiener_hopf,
    year_correlation_for_ratio,
    ylt_from_json,
    ylt_hash,
    ylt_to_json,
    day_hour_times,
)

__all__ = [
    "panjer",
    "fft",
    "fft_auto",
    "recommend_grid",
    "recommend_portfolio_grid",
    "round_bucket",
    "GridSize",
    "audit_grid",
    "Validation",
    "validate_grid",

    "LatticeBucket",
    "dyadic_lattice_step",
    "lattice_bucket",
    "lattice_candidates",
    "audit_portfolio_grid",
    "GridAudit",
    "CompoundReport",
    "simulate_events",
    "simulate_events_weighted",
    "attritional_losses",
    "EventSet",
    "Hawkes",
    "HawkesFit",
    "EventLossTable",
    "UnitEventLossTables",
    "Timeline",
    "Exposure",
    "read_ylt",
    "year_correlation_for_ratio",
    "ylt_from_json",
    "ylt_hash",
    "ylt_to_json",
    "day_hour_times",
    "occurrence_exceedance",
    "occurrence_pml",
    "OccurrencePml",
    "compound_moments",
    "CompoundMoments",
    "Approximation",
    "eventual_ruin",
    "Ruin",
    "finite_horizon_ruin",
    "FiniteRuin",
    "wiener_hopf",
    "RenewalRuin",
    "layer_loss_picks",
    "Picks",
    "fft_bivariate",
    "JointGrid",
    "BivariateReport",
    "Clash",
    "Ledger",
    "Group",
    "Leg",
    "stack",
    "Book",
    "Expense",
    "derive_premium",
    "occurrence_source",
    "pnl_program",
    "pnl_program_stated",
    "size_premium",
    "round_premium",
]


def _whole(text, column, row):
    """A whole number from a CSV cell, written ``3`` or ``3.0``."""
    try:
        return int(text)
    except ValueError:
        pass
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not value.is_integer():
        raise ValueError(f"row {row}: {column} {text!r} is not a whole number")
    return int(value)


def _occurrence_id(value, column, row):
    """An occurrence id from a cell: ``None`` when it is empty or missing,
    otherwise a whole number, never renumbered, so that equal ids in two
    files stay equal (#1383)."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    # Read decimal text and Parquet decimals before converting to either
    # float (which can round a fraction away) or int (which truncates it).
    try:
        number = Decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        number = Decimal("NaN")
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"row {row}: {column} {value!r} is not a whole number")
    if not 0 <= number < 2**53:
        raise ValueError(f"row {row}: {column} must be non-negative and below 2^53")
    return int(number)


def _number_or_nan(v):
    """A cell as a float, NaN when it is empty or not a number, so that the
    core's checks name the row."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def read_ylt(
    path,
    *,
    year="year",
    loss="value",
    slot="slot",
    time=None,
    day=None,
    hour=None,
    labels=None,
    n_years=None,
    n_sims=None,
    expand="tile",
    seed=0,
    unique_by=None,
    expected=None,
    file_format=None,
    losses_negative=False,
    occurrence=None,
):
    """Reads a year loss table from a CSV or Parquet file into years of
    events, checked and expanded to a run's simulations.

    The file has one row per non-zero event loss. Its rows are checked
    (losses finite and non-negative, years from 1, no repeated year and
    slot within the ``unique_by`` labels, labels among the ``expected``
    values, times within the year), ordered by year, then time of loss
    when given, then slot (the file's order breaking ties),
    and expanded as ``EventSet.from_ylt`` describes. The file's bytes are
    hashed (``ylt_hash``) into the events' ``input_hash``, which results
    keep in their provenance. Rows sharing a slot, one event hitting
    several classes, stay separate losses, unless an ``occurrence`` column
    makes them one occurrence.

    Parameters
    ----------
    path : str or path-like
    year, loss : str, default "year", "value"
        The columns of each row's year, from 1, and its loss.
    slot : str or None, default "slot"
        The column of each row's event slot, or ``None`` to keep the file's
        order within a year and skip the check for repeats.
    time : str, optional
        The column of each row's time of loss, the fraction of its year
        elapsed, in ``[0, 1]``. The events then carry times (``has_times``),
        for an hours clause (``EventSet.grouped``) and reinstatements pro
        rata as to time.
    day, hour : str, optional
        Instead of ``time``: the columns of each row's day of the year, from
        1 to 365, and hour of the day, from 0 to 24 (the start of the day
        without ``hour``); the time is ``((day - 1) * 24 + hour) / 8760``,
        on the 8,760-hour year of the hours clause.
    labels : list of str, optional
        Columns kept as labels, ``["peril", "class"]`` say, by which
        ``Tower.apply`` splits its results.
    n_years : int, optional
        The table's years, at least its largest year; by default the
        largest year.
    n_sims : int, optional
        The simulations to expand to, by default ``n_years``.
    expand : {"tile", "resample"}, default "tile"
    seed : int, default 0
        The seed of ``"resample"``.
    unique_by : list of str, optional
        With slots, no two rows may share a year, a slot and their values
        in these labels (``["peril"]``); by default every label.
    expected : dict of str to list of str, optional
        The values allowed in each named label (``{"peril": ["WS", "EQ"]}``).
    file_format : {"csv", "parquet"}, optional
        By default Parquet for a ``.parquet`` or ``.pq`` file and CSV
        otherwise. Parquet needs ``pyarrow``.
    losses_negative : bool, default False
        The file stores losses as negative numbers, money going out, as some
        vendor and cedent files do: each must be at most 0 and is read with
        its sign flipped. Without it a negative loss is an error.
    occurrence : str, optional
        The column of each row's occurrence id (#1383): rows of one year
        with the same id are one occurrence, whose total an occurrence layer
        reads and whose recovery it splits back to the rows. Whole numbers
        below 2**53, read as given (so two files keyed by one vendor
        catalogue agree); an empty cell is an occurrence of its own. The
        slot column may serve.

    Returns
    -------
    EventSet

    Examples
    --------
    >>> import os, tempfile
    >>> from prospicio.aggregate import read_ylt
    >>> path = os.path.join(tempfile.mkdtemp(), "ylt.csv")
    >>> _ = open(path, "w").write("year,peril,slot,value\\n2,wind,9,5\\n1,quake,1,1\\n2,wind,3,7\\n")
    >>> e = read_ylt(path, labels=["peril"], n_sims=4)
    >>> e.events(1), e.labels(1)
    ([7.0, 5.0], {'peril': ['wind', 'wind']})
    >>> e.input_hash.startswith("blake3:")
    True
    >>> _ = open(path, "w").write("year,day,hour,value\\n1,200,6,5\\n1,199,12,1\\n")
    >>> t = read_ylt(path, slot=None, day="day", hour="hour")
    >>> t.events(0), t.has_times
    ([1.0, 5.0], True)
    """
    import io
    from pathlib import Path

    path = Path(path)
    data = path.read_bytes()
    labels = list(labels or [])
    if time is not None and (day is not None or hour is not None):
        raise ValueError("give the time column, or the day and hour columns, not both")
    if hour is not None and day is None:
        raise ValueError("an hour column needs a day column")
    timed = [c for c in (time, day, hour) if c is not None]
    columns = [year, loss] + ([slot] if slot is not None else []) + timed + labels
    if occurrence is not None and occurrence not in columns:
        columns.append(occurrence)
    if file_format is None:
        file_format = "parquet" if path.suffix.lower() in (".parquet", ".pq") else "csv"
    if file_format == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as e:
            raise ImportError("reading a Parquet year loss table needs pyarrow: pip install pyarrow") from e
        table = pq.read_table(io.BytesIO(data))
        missing = [c for c in columns if c not in table.column_names]
        if missing:
            raise ValueError(f"{path}: no column {missing[0]!r}")
        cols = table.select(columns).to_pydict()
        years = [int(y) for y in cols[year]]
        slots = [int(s) for s in cols[slot]] if slot is not None else None
        losses = [float(x) for x in cols[loss]]
        timed_values = {c: [_number_or_nan(v) for v in cols[c]] for c in timed}
        label_values = {d: [str(v) for v in cols[d]] for d in labels}
        ids = (
            [_occurrence_id(v, occurrence, k) for k, v in enumerate(cols[occurrence], start=1)]
            if occurrence is not None
            else None
        )
    elif file_format == "csv":
        import csv

        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: no column {missing[0]!r}")
        years, slots, losses = [], [] if slot is not None else None, []
        timed_values = {c: [] for c in timed}
        label_values = {d: [] for d in labels}
        ids = [] if occurrence is not None else None
        for row, r in enumerate(reader, start=1):
            if occurrence is not None:
                ids.append(_occurrence_id(r[occurrence], occurrence, row))
            years.append(_whole(r[year], year, row))
            if slot is not None:
                slots.append(_whole(r[slot], slot, row))
            losses.append(float(r[loss]))
            for c in timed:
                timed_values[c].append(_number_or_nan(r[c]))
            for d in labels:
                label_values[d].append(r[d])
    else:
        raise ValueError(f'file_format must be "csv" or "parquet", not {file_format!r}')
    times = None
    if time is not None:
        times = timed_values[time]
    elif day is not None:
        # The core's rule (#838), the same in R.
        times = day_hour_times(timed_values[day], timed_values[hour] if hour is not None else None)
    return EventSet.from_ylt(
        years,
        losses,
        slots=slots,
        times=times,
        labels=label_values or None,
        n_years=n_years,
        n_sims=n_sims,
        expand=expand,
        seed=seed,
        unique_by=unique_by,
        expected=expected,
        source_hash=ylt_hash(data),
        losses_negative=losses_negative,
        occurrence_ids=ids,
    )
