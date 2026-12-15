//! Catastrophe model output on a sheet (`docs/design/xll.md`, decision
//! 44): a year loss table's annual totals and largest occurrences, and an
//! event loss table's occurrence exceedance curve and its annual total on
//! an FFT grid (decision 66), over `prospicio_aggregate::ylt` and
//! `prospicio_aggregate::cat`.
//!
//! A year loss table is columns of one row per loss: its year, from 1,
//! and its loss, with optionally its time, the fraction of its year
//! elapsed, for an hours clause that joins the losses within a window
//! into one occurrence, or instead its occurrence id (decision 70, #1383),
//! rows of one year with the same id being one occurrence, a storm that
//! hit several classes, say, and a blank id a loss that is its own
//! occurrence. Years without a row lose nothing; `n_years` gives
//! the table's years when its last ones are empty. Quantiles and TVaRs
//! on the simulated years follow `quantile`: `"inverted_cdf"` (the
//! default, R `type = 1`, with the exact TVaR), `"linear"` (R `type = 7`,
//! with the TVaR of the interpolated quantile) or `"kth_largest"` (the
//! `k`-th worst year, with the mean of the `k` worst), as
//! `prospicio.risk.statistics` reads them.

use prospicio_aggregate::cat::{EltBucketing, EventLossTable};
use prospicio_aggregate::ylt::{Expansion, YearLossTable};
use prospicio_aggregate::{EventSet, compound_moments, fft_with_moments, round_bucket};
use prospicio_prob::statistics::{QuantileMethod, TvarMethod, sample_moments};
use prospicio_prob::{Distribution, Grid as Lattice};

use crate::aggregate::{MAX_POINTS, grid_control, layer, percent};
use crate::pricing::{Result, numbers};
use crate::reserving::{count, number, text_option};
use crate::sheet::{Grid, Value, arguments, position};

fn err(e: prospicio_core::Error) -> String {
    e.to_string()
}

/// The most rows a table may have.
const MAX_ROWS: usize = 1 << 22;

/// A range's cells in reading order, `None` for a blank one; it must be a
/// row or a column.
fn cells(g: &Grid, name: &str) -> Result<Vec<Option<f64>>> {
    if g.rows != 1 && g.columns != 1 {
        return Err(format!("{name} must be a row or a column"));
    }
    if g.cells.len() > MAX_ROWS {
        return Err(format!("{name} has more than {MAX_ROWS} rows"));
    }
    (0..g.rows)
        .flat_map(|r| (0..g.columns).map(move |c| (r, c)))
        .map(|(r, c)| match g.get(r, c) {
            Value::Number(x) => Ok(Some(*x)),
            v if v.is_blank() => Ok(None),
            other => Err(format!(
                "{name} {} must be a number, got {other:?}",
                position(r, c)
            )),
        })
        .collect()
}

/// Columns of equal length read row by row: a row blank in every column
/// is skipped (the empty end of a selected range), a row blank in some is
/// an error.
fn table(columns: &[(&Grid, &str)]) -> Result<Vec<Vec<f64>>> {
    table_rows(columns).map(|(out, _)| out)
}

/// [`table`] with the index of each row it kept among the range's cells.
fn table_rows(columns: &[(&Grid, &str)]) -> Result<(Vec<Vec<f64>>, Vec<usize>)> {
    let read = columns
        .iter()
        .map(|(g, name)| cells(g, name))
        .collect::<Result<Vec<_>>>()?;
    let n = read[0].len();
    for (k, (_, name)) in columns.iter().enumerate().skip(1) {
        if read[k].len() != n {
            return Err(format!(
                "{name} has {} cells for {n} {}: give one per row",
                read[k].len(),
                columns[0].1
            ));
        }
    }
    let mut out = vec![Vec::with_capacity(n); columns.len()];
    let mut kept = Vec::with_capacity(n);
    for i in 0..n {
        let blank = read.iter().filter(|c| c[i].is_none()).count();
        if blank == columns.len() {
            continue;
        }
        if blank > 0 {
            let (_, name) = columns[read.iter().position(|c| c[i].is_none()).unwrap()];
            return Err(format!("row {}: {name} is blank", i + 1));
        }
        for (k, c) in read.iter().enumerate() {
            out[k].push(c[i].unwrap());
        }
        kept.push(i);
    }
    if out[0].is_empty() {
        return Err(format!("{} is required", columns[0].1));
    }
    Ok((out, kept))
}

/// 2^53: occurrence ids stay below it so that they are exact in R and
/// JavaScript numbers and in JSON (`aggregate.md`, #1383 decision (g)).
const OCCURRENCE_ID_BOUND: f64 = 9_007_199_254_740_992.0;

/// The `occurrence_ids` column, one cell per row of `years` (`n` cells),
/// for the rows `kept`: a blank cell is a loss that is its own occurrence,
/// a number a whole id from 0 below 2^53, read as given. A row left out as
/// blank must have no id.
fn occurrence_ids(g: &Grid, n: usize, kept: &[usize]) -> Result<Vec<Option<u64>>> {
    let name = "occurrence_ids";
    let read = cells(g, name)?;
    if read.len() != n {
        return Err(format!(
            "{name} has {} cells for the {n} cells of years: give one per row",
            read.len()
        ));
    }
    let mut next = kept.iter().peekable();
    let mut ids = Vec::with_capacity(kept.len());
    for (i, id) in read.into_iter().enumerate() {
        if next.next_if_eq(&&i).is_none() {
            if let Some(x) = id {
                return Err(format!(
                    "row {}: {name} is {x} but the row has no loss",
                    i + 1
                ));
            }
            continue;
        }
        ids.push(match id {
            None => None,
            Some(x) if x >= 0.0 && x.fract() == 0.0 && x < OCCURRENCE_ID_BOUND => Some(x as u64),
            Some(x) => {
                return Err(format!(
                    "row {}: {name} are whole numbers from 0 below 2^53, got {x}",
                    i + 1
                ));
            }
        });
    }
    Ok(ids)
}

/// The year loss table's simulated years, one per year of the table, with
/// the hours clause applied when `hours` is given, or the occurrence ids
/// when `occurrence_ids` is (#1383; not both, since the hours clause's
/// windows replace the ids):
/// `years, losses, [n_years], [times], [hours], [negative],
/// [occurrence_ids]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn years(
    years: &Grid,
    losses: &Grid,
    n_years: &Grid,
    times: &Grid,
    hours: &Grid,
    negative: &Grid,
    occurrence: &Grid,
) -> Result<(EventSet, usize)> {
    if !occurrence.is_blank() && !hours.is_blank() {
        return Err(
            "give occurrence_ids or an hours clause, not both: the clause's windows are the occurrences"
                .into(),
        );
    }
    let mut columns = vec![(years, "years"), (losses, "losses")];
    if !times.is_blank() {
        columns.push((times, "times"));
    }
    let (read, kept) = table_rows(&columns)?;
    let ids = if occurrence.is_blank() {
        None
    } else {
        Some(occurrence_ids(occurrence, years.cells.len(), &kept)?)
    };
    let ys = read[0]
        .iter()
        .enumerate()
        .map(|(k, &y)| {
            if y >= 1.0 && y.fract() == 0.0 && y <= MAX_ROWS as f64 {
                Ok(y as usize)
            } else {
                Err(format!("row {}: years run 1, 2, ..., got {y}", k + 1))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let negative = match negative.as_scalar() {
        Some(v) if v.is_blank() => false,
        Some(Value::Bool(b)) => *b,
        _ => return Err("negative must be TRUE or FALSE".into()),
    };
    let mut ylt = if negative {
        YearLossTable::from_negative_losses(&ys, &read[1])
    } else {
        YearLossTable::new(&ys, &read[1])
    }
    .map_err(err)?;
    if let Some(t) = read.get(2) {
        ylt = ylt.with_times(t.clone()).map_err(err)?;
    }
    if !n_years.is_blank() {
        let n = count(n_years, "n_years", 1, MAX_ROWS)?;
        ylt = ylt.with_n_years(n).map_err(err)?;
    }
    if let Some(ids) = ids {
        ylt = ylt.with_occurrence_ids(ids).map_err(err)?;
    }
    let events = ylt.events(None, Expansion::Tile).map_err(err)?;
    let n_losses = ys.len();
    if hours.is_blank() {
        return Ok((events, n_losses));
    }
    if times.is_blank() {
        return Err("an hours clause needs each loss's time: give times".into());
    }
    let h = number(hours, "hours")?;
    Ok((events.grouped(h).map_err(err)?, n_losses))
}

/// The `quantile` argument and the TVaR that goes with it.
pub(crate) fn methods(g: &Grid) -> Result<(QuantileMethod, TvarMethod)> {
    let quantile = match text_option(g, "quantile")?.as_deref() {
        None => QuantileMethod::default(),
        Some(name) => QuantileMethod::from_name(name)
            .ok_or_else(|| crate::unknown_name("quantile", name, QuantileMethod::NAMES))?,
    };
    let tvar = match quantile {
        QuantileMethod::InvertedCdf => TvarMethod::Exact,
        QuantileMethod::Linear => TvarMethod::Linear,
        QuantileMethod::KthLargest => TvarMethod::WholeYears,
    };
    Ok((quantile, tvar))
}

fn row(label: &str, x: f64) -> Vec<Value> {
    vec![Value::from(label), Value::number(x)]
}

fn sorted(mut x: Vec<f64>) -> Vec<f64> {
    x.sort_by(f64::total_cmp);
    x
}

/// Each year's total, the sum of its losses, and largest occurrence, the
/// largest of its occurrence totals: its largest loss without occurrence
/// ids, where `occurrence_losses` borrows the losses themselves.
fn totals_and_maxima(events: &EventSet) -> (Vec<f64>, Vec<f64>) {
    (0..events.n_sims())
        .map(|y| {
            let total = events.events(y).iter().sum::<f64>();
            let largest = events
                .occurrence_losses(y)
                .iter()
                .copied()
                .fold(0.0, f64::max);
            (total, largest)
        })
        .unzip()
}

/// A year loss table's annual totals: `PRO.CAP.YLT.STATS(years, losses,
/// [n_years], [probabilities], [quantile], [times], [hours], [negative],
/// [occurrence_ids])`. The rows are the years, losses and occurrences
/// (fewer than the losses under an hours clause or where losses share an
/// occurrence id), the years with a loss, the occurrences a year,
/// the annual total's mean (the average annual loss), SD and CV
/// (population, dividing by the years), skewness, smallest and largest
/// year, the largest occurrence, then the total's VaR and TVaR at each
/// probability (0.99, 0.995, 0.999 if omitted).
pub fn ylt_stats(args: &[Grid]) -> Result<Grid> {
    let [
        ys,
        losses,
        n_years,
        probs,
        quantile,
        times,
        hours,
        negative,
        ids,
    ] = arguments(args);
    let (events, n_losses) = years(ys, losses, n_years, times, hours, negative, ids)?;
    let ps = probabilities(probs)?;
    let (q, t) = methods(quantile)?;
    let (totals, maxima) = totals_and_maxima(&events);
    let n = totals.len() as f64;
    let counts = events.occurrence_counts();
    let moments = sample_moments(&totals).map_err(|e| e.to_string())?;
    let sorted = sorted(totals);
    let mut rows = vec![
        row("Years", n),
        row("Losses", n_losses as f64),
        row("Occurrences", counts.iter().sum::<usize>() as f64),
        row(
            "Years with a loss",
            counts.iter().filter(|&&c| c > 0).count() as f64,
        ),
        row(
            "Occurrences a year",
            counts.iter().sum::<usize>() as f64 / n,
        ),
        row("Mean", moments.mean),
        row("SD", moments.sd),
        row("CV", moments.cv),
        row("Skewness", moments.skewness),
        row("Min", sorted[0]),
        row("Max", sorted[sorted.len() - 1]),
        row(
            "Largest occurrence",
            maxima.iter().copied().fold(0.0, f64::max),
        ),
    ];
    for &p in &ps {
        rows.push(vec![
            Value::Text(format!("VaR {}", percent(p))),
            Value::number(q.quantile(&sorted, p).map_err(err)?),
        ]);
    }
    for &p in &ps {
        rows.push(vec![
            Value::Text(format!("TVaR {}", percent(p))),
            Value::number(t.tvar(&sorted, p).map_err(err)?),
        ]);
    }
    Ok(Grid::from_rows(rows))
}

/// Probabilities in (0, 1), 0.99, 0.995 and 0.999 if omitted.
pub(crate) fn probabilities(g: &Grid) -> Result<Vec<f64>> {
    let ps = if g.is_blank() {
        vec![0.99, 0.995, 0.999]
    } else {
        numbers(g, "probabilities")?
    };
    if let Some(p) = ps.iter().find(|p| !(**p > 0.0 && **p < 1.0)) {
        return Err(format!("probabilities must be in (0, 1), got {p}"));
    }
    Ok(ps)
}

/// The return periods asked for, as annual probabilities (a value below
/// 1 is a probability), and whether they are the defaults.
fn exceedance_probabilities(g: &Grid) -> Result<(Vec<f64>, bool)> {
    if g.is_blank() {
        return Ok((
            [2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0]
                .iter()
                .map(|t| 1.0 / t)
                .collect(),
            true,
        ));
    }
    let ps = numbers(g, "return_periods")?
        .into_iter()
        .map(|t| match t {
            t if t > 1.0 && t.is_finite() => Ok(1.0 / t),
            t if t > 0.0 && t < 1.0 => Ok(t),
            t => Err(format!(
                "return periods must be above 1 (or probabilities in (0, 1)), got {t}"
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((ps, false))
}

/// `1 / p`, blank for a probability of 0.
fn period(p: f64) -> Value {
    Value::number(1.0 / p)
}

/// A year loss table's exceedance curves: `PRO.CAP.YLT.OEP(years, losses,
/// [return_periods], [amounts], [n_years], [quantile], [times], [hours],
/// [negative], [occurrence_ids])`. By return period (2 to 1000 years if
/// omitted, those
/// past the table's years left out), a row each: the return period, its
/// annual probability `p`, the occurrence PML (the quantile at `1 - p` of
/// each year's largest occurrence), the aggregate PML (of each year's
/// total) and the TVaRs of both at `1 - p`. With `amounts` instead, a row
/// each: the amount, the OEP and AEP (the share of years whose largest
/// occurrence, or total, is above it) and their return periods.
pub fn ylt_oep(args: &[Grid]) -> Result<Grid> {
    let [
        ys,
        losses,
        periods,
        amounts,
        n_years,
        quantile,
        times,
        hours,
        negative,
        ids,
    ] = arguments(args);
    let (events, _) = years(ys, losses, n_years, times, hours, negative, ids)?;
    let (q, t) = methods(quantile)?;
    let (totals, maxima) = totals_and_maxima(&events);
    let n = totals.len();
    if !amounts.is_blank() {
        if !periods.is_blank() {
            return Err("give return_periods or amounts, not both".into());
        }
        let share =
            |draws: &[f64], x: f64| draws.iter().filter(|&&d| d > x).count() as f64 / n as f64;
        let mut rows = vec![
            [
                "Amount",
                "OEP",
                "AEP",
                "OEP return period",
                "AEP return period",
            ]
            .map(Value::from)
            .to_vec(),
        ];
        for x in numbers(amounts, "amounts")? {
            let (o, a) = (share(&maxima, x), share(&totals, x));
            rows.push(vec![
                Value::number(x),
                Value::number(o),
                Value::number(a),
                period(o),
                period(a),
            ]);
        }
        return Ok(Grid::from_rows(rows));
    }
    let (mut ps, defaults) = exceedance_probabilities(periods)?;
    let floor = 1.0 / n as f64;
    if defaults {
        ps.retain(|&p| p >= floor);
    } else if let Some(p) = ps.iter().find(|&&p| p < floor) {
        return Err(format!(
            "the table has {n} years: return period {} reads past them",
            1.0 / p
        ));
    }
    let (totals, maxima) = (sorted(totals), sorted(maxima));
    let mut rows = vec![
        [
            "Return period",
            "Probability",
            "Occurrence PML",
            "Aggregate PML",
            "Occurrence TVaR",
            "Aggregate TVaR",
        ]
        .map(Value::from)
        .to_vec(),
    ];
    for p in ps {
        rows.push(vec![
            period(p),
            Value::number(p),
            Value::number(q.quantile(&maxima, 1.0 - p).map_err(err)?),
            Value::number(q.quantile(&totals, 1.0 - p).map_err(err)?),
            Value::number(t.tvar(&maxima, 1.0 - p).map_err(err)?),
            Value::number(t.tvar(&totals, 1.0 - p).map_err(err)?),
        ]);
    }
    Ok(Grid::from_rows(rows))
}

/// The event loss table from its columns, with its rates and means:
/// `rates, means, [sd_independent], [sd_correlated], exposures`, a
/// standard deviation omitted read as 0.
fn elt(args: &[Grid]) -> Result<(EventLossTable, Vec<f64>, Vec<f64>)> {
    let names = [
        "rates",
        "means",
        "sd_independent",
        "sd_correlated",
        "exposures",
    ];
    let given: Vec<usize> = (0..5)
        .filter(|&k| k % 4 == 0 || k == 1 || !args[k].is_blank())
        .collect();
    let columns: Vec<(&Grid, &str)> = given.iter().map(|&k| (&args[k], names[k])).collect();
    let read = table(&columns)?;
    let column = |k: usize| match given.iter().position(|&g| g == k) {
        Some(i) => read[i].clone(),
        None => vec![0.0; read[0].len()],
    };
    let (rates, means) = (column(0), column(1));
    let elt =
        EventLossTable::new(&rates, &means, &column(2), &column(3), &column(4)).map_err(err)?;
    Ok((elt, rates, means))
}

/// An event loss table's summary: `PRO.CAP.ELT.STATS(rates, means,
/// [sd_independent], [sd_correlated], exposures)`. The rows are the
/// events, the mean number of events a year `Λ = Σ rate`, the chance of a
/// year with an event `1 - exp(-Λ)`, the expected annual loss
/// `Σ rate × mean`, the annual loss's SD and CV (a compound Poisson's,
/// `Var = Σ rate (mean² + σ²)` with `σ` the two standard deviations
/// summed) and the largest exposure.
pub fn elt_stats(args: &[Grid]) -> Result<Grid> {
    let (elt, rates, means) = elt(args)?;
    let variance: f64 = rates
        .iter()
        .zip(&means)
        .zip(elt.standard_deviations())
        .map(|((r, m), s)| r * (m * m + s * s))
        .sum();
    let eal = elt.expected_annual_loss();
    Ok(Grid::from_rows(vec![
        row("Events", elt.len() as f64),
        row("Events a year", elt.rate()),
        row("Chance of an event", -(-elt.rate()).exp_m1()),
        row("Expected annual loss", eal),
        row("SD", variance.sqrt()),
        row("CV", variance.sqrt() / eal),
        row(
            "Largest exposure",
            elt.exposures().iter().copied().fold(0.0, f64::max),
        ),
    ]))
}

/// An event loss table's occurrence exceedance curve:
/// `PRO.CAP.ELT.OEP(rates, means, [sd_independent], [sd_correlated],
/// exposures, [return_periods], [amounts])`, events independent Poisson
/// processes and each one's loss a beta on `[0, exposure]` with its mean
/// and standard deviation. By return period (2 to 1000 years if omitted,
/// those past the chance of any event left out), a row each: the return
/// period, its annual probability `p`, the occurrence PML (the loss whose
/// OEP is `p`), the annual frequency of events above it and its
/// occurrence return period (`1 /` that frequency). With `amounts`
/// instead, a row each: the amount, the frequency of events above it, the
/// OEP `1 - exp(-frequency)` and its return period.
pub fn elt_oep(args: &[Grid]) -> Result<Grid> {
    let (elt, _, _) = elt(args)?;
    if !args[6].is_blank() {
        if !args[5].is_blank() {
            return Err("give return_periods or amounts, not both".into());
        }
        let mut rows = vec![
            ["Amount", "Exceedance frequency", "OEP", "Return period"]
                .map(Value::from)
                .to_vec(),
        ];
        for x in numbers(&args[6], "amounts")? {
            let p = elt.oep(x);
            rows.push(vec![
                Value::number(x),
                Value::number(elt.exceedance_frequency(x)),
                Value::number(p),
                period(p),
            ]);
        }
        return Ok(Grid::from_rows(rows));
    }
    let (mut ps, defaults) = exceedance_probabilities(&args[5])?;
    let ceiling = -(-elt.rate()).exp_m1();
    if defaults {
        ps.retain(|&p| p < ceiling);
    }
    let mut rows = vec![
        [
            "Return period",
            "Probability",
            "Occurrence PML",
            "Exceedance frequency",
            "Occurrence return period",
        ]
        .map(Value::from)
        .to_vec(),
    ];
    for p in ps {
        if p >= ceiling {
            return Err(format!(
                "the chance of a year with any event is {ceiling}; probability {p} is past it"
            ));
        }
        let x = elt.occurrence_pml(p).map_err(err)?;
        let f = elt.exceedance_frequency(x);
        rows.push(vec![
            period(p),
            Value::number(p),
            Value::number(x),
            Value::number(f),
            period(f),
        ]);
    }
    Ok(Grid::from_rows(rows))
}

/// The `bucketing` argument: `"nearest"` or `"linear"`; if omitted,
/// `"nearest"` for a table with secondary uncertainty and `"linear"` for
/// one of means alone, as `aggregate` lowers an ELT6 and an ELT3.
fn bucketing(g: &Grid, elt: &EventLossTable) -> Result<EltBucketing> {
    match text_option(g, "bucketing")?.as_deref() {
        None if elt.standard_deviations().iter().any(|&s| s > 0.0) => Ok(EltBucketing::Nearest),
        None => Ok(EltBucketing::MeansLinear),
        Some(name) => EltBucketing::from_name(name)
            .ok_or_else(|| crate::unknown_name("bucketing", name, EltBucketing::NAMES)),
    }
}

/// An event loss table's annual total on an FFT grid, ground up or of an
/// occurrence layer's losses: `PRO.CAP.ELT.AGG(rates, means,
/// [sd_independent], [sd_correlated], exposures, [limit], [attachment],
/// [probabilities], [bucketing], [step], [points])`. The year's events
/// are a Poisson count with mean `Λ = Σ rate` and one event's loss the
/// rows' losses mixed by `rate / Λ`, bucketed on the grid
/// (`EventLossTable::severity_grid`), as `aggregate` lowers `agg NAME elt`.
/// The rows are the total's mean, SD, CV and skewness (exact for the
/// bucketed severity), its VaR and TVaR at each probability (0.99, 0.995
/// and 0.999 if omitted), then how the grid was built: its mean, the
/// events a year, one event's ground-up mean in the table and on the
/// grid, the rate of events above the grid, the bucketing, the step, the
/// points, the tail mass, the aliasing error and a validation against
/// the original event losses or layer recoveries. Without `step` and
/// `points` the step puts about 2^16 buckets under the largest exposure
/// (or the layer's top, if lower), as `aggregate`'s default `log2 = 16`,
/// and the points reach the total's mean plus 12 SDs.
pub fn elt_agg(args: &[Grid]) -> Result<Grid> {
    let e = |e: prospicio_core::Error| e.to_string();
    let (elt, _, _) = elt(args)?;
    let layer = layer(&args[5], &args[6])?;
    let ps = probabilities(&args[7])?;
    let rule = bucketing(&args[8], &elt)?;
    let count = elt.count();
    let image = |g: Lattice| -> Result<Lattice> {
        match layer {
            None => Ok(g),
            Some((l, a)) => g.map(|x| (x - a).clamp(0.0, l)).map(|(g, _)| g).map_err(e),
        }
    };
    let ((severity, report), points) = match grid_control(&args[9], &args[10])? {
        Some((step, points)) => (elt.severity_grid(step, points, rule).map_err(e)?, points),
        None => {
            let top = elt.exposures().iter().copied().fold(0.0, f64::max);
            let reach = match layer {
                Some((l, a)) if l.is_finite() => (a + l).min(top),
                _ => top,
            };
            let mut step = round_bucket(reach / 65536.0).map_err(e)?;
            loop {
                let n = (reach / step).ceil() as usize + 2;
                let (sev, report) = elt.severity_grid(step, n, rule).map_err(e)?;
                let m = compound_moments(&count, &image(sev.clone())?).map_err(e)?;
                let points = m.covering_points(reach, step);
                if points <= MAX_POINTS {
                    break ((sev, report), points);
                }
                step = round_bucket(2.0 * step).map_err(e)?;
            }
        }
    };
    let severity = image(severity)?;
    let m = compound_moments(&count, &severity).map_err(e)?;
    let (total, compound) = match layer {
        None => elt.compound_grid(&severity, points),
        Some((limit, attachment)) => fft_with_moments(
            &count,
            &severity,
            points,
            elt.occurrence_moments(limit, attachment).map_err(e)?,
        ),
    }
    .map_err(e)?;
    let mut rows = vec![
        row("Mean", m.mean),
        row("SD", m.variance.sqrt()),
        row("CV", m.cv()),
        row("Skewness", m.skew()),
    ];
    for &p in &ps {
        rows.push(vec![
            Value::Text(format!("VaR {}", percent(p))),
            Value::number(total.quantile(p).map_err(e)?),
        ]);
    }
    for &p in &ps {
        rows.push(vec![
            Value::Text(format!("TVaR {}", percent(p))),
            Value::number(total.tvar(p).map_err(e)?),
        ]);
    }
    rows.extend([
        row("Grid mean", total.mean()),
        row("Events a year", elt.rate()),
        row("Event mean, table", report.severity_mean),
        row("Event mean, grid", report.grid_mean),
        row("Rate above the grid", report.rate_above),
        vec![
            Value::from("Bucketing"),
            Value::from(match rule {
                EltBucketing::Nearest => "nearest",
                EltBucketing::MeansLinear => "linear",
            }),
        ],
        row("Step", total.step()),
        row("Points", total.len() as f64),
        row("Tail mass", compound.tail_mass),
        row("Aliasing error", compound.aliasing_error),
        vec![
            Value::from("Validation"),
            Value::Text(compound.validation.description()),
        ],
    ]);
    Ok(Grid::from_rows(rows))
}
