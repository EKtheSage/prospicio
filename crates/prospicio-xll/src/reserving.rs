//! The reserving functions: the chain ladder, Mack's model and the ODP
//! bootstrap on a triangle laid out on the sheet (`docs/design/xll.md`).
//!
//! A triangle argument is a range of cumulative values, one row per origin
//! (oldest first) and one column per development age (youngest first).
//! Blank cells, empty text and `#N/A` are unobserved; each row is observed
//! from its first column up to its latest value and blank after it. Ages
//! are read as development periods, so the same range serves a yearly,
//! quarterly or monthly triangle; only the labels a user puts around it
//! say which.

use prospicio_core::{Grain, Lag, Month};
use prospicio_prob::{Distribution, PredictiveDistribution, Sampled};
use prospicio_reserving::{
    Apriori, Average, Benktander, BornhuetterFerguson, CapeCod, CapeCodFit, ChainLadder,
    ChainLadderFit, ClarkCapeCod, ClarkFit, ClarkLdf, CurveShape, Development, DevelopmentColumn,
    ExpectedLoss, ExpectedLossFit, GrowthCurve, Long, Mack, MackBootstrap, MackBootstrapFit,
    MackFit, MackProcess, OdpBootstrap, OdpBootstrapFit, OneYearMethod, PatternKind, PatternWeight,
    ProcessDistribution, SelectedPattern, SigmaInterpolation, Tail, TailBondy, TailCurve, Triangle,
};

use crate::diagonal::months;
use crate::sheet::{CellError, Grid, Value, position};

/// The measure name inside the triangle; never shown on the sheet.
pub const COLUMN: &str = "values";

/// Its position among the triangle's measures: the first.
pub(crate) const COLUMN_POSITION: usize = 0;

type Result<T> = std::result::Result<T, String>;

/// The triangle laid out in `grid`.
pub fn triangle(grid: &Grid) -> Result<Triangle> {
    triangle_with(grid, None)
}

/// The measure name of an exposure column inside the triangle.
pub const EXPOSURE: &str = "exposure";

/// The triangle laid out in `grid`, with `exposure` (one value per origin)
/// as a second measure on every observed cell of its origin when given.
fn triangle_with(grid: &Grid, exposure: Option<&[f64]>) -> Result<Triangle> {
    triangle_of(grid, exposure, true)
}

/// The triangle laid out in `grid`, of cumulative values or, with
/// `cumulative` false, of incremental ones.
pub fn triangle_of(grid: &Grid, exposure: Option<&[f64]>, cumulative: bool) -> Result<Triangle> {
    if grid.rows < 1 || grid.columns < 2 {
        return Err("the triangle needs at least two development columns".into());
    }
    let mut origin = Vec::new();
    let mut age: Vec<Lag> = Vec::new();
    let mut values = Vec::new();
    let mut exposures = Vec::new();
    if let Some(e) = exposure
        && e.len() != grid.rows
    {
        return Err(format!(
            "exposure must have {} values, one per triangle row, got {}",
            grid.rows,
            e.len()
        ));
    }
    for r in 0..grid.rows {
        let mut ended = false;
        let mut observed = 0;
        for c in 0..grid.columns {
            let x = match grid.get(r, c) {
                Value::Number(x) => *x,
                v if v.is_blank() => {
                    ended = true;
                    continue;
                }
                Value::Error(CellError::NA) => {
                    ended = true;
                    continue;
                }
                Value::Error(e) => {
                    return Err(format!("triangle {} is {e}", position(r, c)));
                }
                Value::Text(s) => {
                    return Err(format!(
                        "triangle {} is text ({s:?}); select the values only, without labels",
                        position(r, c)
                    ));
                }
                Value::Bool(_) => {
                    return Err(format!("triangle {} is TRUE or FALSE", position(r, c)));
                }
                Value::Empty => unreachable!("blank handled above"),
            };
            if ended {
                return Err(format!(
                    "triangle {} has a value after a blank; each origin must be observed \
                     from the first column up to its latest value",
                    position(r, c)
                ));
            }
            origin.push(Month::january(2001 + r as i32));
            age.push(12 * (c as Lag + 1));
            values.push(x);
            if let Some(e) = exposure {
                exposures.push(e[r]);
            }
            observed += 1;
        }
        if observed == 0 {
            return Err(format!("triangle row {} has no values", r + 1));
        }
    }
    let mut measures: Vec<(&str, &[f64])> = vec![(COLUMN, &values)];
    if exposure.is_some() {
        measures.push((EXPOSURE, &exposures));
    }
    Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&age),
        values: &measures,
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative,
    })
    .map_err(|e| e.to_string())
}

/// The text of an optional argument, lower-cased; `None` when omitted.
pub(crate) fn text_option(grid: &Grid, name: &str) -> Result<Option<String>> {
    match grid.as_scalar() {
        Some(v) if v.is_blank() => Ok(None),
        Some(Value::Text(s)) => Ok(Some(s.trim().to_ascii_lowercase())),
        _ => Err(format!("{name} must be a single text value")),
    }
}

/// The `average` argument: how link ratios are averaged into factors, as
/// a [`Development`] with its other settings at their defaults. Either a
/// kind, "volume" (the default), "simple", "regression" or "geometric", or
/// a row or column `kind, n_periods, drop_high, drop_low` (any of them
/// blank): average only the link ratios of the latest `n_periods`
/// calendar periods, then leave out the `drop_high` highest and
/// `drop_low` lowest at each age (`docs/design/xll.md`, decision 34).
pub fn average(grid: &Grid) -> Result<Development> {
    if grid.rows != 1 && grid.columns != 1 || grid.cells.len() > 4 {
        return Err(
            "average must be a kind or a row or column of up to four cells: kind, n_periods, drop_high, drop_low"
                .into(),
        );
    }
    let cell = |i: usize| grid.cells.get(i).cloned().unwrap_or(Value::Empty);
    let kind = match cell(0) {
        v if v.is_blank() => Average::Volume,
        Value::Text(s) => {
            let key = s.trim().to_ascii_lowercase();
            Average::from_name(&key)
                .ok_or_else(|| crate::unknown_name("average", &key, Average::NAMES))?
        }
        other => {
            return Err(format!(
                "average's first cell is its kind (\"volume\", \"simple\", \"regression\" or \"geometric\"), got {other:?}"
            ));
        }
    };
    let whole = |i: usize, name: &str, min: f64| -> Result<Option<usize>> {
        match cell(i) {
            v if v.is_blank() => Ok(None),
            Value::Number(x) if x.fract() == 0.0 && x >= min && x <= 1e6 => Ok(Some(x as usize)),
            other => Err(format!(
                "average's {name} must be a whole number from {min}, got {other:?}"
            )),
        }
    };
    Ok(Development {
        average: kind,
        n_periods: whole(1, "n_periods", 1.0)?,
        drop_high: whole(2, "drop_high", 0.0)?.unwrap_or(0),
        drop_low: whole(3, "drop_low", 0.0)?.unwrap_or(0),
        ..Development::default()
    })
}

/// The `tail` argument: omitted for none, a number for a constant factor
/// to ultimate at the oldest age, or "exponential", "inverse_power",
/// "bondy" or "log-linear" (R ChainLadder's `tail = TRUE` rule) for a
/// fitted tail.
pub fn tail(grid: &Grid) -> Result<Tail> {
    match grid.as_scalar() {
        Some(v) if v.is_blank() => Ok(Tail::default()),
        Some(Value::Number(f)) if f.is_finite() && *f > 0.0 => Ok(Tail::from(*f)),
        Some(Value::Number(f)) => Err(format!("a tail factor must be positive, got {f}")),
        Some(Value::Text(s)) => match s
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '-'], "_")
            .as_str()
        {
            "none" => Ok(Tail::default()),
            "exponential" => Ok(Tail::from(TailCurve::default())),
            "inverse_power" => Ok(Tail::from(TailCurve {
                curve: CurveShape::InversePower,
                ..TailCurve::default()
            })),
            "bondy" => Ok(Tail::from(TailBondy::default())),
            "log_linear" | "loglinear" | "log-linear" => Ok(Tail::LogLinear),
            other => Err(format!(
                "tail must be a factor or \"exponential\", \"inverse_power\", \"bondy\" or \
                 \"log-linear\", got {other:?}"
            )),
        },
        _ => Err("tail must be a single number or text value".into()),
    }
}

/// The origin labels for a result table: the `origins` argument when
/// given, one cell per origin as a row or a column, else 1, 2, ...
pub(crate) fn origin_labels(grid: &Grid, n: usize) -> Result<Vec<Value>> {
    if grid.is_blank() {
        return Ok((1..=n).map(|i| Value::Number(i as f64)).collect());
    }
    if grid.cells.len() != n || (grid.rows != 1 && grid.columns != 1) {
        return Err(format!(
            "origins must be a row or column of {n} labels, one per triangle row"
        ));
    }
    Ok(grid.cells.clone())
}

/// Labels of each development link, "12-24" and on, then the tail's
/// "120-Ult", in development periods of 12.
pub(crate) fn link_labels(ages: usize) -> Vec<Value> {
    (1..=ages)
        .map(|k| {
            let to = if k == ages {
                "Ult".to_owned()
            } else {
                (12 * (k + 1)).to_string()
            };
            Value::Text(format!("{}-{to}", 12 * k))
        })
        .collect()
}

/// The `sigma` argument: how Mack's last sigma is filled in,
/// "log-linear" (default, R's and chainladder-python's) or "mack" (Mack
/// 1993).
fn sigma(grid: &Grid) -> Result<SigmaInterpolation> {
    match text_option(grid, "sigma")?.as_deref() {
        None => Ok(SigmaInterpolation::LogLinear),
        Some(name) => SigmaInterpolation::from_name(name)
            .ok_or_else(|| crate::unknown_name("sigma", name, SigmaInterpolation::NAMES)),
    }
}

/// The `selected`, `kind`, `weight` and `pattern_ages` arguments: factors
/// chosen by the user, one cell per triangle column (blank keeps the
/// estimate), or each at its age in months given by `pattern_ages` (a
/// monthly pattern on the triangle's 12, 24, ... columns, read as
/// `reserving-v02.md` decision 18 item 4 reads it), as age-to-age factors
/// ("ldf", the default), factors to ultimate ("cdf") or percents developed
/// ("percent"), blended `weight * selected + (1 - weight) * estimated` (1,
/// fully selected, if omitted). `None` when no factor is selected.
fn selected(
    selected: &Grid,
    kind: &Grid,
    weight: &Grid,
    ages_arg: &Grid,
) -> Result<Option<SelectedPattern>> {
    if selected.is_blank() {
        if !kind.is_blank() || !weight.is_blank() || !ages_arg.is_blank() {
            return Err("kind, weight and pattern_ages need selected factors".into());
        }
        return Ok(None);
    }
    if selected.rows != 1 && selected.columns != 1 {
        return Err("selected must be a row or a column, one cell per triangle column".into());
    }
    let ages = if ages_arg.is_blank() {
        None
    } else if ages_arg.rows != 1 && ages_arg.columns != 1 {
        return Err("pattern_ages must be a row or a column, one age per selected value".into());
    } else if ages_arg.cells.len() != selected.cells.len() {
        return Err(format!(
            "pattern_ages must have {} cells, one per selected value, got {}",
            selected.cells.len(),
            ages_arg.cells.len()
        ));
    } else {
        Some(&ages_arg.cells)
    };
    let kind = pattern_kind(kind)?;
    let mut values = Vec::new();
    for (c, v) in selected.cells.iter().enumerate() {
        let x = match v {
            Value::Number(x) => *x,
            v if v.is_blank() => continue,
            other => {
                return Err(format!(
                    "selected {} must be a number, got {other:?}",
                    c + 1
                ));
            }
        };
        let age = match ages.map(|a| &a[c]) {
            None => 12 * (c as Lag + 1),
            Some(a) => months(a).ok_or_else(|| {
                format!(
                    "pattern_ages {} must be a whole number of months from 1, got {a:?}",
                    c + 1
                )
            })?,
        };
        values.push((age, x));
    }
    let mut pattern = SelectedPattern::new(kind, values);
    if !weight.is_blank() {
        pattern.weight = PatternWeight::All(number(weight, "weight")?);
    }
    Ok(Some(pattern))
}

/// The `kind` argument: how a selected pattern's values are expressed,
/// as age-to-age factors ("ldf", the default), factors to ultimate
/// ("cdf") or percents developed ("percent").
pub(crate) fn pattern_kind(kind: &Grid) -> Result<PatternKind> {
    match text_option(kind, "kind")?.as_deref() {
        None => Ok(PatternKind::AgeToAge),
        Some(name) => PatternKind::from_name(name)
            .ok_or_else(|| crate::unknown_name("kind", name, PatternKind::NAMES)),
    }
}

/// The development options of a chain-ladder function; `selected_args`
/// are `selected`, `kind`, `weight` and `pattern_ages`.
pub(crate) fn development_with(
    average_arg: &Grid,
    selected_args: [&Grid; 4],
    sigma_arg: &Grid,
) -> Result<Development> {
    let [s, kind, weight, ages] = selected_args;
    Ok(Development {
        sigma_interpolation: sigma(sigma_arg)?,
        pattern: selected(s, kind, weight, ages)?,
        ..average(average_arg)?
    })
}

/// The chain-ladder fit of a triangle argument and its options.
pub(crate) fn chain_ladder(
    triangle_arg: &Grid,
    development: Development,
    tail_arg: &Grid,
) -> Result<ChainLadderFit> {
    let tri = triangle(triangle_arg)?;
    ChainLadder {
        development,
        tail: tail(tail_arg)?,
    }
    .fit(&tri, COLUMN)
    .map_err(|e| e.to_string())
}

/// The chain-ladder fit of a vector function's arguments: `triangle,
/// [average], [tail], [selected], [kind], [weight], [pattern_ages]`.
fn chain_ladder_args(args: &[Grid]) -> Result<ChainLadderFit> {
    let dev = development_with(
        &args[1],
        [&args[3], &args[4], &args[5], &args[6]],
        &Grid::missing(),
    )?;
    chain_ladder(&args[0], dev, &args[2])
}

/// Selected age-to-age factors, one per development column: the factors
/// within the triangle, then the tail factor to ultimate (1 without a
/// tail), so the row sits under the triangle's columns.
pub fn cl_ldf(args: &[Grid]) -> Result<Grid> {
    let fit = chain_ladder_args(args)?;
    let mut ldf = fit.ldf().to_vec();
    ldf.push(fit.tail.factor);
    Ok(Grid::row(&ldf))
}

/// Factors from each development column's age to ultimate.
pub fn cl_cdf(args: &[Grid]) -> Result<Grid> {
    let fit = chain_ladder_args(args)?;
    Ok(Grid::row(&fit.cdf))
}

/// Projected ultimate per origin, a column beside the triangle.
pub fn cl_ultimate(args: &[Grid]) -> Result<Grid> {
    let fit = chain_ladder_args(args)?;
    Ok(Grid::column(&fit.ultimate))
}

/// Reserve (ultimate less latest, IBNR) per origin.
pub fn cl_reserve(args: &[Grid]) -> Result<Grid> {
    let fit = chain_ladder_args(args)?;
    Ok(Grid::column(&fit.reserves()))
}

/// The chain-ladder exhibit: Origin, Latest, CDF, Ultimate, Reserve per
/// origin, then a total row.
pub fn cl_summary(args: &[Grid]) -> Result<Grid> {
    let dev = development_with(
        &args[1],
        [&args[4], &args[5], &args[6], &args[7]],
        &Grid::missing(),
    )?;
    let fit = chain_ladder(&args[0], dev, &args[2])?;
    let labels = origin_labels(&args[3], fit.origins.len())?;
    let reserves = fit.reserves();
    let mut rows = vec![
        ["Origin", "Latest", "CDF", "Ultimate", "Reserve"]
            .map(Value::from)
            .to_vec(),
    ];
    for (i, label) in labels.into_iter().enumerate() {
        rows.push(vec![
            label,
            Value::number(fit.latest[i]),
            Value::number(fit.cdf[fit.latest_position[i]]),
            Value::number(fit.ultimate[i]),
            Value::number(reserves[i]),
        ]);
    }
    rows.push(vec![
        Value::from("Total"),
        Value::number(fit.latest.iter().sum()),
        Value::Empty,
        Value::number(fit.total_ultimate()),
        Value::number(fit.total_reserve()),
    ]);
    Ok(Grid::from_rows(rows))
}

/// The development exhibit: per link, the selected factor, the factor to
/// ultimate, Mack's sigma and the factor's standard error, then the tail.
pub fn cl_factors(args: &[Grid]) -> Result<Grid> {
    let dev = development_with(&args[1], [&args[3], &args[4], &args[5], &args[7]], &args[6])?;
    let fit = chain_ladder(&args[0], dev, &args[2])?;
    let ldf = fit.ldf();
    let n = ldf.len();
    let mut rows = vec![
        ["Link", "LDF", "CDF", "Sigma", "Std err"]
            .map(Value::from)
            .to_vec(),
    ];
    for (k, label) in link_labels(n + 1).into_iter().enumerate() {
        let (f, sigma, se) = if k < n {
            (ldf[k], fit.development.sigma[k], fit.development.std_err[k])
        } else {
            (fit.tail.factor, fit.tail.sigma, fit.tail.std_err)
        };
        rows.push(vec![
            label,
            Value::number(f),
            Value::number(fit.cdf[k]),
            Value::number(sigma),
            Value::number(se),
        ]);
    }
    Ok(Grid::from_rows(rows))
}

/// Mack's exhibit: Origin, Latest, Ultimate, Reserve, Process SE,
/// Parameter SE, Mack SE and CV per origin, then a total row.
pub fn mack_summary(args: &[Grid]) -> Result<Grid> {
    let fit = mack_fit(args)?;
    let cl = &fit.chain_ladder;
    let labels = origin_labels(&args[3], cl.origins.len())?;
    let reserves = cl.reserves();
    let cv = |se: f64, reserve: f64| {
        if reserve > 0.0 {
            Value::number(se / reserve)
        } else {
            Value::Empty
        }
    };
    let mut rows = vec![
        [
            "Origin",
            "Latest",
            "Ultimate",
            "Reserve",
            "Process SE",
            "Parameter SE",
            "Mack SE",
            "CV",
        ]
        .map(Value::from)
        .to_vec(),
    ];
    for (i, label) in labels.into_iter().enumerate() {
        rows.push(vec![
            label,
            Value::number(cl.latest[i]),
            Value::number(cl.ultimate[i]),
            Value::number(reserves[i]),
            Value::number(fit.process_risk[i]),
            Value::number(fit.parameter_risk[i]),
            Value::number(fit.standard_error[i]),
            cv(fit.standard_error[i], reserves[i]),
        ]);
    }
    rows.push(vec![
        Value::from("Total"),
        Value::number(cl.latest.iter().sum()),
        Value::number(cl.total_ultimate()),
        Value::number(cl.total_reserve()),
        Value::number(fit.total_process_risk),
        Value::number(fit.total_parameter_risk),
        Value::number(fit.total_standard_error),
        cv(fit.total_standard_error, cl.total_reserve()),
    ]);
    Ok(Grid::from_rows(rows))
}

/// The most simulations `PRO.RES.ODP` runs: a recalculation should not hang
/// Excel for minutes.
pub const MAX_SIMS: usize = 1_000_000;

/// The percentiles `PRO.RES.ODP` reports when none are given.
pub const PERCENTILES: [f64; 4] = [0.75, 0.9, 0.95, 0.995];

/// An optional whole-number argument within `1..=max`.
pub(crate) fn count(grid: &Grid, name: &str, default: usize, max: usize) -> Result<usize> {
    match grid.as_scalar() {
        Some(v) if v.is_blank() => Ok(default),
        Some(Value::Number(x)) if x.fract() == 0.0 && *x >= 1.0 && *x <= max as f64 => {
            Ok(*x as usize)
        }
        _ => Err(format!("{name} must be a whole number from 1 to {max}")),
    }
}

/// The `seed` argument: a whole number from 0, default 0.
pub(crate) fn seed(grid: &Grid) -> Result<u64> {
    match grid.as_scalar() {
        Some(v) if v.is_blank() => Ok(0),
        Some(Value::Number(x)) if x.fract() == 0.0 && *x >= 0.0 && *x < 2f64.powi(53) => {
            Ok(*x as u64)
        }
        _ => Err("seed must be a whole number from 0".into()),
    }
}

/// The `percentiles` argument: probabilities strictly between 0 and 1, as
/// a row or a column; blanks are skipped.
pub(crate) fn percentiles(grid: &Grid) -> Result<Vec<f64>> {
    if grid.is_blank() {
        return Ok(PERCENTILES.to_vec());
    }
    if grid.rows != 1 && grid.columns != 1 {
        return Err("percentiles must be a row or a column".into());
    }
    grid.cells
        .iter()
        .filter(|v| !v.is_blank())
        .map(|v| match v {
            Value::Number(p) if *p > 0.0 && *p < 1.0 => Ok(*p),
            other => Err(format!(
                "percentiles must be probabilities between 0 and 1, such as 0.995, got {other:?}"
            )),
        })
        .collect()
}

/// The `process` argument: "gamma" (default) or "none" (parameter error
/// only).
pub(crate) fn process(grid: &Grid) -> Result<ProcessDistribution> {
    match text_option(grid, "process")?.as_deref() {
        None => Ok(ProcessDistribution::default()),
        Some(name) => ProcessDistribution::from_name(name)
            .ok_or_else(|| crate::unknown_name("process", name, ProcessDistribution::NAMES)),
    }
}

/// A percentile's column heading: "P99.5" for 0.995, in percent to four
/// decimals.
pub(crate) fn percentile_label(p: f64) -> String {
    let pct = format!("{:.4}", p * 100.0);
    format!("P{}", pct.trim_end_matches('0').trim_end_matches('.'))
}

/// The level itself in percent, every digit kept: the shortest decimal
/// that reads back as `p`, its point moved two places by hand, so no
/// multiplication rounds two levels together ("P50.00001" for 0.5000001).
fn exact_percentile_label(p: f64) -> String {
    let text = format!("{p}");
    let (sign, digits) = match text.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", text.as_str()),
    };
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    let fraction = format!("{fraction:0<2}");
    let (moved, rest) = fraction.split_at(2);
    let whole = format!("{whole}{moved}");
    let whole = whole.trim_start_matches('0');
    let whole = if whole.is_empty() { "0" } else { whole };
    let rest = rest.trim_end_matches('0');
    if rest.is_empty() {
        format!("P{sign}{whole}")
    } else {
        format!("P{sign}{whole}.{rest}")
    }
}

/// The headings of a list of percentile levels: [`percentile_label`]'s
/// ("P5", "P99.5"), except for a level whose heading another, different
/// level shares at four decimals: those show every digit of the level
/// ([`exact_percentile_label`]), so distinct levels have distinct
/// headings (0.5 and 0.5000001 are "P50" and "P50.00001").
pub(crate) fn percentile_labels(levels: &[f64]) -> Vec<String> {
    let short: Vec<String> = levels.iter().map(|&p| percentile_label(p)).collect();
    levels
        .iter()
        .zip(&short)
        .map(|(&p, label)| {
            let shared = levels
                .iter()
                .zip(&short)
                .any(|(&q, other)| other == label && q.to_bits() != p.to_bits());
            if shared {
                exact_percentile_label(p)
            } else {
                label.clone()
            }
        })
        .collect()
}

/// A bootstrap's exhibit: per origin, the chain-ladder reserve and the
/// simulated reserve's mean, SD, CV and `probabilities`' percentiles, then
/// the total, whose percentiles are of the simulated total.
pub(crate) fn bootstrap_exhibit(
    reserves: &PredictiveDistribution,
    cl: &ChainLadderFit,
    labels: Vec<Value>,
    probabilities: &[f64],
) -> Result<Grid> {
    let n = reserves.n_components();
    let draws = reserves.draw_matrix();
    let column = |j: usize| -> Vec<f64> { draws.iter().skip(j).step_by(n).copied().collect() };
    let stats = |s: &Sampled, reserve: f64| -> Result<Vec<Value>> {
        let (mean, sd) = (s.mean(), s.std_dev());
        let mut row = vec![
            Value::number(reserve),
            Value::number(mean),
            Value::number(sd),
            if mean > 0.0 {
                Value::number(sd / mean)
            } else {
                Value::Empty
            },
        ];
        for &p in probabilities {
            row.push(Value::number(s.quantile(p).map_err(|e| e.to_string())?));
        }
        Ok(row)
    };
    let mut header: Vec<Value> = ["Origin", "CL reserve", "Mean", "SD", "CV"]
        .map(Value::from)
        .to_vec();
    header.extend(
        percentile_labels(probabilities)
            .into_iter()
            .map(Value::Text),
    );
    let mut rows = vec![header];
    let cl_reserves = cl.reserves();
    for (j, label) in labels.into_iter().enumerate() {
        let s = Sampled::new(column(j)).map_err(|e| e.to_string())?;
        let mut row = vec![label];
        row.extend(stats(&s, cl_reserves[j])?);
        rows.push(row);
    }
    let mut total = vec![Value::from("Total")];
    total.extend(stats(reserves.total(), cl.total_reserve())?);
    rows.push(total);
    Ok(Grid::from_rows(rows))
}

/// A bootstrap's draws: a header of the origin labels and "Total", then
/// one row per simulation.
fn draws_table(reserves: &PredictiveDistribution, mut header: Vec<Value>) -> Grid {
    header.push(Value::from("Total"));
    let n = reserves.n_components();
    let mut rows = vec![header];
    for row in reserves.draw_matrix().chunks_exact(n) {
        let mut cells: Vec<Value> = row.iter().map(|&x| Value::number(x)).collect();
        cells.push(Value::number(row.iter().sum()));
        rows.push(cells);
    }
    Grid::from_rows(rows)
}

/// The ODP bootstrap of a triangle argument with its options; `sims` at
/// most `max`.
fn odp_fit(
    triangle_arg: &Grid,
    sims: &Grid,
    seed_arg: &Grid,
    tail_arg: &Grid,
    process_arg: &Grid,
    average_arg: &Grid,
    max: usize,
) -> Result<OdpBootstrapFit> {
    let options = [
        triangle_arg,
        sims,
        seed_arg,
        tail_arg,
        process_arg,
        average_arg,
    ];
    odp_fit_at(options, max, OdpBootstrap::default().cell_levels).map(|(_, fit)| fit)
}

/// [`odp_fit`] of `triangle, sims, seed, tail, process, average`, each
/// projected cell summarised at `cell_levels`, with the triangle it fits.
pub(crate) fn odp_fit_at(
    [
        triangle_arg,
        sims,
        seed_arg,
        tail_arg,
        process_arg,
        average_arg,
    ]: [&Grid; 6],
    max: usize,
    cell_levels: Vec<f64>,
) -> Result<(Triangle, OdpBootstrapFit)> {
    let tri = triangle(triangle_arg)?;
    let fit = odp_excluding(
        OdpBootstrap {
            n_sims: count(sims, "sims", 10_000, max)?,
            seed: seed(seed_arg)?,
            tail: tail(tail_arg)?,
            process: process(process_arg)?,
            cell_levels,
            ..OdpBootstrap::default()
        },
        average_arg,
    )?
    .fit(&tri, COLUMN)
    .map_err(|e| e.to_string())?;
    Ok((tri, fit))
}

/// The ODP bootstrap with the link-ratio exclusions of an `average`
/// argument, whose kind must be the volume average the ODP model is.
fn odp_excluding(boot: OdpBootstrap, average_arg: &Grid) -> Result<OdpBootstrap> {
    let dev = average(average_arg)?;
    if dev.average != Average::Volume {
        return Err(
            "the ODP bootstrap is the volume-weighted chain ladder: average's kind must be \"volume\" or blank"
                .into(),
        );
    }
    Ok(OdpBootstrap {
        n_periods: dev.n_periods,
        drop_high: dev.drop_high,
        drop_low: dev.drop_low,
        ..boot
    })
}

/// The ODP bootstrap exhibit: per origin, the chain-ladder reserve and the
/// simulated reserve's mean, standard deviation, CV and percentiles, then
/// the total, whose percentiles are of the simulated total (not the sum of
/// the origins'):
/// `PRO.RES.ODP(triangle, [sims], [seed], [percentiles], [tail], [process], [origins], [average])`.
pub fn odp_summary(args: &[Grid]) -> Result<Grid> {
    let probabilities = percentiles(&args[3])?;
    let fit = odp_fit(
        &args[0], &args[1], &args[2], &args[4], &args[5], &args[7], MAX_SIMS,
    )?;
    let labels = origin_labels(&args[6], fit.chain_ladder.origins.len())?;
    bootstrap_exhibit(&fit.reserves, &fit.chain_ladder, labels, &probabilities)
}

/// The most simulations `PRO.RES.ODP.SIMS` returns: each is a row of cells
/// Excel holds in memory (100,000 rows of 11 cells is about 35 MB), well
/// under its 1,048,576 rows.
pub const MAX_SIM_ROWS: usize = 100_000;

/// The ODP bootstrap's simulated reserves, one row per simulation: a
/// column per origin, then the total, under a header row of the origin
/// labels and "Total". The same `sims`, `seed`, `tail` and `process` give
/// the draws `PRO.RES.ODP` summarizes:
/// `PRO.RES.ODP.SIMS(triangle, [sims], [seed], [tail], [process], [origins], [average])`.
pub fn odp_sims(args: &[Grid]) -> Result<Grid> {
    let fit = odp_fit(
        &args[0],
        &args[1],
        &args[2],
        &args[3],
        &args[4],
        &args[6],
        MAX_SIM_ROWS,
    )?;
    let labels = origin_labels(&args[5], fit.chain_ladder.origins.len())?;
    Ok(draws_table(&fit.reserves, labels))
}

/// The `process` argument of Mack's bootstrap: "gamma" (default),
/// "lognormal", "residuals", "normal" or "none" (parameter error only).
fn mack_process(grid: &Grid) -> Result<MackProcess> {
    match text_option(grid, "process")?.as_deref() {
        None => Ok(MackProcess::default()),
        Some(name) => MackProcess::from_name(name)
            .ok_or_else(|| crate::unknown_name("process", name, MackProcess::NAMES)),
    }
}

/// Mack's bootstrap (England, Verrall and Wuthrich) of a triangle argument
/// with its options, centred residuals; `sims` at most `max`.
#[allow(clippy::too_many_arguments)]
fn mack_bootstrap_fit(
    triangle_arg: &Grid,
    sims: &Grid,
    seed_arg: &Grid,
    average_arg: &Grid,
    tail_arg: &Grid,
    process_arg: &Grid,
    sigma_arg: &Grid,
    max: usize,
) -> Result<MackBootstrapFit> {
    let options = [
        triangle_arg,
        sims,
        seed_arg,
        average_arg,
        tail_arg,
        process_arg,
        sigma_arg,
    ];
    mack_bootstrap_fit_at(options, max, MackBootstrap::default().cell_levels).map(|(_, fit)| fit)
}

/// [`mack_bootstrap_fit`] of `triangle, sims, seed, average, tail,
/// process, sigma`, each projected cell summarised at `cell_levels`, with
/// the triangle it fits.
pub(crate) fn mack_bootstrap_fit_at(
    [
        triangle_arg,
        sims,
        seed_arg,
        average_arg,
        tail_arg,
        process_arg,
        sigma_arg,
    ]: [&Grid; 7],
    max: usize,
    cell_levels: Vec<f64>,
) -> Result<(Triangle, MackBootstrapFit)> {
    let tri = triangle(triangle_arg)?;
    let fit = MackBootstrap {
        n_sims: count(sims, "sims", 10_000, max)?,
        seed: seed(seed_arg)?,
        process: mack_process(process_arg)?,
        development: Development {
            sigma_interpolation: sigma(sigma_arg)?,
            ..average(average_arg)?
        },
        tail: tail(tail_arg)?,
        cell_levels,
        ..MackBootstrap::default()
    }
    .fit(&tri, COLUMN)
    .map_err(|e| e.to_string())?;
    Ok((tri, fit))
}

/// Mack's bootstrap exhibit, laid out as `PRO.RES.ODP`'s:
/// `PRO.RES.MACK.BOOT(triangle, [sims], [seed], [percentiles], [average], [tail], [process], [origins], [sigma])`.
pub fn mack_bootstrap_summary(args: &[Grid]) -> Result<Grid> {
    let probabilities = percentiles(&args[3])?;
    let fit = mack_bootstrap_fit(
        &args[0], &args[1], &args[2], &args[4], &args[5], &args[6], &args[8], MAX_SIMS,
    )?;
    let cl = &fit.mack.chain_ladder;
    let labels = origin_labels(&args[7], cl.origins.len())?;
    bootstrap_exhibit(&fit.reserves, cl, labels, &probabilities)
}

/// Mack's bootstrap's simulated reserves, laid out as `PRO.RES.ODP.SIMS`':
/// `PRO.RES.MACK.BOOT.SIMS(triangle, [sims], [seed], [average], [tail], [process], [origins], [sigma])`.
pub fn mack_bootstrap_sims(args: &[Grid]) -> Result<Grid> {
    let fit = mack_bootstrap_fit(
        &args[0],
        &args[1],
        &args[2],
        &args[3],
        &args[4],
        &args[5],
        &args[7],
        MAX_SIM_ROWS,
    )?;
    let labels = origin_labels(&args[6], fit.mack.chain_ladder.origins.len())?;
    Ok(draws_table(&fit.reserves, labels))
}

/// The `exposure` argument: one positive number per origin, as a row or a
/// column.
fn exposure(grid: &Grid, origins: usize) -> Result<Vec<f64>> {
    if grid.cells.len() != origins || (grid.rows != 1 && grid.columns != 1) {
        return Err(format!(
            "exposure must be a row or column of {origins} values, one per triangle row"
        ));
    }
    grid.cells
        .iter()
        .enumerate()
        .map(|(i, v)| match v {
            Value::Number(x) if *x > 0.0 => Ok(*x),
            other => Err(format!(
                "exposure {} must be a positive number, got {other:?}",
                i + 1
            )),
        })
        .collect()
}

/// A required number argument.
pub(crate) fn number(grid: &Grid, name: &str) -> Result<f64> {
    match grid.as_scalar() {
        Some(Value::Number(x)) => Ok(*x),
        Some(v) if v.is_blank() => Err(format!("{name} is required")),
        _ => Err(format!("{name} must be a single number")),
    }
}

/// An optional number argument with a default.
pub(crate) fn number_or(grid: &Grid, name: &str, default: f64) -> Result<f64> {
    match grid.as_scalar() {
        Some(v) if v.is_blank() => Ok(default),
        _ => number(grid, name),
    }
}

/// The triangle and exposure arguments of an expected-loss method: the
/// values under [`COLUMN`] and the exposure under [`EXPOSURE`].
pub fn exposed_triangle(triangle_arg: &Grid, exposure_arg: &Grid) -> Result<Triangle> {
    let e = exposure(exposure_arg, triangle_arg.rows)?;
    triangle_with(triangle_arg, Some(&e))
}

/// The expected-loss methods' exhibit: Origin, Exposure, Latest, CDF,
/// A priori (the loss ratio applied), Ultimate and Reserve per origin, then
/// a total row.
fn expected_loss_exhibit(fit: &ExpectedLossFit, labels: Vec<Value>) -> Grid {
    let cl = &fit.chain_ladder;
    let reserves = fit.reserves();
    let mut rows = vec![
        [
            "Origin", "Exposure", "Latest", "CDF", "A priori", "Ultimate", "Reserve",
        ]
        .map(Value::from)
        .to_vec(),
    ];
    for (i, label) in labels.into_iter().enumerate() {
        rows.push(vec![
            label,
            Value::number(fit.exposure[i]),
            Value::number(cl.latest[i]),
            Value::number(cl.cdf[cl.latest_position[i]]),
            Value::number(fit.apriori[i]),
            Value::number(fit.ultimate[i]),
            Value::number(reserves[i]),
        ]);
    }
    rows.push(vec![
        Value::from("Total"),
        Value::number(fit.exposure.iter().sum()),
        Value::number(cl.latest.iter().sum()),
        Value::Empty,
        Value::Empty,
        Value::number(fit.total_ultimate()),
        Value::number(fit.total_reserve()),
    ]);
    Grid::from_rows(rows)
}

/// The chain ladder an expected-loss method takes its pattern from: its
/// `average` and `tail`, then `selected`, `kind`, `weight` and
/// `pattern_ages` from `args[selected_at..]`.
fn pattern(
    average_arg: &Grid,
    tail_arg: &Grid,
    args: &[Grid],
    selected_at: usize,
) -> Result<ChainLadder> {
    let [s, kind, weight, ages]: [&Grid; 4] = std::array::from_fn(|k| &args[selected_at + k]);
    Ok(ChainLadder {
        development: Development {
            pattern: selected(s, kind, weight, ages)?,
            ..average(average_arg)?
        },
        tail: tail(tail_arg)?,
    })
}

/// The `apriori` argument: one loss ratio for every origin, or a row or
/// column of `origins` loss ratios, one per triangle row (or per origin of
/// a diagonal), oldest first.
pub(crate) fn apriori(grid: &Grid, origins: usize) -> Result<Apriori> {
    if grid.cells.len() == 1 {
        return Ok(number(grid, "apriori")?.into());
    }
    if grid.rows != 1 && grid.columns != 1 || grid.cells.len() != origins {
        return Err(format!(
            "apriori must be one loss ratio or a row or column of {origins}, one per origin"
        ));
    }
    grid.cells
        .iter()
        .enumerate()
        .map(|(i, v)| match v {
            Value::Number(x) => Ok(*x),
            other => Err(format!("apriori {} must be a number, got {other:?}", i + 1)),
        })
        .collect::<Result<_>>()
        .map(Apriori::InOrder)
}

/// The expected loss method: exposure times the a priori loss ratio:
/// `PRO.RES.EL(triangle, exposure, apriori, [average], [tail], [origins], [selected], [kind], [weight], [pattern_ages])`.
pub fn expected_loss(args: &[Grid]) -> Result<Grid> {
    let (_, fit) = expected_loss_fit(args)?;
    let labels = origin_labels(&args[5], fit.chain_ladder.origins.len())?;
    Ok(expected_loss_exhibit(&fit, labels))
}

/// Bornhuetter-Ferguson: the latest plus the a priori ultimate's
/// unreported share:
/// `PRO.RES.BF(triangle, exposure, apriori, [average], [tail], [origins], [selected], [kind], [weight], [pattern_ages])`.
pub fn bornhuetter_ferguson(args: &[Grid]) -> Result<Grid> {
    let (_, fit) = bornhuetter_ferguson_fit(args)?;
    let labels = origin_labels(&args[5], fit.chain_ladder.origins.len())?;
    Ok(expected_loss_exhibit(&fit, labels))
}

/// Benktander: Bornhuetter-Ferguson iterated, each pass taking the last
/// ultimate as its a priori (1 is Bornhuetter-Ferguson):
/// `PRO.RES.BENKTANDER(triangle, exposure, apriori, [iterations], [average], [tail], [origins], [selected], [kind], [weight], [pattern_ages])`.
pub fn benktander(args: &[Grid]) -> Result<Grid> {
    let (_, fit) = benktander_fit(args)?;
    let labels = origin_labels(&args[6], fit.chain_ladder.origins.len())?;
    Ok(expected_loss_exhibit(&fit, labels))
}

/// Cape Cod (Stanard-Buhlmann): the a priori loss ratio estimated from the
/// triangle, trended and decayed by distance between origins:
/// `PRO.RES.CAPECOD(triangle, exposure, [trend], [decay], [average], [tail], [origins], [selected], [kind], [weight], [pattern_ages])`.
pub fn cape_cod(args: &[Grid]) -> Result<Grid> {
    let (_, fit) = cape_cod_fit(args)?;
    let labels = origin_labels(&args[6], fit.expected_loss.chain_ladder.origins.len())?;
    Ok(expected_loss_exhibit(&fit.expected_loss, labels))
}

/// The expected loss method's fit of `PRO.RES.EL`'s arguments, with the
/// triangle it fits.
pub(crate) fn expected_loss_fit(args: &[Grid]) -> Result<(Triangle, ExpectedLossFit)> {
    let tri = exposed_triangle(&args[0], &args[1])?;
    let fit = ExpectedLoss {
        apriori: apriori(&args[2], args[0].rows)?,
        chain_ladder: pattern(&args[3], &args[4], args, 6)?,
    }
    .fit(&tri, COLUMN, EXPOSURE)
    .map_err(|e| e.to_string())?;
    Ok((tri, fit))
}

/// Bornhuetter-Ferguson's fit of `PRO.RES.BF`'s arguments, with the
/// triangle it fits.
pub(crate) fn bornhuetter_ferguson_fit(args: &[Grid]) -> Result<(Triangle, ExpectedLossFit)> {
    let tri = exposed_triangle(&args[0], &args[1])?;
    let fit = BornhuetterFerguson {
        apriori: apriori(&args[2], args[0].rows)?,
        chain_ladder: pattern(&args[3], &args[4], args, 6)?,
    }
    .fit(&tri, COLUMN, EXPOSURE)
    .map_err(|e| e.to_string())?;
    Ok((tri, fit))
}

/// Benktander's fit of `PRO.RES.BENKTANDER`'s arguments, with the triangle
/// it fits.
pub(crate) fn benktander_fit(args: &[Grid]) -> Result<(Triangle, ExpectedLossFit)> {
    let tri = exposed_triangle(&args[0], &args[1])?;
    let fit = Benktander {
        apriori: apriori(&args[2], args[0].rows)?,
        n_iters: count(&args[3], "iterations", 1, 10_000)?,
        chain_ladder: pattern(&args[4], &args[5], args, 7)?,
    }
    .fit(&tri, COLUMN, EXPOSURE)
    .map_err(|e| e.to_string())?;
    Ok((tri, fit))
}

/// Cape Cod's fit of `PRO.RES.CAPECOD`'s arguments, with the triangle it
/// fits.
pub(crate) fn cape_cod_fit(args: &[Grid]) -> Result<(Triangle, CapeCodFit)> {
    let tri = exposed_triangle(&args[0], &args[1])?;
    let fit = CapeCod {
        trend: number_or(&args[2], "trend", 0.0)?,
        decay: number_or(&args[3], "decay", 1.0)?,
        chain_ladder: pattern(&args[4], &args[5], args, 7)?,
    }
    .fit(&tri, COLUMN, EXPOSURE)
    .map_err(|e| e.to_string())?;
    Ok((tri, fit))
}

/// Mack's model of a triangle argument with the chain-ladder options at
/// `args[1]` (average), `args[2]` (tail) and `args[4..9]` (selected, kind,
/// weight, sigma, pattern_ages).
pub(crate) fn mack_fit(args: &[Grid]) -> Result<MackFit> {
    let tri = triangle(&args[0])?;
    Mack {
        development: development_with(
            &args[1],
            [&args[4], &args[5], &args[6], &args[8]],
            &args[7],
        )?,
        tail: tail(&args[2])?,
        ..Mack::default()
    }
    .fit(&tri, COLUMN)
    .map_err(|e| e.to_string())
}

/// Merz and Wuthrich's one-year view of Mack's model: per origin the
/// reserve, the standard error of the claims development result in the
/// coming year (R's `CDR(1)S.E.`) and of the full run-off (Mack's), then
/// the total:
/// `PRO.RES.MACK.CDR(triangle, [average], [tail], [origins], [selected], [kind], [weight], [sigma], [pattern_ages])`.
pub fn mack_cdr(args: &[Grid]) -> Result<Grid> {
    let fit = mack_fit(args)?;
    let cdr = fit.claims_development_result().map_err(|e| e.to_string())?;
    let cl = &fit.chain_ladder;
    let labels = origin_labels(&args[3], cl.origins.len())?;
    let reserves = cl.reserves();
    let run_off = cdr.run_off_standard_error();
    let mut rows = vec![
        ["Origin", "Reserve", "CDR(1) SE", "Run-off SE"]
            .map(Value::from)
            .to_vec(),
    ];
    for (i, label) in labels.into_iter().enumerate() {
        rows.push(vec![
            label,
            Value::number(reserves[i]),
            Value::number(cdr.one_year_standard_error[i]),
            Value::number(run_off[i]),
        ]);
    }
    rows.push(vec![
        Value::from("Total"),
        Value::number(cl.total_reserve()),
        Value::number(cdr.total_one_year_standard_error),
        Value::number(fit.total_standard_error),
    ]);
    Ok(Grid::from_rows(rows))
}

/// The standard error of each origin's claims development result in each
/// future calendar year (R's `CDR(k)S.E.`), a column per year, then the
/// total's:
/// `PRO.RES.MACK.CDR.YEARS(triangle, [average], [tail], [origins], [selected], [kind], [weight], [sigma], [pattern_ages])`.
pub fn mack_cdr_years(args: &[Grid]) -> Result<Grid> {
    let fit = mack_fit(args)?;
    let cdr = fit.claims_development_result().map_err(|e| e.to_string())?;
    let labels = origin_labels(&args[3], cdr.origins.len())?;
    let years = cdr.by_calendar_year.len();
    let mut header = vec![Value::from("Origin")];
    header.extend((1..=years).map(|t| Value::Text(format!("Year {t}"))));
    let mut rows = vec![header];
    for (o, label) in labels.into_iter().enumerate() {
        let mut row = vec![label];
        row.extend(
            cdr.by_calendar_year
                .iter()
                .map(|year| Value::number(year[o])),
        );
        rows.push(row);
    }
    let mut total = vec![Value::from("Total")];
    total.extend(cdr.total_by_calendar_year.iter().map(|&x| Value::number(x)));
    rows.push(total);
    Ok(Grid::from_rows(rows))
}

/// The percentiles a simulated CDR exhibit reports when none are given:
/// the adverse tail (a negative CDR is adverse) and its mirror.
pub const CDR_PERCENTILES: [f64; 4] = [0.005, 0.05, 0.95, 0.995];

/// A simulated one-year exhibit: per origin the opening reserve and the
/// simulated claims development result's mean, SD and percentiles, then
/// the total, whose percentiles are of the simulated total CDR.
fn cdr_exhibit(
    cdr: &PredictiveDistribution,
    opening_reserve: &[f64],
    labels: Vec<Value>,
    probabilities: &[f64],
) -> Result<Grid> {
    let n = cdr.n_components();
    let draws = cdr.draw_matrix();
    let stats = |s: &Sampled, reserve: f64| -> Result<Vec<Value>> {
        let mut row = vec![
            Value::number(reserve),
            Value::number(s.mean()),
            Value::number(s.std_dev()),
        ];
        for &p in probabilities {
            row.push(Value::number(s.quantile(p).map_err(|e| e.to_string())?));
        }
        Ok(row)
    };
    let mut header: Vec<Value> = ["Origin", "Opening reserve", "Mean CDR", "SD"]
        .map(Value::from)
        .to_vec();
    header.extend(
        percentile_labels(probabilities)
            .into_iter()
            .map(Value::Text),
    );
    let mut rows = vec![header];
    for (j, label) in labels.into_iter().enumerate() {
        let column: Vec<f64> = draws.iter().skip(j).step_by(n).copied().collect();
        let s = Sampled::new(column).map_err(|e| e.to_string())?;
        let mut row = vec![label];
        row.extend(stats(&s, opening_reserve[j])?);
        rows.push(row);
    }
    let mut total = vec![Value::from("Total")];
    total.extend(stats(cdr.total(), opening_reserve.iter().sum())?);
    rows.push(total);
    Ok(Grid::from_rows(rows))
}

/// The `percentiles` argument of a CDR exhibit, [`CDR_PERCENTILES`] when
/// omitted.
fn cdr_percentiles(grid: &Grid) -> Result<Vec<f64>> {
    if grid.is_blank() {
        Ok(CDR_PERCENTILES.to_vec())
    } else {
        percentiles(grid)
    }
}

/// The ODP bootstrap's one-year view, re-reserving with the chain ladder
/// on each simulated year:
/// `PRO.RES.ODP.CDR(triangle, [sims], [seed], [percentiles], [tail], [process], [origins])`.
pub fn odp_cdr(args: &[Grid]) -> Result<Grid> {
    let tri = triangle(&args[0])?;
    let probabilities = cdr_percentiles(&args[3])?;
    let tail = tail(&args[4])?;
    let boot = odp_excluding(
        OdpBootstrap {
            n_sims: count(&args[1], "sims", 10_000, MAX_SIMS)?,
            seed: seed(&args[2])?,
            tail,
            process: process(&args[5])?,
            ..OdpBootstrap::default()
        },
        &args[7],
    )?;
    // Each simulated year is re-reserved on the same link ratios.
    let method = OneYearMethod::ChainLadder(ChainLadder {
        tail,
        development: average(&args[7])?,
    });
    let fit = boot
        .one_year(&tri, COLUMN, &method)
        .map_err(|e| e.to_string())?;
    let labels = origin_labels(&args[6], fit.opening_reserve.len())?;
    cdr_exhibit(&fit.cdr, &fit.opening_reserve, labels, &probabilities)
}

/// Mack's bootstrap's one-year view, re-reserving with the chain ladder
/// (the same average and sigma rule) on each simulated year:
/// `PRO.RES.MACK.BOOT.CDR(triangle, [sims], [seed], [percentiles], [average], [tail], [process], [origins], [sigma])`.
pub fn mack_bootstrap_cdr(args: &[Grid]) -> Result<Grid> {
    let tri = triangle(&args[0])?;
    let probabilities = cdr_percentiles(&args[3])?;
    let dev = Development {
        sigma_interpolation: sigma(&args[8])?,
        ..average(&args[4])?
    };
    let tail = tail(&args[5])?;
    let fit = MackBootstrap {
        n_sims: count(&args[1], "sims", 10_000, MAX_SIMS)?,
        seed: seed(&args[2])?,
        process: mack_process(&args[6])?,
        development: dev.clone(),
        tail,
        ..MackBootstrap::default()
    }
    .one_year(
        &tri,
        COLUMN,
        &OneYearMethod::ChainLadder(ChainLadder {
            development: dev,
            tail,
        }),
    )
    .map_err(|e| e.to_string())?;
    let labels = origin_labels(&args[7], fit.opening_reserve.len())?;
    cdr_exhibit(&fit.cdr, &fit.opening_reserve, labels, &probabilities)
}

/// The `curve` argument of Clark's methods: "loglogistic" (default) or
/// "weibull".
fn growth_curve(grid: &Grid) -> Result<GrowthCurve> {
    match text_option(grid, "curve")?.as_deref() {
        None => Ok(GrowthCurve::LogLogistic),
        Some(name) => GrowthCurve::from_name(name)
            .ok_or_else(|| crate::unknown_name("curve", name, GrowthCurve::NAMES)),
    }
}

/// The `max_age` argument: the age in months development stops at;
/// omitted (or "inf") develops to infinity, as R's `maxage = Inf`.
fn max_age(grid: &Grid) -> Result<Option<f64>> {
    match grid.as_scalar() {
        Some(v) if v.is_blank() => Ok(None),
        Some(Value::Text(s))
            if matches!(s.trim().to_ascii_lowercase().as_str(), "inf" | "unlimited") =>
        {
            Ok(None)
        }
        Some(Value::Number(x)) if *x > 0.0 => Ok(Some(*x)),
        _ => Err("max_age must be a positive age in months, or \"inf\"".into()),
    }
}

/// Clark's growth-curve fit: the LDF method without `exposure`, Cape Cod
/// with it.
fn clark_fit(
    triangle_arg: &Grid,
    exposure_arg: &Grid,
    curve: &Grid,
    max: &Grid,
) -> Result<ClarkFit> {
    let (curve, max_age) = (growth_curve(curve)?, max_age(max)?);
    if exposure_arg.is_blank() {
        let tri = triangle(triangle_arg)?;
        ClarkLdf { curve, max_age }.fit(&tri, COLUMN)
    } else {
        let tri = exposed_triangle(triangle_arg, exposure_arg)?;
        ClarkCapeCod { curve, max_age }.fit(&tri, COLUMN, EXPOSURE)
    }
    .map_err(|e| e.to_string())
}

/// Clark's exhibit (R's `ClarkLDF` and `ClarkCapeCod`): per origin the
/// latest, the ultimate, the reserve and its process, parameter and total
/// standard errors, then the total:
/// `PRO.RES.CLARK(triangle, [exposure], [curve], [max_age], [origins])`.
pub fn clark(args: &[Grid]) -> Result<Grid> {
    let fit = clark_fit(&args[0], &args[1], &args[2], &args[3])?;
    let cl = &fit.chain_ladder;
    let labels = origin_labels(&args[4], cl.origins.len())?;
    let reserves = fit.reserves();
    let mut rows = vec![
        [
            "Origin",
            "Latest",
            "Ultimate",
            "Reserve",
            "Process SE",
            "Parameter SE",
            "Total SE",
        ]
        .map(Value::from)
        .to_vec(),
    ];
    for (i, label) in labels.into_iter().enumerate() {
        rows.push(vec![
            label,
            Value::number(cl.latest[i]),
            Value::number(fit.ultimate[i]),
            Value::number(reserves[i]),
            Value::number(fit.process_risk[i]),
            Value::number(fit.parameter_risk[i]),
            Value::number(fit.standard_error[i]),
        ]);
    }
    rows.push(vec![
        Value::from("Total"),
        Value::number(cl.latest.iter().sum()),
        Value::number(fit.total_ultimate()),
        Value::number(fit.total_reserve()),
        Value::number(fit.total_process_risk),
        Value::number(fit.total_parameter_risk),
        Value::number(fit.total_standard_error),
    ]);
    Ok(Grid::from_rows(rows))
}

/// Clark's fitted parameters, a name and a value per row: the curve,
/// omega, theta, the expected loss ratio (Cape Cod only), the scale
/// (R's `sigma2`) and the number of incremental observations:
/// `PRO.RES.CLARK.PARAMS(triangle, [exposure], [curve], [max_age])`.
pub fn clark_params(args: &[Grid]) -> Result<Grid> {
    let fit = clark_fit(&args[0], &args[1], &args[2], &args[3])?;
    let curve = fit.curve.name();
    let mut rows = vec![
        vec![Value::from("Curve"), Value::from(curve)],
        vec![Value::from("Omega"), Value::number(fit.omega)],
        vec![Value::from("Theta"), Value::number(fit.theta)],
    ];
    if let Some(elr) = fit.elr {
        rows.push(vec![Value::from("ELR"), Value::number(elr)]);
    }
    rows.push(vec![Value::from("Scale"), Value::number(fit.scale)]);
    rows.push(vec![
        Value::from("Observations"),
        Value::Number(fit.n_observations as f64),
    ]);
    Ok(Grid::from_rows(rows))
}
