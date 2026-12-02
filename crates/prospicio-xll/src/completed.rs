//! Completed triangles on a sheet (`docs/design/xll.md`, decision 68;
//! `docs/design/reserving-v02.md`, decision 38): the grid of a reserving
//! fit with every future cell filled in, each observed cell the
//! triangle's own value and each projected row ending at the fit's
//! ultimate.
//!
//! Each function takes its model function's arguments, in the same order,
//! with the statistic to show; the simulated ones take the percentile
//! levels in place of the model function's `percentiles`. The grid comes
//! from `CompletedTriangle` of `prospicio-reserving`: this module reads
//! its arguments, calls the fit's `completed` and lays out one statistic.
//!
//! The layout is the triangle's: one row per origin, oldest first, one
//! column per age, youngest first, with a header row of the ages (in
//! months, 12, 24, ... as the sheet's ages are read) and a first column
//! of the origin labels. A fit with a tail factor other than 1 has one
//! more column, headed `Ult`, one development period past the oldest age,
//! where every row is at its ultimate. The top left cell names the
//! statistic, so a grid can be read on its own.

use prospicio_reserving::ChainLadder;
use prospicio_reserving::completed::{CellStatus, CompletedTriangle, DEFAULT_LEVELS};

use crate::reserving::{
    COLUMN, MAX_SIMS, benktander_fit, bornhuetter_ferguson_fit, cape_cod_fit, development_with,
    expected_loss_fit, mack_bootstrap_fit_at, mack_fit, odp_fit_at, origin_labels,
    percentile_labels, tail, text_option, triangle,
};
use crate::sheet::{Grid, Value};

type Result<T> = std::result::Result<T, String>;

/// What one grid shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Statistic {
    /// Each cell's cumulative value: the projection of a point estimate,
    /// the mean of a simulated model.
    Value,
    /// The cumulative value less the one at the age before.
    Incremental,
    /// The standard deviation of each projected cell's simulated value.
    StdDev,
    /// Each projected cell's analytic standard error (Mack's).
    StdErr,
    /// One grid per percentile level of each projected cell's simulated
    /// value.
    Percentile,
    /// `observed`, `projected` or `missing` per cell.
    Status,
}

const STATISTICS: &str = "statistic must be \"value\" (or \"mean\"), \"sd\", \"se\", \"percentile\", \"incremental\" or \"status\"";

/// The `statistic` argument: `"value"` (or `"mean"`, the default),
/// `"sd"`, `"se"`, `"percentile"`, `"incremental"` or `"status"`.
pub(crate) fn statistic(grid: &Grid) -> Result<Statistic> {
    let name = text_option(grid, "statistic").map_err(|_| STATISTICS.to_owned())?;
    Ok(match name.as_deref() {
        None | Some("value" | "mean") => Statistic::Value,
        Some("incremental") => Statistic::Incremental,
        Some("sd" | "std_dev" | "std dev") => Statistic::StdDev,
        Some("se" | "std_err" | "std err" | "rmsep") => Statistic::StdErr,
        Some("percentile" | "percentiles") => Statistic::Percentile,
        Some("status") => Statistic::Status,
        Some(_) => return Err(STATISTICS.into()),
    })
}

/// The `levels` argument: the percentile levels, as probabilities in a row
/// or a column (blanks skipped); 5%, 50% and 95% (the crate's
/// `DEFAULT_LEVELS`) when omitted or all blank. Each must be a number; the fit checks
/// that each is in `[0, 1]`.
pub(crate) fn levels(grid: &Grid) -> Result<Vec<f64>> {
    if grid.is_blank() {
        return Ok(DEFAULT_LEVELS.to_vec());
    }
    if grid.rows != 1 && grid.columns != 1 {
        return Err("levels must be a row or a column of probabilities".into());
    }
    let levels: Vec<f64> = grid
        .cells
        .iter()
        .filter(|v| !v.is_blank())
        .map(|v| match v {
            Value::Number(p) if p.is_finite() => Ok(*p),
            other => Err(format!(
                "levels must be probabilities from 0 to 1, such as 0.995, got {other:?}"
            )),
        })
        .collect::<Result<_>>()?;
    // A range of blank cells is omitted levels too.
    Ok(if levels.is_empty() {
        DEFAULT_LEVELS.to_vec()
    } else {
        levels
    })
}

/// The top left cell of a grid of `statistic`.
fn corner(statistic: Statistic, simulated: bool) -> &'static str {
    match statistic {
        Statistic::Value if simulated => "Mean",
        Statistic::Value => "Value",
        Statistic::Incremental => "Incremental",
        Statistic::StdDev => "SD",
        Statistic::StdErr => "SE",
        Statistic::Percentile => "",
        Statistic::Status => "Status",
    }
}

/// One grid under a header row of the ages, with the origin labels down
/// the first column and `cell` in each other cell.
fn layout(
    completed: &CompletedTriangle,
    corner: Value,
    labels: &[Value],
    cell: impl Fn(usize, usize) -> Value,
) -> Vec<Vec<Value>> {
    let last = completed.development.len() - 1;
    let mut header = vec![corner];
    header.extend(completed.development.iter().enumerate().map(|(j, &age)| {
        if completed.has_tail_age && j == last {
            Value::from("Ult")
        } else {
            Value::Number(f64::from(age))
        }
    }));
    let mut rows = vec![header];
    for (i, label) in labels.iter().enumerate() {
        let mut row = vec![label.clone()];
        row.extend((0..=last).map(|j| cell(i, j)));
        rows.push(row);
    }
    rows
}

fn number(x: Option<f64>) -> Value {
    x.map_or(Value::Empty, Value::number)
}

/// The grid of `statistic` of `completed`, with `labels` down the first
/// column; `simulated` heads the values "Mean" rather than "Value". The
/// percentiles are one grid per level, in the order of the levels, each
/// headed by its level ("P95"; every digit of it where two levels would
/// otherwise share a heading) and under the one before with a blank row
/// between.
pub(crate) fn sheet(
    completed: &CompletedTriangle,
    statistic: Statistic,
    labels: Vec<Value>,
    simulated: bool,
) -> Result<Grid> {
    let c = completed;
    let head = Value::from(corner(statistic, simulated));
    let rows = match statistic {
        Statistic::Value => layout(c, head, &labels, |i, j| number(c.get(i, j))),
        Statistic::Incremental => layout(c, head, &labels, |i, j| number(c.incremental(i, j))),
        Statistic::StdDev => {
            if c.spread.is_none() {
                return Err(NO_SPREAD.replace("{}", "sd"));
            }
            layout(c, head, &labels, |i, j| number(c.std_dev(i, j)))
        }
        Statistic::StdErr => {
            if c.prediction_error.is_none() {
                return Err(
                    "statistic \"se\" is the standard error of Mack's model per cell (PRO.RES.MACK.COMPLETED); this model has none: use \"sd\" for a simulated model".into(),
                );
            }
            layout(c, head, &labels, |i, j| number(c.rmsep(i, j)))
        }
        Statistic::Status => layout(c, head, &labels, |i, j| {
            Value::from(match c.status(i, j) {
                CellStatus::Observed => "observed",
                CellStatus::Projected => "projected",
                CellStatus::Missing => "missing",
            })
        }),
        Statistic::Percentile => {
            let Some(spread) = &c.spread else {
                return Err(NO_SPREAD.replace("{}", "percentile"));
            };
            let width = c.development.len() + 1;
            let mut rows = Vec::new();
            for (k, head) in percentile_labels(&spread.levels).into_iter().enumerate() {
                if k > 0 {
                    rows.push(vec![Value::Empty; width]);
                }
                let head = Value::Text(head);
                rows.extend(layout(c, head, &labels, |i, j| {
                    number(c.percentile(i, j, k))
                }));
            }
            rows
        }
    };
    Ok(Grid::from_rows(rows))
}

const NO_SPREAD: &str = "statistic \"{}\" needs a simulated model: the bootstraps' or the Bayesian fits' completed triangle";

// ---------------------------------------------------------------------------
// The point estimates.

/// The chain ladder's completed triangle:
/// `PRO.RES.CL.COMPLETED(triangle, [average], [tail], [origins],
/// [selected], [kind], [weight], [pattern_ages], [statistic])`, the
/// arguments of `PRO.RES.CL` and the statistic (`"value"`,
/// `"incremental"` or `"status"`).
pub fn cl_completed(args: &[Grid]) -> Result<Grid> {
    let statistic = statistic(&args[8])?;
    let tri = triangle(&args[0])?;
    let development = development_with(
        &args[1],
        [&args[4], &args[5], &args[6], &args[7]],
        &Grid::missing(),
    )?;
    let fit = ChainLadder {
        development,
        tail: tail(&args[2])?,
    }
    .fit(&tri, COLUMN)
    .map_err(|e| e.to_string())?;
    let completed = fit.completed(&tri, COLUMN).map_err(|e| e.to_string())?;
    let labels = origin_labels(&args[3], completed.origins.len())?;
    sheet(&completed, statistic, labels, false)
}

/// Mack's completed triangle, the chain ladder's with each projected
/// cell's standard error (`"se"`):
/// `PRO.RES.MACK.COMPLETED(triangle, [average], [tail], [origins],
/// [selected], [kind], [weight], [sigma], [pattern_ages], [statistic])`.
pub fn mack_completed(args: &[Grid]) -> Result<Grid> {
    let statistic = statistic(&args[9])?;
    let fit = mack_fit(args)?;
    let tri = triangle(&args[0])?;
    let completed = fit.completed(&tri, COLUMN).map_err(|e| e.to_string())?;
    let labels = origin_labels(&args[3], completed.origins.len())?;
    sheet(&completed, statistic, labels, false)
}

/// The completed triangle of an expected-loss method, whose reserve
/// emerges by the chain ladder's pattern, from the method's arguments
/// (`args[..at]`, origins at `origins`) and the statistic at `at`.
fn expected_loss_completed(
    args: &[Grid],
    at: usize,
    origins: usize,
    fit: impl FnOnce(
        &[Grid],
    ) -> Result<(
        prospicio_reserving::Triangle,
        prospicio_reserving::ExpectedLossFit,
    )>,
) -> Result<Grid> {
    let statistic = statistic(&args[at])?;
    let (tri, fit) = fit(args)?;
    let completed = fit.completed(&tri, COLUMN).map_err(|e| e.to_string())?;
    let labels = origin_labels(&args[origins], completed.origins.len())?;
    sheet(&completed, statistic, labels, false)
}

/// The expected loss method's completed triangle. An origin whose factor
/// to ultimate at its latest age is exactly 1 has no development left: its
/// later cells stay at the latest observed value, even where the method's
/// a priori ultimate (`PRO.RES.EL`'s) differs (`reserving-v02.md` decision
/// 38, item 4):
/// `PRO.RES.EL.COMPLETED(triangle, exposure, apriori, [average], [tail],
/// [origins], [selected], [kind], [weight], [pattern_ages], [statistic])`.
pub fn el_completed(args: &[Grid]) -> Result<Grid> {
    expected_loss_completed(args, 10, 5, expected_loss_fit)
}

/// Bornhuetter-Ferguson's completed triangle:
/// `PRO.RES.BF.COMPLETED(triangle, exposure, apriori, [average], [tail],
/// [origins], [selected], [kind], [weight], [pattern_ages], [statistic])`.
pub fn bf_completed(args: &[Grid]) -> Result<Grid> {
    expected_loss_completed(args, 10, 5, bornhuetter_ferguson_fit)
}

/// Benktander's completed triangle:
/// `PRO.RES.BENKTANDER.COMPLETED(triangle, exposure, apriori,
/// [iterations], [average], [tail], [origins], [selected], [kind],
/// [weight], [pattern_ages], [statistic])`.
pub fn benktander_completed(args: &[Grid]) -> Result<Grid> {
    expected_loss_completed(args, 11, 6, benktander_fit)
}

/// Cape Cod's completed triangle:
/// `PRO.RES.CAPECOD.COMPLETED(triangle, exposure, [trend], [decay],
/// [average], [tail], [origins], [selected], [kind], [weight],
/// [pattern_ages], [statistic])`.
pub fn capecod_completed(args: &[Grid]) -> Result<Grid> {
    let statistic = statistic(&args[11])?;
    let (tri, fit) = cape_cod_fit(args)?;
    let completed = fit.completed(&tri, COLUMN).map_err(|e| e.to_string())?;
    let labels = origin_labels(&args[6], completed.origins.len())?;
    sheet(&completed, statistic, labels, false)
}

// ---------------------------------------------------------------------------
// The bootstraps.

/// The ODP bootstrap's completed triangle, each projected cell the mean of
/// its simulated cumulative value, with its standard deviation and its
/// percentiles at `levels`:
/// `PRO.RES.ODP.COMPLETED(triangle, [sims], [seed], [levels], [tail],
/// [process], [origins], [average], [statistic])`, the arguments of
/// `PRO.RES.ODP` with `levels` for `percentiles`. The same `sims` and
/// `seed` give the simulations `PRO.RES.ODP` summarises, whatever the
/// levels.
pub fn odp_completed(args: &[Grid]) -> Result<Grid> {
    let statistic = statistic(&args[8])?;
    let levels = levels(&args[3])?;
    let options = [&args[0], &args[1], &args[2], &args[4], &args[5], &args[7]];
    let (tri, fit) = odp_fit_at(options, MAX_SIMS, levels.clone())?;
    let completed = fit
        .completed(&tri, COLUMN, &levels)
        .map_err(|e| e.to_string())?;
    let labels = origin_labels(&args[6], completed.origins.len())?;
    sheet(&completed, statistic, labels, true)
}

/// Mack's bootstrap's completed triangle, as `PRO.RES.ODP.COMPLETED`'s:
/// `PRO.RES.MACK.BOOT.COMPLETED(triangle, [sims], [seed], [levels],
/// [average], [tail], [process], [origins], [sigma], [statistic])`.
pub fn mack_boot_completed(args: &[Grid]) -> Result<Grid> {
    let statistic = statistic(&args[9])?;
    let levels = levels(&args[3])?;
    let options = [
        &args[0], &args[1], &args[2], &args[4], &args[5], &args[6], &args[8],
    ];
    let (tri, fit) = mack_bootstrap_fit_at(options, MAX_SIMS, levels.clone())?;
    let completed = fit
        .completed(&tri, COLUMN, &levels)
        .map_err(|e| e.to_string())?;
    let labels = origin_labels(&args[7], completed.origins.len())?;
    sheet(&completed, statistic, labels, true)
}
