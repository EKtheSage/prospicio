//! The outcome of the diagonals observed since a fit (`reserving-v02.md`
//! decision 40, #1388): per origin, the expected and the actual increment
//! from the opening valuation to the closing one, actual less expected, the
//! opening and closing ultimates and the claims development result, from
//! two completed triangles of one measure.

use prospicio_core::{Lag, Month, Period};

use super::{CellStatus, CompletedTriangle, err};
use crate::error::Result;
use crate::segments::FitTable;

/// What a reserving roll-forward reports per origin when new diagonals
/// come in: the increment the opening fit expected, the increment that
/// came, actual less expected, the opening and the closing ultimate and the
/// claims development result (CDR), with their totals. Made by
/// [`CompletedTriangle::diagonal_outcome`] from the opening fit's completed
/// triangle and the closing (refitted) one.
///
/// Signs: `actual_less_expected = actual - expected`, positive when more
/// came than expected (adverse); `cdr = opening_ultimate -
/// closing_ultimate`, as the library's one-year views have it, negative
/// when the ultimate rose (adverse). With `opening_reserve = opening
/// ultimate - opening latest` and `closing_reserve = closing ultimate -
/// closing latest`, `cdr = opening_reserve - actual - closing_reserve` for
/// every origin with an actual.
///
/// The rows are the opening triangle's origins, oldest first; an origin
/// the closing triangle adds (the newest) has no opening ultimate and is
/// left out, as in Merz and Wüthrich's CDR.
///
/// ```
/// use prospicio_reserving::{ChainLadder, DevelopmentColumn, Grain, Long, Month, Triangle};
///
/// let tri = |origin: &[i32], age: &[u32], paid: &[f64]| {
///     let origin: Vec<Month> = origin.iter().map(|&y| Month::january(y)).collect();
///     Triangle::from_long(&Long {
///         keys: &[],
///         origin: &origin,
///         development: DevelopmentColumn::Age(age),
///         values: &[("paid", paid)],
///         origin_grain: Grain::Year,
///         development_grain: Grain::Year,
///         cumulative: true,
///     })
/// };
/// let opening = tri(&[2020, 2020, 2021], &[12, 24, 12], &[100.0, 150.0, 200.0])?;
/// let closing = tri(
///     &[2020, 2020, 2021, 2021, 2022],
///     &[12, 24, 12, 24, 12],
///     &[100.0, 150.0, 200.0, 280.0, 300.0],
/// )?;
/// let cl = ChainLadder::default();
/// let before = cl.fit(&opening, "paid")?.completed(&opening, "paid")?;
/// let after = cl.fit(&closing, "paid")?.completed(&closing, "paid")?;
/// let outcome = before.diagonal_outcome(&after)?;
/// // 2021 was expected to pay 200 x (1.5 - 1) = 100 and paid 80.
/// assert_eq!(outcome.expected[1], 100.0);
/// assert_eq!(outcome.actual[1], 80.0);
/// assert_eq!(outcome.actual_less_expected[1], -20.0);
/// // Its ultimate fell from 300 to 280: a favourable CDR of 20.
/// assert_eq!(outcome.cdr[1], 20.0);
/// # Ok::<(), prospicio_reserving::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DiagonalOutcome {
    /// The measure column.
    pub column: String,
    /// The opening triangle's origins, oldest first; every per-origin
    /// vector follows them.
    pub origins: Vec<Period>,
    /// Each origin's latest age at the opening valuation, 0 for an origin
    /// the opening triangle does not observe (it starts from nothing).
    pub opening_age: Vec<Lag>,
    /// The age the increment runs to: the origin's latest age in the
    /// closing triangle, or with no actual the age it reaches at the
    /// closing valuation.
    pub closing_age: Vec<Lag>,
    /// Each origin's latest value at the opening valuation (0 for an
    /// origin with no observed cell).
    pub opening_latest: Vec<f64>,
    /// The increment the opening fit expected from `opening_age` to
    /// `closing_age`: its completed triangle's cell there less the opening
    /// latest value, or past the opening triangle's oldest age its ultimate
    /// less the latest value (the whole tail, 0 without one).
    pub expected: Vec<f64>,
    /// The closing triangle's latest value less the opening latest value;
    /// NaN where the closing triangle observes no later cell of the
    /// origin (no actual).
    pub actual: Vec<f64>,
    /// `actual - expected`; NaN with no actual.
    pub actual_less_expected: Vec<f64>,
    /// The opening fit's ultimate per origin.
    pub opening_ultimate: Vec<f64>,
    /// The closing fit's ultimate per origin.
    pub closing_ultimate: Vec<f64>,
    /// The claims development result, `opening_ultimate -
    /// closing_ultimate`.
    pub cdr: Vec<f64>,
    /// The sum of `expected` over the origins with an actual, so that the
    /// totals of actual, expected and actual less expected agree.
    pub total_expected: f64,
    /// The sum of `actual` over the origins with an actual.
    pub total_actual: f64,
    /// `total_actual - total_expected`.
    pub total_actual_less_expected: f64,
    /// The sum of the opening ultimates.
    pub total_opening_ultimate: f64,
    /// The sum of the closing ultimates.
    pub total_closing_ultimate: f64,
    /// The sum of the CDRs, `total_opening_ultimate -
    /// total_closing_ultimate`.
    pub total_cdr: f64,
}

/// An origin's latest observed age and value, `None` with no observed cell.
fn latest(t: &CompletedTriangle, o: usize) -> Option<(Lag, f64)> {
    let d = t.latest_position[o];
    match t.status(o, d) {
        CellStatus::Observed => Some((t.development[d], t.get(o, d)?)),
        _ => None,
    }
}

/// The valuation month of a cell of `origin` at `age`.
fn valuation(origin: Period, age: Lag) -> Month {
    origin.start().add_months(i64::from(age) - 1)
}

/// The latest valuation of any observed cell of `t`.
fn latest_valuation(t: &CompletedTriangle, which: &str) -> Result<Month> {
    (0..t.origins.len())
        .filter_map(|o| Some(valuation(t.origins[o], latest(t, o)?.0)))
        .max()
        .ok_or_else(|| err(format!("the {which} triangle observes no cell")))
}

impl CompletedTriangle {
    /// The outcome of the diagonals observed between this completed
    /// triangle (the opening fit's) and `closing`, the completed triangle
    /// of a fit of the same measure on the triangle valued later
    /// (`reserving-v02.md` decision 40). Origins are matched by period and
    /// cells by age, so the closing triangle may add an origin and an age.
    ///
    /// For each opening origin the increment runs from its opening latest
    /// age to its closing latest age (one development period for an annual
    /// roll-forward of an annual triangle, more for a longer step). The
    /// expected increment is the opening completed triangle's cell at the
    /// closing age less the opening latest value, so a method with its own
    /// ultimate expects its reserve to emerge by its pattern (decision 38).
    /// Past the opening triangle's oldest age the opening ultimate is
    /// expected: the oldest origin without a tail expects 0, and with a
    /// tail the whole tail in the one step, as the one-year bootstrap takes
    /// it (an upper bound on one year's tail development).
    ///
    /// An origin the closing triangle observes at no later age than the
    /// opening one (the oldest origin when the closing triangle adds no
    /// age, or a missing cell) has no actual: `actual` and
    /// `actual_less_expected` are NaN, `expected` runs to the age it
    /// reaches at the closing valuation, and the totals of actual and
    /// expected leave it out. Its CDR is still defined.
    ///
    /// The actual increment is measured from the opening triangle's latest
    /// value, so a closing triangle that restates an earlier cell puts the
    /// restatement in the actual. For a method with a distribution the
    /// ultimates and the expected cells are means of the simulations.
    ///
    /// Errors: the two columns differ, an opening origin is missing from
    /// the closing triangle or observed there at an earlier age or at none, the
    /// closing triangle is not valued after the opening one, or a closing
    /// age falls between two ages of the opening triangle.
    pub fn diagonal_outcome(&self, closing: &CompletedTriangle) -> Result<DiagonalOutcome> {
        if self.column != closing.column {
            return Err(err(format!(
                "the opening triangle is of {} and the closing one of {}: give both of one measure",
                self.column, closing.column
            )));
        }
        let opened = latest_valuation(self, "opening")?;
        let closed = latest_valuation(closing, "closing")?;
        if closed <= opened {
            return Err(err(format!(
                "the closing triangle is valued at {closed}, not after the opening one at {opened}"
            )));
        }
        // The ages past which the opening rows are at their ultimate: the
        // last age, or the oldest one before a tail age.
        let oldest = self.development[self.development.len() - 1 - usize::from(self.has_tail_age)];
        let n = self.origins.len();
        let mut out = DiagonalOutcome {
            column: self.column.clone(),
            origins: self.origins.clone(),
            opening_age: Vec::with_capacity(n),
            closing_age: Vec::with_capacity(n),
            opening_latest: Vec::with_capacity(n),
            expected: Vec::with_capacity(n),
            actual: Vec::with_capacity(n),
            actual_less_expected: Vec::with_capacity(n),
            opening_ultimate: self.ultimate.clone(),
            closing_ultimate: Vec::with_capacity(n),
            cdr: Vec::with_capacity(n),
            total_expected: 0.0,
            total_actual: 0.0,
            total_actual_less_expected: 0.0,
            total_opening_ultimate: 0.0,
            total_closing_ultimate: 0.0,
            total_cdr: 0.0,
        };
        for (o, &origin) in self.origins.iter().enumerate() {
            let c = closing
                .origins
                .iter()
                .position(|&p| p == origin)
                .ok_or_else(|| {
                    err(format!(
                        "origin {origin} of the opening triangle is not in the closing one"
                    ))
                })?;
            let opening_latest = latest(self, o);
            let (age0, latest0) = opening_latest.unwrap_or((0, 0.0));
            let (age1, actual) = match latest(closing, c) {
                Some((age, _)) if age < age0 => {
                    return Err(err(format!(
                        "origin {origin} is observed at {age0} months in the opening triangle \
                         but only at {age} in the closing one"
                    )));
                }
                None if opening_latest.is_some() => {
                    return Err(err(format!(
                        "origin {origin} is observed at {age0} months in the opening triangle \
                         but at no age in the closing one"
                    )));
                }
                Some((age, value)) if age > age0 => (age, value - latest0),
                _ => {
                    let months = closed.months_since(origin.start()) + 1;
                    (Lag::try_from(months).unwrap_or(0), f64::NAN)
                }
            };
            let between = || {
                err(format!(
                    "origin {origin} runs to {age1} months, which is between two ages of the \
                     opening triangle ({:?})",
                    self.development
                ))
            };
            let expected = if age1 > oldest {
                self.ultimate[o] - latest0
            } else {
                let d = self
                    .development
                    .iter()
                    .position(|&a| a == age1)
                    .ok_or_else(between)?;
                self.get(o, d).map_or(f64::NAN, |v| v - latest0)
            };
            out.opening_age.push(age0);
            out.closing_age.push(age1);
            out.opening_latest.push(latest0);
            out.expected.push(expected);
            out.actual.push(actual);
            out.actual_less_expected.push(actual - expected);
            out.closing_ultimate.push(closing.ultimate[c]);
            out.cdr.push(self.ultimate[o] - closing.ultimate[c]);
            if !actual.is_nan() {
                out.total_expected += expected;
                out.total_actual += actual;
            }
        }
        out.total_actual_less_expected = out.total_actual - out.total_expected;
        out.total_opening_ultimate = out.opening_ultimate.iter().sum();
        out.total_closing_ultimate = out.closing_ultimate.iter().sum();
        out.total_cdr = out.total_opening_ultimate - out.total_closing_ultimate;
        Ok(out)
    }
}

impl DiagonalOutcome {
    /// One row per origin: `origin`, then `opening_age`, `closing_age`,
    /// `opening_latest`, `expected`, `actual`, `actual_less_expected`,
    /// `opening_ultimate`, `closing_ultimate` and `cdr` (NaN where the
    /// field is).
    pub fn to_long(&self) -> FitTable {
        let ages = |a: &[Lag]| a.iter().map(|&x| f64::from(x)).collect();
        let values = vec![
            ("opening_age", ages(&self.opening_age)),
            ("closing_age", ages(&self.closing_age)),
            ("opening_latest", self.opening_latest.clone()),
            ("expected", self.expected.clone()),
            ("actual", self.actual.clone()),
            ("actual_less_expected", self.actual_less_expected.clone()),
            ("opening_ultimate", self.opening_ultimate.clone()),
            ("closing_ultimate", self.closing_ultimate.clone()),
            ("cdr", self.cdr.clone()),
        ];
        FitTable {
            keys: Vec::new(),
            origin: Some(self.origins.clone()),
            age: None,
            values: values
                .into_iter()
                .map(|(n, v)| (n.to_string(), v))
                .collect(),
        }
    }
}
