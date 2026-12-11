//! The completed triangle of a fit (`reserving-v02.md` decision 38, #1245,
//! #1253): `completed()` on the chain ladder, Mack, the expected-loss
//! methods, the ODP and Mack bootstraps and the Bayesian ODP chain ladder
//! (#1247), and over segments and of latest valuations `completed()` with
//! the segment's keys and `completed_frame()` (#1250).

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_reserving::{
    CellStatus, CompletedTriangle as CompletedInner, DiagonalOutcome as DiagonalOutcomeInner,
    SegmentFits,
};

use prospicio_reserving::bayes::CompartmentalResponse;

use crate::odp_glm::OdpGlmFit;
use crate::reserving::{
    BayesBfFit, BayesBfNormalisedFit, BayesOdpFit, BayesOdpFits, CapeCodFit, ChainLadderFit,
    ClarkFit, CompartmentalFit, CompartmentalFits, ExpectedLossFit, HierarchicalBfFit,
    LatestDiagonals, MackBootstrapFit, MackFit, MeyersFit, MeyersFits, MunichFit, OdpBootstrapFit,
    PaidIncurredFit, Triangle, choice, fit_table, to_r,
};

/// A fit's completed triangle of one segment and measure. Grids are
/// row-major over origin x development, NaN where a cell has no value.
#[extendr]
pub(crate) struct CompletedTriangle {
    inner: CompletedInner,
}

impl CompletedTriangle {
    fn grid(&self, f: impl Fn(usize, usize) -> Option<f64>) -> Vec<f64> {
        let nd = self.inner.development.len();
        (0..self.inner.origins.len())
            .flat_map(|o| (0..nd).map(move |d| (o, d)))
            .map(|(o, d)| f(o, d).unwrap_or(f64::NAN))
            .collect()
    }
}

#[extendr]
impl CompletedTriangle {
    fn column(&self) -> String {
        self.inner.column.clone()
    }

    fn origins(&self) -> Vec<String> {
        self.inner.origins.iter().map(ToString::to_string).collect()
    }

    fn development(&self) -> Vec<i32> {
        self.inner.development.iter().map(|&a| a as i32).collect()
    }

    fn has_tail_age(&self) -> bool {
        self.inner.has_tail_age
    }

    /// Each origin's latest observed position, from 1.
    fn latest_position(&self) -> Vec<i32> {
        self.inner
            .latest_position
            .iter()
            .map(|&p| p as i32 + 1)
            .collect()
    }

    fn values(&self) -> Vec<f64> {
        self.grid(|o, d| self.inner.get(o, d))
    }

    fn status(&self) -> Vec<String> {
        let nd = self.inner.development.len();
        (0..self.inner.origins.len())
            .flat_map(|o| (0..nd).map(move |d| (o, d)))
            .map(|(o, d)| {
                match self.inner.status(o, d) {
                    CellStatus::Observed => "observed",
                    CellStatus::Projected => "projected",
                    CellStatus::Missing => "missing",
                }
                .to_string()
            })
            .collect()
    }

    fn incremental(&self) -> Vec<f64> {
        self.grid(|o, d| self.inner.incremental(o, d))
    }

    fn ultimate(&self) -> Vec<f64> {
        self.inner.ultimate.clone()
    }

    fn reserves(&self) -> Vec<f64> {
        self.inner.reserves()
    }

    /// The percentile levels, `NULL` from a point estimate.
    fn levels(&self) -> Nullable<Vec<f64>> {
        match &self.inner.spread {
            Some(s) => Nullable::NotNull(s.levels.clone()),
            None => Nullable::Null,
        }
    }

    /// The number of simulations, `NULL` from a point estimate.
    fn n_sims(&self) -> Nullable<i32> {
        match &self.inner.spread {
            Some(s) => Nullable::NotNull(s.n_sims as i32),
            None => Nullable::Null,
        }
    }

    /// The projected cells' standard deviations, `NULL` from a point
    /// estimate.
    fn std_dev(&self) -> Nullable<Vec<f64>> {
        match &self.inner.spread {
            Some(_) => Nullable::NotNull(self.grid(|o, d| self.inner.std_dev(o, d))),
            None => Nullable::Null,
        }
    }

    /// The projected cells' analytic prediction errors, `NULL` from a model
    /// without them.
    fn prediction_error(&self) -> Nullable<Vec<f64>> {
        match &self.inner.prediction_error {
            Some(_) => Nullable::NotNull(self.grid(|o, d| self.inner.rmsep(o, d))),
            None => Nullable::Null,
        }
    }

    /// The projected cells' percentiles, cell by cell (row-major) and level
    /// by level within a cell; `NULL` from a point estimate.
    fn percentiles(&self) -> Nullable<Vec<f64>> {
        let Some(spread) = &self.inner.spread else {
            return Nullable::Null;
        };
        let nd = self.inner.development.len();
        let nl = spread.levels.len();
        Nullable::NotNull(
            (0..self.inner.origins.len())
                .flat_map(|o| (0..nd).flat_map(move |d| (0..nl).map(move |q| (o, d, q))))
                .map(|(o, d, q)| self.inner.percentile(o, d, q).unwrap_or(f64::NAN))
                .collect(),
        )
    }

    fn long_table(&self) -> List {
        fit_table(self.inner.to_long())
    }

    fn text(&self, max_rows: i32, max_cols: i32) -> String {
        self.inner
            .to_text(max_rows.max(0) as usize, max_cols.max(0) as usize)
    }

    fn html(&self, max_rows: i32, max_cols: i32) -> String {
        self.inner
            .to_html(max_rows.max(0) as usize, max_cols.max(0) as usize)
    }

    /// The outcome of the diagonals observed between this completed
    /// triangle (the opening fit's) and `closing`, the refitted one
    /// (`reserving-v02.md` decision 40, #1388).
    fn diagonal_outcome(&self, closing: &CompletedTriangle) -> Result<DiagonalOutcome> {
        Ok(DiagonalOutcome {
            inner: self.inner.diagonal_outcome(&closing.inner).map_err(to_r)?,
        })
    }
}

/// Per origin, the expected and actual increments, actual less expected,
/// the opening and closing ultimates and the claims development result
/// between two completed triangles (`reserving-v02.md` decision 40).
#[extendr]
pub(crate) struct DiagonalOutcome {
    inner: DiagonalOutcomeInner,
}

#[extendr]
impl DiagonalOutcome {
    fn column(&self) -> String {
        self.inner.column.clone()
    }

    fn origins(&self) -> Vec<String> {
        self.inner.origins.iter().map(ToString::to_string).collect()
    }

    fn opening_age(&self) -> Vec<i32> {
        self.inner.opening_age.iter().map(|&a| a as i32).collect()
    }

    fn closing_age(&self) -> Vec<i32> {
        self.inner.closing_age.iter().map(|&a| a as i32).collect()
    }

    fn opening_latest(&self) -> Vec<f64> {
        self.inner.opening_latest.clone()
    }

    fn expected(&self) -> Vec<f64> {
        self.inner.expected.clone()
    }

    fn actual(&self) -> Vec<f64> {
        self.inner.actual.clone()
    }

    fn actual_less_expected(&self) -> Vec<f64> {
        self.inner.actual_less_expected.clone()
    }

    fn opening_ultimate(&self) -> Vec<f64> {
        self.inner.opening_ultimate.clone()
    }

    fn closing_ultimate(&self) -> Vec<f64> {
        self.inner.closing_ultimate.clone()
    }

    fn cdr(&self) -> Vec<f64> {
        self.inner.cdr.clone()
    }

    /// The totals: expected, actual and actual less expected over the
    /// origins with an actual; the ultimates and the CDR over every origin.
    fn totals(&self) -> Vec<f64> {
        let i = &self.inner;
        vec![
            i.total_expected,
            i.total_actual,
            i.total_actual_less_expected,
            i.total_opening_ultimate,
            i.total_closing_ultimate,
            i.total_cdr,
        ]
    }

    fn long_table(&self) -> List {
        fit_table(self.inner.to_long())
    }
}

pub(crate) fn wrap(
    inner: prospicio_reserving::Result<CompletedInner>,
) -> Result<CompletedTriangle> {
    Ok(CompletedTriangle {
        inner: inner.map_err(to_r)?,
    })
}

/// Every segment's completed triangle of a fit over segments
/// (`reserving-v02.md` decision 38 item 20, #1250), labelled as the fits.
#[extendr]
pub(crate) struct CompletedTriangles {
    inner: SegmentFits<CompletedInner>,
}

#[extendr]
impl CompletedTriangles {
    fn n_segments(&self) -> i32 {
        self.inner.len() as i32
    }

    /// The completed triangle of segment `i`, from 1.
    fn get(&self, i: i32) -> Result<CompletedTriangle> {
        let at = usize::try_from(i - 1)
            .ok()
            .filter(|&at| at < self.inner.len())
            .ok_or_else(|| Error::Other(format!("no segment {i}")))?;
        Ok(CompletedTriangle {
            inner: self.inner.fits[at].clone(),
        })
    }

    /// One long table of every segment's cells, with the key columns.
    fn long_table(&self) -> List {
        fit_table(self.inner.to_long())
    }
}

/// Every segment's completed triangle of a fit of `n` segments; unless
/// `all`, the fit must have one segment, as `completed()` takes one.
fn segments(
    n: usize,
    all: bool,
    completed: impl FnOnce() -> prospicio_reserving::Result<SegmentFits<CompletedInner>>,
) -> Result<CompletedTriangles> {
    if !all && n != 1 {
        return Err(Error::Other(format!(
            "completed() needs a fit of one segment, and this one has {n} segments; name the \
             segment by key (lob = \"a\"), choose one with segment(), or take every segment's \
             with completed_frame()"
        )));
    }
    Ok(CompletedTriangles {
        inner: completed().map_err(to_r)?,
    })
}

#[extendr]
fn completed_chain_ladder_rust(
    fit: &ChainLadderFit,
    triangle: &Triangle,
    column: &str,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.len(), all, || {
        fit.inner.completed_segments(&triangle.inner, column)
    })
}

#[extendr]
fn completed_mack_rust(
    fit: &MackFit,
    triangle: &Triangle,
    column: &str,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.len(), all, || {
        fit.inner.completed_segments(&triangle.inner, column)
    })
}

#[extendr]
fn completed_clark_rust(
    fit: &ClarkFit,
    triangle: &Triangle,
    column: &str,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.len(), all, || {
        fit.inner.completed_segments(&triangle.inner, column)
    })
}

#[extendr]
fn completed_munich_rust(
    fit: &MunichFit,
    triangle: &Triangle,
    column: &str,
    response: &str,
    all: bool,
) -> Result<CompletedTriangles> {
    let paid = match response {
        "paid" => true,
        "incurred" => false,
        other => {
            return Err(Error::Other(format!(
                "response must be \"paid\" or \"incurred\", not {other:?}"
            )));
        }
    };
    let fits = &fit.inner;
    segments(fits.len(), all, || {
        if paid {
            fits.completed_paid_segments(&triangle.inner, column)
        } else {
            fits.completed_incurred_segments(&triangle.inner, column)
        }
    })
}

#[extendr]
fn completed_paid_incurred_rust(
    fit: &PaidIncurredFit,
    triangle: &Triangle,
    column: &str,
    response: &str,
) -> Result<CompletedTriangle> {
    wrap(match response {
        "paid" => fit.inner.completed(&triangle.inner, column),
        "incurred" => fit.inner.completed_incurred(&triangle.inner, column),
        other => {
            return Err(Error::Other(format!(
                "response must be \"paid\" or \"incurred\", not {other:?}"
            )));
        }
    })
}

#[extendr]
fn completed_expected_loss_rust(
    fit: &ExpectedLossFit,
    triangle: &Triangle,
    column: &str,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.len(), all, || {
        fit.inner.completed_segments(&triangle.inner, column)
    })
}

#[extendr]
fn completed_cape_cod_rust(
    fit: &CapeCodFit,
    triangle: &Triangle,
    column: &str,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.len(), all, || {
        fit.inner.completed_segments(&triangle.inner, column)
    })
}

#[extendr]
fn completed_odp_bootstrap_rust(
    fit: &OdpBootstrapFit,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.segments.len(), all, || {
        fit.inner
            .completed_segments(&triangle.inner, column, &levels)
    })
}

#[extendr]
fn completed_mack_bootstrap_rust(
    fit: &MackBootstrapFit,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.segments.len(), all, || {
        fit.inner
            .completed_segments(&triangle.inner, column, &levels)
    })
}

#[extendr]
fn completed_bayes_odp_rust(
    fit: &BayesOdpFit,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
) -> Result<CompletedTriangle> {
    wrap(fit.inner.completed(&triangle.inner, column, &levels))
}

#[extendr]
fn completed_bayes_odp_segments_rust(
    fit: &BayesOdpFits,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.segments.len(), all, || {
        fit.inner
            .completed_segments(&triangle.inner, column, &levels)
    })
}

#[extendr]
fn completed_bayes_bf_rust(
    fit: &BayesBfFit,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
) -> Result<CompletedTriangle> {
    wrap(fit.inner.completed(&triangle.inner, column, &levels))
}

#[extendr]
fn completed_bayes_bf_normalised_rust(
    fit: &BayesBfNormalisedFit,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
) -> Result<CompletedTriangle> {
    wrap(fit.inner.completed(&triangle.inner, column, &levels))
}

#[extendr]
fn completed_meyers_rust(
    fit: &MeyersFit,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
) -> Result<CompletedTriangle> {
    wrap(fit.inner.completed(&triangle.inner, column, &levels))
}

#[extendr]
fn completed_meyers_segments_rust(
    fit: &MeyersFits,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.segments.len(), all, || {
        fit.inner
            .completed_segments(&triangle.inner, column, &levels)
    })
}

/// The completed triangle of one program of a hierarchical BF: `triangle`
/// is that program's, or with `program` (its label) the fit's whole one.
#[extendr]
fn completed_hierarchical_bf_rust(
    fit: &HierarchicalBfFit,
    triangle: &Triangle,
    column: &str,
    program: Nullable<String>,
    levels: Vec<f64>,
) -> Result<CompletedTriangle> {
    let tri = match program {
        Nullable::NotNull(name) => {
            let found = fit
                .inner
                .programs
                .iter()
                .find(|p| p.label.to_string() == name)
                .ok_or_else(|| Error::Other(format!("{name:?} is none of the fit's programs")))?;
            let parts: Vec<[&str; 1]> = found.label.parts().iter().map(|p| [p.as_str()]).collect();
            let conditions: Vec<(&str, &[&str])> = triangle
                .inner
                .key_names()
                .iter()
                .zip(&parts)
                .map(|(k, v)| (k.as_str(), &v[..]))
                .collect();
            triangle.inner.select(&conditions).map_err(to_r)?
        }
        Nullable::Null => triangle.inner.clone(),
    };
    wrap(fit.inner.completed(&tri, column, &levels))
}

/// The completed triangle of an ODP GLM (or an APC GLM's): the point
/// estimate with its prediction errors, or with `simulate` the spread of
/// `n_sims` simulations at `levels` too.
#[extendr]
fn completed_odp_glm_rust(
    fit: &OdpGlmFit,
    triangle: &Triangle,
    column: &str,
    simulate: bool,
    levels: Vec<f64>,
    n_sims: f64,
    seed: f64,
) -> Result<CompletedTriangle> {
    if !simulate {
        return wrap(fit.inner.completed(&triangle.inner, column));
    }
    let n_sims = crate::whole(n_sims, "n_sims")? as usize;
    let seed = crate::whole(seed, "seed")?;
    wrap(
        fit.inner
            .completed_simulated(&triangle.inner, column, &levels, n_sims, seed),
    )
}

/// Every segment's completed triangle of a chain ladder fitted to a
/// latest valuation, on the fit's grid with each origin's latest value
/// its only observed cell; unless `all`, of a fit of one segment.
#[extendr]
fn completed_diagonal_chain_ladder_rust(
    fit: &ChainLadderFit,
    diagonal: &LatestDiagonals,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.len(), all, || {
        fit.inner.completed_diagonal_segments(&diagonal.inner)
    })
}

/// The same for an expected-loss method fitted to a latest valuation.
#[extendr]
fn completed_diagonal_expected_loss_rust(
    fit: &ExpectedLossFit,
    diagonal: &LatestDiagonals,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.len(), all, || {
        fit.inner.completed_diagonal_segments(&diagonal.inner)
    })
}

/// The same for Cape Cod fitted to a latest valuation.
#[extendr]
fn completed_diagonal_cape_cod_rust(
    fit: &CapeCodFit,
    diagonal: &LatestDiagonals,
    all: bool,
) -> Result<CompletedTriangles> {
    segments(fit.inner.len(), all, || {
        fit.inner.completed_diagonal_segments(&diagonal.inner)
    })
}

/// A compartmental response by name.
fn compartmental_response(response: &str) -> Result<CompartmentalResponse> {
    match response {
        "paid" => Ok(CompartmentalResponse::Paid),
        "outstanding" | "incurred" | "second" => Ok(CompartmentalResponse::Second),
        _ => Err(Error::Other(format!(
            "response {response:?} is none of \"paid\", \"outstanding\", \"incurred\" and \
             \"second\""
        ))),
    }
}

/// The response a compartmental completed triangle is asked for by name,
/// and a check that a second response named `outstanding` or `incurred`
/// is the fit's.
fn compartmental(
    response: &str,
    completed: impl FnOnce(CompartmentalResponse) -> prospicio_reserving::Result<CompletedInner>,
) -> Result<CompletedTriangle> {
    let which = compartmental_response(response)?;
    let triangle = wrap(completed(which))?;
    let column = &triangle.inner.column;
    if matches!(response, "outstanding" | "incurred") && response != column {
        return Err(Error::Other(format!(
            "this fit's second response is {column}, not {response}"
        )));
    }
    Ok(triangle)
}

/// The completed triangle of one response of a compartmental fit, from the
/// observed cells and the posterior predictive cells it keeps.
#[extendr]
fn completed_compartmental_rust(
    fit: &CompartmentalFit,
    response: &str,
    levels: Vec<f64>,
) -> Result<CompletedTriangle> {
    compartmental(response, |r| fit.inner.completed(r, &levels))
}

/// Every segment's completed triangle of one response of a compartmental
/// fit over segments.
#[extendr]
fn completed_compartmental_all_rust(
    fit: &CompartmentalFits,
    response: &str,
    levels: Vec<f64>,
) -> Result<CompletedTriangles> {
    let which = compartmental_response(response)?;
    let all = fit.inner.completed_segments(which, &levels).map_err(to_r)?;
    if let (Some(first), "outstanding" | "incurred") = (all.fits.first(), response)
        && first.column != response
    {
        return Err(Error::Other(format!(
            "this fit's second response is {}, not {response}",
            first.column
        )));
    }
    Ok(CompletedTriangles { inner: all })
}

/// The same for one segment of a compartmental fit over segments.
#[extendr]
fn completed_compartmental_segments_rust(
    fit: &CompartmentalFits,
    keys: Vec<String>,
    values: Vec<String>,
    response: &str,
    levels: Vec<f64>,
) -> Result<CompletedTriangle> {
    let keys = choice(&keys, &values)?;
    compartmental(response, |r| fit.inner.completed(&keys, r, &levels))
}

extendr_module! {
    mod reserving_completed;
    impl CompletedTriangle;
    impl CompletedTriangles;
    impl DiagonalOutcome;
    fn completed_chain_ladder_rust;
    fn completed_mack_rust;
    fn completed_munich_rust;
    fn completed_clark_rust;
    fn completed_paid_incurred_rust;
    fn completed_expected_loss_rust;
    fn completed_cape_cod_rust;
    fn completed_odp_bootstrap_rust;
    fn completed_mack_bootstrap_rust;
    fn completed_bayes_odp_rust;
    fn completed_bayes_odp_segments_rust;
    fn completed_bayes_bf_rust;
    fn completed_bayes_bf_normalised_rust;
    fn completed_hierarchical_bf_rust;
    fn completed_meyers_rust;
    fn completed_meyers_segments_rust;
    fn completed_compartmental_rust;
    fn completed_compartmental_segments_rust;
    fn completed_compartmental_all_rust;
    fn completed_diagonal_chain_ladder_rust;
    fn completed_diagonal_expected_loss_rust;
    fn completed_diagonal_cape_cod_rust;
    fn completed_odp_glm_rust;
}
