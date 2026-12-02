//! The completed triangle of a fit (`reserving-v02.md` decision 38, #1245,
//! #1253): `completed()` on the chain ladder, Mack, the expected-loss
//! methods, the ODP and Mack bootstraps and the Bayesian ODP chain ladder
//! (#1247).

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_reserving::{CellStatus, CompletedTriangle as CompletedInner, SegmentFits};

use prospicio_reserving::bayes::CompartmentalResponse;

use crate::odp_glm::OdpGlmFit;
use crate::reserving::{
    BayesBfFit, BayesBfNormalisedFit, BayesOdpFit, BayesOdpFits, CapeCodFit, ChainLadderFit,
    ClarkFit, CompartmentalFit, CompartmentalFits, ExpectedLossFit, HierarchicalBfFit,
    MackBootstrapFit, MackFit, MeyersFit, MeyersFits, MunichFit, OdpBootstrapFit, PaidIncurredFit,
    Triangle, choice, fit_table, to_r,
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
}

pub(crate) fn wrap(
    inner: prospicio_reserving::Result<CompletedInner>,
) -> Result<CompletedTriangle> {
    Ok(CompletedTriangle {
        inner: inner.map_err(to_r)?,
    })
}

/// The one fit of a single-segment result, or an error pointing to
/// `segment()`.
fn one<T>(fits: &SegmentFits<T>) -> Result<&T> {
    match fits.fits.as_slice() {
        [one] => Ok(one),
        _ => Err(Error::Other(format!(
            "completed() needs a single-segment fit, and this one has {} segments; choose one \
             with segment() and give that segment's triangle (select())",
            fits.len()
        ))),
    }
}

#[extendr]
fn completed_chain_ladder_rust(
    fit: &ChainLadderFit,
    triangle: &Triangle,
    column: &str,
) -> Result<CompletedTriangle> {
    wrap(one(&fit.inner)?.completed(&triangle.inner, column))
}

#[extendr]
fn completed_mack_rust(
    fit: &MackFit,
    triangle: &Triangle,
    column: &str,
) -> Result<CompletedTriangle> {
    wrap(one(&fit.inner)?.completed(&triangle.inner, column))
}

#[extendr]
fn completed_clark_rust(
    fit: &ClarkFit,
    triangle: &Triangle,
    column: &str,
) -> Result<CompletedTriangle> {
    wrap(one(&fit.inner)?.completed(&triangle.inner, column))
}

#[extendr]
fn completed_munich_rust(
    fit: &MunichFit,
    triangle: &Triangle,
    column: &str,
    response: &str,
) -> Result<CompletedTriangle> {
    let fit = one(&fit.inner)?;
    wrap(match response {
        "paid" => fit.completed_paid(&triangle.inner, column),
        "incurred" => fit.completed_incurred(&triangle.inner, column),
        other => {
            return Err(Error::Other(format!(
                "response must be \"paid\" or \"incurred\", not {other:?}"
            )));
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
) -> Result<CompletedTriangle> {
    wrap(one(&fit.inner)?.completed(&triangle.inner, column))
}

#[extendr]
fn completed_cape_cod_rust(
    fit: &CapeCodFit,
    triangle: &Triangle,
    column: &str,
) -> Result<CompletedTriangle> {
    wrap(one(&fit.inner)?.completed(&triangle.inner, column))
}

#[extendr]
fn completed_odp_bootstrap_rust(
    fit: &OdpBootstrapFit,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
) -> Result<CompletedTriangle> {
    wrap(fit.inner.completed(&triangle.inner, column, &levels))
}

#[extendr]
fn completed_mack_bootstrap_rust(
    fit: &MackBootstrapFit,
    triangle: &Triangle,
    column: &str,
    levels: Vec<f64>,
) -> Result<CompletedTriangle> {
    wrap(fit.inner.completed(&triangle.inner, column, &levels))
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
) -> Result<CompletedTriangle> {
    wrap(fit.inner.completed(&triangle.inner, column, &levels))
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
) -> Result<CompletedTriangle> {
    wrap(fit.inner.completed(&triangle.inner, column, &levels))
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

/// The response a compartmental completed triangle is asked for by name,
/// and a check that a second response named `outstanding` or `incurred`
/// is the fit's.
fn compartmental(
    response: &str,
    completed: impl FnOnce(CompartmentalResponse) -> prospicio_reserving::Result<CompletedInner>,
) -> Result<CompletedTriangle> {
    let which = match response {
        "paid" => CompartmentalResponse::Paid,
        "outstanding" | "incurred" | "second" => CompartmentalResponse::Second,
        _ => {
            return Err(Error::Other(format!(
                "response {response:?} is none of \"paid\", \"outstanding\", \"incurred\" and \
                 \"second\""
            )));
        }
    };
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
    fn completed_odp_glm_rust;
}
