//! R bindings, built by `R CMD INSTALL R/prospicio`.
//!
//! Wrappers convert arguments and return [`prospicio_core::Error`]s as R condition
//! objects (extendr `result_condition`), which the R layer raises. They
//! hold no numerical code; the idiomatic R API (functions and S3 methods)
//! lives in `R/prospicio/R`.
//!
//! Each lane keeps its wrappers in its own module, registered below.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};

mod aggregate;
mod bayes_logistic_credibility;
mod bonus_malus;
mod book;
mod boosting;
mod cashflow;
mod casualty;
mod chf;
mod counts;
mod credibility;
mod discrete;
mod distributions;
mod earned;
mod emod;
mod esg;
mod excess;
mod logistic_credibility;
mod models;
mod multivariate;
#[cfg(feature = "nn")]
mod nn;
mod normal;
mod odp_glm;
mod progress;
/// Without the `nn` feature the module registers nothing, and the R
/// functions that call it fail when called.
#[cfg(not(feature = "nn"))]
mod nn {
    use extendr_api::prelude::*;
    extendr_module! {
        mod nn;
    }
}
mod pareto;
mod pnl;
mod pricing;
mod ratemaking;
mod reinsurance;
mod reserving;
mod reserving_apc;
mod reserving_completed;
mod reserving_counts;
mod reserving_discount;
mod reserving_expense;
mod reserving_ifrs17;
mod reserving_inflation;
mod reserving_inflation_draws;
mod reserving_intake;
mod reserving_separation;
mod retro;
mod risk;

pub(crate) fn to_r(e: prospicio_core::Error) -> Error {
    Error::Other(e.to_string())
}

/// A row-major matrix of `ncol` columns as an R matrix (#978). R stores by
/// column, so this is the one copy, in place of a flat vector and
/// `matrix(..., byrow = TRUE)`, which made two. With no columns the matrix
/// is `0 × 0`.
pub(crate) fn row_major(values: &[f64], ncol: usize) -> RMatrix<f64> {
    let nrow = values.len().checked_div(ncol).unwrap_or(0);
    RMatrix::new_matrix(nrow, ncol, |r, c| values[r * ncol + c])
}

/// The error for an option name not in a core enum's `NAMES` (#834): one
/// message format, `arg must be "a", "b" or "c", got "x"`.
pub(crate) fn unknown_name<T>(arg: &str, got: &str, names: &[(&str, T)]) -> Error {
    let quoted: Vec<String> = names.iter().map(|(n, _)| format!("{n:?}")).collect();
    let list = match quoted.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
        None => String::new(),
    };
    Error::Other(format!("{arg} must be {list}, got {got:?}"))
}

/// Converts an R double holding a non-negative whole number below 2^53.
pub(crate) fn whole(x: f64, name: &str) -> Result<u64> {
    if x.is_finite() && x >= 0.0 && x.fract() == 0.0 && x < 9_007_199_254_740_992.0 {
        Ok(x as u64)
    } else {
        Err(Error::Other(format!(
            "{name} must be a non-negative whole number below 2^53, got {x}"
        )))
    }
}

extendr_module! {
    mod prospicio;
    use aggregate;
    use bayes_logistic_credibility;
    use bonus_malus;
    use book;
    use boosting;
    use cashflow;
    use casualty;
    use chf;
    use counts;
    use credibility;
    use discrete;
    use distributions;
    use earned;
    use emod;
    use esg;
    use excess;
    use logistic_credibility;
    use models;
    use multivariate;
    use nn;
    use normal;
    use odp_glm;
    use pareto;
    use pnl;
    use pricing;
    use ratemaking;
    use retro;
    use reinsurance;
    use reserving;
    use reserving_apc;
    use reserving_completed;
    use reserving_counts;
    use reserving_discount;
    use reserving_expense;
    use reserving_ifrs17;
    use reserving_inflation;
    use reserving_inflation_draws;
    use reserving_intake;
    use reserving_separation;
    use risk;
}
