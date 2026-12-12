//! Mack's distribution-free chain ladder: the chain-ladder projection plus
//! the mean squared error of each origin's and the total reserve.

use crate::assumptions::LinkRatios;
use crate::chain_ladder::{ChainLadder, ChainLadderFit};
use crate::development::Development;
use crate::error::{Error, Result};
use crate::segments::{SegmentFits, fit_each};
use crate::tail::Tail;
use crate::triangle::{Segment, Triangle};
use prospicio_core::Lag;

/// Mack's chain ladder (Mack 1993, 1999), with the process and parameter
/// risk recursions of R ChainLadder's `MackChainLadder`.
///
/// The factors use the development estimator's `alpha`: the conditional
/// variance of `C[k+1]` given `C[k]` is `sigma_k^2 C[k]^(2 - alpha)`.
///
/// A tail other than 1 is one more development step, from the oldest age
/// to ultimate, with its own sigma and standard error, as R's
/// `MackChainLadder(tail = ...)` and chainladder-python's `MackChainladder`
/// on a tailed pattern do. Unless given, both are extrapolated log-linearly
/// (see [`TailFit`](crate::TailFit)). Every origin, the oldest included,
/// carries the tail's risk. A tail below 1 follows chainladder-python: it
/// scales the ultimates and carries the risk read where a tail of 1.001
/// would be. R's `MackChainLadder` ignores a tail below 1 altogether.
///
/// With a selected pattern ([`Development::pattern`]), a selected factor
/// is taken as known: its parameter error is zero, and a blended one with
/// weight `w` keeps the estimate's share, `(1 - w)` times its standard
/// error, so that
/// `mse(R_i) = U_i^2 sum_k (sigma_k^2 / f_k^2) (1 / C_ik + (1 - w_k)^2 / S_k)`
/// with `f_k` the factors used. The process error is the triangle's (its
/// sigmas, estimated around its own factors). A pattern therefore lowers
/// the reported standard errors, and a wrong benchmark is not reflected in
/// them (`docs/design/reserving-v02.md`, decision 12).
///
/// ```
/// use prospicio_reserving::{Mack, Tail};
/// # use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, Triangle};
/// # let origin = [2020, 2020, 2020, 2020, 2021, 2021, 2021, 2022, 2022, 2023].map(Month::january);
/// # let tri = Triangle::from_long(&Long {
/// #     keys: &[],
/// #     origin: &origin,
/// #     development: DevelopmentColumn::Age(&[12, 24, 36, 48, 12, 24, 36, 12, 24, 12]),
/// #     values: &[("paid", &[100.0, 150.0, 165.0, 170.0, 110.0, 170.0, 180.0, 120.0, 175.0, 130.0])],
/// #     origin_grain: Grain::Year,
/// #     development_grain: Grain::Year,
/// #     cumulative: true,
/// # })
/// # .unwrap();
/// let mack = Mack { tail: Tail::LogLinear, ..Default::default() }.fit(&tri, "paid").unwrap();
/// assert!(mack.chain_ladder.tail.factor > 1.0);
/// assert!(mack.standard_error[0] > 0.0);
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mack {
    /// How factors are estimated and unestimable sigmas filled in.
    pub development: Development,
    /// Development past the oldest age; the default is no tail.
    pub tail: Tail,
    /// The tail's sigma, R's `tail.sigma`; `None` extrapolates it. Unused
    /// when the tail factor is 1.
    pub tail_sigma: Option<f64>,
    /// The tail factor's standard error, R's `tail.se`; `None` extrapolates
    /// it. Unused when the tail factor is 1.
    pub tail_std_err: Option<f64>,
}

/// A fitted Mack model. Risks are standard errors (square roots of the
/// variance components) of each origin's ultimate, which equal those of its
/// reserve since the latest value is known. For the one-year view of the
/// same risk, see [`MackFit::claims_development_result`].
#[derive(Debug, Clone, PartialEq)]
pub struct MackFit {
    /// The underlying chain-ladder projection.
    pub chain_ladder: ChainLadderFit,
    /// Process standard error per origin.
    pub process_risk: Vec<f64>,
    /// Parameter (estimation) standard error per origin.
    pub parameter_risk: Vec<f64>,
    /// Mack standard error per origin: `sqrt(process^2 + parameter^2)`.
    pub standard_error: Vec<f64>,
    /// Process standard error of the total reserve.
    pub total_process_risk: f64,
    /// Parameter standard error of the total reserve, including the
    /// correlation between origins that share estimated factors.
    pub total_parameter_risk: f64,
    /// Mack standard error of the total reserve.
    pub total_standard_error: f64,
    /// Whether the `Development` the model was fitted with sets `n_periods`,
    /// `drop_high`, `drop_low` or `exclude` (even one that removes nothing
    /// today), saved with the fit,
    /// which the closed-form one-year view rejects.
    pub(crate) exclusions_set: bool,
    /// The link ratios the factors averaged (after `n_periods` and the
    /// drops), for Mack's assumption tests
    /// ([`MackFit::calendar_year_effect`],
    /// [`MackFit::development_correlation`]).
    pub(crate) links: LinkRatios,
    // Only mixed averages need this vector. A common exponent remains
    // in DevelopmentFit::alpha, including in older serialised fits.
    pub(crate) mixed_alpha: Vec<f64>,
}

impl Mack {
    /// Fits `column` of a single-segment triangle. Needs at least three
    /// development ages, and every sigma estimable (two or more link ratios
    /// at that age) or fillable: log-linear needs two estimated positive
    /// sigmas, Mack's rule the two before the gap. A square triangle
    /// therefore needs at least four ages.
    pub fn fit(&self, triangle: &Triangle, column: &str) -> Result<MackFit> {
        self.fit_by_age(triangle, column, &[])
    }

    /// A single-segment fit using a complete estimator at each listed
    /// starting age in months. Unlisted ages use the global settings.
    pub fn fit_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        by_age: &[(Lag, crate::AgeEstimator)],
    ) -> Result<MackFit> {
        let segment = triangle.segment(column)?;
        self.fit_segment_by_age(&segment, &segment.ages, by_age)
    }

    /// Fits `column` in every segment of `triangle`, each on its own; see
    /// [`SegmentFits`] for the long tables. A failure names its segment.
    pub fn fit_segments(&self, triangle: &Triangle, column: &str) -> Result<SegmentFits<MackFit>> {
        self.fit_segments_by_age(triangle, column, &[])
    }

    /// [`Self::fit_by_age`] on each segment, validating the named ages on
    /// each segment's own development grid.
    pub fn fit_segments_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        by_age: &[(Lag, crate::AgeEstimator)],
    ) -> Result<SegmentFits<MackFit>> {
        fit_each(triangle, column, |s| {
            self.fit_segment_by_age(s, &s.ages, by_age)
        })
    }

    pub(crate) fn fit_segment_by_age(
        &self,
        segment: &Segment,
        ages: &[Lag],
        by_age: &[(Lag, crate::AgeEstimator)],
    ) -> Result<MackFit> {
        self.fit_segment_with_sigma(segment, ages, by_age, None)
    }

    pub(crate) fn fit_segment_with_sigma(
        &self,
        segment: &Segment,
        ages: &[Lag],
        by_age: &[(Lag, crate::AgeEstimator)],
        terminal_sigma: Option<f64>,
    ) -> Result<MackFit> {
        let averages = self
            .development
            .regression_averages(segment, by_age, "Mack's model")?;
        if segment.is_latest_diagonal_only() {
            return Err(Error::LatestDiagonalOnly {
                method: "Mack's model",
            });
        }
        if segment.n_dev < 3 {
            return Err(Error::TooFewAges {
                needed: 3,
                found: segment.n_dev,
            });
        }
        let mut chain_ladder = ChainLadder {
            development: self.development.clone(),
            tail: self.tail,
        }
        .fit_segment_by_age(segment, ages, by_age)?;

        // Munich can supply the missing last sigma. Apply it before
        // computing Mack errors so that the column fit stays consistent.
        let dev = &mut chain_ladder.development;
        if let Some(s) = terminal_sigma {
            let k = segment.n_dev - 2;
            if !s.is_finite() || s < 0.0 || dev.n_links[k] != 1 || !self.tail.is_none() {
                return Err(Error::Munich(
                    "terminal_sigmas require finite non-negative values, exactly one observed \
                     final link per column and no tail"
                        .into(),
                ));
            }
            dev.sigma[k] = s;
            dev.std_err[k] = s / dev.volume[k].sqrt();
        }
        if let Some(age) = dev.sigma.iter().position(|s| s.is_nan()) {
            return Err(Error::Factor {
                age,
                reason: "sigma can neither be estimated nor interpolated",
            });
        }
        let tail = &mut chain_ladder.tail;
        if tail.factor != 1.0 {
            for (given, fitted) in [
                (self.tail_sigma, &mut tail.sigma),
                (self.tail_std_err, &mut tail.std_err),
            ] {
                if let Some(v) = given {
                    if !v.is_finite() || v < 0.0 {
                        return Err(Error::Tail(
                            "a given tail sigma or standard error must be finite and non-negative",
                        ));
                    }
                    *fitted = v;
                }
            }
            if !tail.sigma.is_finite() || !tail.std_err.is_finite() {
                return Err(Error::Tail(
                    "the tail's sigma or standard error cannot be extrapolated; give them",
                ));
            }
        }
        let links = LinkRatios::by_age(segment, Some(&self.development), by_age)?;
        let mixed_alpha: Vec<_> = if dev.alpha.is_nan() {
            averages
                .iter()
                .map(|a| a.alpha().expect("regression checked"))
                .collect()
        } else {
            vec![]
        };
        let (cells, total_parameter_var) = recursions(&chain_ladder, &mixed_alpha);
        let last = |o: usize| cells[o].last().copied().unwrap_or((0.0, 0.0));
        let process_var: Vec<f64> = (0..cells.len()).map(|o| last(o).0).collect();
        let parameter_var: Vec<f64> = (0..cells.len()).map(|o| last(o).1).collect();

        let total_process_var: f64 = process_var.iter().sum();
        Ok(MackFit {
            process_risk: process_var.iter().map(|v| v.sqrt()).collect(),
            parameter_risk: parameter_var.iter().map(|v| v.sqrt()).collect(),
            standard_error: process_var
                .iter()
                .zip(&parameter_var)
                .map(|(p, q)| (p + q).sqrt())
                .collect(),
            total_process_risk: total_process_var.sqrt(),
            total_parameter_risk: total_parameter_var.sqrt(),
            total_standard_error: (total_process_var + total_parameter_var).sqrt(),
            exclusions_set: self
                .development
                .has_exclusions_by_age(averages.len(), by_age),
            mixed_alpha,
            links,
            chain_ladder,
        })
    }
}

/// Mack's recursions over each origin's projected ages: for each origin,
/// the process and parameter variances of its cumulative value after each
/// development step from its latest age on (the last step the tail's, to
/// ultimate), and the total parameter variance, which chains the sum of
/// the projected values of every origin still developing at each age. With
/// no tail (factor 1, sigma and standard error 0) the last step changes
/// nothing.
fn recursions(chain_ladder: &ChainLadderFit, mixed_alpha: &[f64]) -> (Vec<Vec<(f64, f64)>>, f64) {
    let tail = &chain_ladder.tail;
    let dev = &chain_ladder.development;
    // The selected factors, then the tail as one more step to ultimate.
    let ldf: Vec<f64> = chain_ladder
        .ldf()
        .iter()
        .copied()
        .chain([tail.factor])
        .collect();
    let sigma: Vec<f64> = dev.sigma.iter().copied().chain([tail.sigma]).collect();
    // A selected factor carries no estimation error and a blended one the
    // estimate's share, `(1 - w) std_err` (decision 12); the process error
    // is the triangle's sigma, unchanged.
    let std_err: Vec<f64> = dev
        .blended_std_err()
        .into_iter()
        .chain([tail.std_err])
        .collect();
    let n_origins = chain_ladder.origins.len();
    let mut cells = vec![Vec::new(); n_origins];
    let mut total_parameter_var = 0.0;
    let projections: Vec<Vec<f64>> = (0..n_origins).map(|o| chain_ladder.projection(o)).collect();
    for k in 0..ldf.len() {
        // An additional tail step uses the last fitted link's variance scale.
        let alpha = mixed_alpha
            .get(k)
            .or_else(|| mixed_alpha.last())
            .copied()
            .unwrap_or(dev.alpha);
        let f2 = ldf[k] * ldf[k];
        let mut developing = 0.0;
        for o in 0..n_origins {
            let start = chain_ladder.latest_position[o];
            if k < start {
                continue;
            }
            let c = projections[o][k - start];
            let (process, parameter) = cells[o].last().copied().unwrap_or((0.0, 0.0));
            cells[o].push((
                process * f2 + sigma[k].powi(2) * c.powf(2.0 - alpha),
                parameter * f2 + (c * std_err[k]).powi(2),
            ));
            developing += c;
        }
        total_parameter_var = total_parameter_var * f2 + (developing * std_err[k]).powi(2);
    }
    (cells, total_parameter_var)
}

impl MackFit {
    /// Mack's regression exponent for each development interval.
    /// Zero denotes simple averaging, one volume, and two regression.
    pub fn alpha_by_age(&self) -> Vec<f64> {
        let dev = &self.chain_ladder.development;
        if self.mixed_alpha.is_empty() {
            vec![dev.alpha; dev.ldf.len()]
        } else {
            self.mixed_alpha.clone()
        }
    }

    /// Coefficient of variation of the total reserve.
    /// Mack's standard error of each origin's cumulative value after each
    /// development step from its latest age on, `sqrt(process + parameter
    /// variance)` by the same recursions as [`standard_error`](Self::standard_error),
    /// whose value is each row's last; the last step is the tail's.
    pub(crate) fn cell_standard_errors(&self) -> Vec<Vec<f64>> {
        recursions(&self.chain_ladder, &self.mixed_alpha)
            .0
            .into_iter()
            .map(|row| row.into_iter().map(|(p, q)| (p + q).sqrt()).collect())
            .collect()
    }

    pub fn total_cv(&self) -> f64 {
        self.total_standard_error / self.chain_ladder.total_reserve()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain_ladder::ChainLadder;
    use crate::development::SigmaInterpolation;
    use crate::triangle::tests::{annual, raa};

    fn close(got: f64, want: f64, tol: f64) {
        assert!((got - want).abs() < tol, "got {got}, want {want}");
    }

    #[test]
    fn raa_standard_error_mack_sigma() {
        // R ChainLadder: MackChainLadder(RAA, est.sigma = "Mack").
        let mack = Mack {
            development: Development {
                sigma_interpolation: SigmaInterpolation::Mack,
                ..Default::default()
            },
            ..Default::default()
        }
        .fit(&raa(), "values")
        .unwrap();
        close(mack.total_standard_error, 26_909.01, 0.01);
        close(mack.total_cv(), 0.5161, 1e-4);
        assert_eq!(mack.standard_error[0], 0.0);
    }

    #[test]
    fn raa_standard_error_log_linear() {
        // chainladder-python: MackChainladder().fit(raa).total_mack_std_err_.
        let mack = Mack::default().fit(&raa(), "values").unwrap();
        close(mack.total_standard_error, 26_880.740_33, 1e-4);
    }

    #[test]
    fn raa_with_r_log_linear_tail() {
        // R ChainLadder: MackChainLadder(RAA, tail = TRUE): Total.Mack.S.E
        // and the oldest origin's Mack.S.E (validation/reference/
        // reserving_tails_r.csv).
        let mack = Mack {
            tail: Tail::LogLinear,
            ..Default::default()
        }
        .fit(&raa(), "values")
        .unwrap();
        close(mack.standard_error[0], 149.205_919_099_168, 1e-6);
        close(mack.chain_ladder.ultimate[0], 19_011.712_945_280_9, 1e-6);
    }

    #[test]
    fn given_tail_sigma_and_std_err() {
        // R ChainLadder: MackChainLadder(RAA, tail = 1.05, tail.se = ...,
        // tail.sigma = ...) reports the given values back.
        let mack = Mack {
            tail: 1.05.into(),
            tail_sigma: Some(1.5),
            tail_std_err: Some(0.003),
            ..Default::default()
        }
        .fit(&raa(), "values")
        .unwrap();
        assert_eq!(
            (mack.chain_ladder.tail.sigma, mack.chain_ladder.tail.std_err),
            (1.5, 0.003)
        );
        // The oldest origin's process variance is the tail's alone.
        let latest = mack.chain_ladder.latest[0];
        close(mack.process_risk[0], 1.5 * latest.sqrt(), 1e-9);
        close(mack.parameter_risk[0], 0.003 * latest, 1e-9);
        let bad = Mack {
            tail: 1.05.into(),
            tail_sigma: Some(f64::NAN),
            ..Default::default()
        };
        assert!(matches!(bad.fit(&raa(), "values"), Err(Error::Tail(_))));
    }

    #[test]
    fn tail_below_one_follows_chainladder_python() {
        // chainladder-python 0.10.1: MackChainladder on TailConstant(0.98)
        // of RAA gives a total ultimate of 208859.783696 and a total
        // standard error of 26343.488605. R's MackChainLadder(RAA,
        // tail = 0.98) ignores the tail (213122.2 and 26880.74).
        let mack = Mack {
            tail: 0.98.into(),
            ..Default::default()
        }
        .fit(&raa(), "values")
        .unwrap();
        close(mack.chain_ladder.total_ultimate(), 208_859.783_696, 1e-5);
        close(mack.total_standard_error, 26_343.488_605, 1e-5);
        assert!(mack.standard_error[0] > 0.0);
    }

    #[test]
    fn needs_three_ages() {
        let t = annual(2020, &[&[1.0, 2.0], &[1.0, 3.0], &[1.0]]);
        assert_eq!(
            Mack::default().fit(&t, "values"),
            Err(Error::TooFewAges {
                needed: 3,
                found: 2
            })
        );
    }

    #[test]
    fn rejects_sigma_that_cannot_be_filled() {
        // Three ages but only one estimable sigma: log-linear needs two.
        let t = annual(2020, &[&[1.0, 2.0, 3.0], &[1.0, 3.0], &[1.0]]);
        assert!(ChainLadder::default().fit(&t, "values").is_ok());
        assert!(matches!(
            Mack::default().fit(&t, "values"),
            Err(Error::Factor { age: 1, .. })
        ));
    }
}
