//! The sampled representation: a distribution known only through draws.

use std::sync::OnceLock;

use prospicio_core::{Error, Result};

use crate::distortion::Distortion;
use crate::distribution::Distribution;
use crate::risk::{tvar_sorted, var_sorted};
use crate::statistics::{QuantileMethod, TvarMethod};

/// Operations that are exact on draws: any statistic of the empirical
/// distribution.
///
/// Every result is exact for the draws and an estimate of the distribution
/// they came from. Operations that are exact only on a parametric or
/// discretized distribution (limited expected value, layers) are not
/// offered here; a caller who wants an estimate from draws asks for it
/// with [`Empirical::mean_of`].
pub trait Empirical: Distribution {
    /// The draws, in the order they were simulated. Draw `i` came from
    /// simulation `i`, so two distributions from the same simulations can
    /// be paired draw by draw.
    fn draws(&self) -> &[f64];

    /// The draws sorted ascending.
    fn sorted(&self) -> &[f64];

    /// Mean of `f(x)` over the draws.
    ///
    /// ```
    /// use prospicio_prob::{Empirical, Sampled};
    ///
    /// let s = Sampled::new(vec![50.0, 150.0, 400.0]).unwrap();
    /// // Estimated limited expected value at 100.
    /// assert_eq!(s.mean_of(|x| x.min(100.0)), 250.0 / 3.0);
    /// ```
    fn mean_of(&self, f: impl Fn(f64) -> f64) -> f64 {
        let draws = self.draws();
        draws.iter().map(|&x| f(x)).sum::<f64>() / draws.len() as f64
    }

    /// Value at risk at level `p`; see [`var_sorted`].
    fn var(&self, p: f64) -> Result<f64> {
        var_sorted(self.sorted(), p)
    }

    /// Tail value at risk at level `p`; see [`tvar_sorted`].
    fn tvar(&self, p: f64) -> Result<f64> {
        tvar_sorted(self.sorted(), p)
    }

    /// Value at risk at level `p` under `method`: [`var_sorted`] for
    /// [`QuantileMethod::InvertedCdf`], linear interpolation of the order
    /// statistics (numpy's default, R `type = 7`) for
    /// [`QuantileMethod::Linear`], the `k`-th largest draw for
    /// [`QuantileMethod::KthLargest`].
    ///
    /// ```
    /// use prospicio_prob::statistics::QuantileMethod;
    /// use prospicio_prob::{Empirical, Sampled};
    ///
    /// let s = Sampled::new(vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(s.var_with(0.5, QuantileMethod::Linear), Ok(2.5));
    /// assert_eq!(s.var_with(0.5, QuantileMethod::InvertedCdf), s.var(0.5));
    /// ```
    fn var_with(&self, p: f64, method: QuantileMethod) -> Result<f64> {
        method.quantile(self.sorted(), p)
    }

    /// Tail value at risk at level `p` under `method`: [`tvar_sorted`] for
    /// [`TvarMethod::Exact`], the mean of the linear quantile function over
    /// `[p, 1]` for [`TvarMethod::Linear`], the mean of the `k` largest
    /// draws for [`TvarMethod::WholeYears`].
    fn tvar_with(&self, p: f64, method: TvarMethod) -> Result<f64> {
        method.tvar(self.sorted(), p)
    }

    /// The excess of the value at risk at level `p` over the mean,
    /// `var(p) - mean` (#1343): what a capital measure such as the 99.5th
    /// percentile less the expected loss reads. It is negative when the
    /// quantile is below the mean, and fails as [`var`](Self::var) does.
    ///
    /// ```
    /// use prospicio_prob::{Empirical, Sampled};
    ///
    /// let s = Sampled::new(vec![1.0, 2.0, 3.0, 10.0]).unwrap();
    /// // The mean is 4 and the 75th percentile is the third draw.
    /// assert_eq!(s.var_excess(0.75), Ok(3.0 - 4.0));
    /// assert_eq!(s.var_excess(1.0), Ok(10.0 - 4.0));
    /// ```
    fn var_excess(&self, p: f64) -> Result<f64> {
        Ok(self.var(p)? - self.mean())
    }

    /// The excess of the tail value at risk at level `p` over the mean,
    /// `tvar(p) - mean` (#1343). The exact TVaR is at least the mean, so
    /// this is negative only by rounding; it fails as [`tvar`](Self::tvar)
    /// does.
    ///
    /// ```
    /// use prospicio_prob::{Empirical, Sampled};
    ///
    /// let s = Sampled::new(vec![1.0, 2.0, 3.0, 10.0]).unwrap();
    /// // The mean is 4 and the worst half averages 6.5.
    /// assert_eq!(s.tvar_excess(0.5), Ok(6.5 - 4.0));
    /// assert_eq!(s.tvar_excess(0.0), Ok(0.0));
    /// ```
    fn tvar_excess(&self, p: f64) -> Result<f64> {
        Ok(self.tvar(p)? - self.mean())
    }

    /// [`var_excess`](Self::var_excess) under `method`:
    /// `var_with(p, method) - mean`.
    ///
    /// ```
    /// use prospicio_prob::statistics::QuantileMethod;
    /// use prospicio_prob::{Empirical, Sampled};
    ///
    /// let s = Sampled::new(vec![1.0, 2.0, 3.0, 10.0]).unwrap();
    /// assert_eq!(s.var_excess_with(0.5, QuantileMethod::Linear), Ok(2.5 - 4.0));
    /// ```
    fn var_excess_with(&self, p: f64, method: QuantileMethod) -> Result<f64> {
        Ok(self.var_with(p, method)? - self.mean())
    }

    /// [`tvar_excess`](Self::tvar_excess) under `method`:
    /// `tvar_with(p, method) - mean`.
    fn tvar_excess_with(&self, p: f64, method: TvarMethod) -> Result<f64> {
        Ok(self.tvar_with(p, method)? - self.mean())
    }

    /// The mean of the draws between the levels `p_low` and `p_high`, a
    /// band of bad years such as the 98th to 99th percentiles (#583); see
    /// [`window_tvar_sorted`](crate::risk::window_tvar_sorted).
    ///
    /// ```
    /// use prospicio_prob::{Empirical, Sampled};
    ///
    /// let s = Sampled::new((1..=10).map(f64::from).collect()).unwrap();
    /// assert_eq!(s.window_tvar(0.7, 0.9), Ok(8.5));
    /// assert_eq!(s.window_tvar(0.5, 1.0), s.tvar(0.5));
    /// ```
    fn window_tvar(&self, p_low: f64, p_high: f64) -> Result<f64> {
        TvarMethod::Exact.window_tvar(self.sorted(), p_low, p_high)
    }

    /// [`window_tvar`](Self::window_tvar) under `method`, the conventions of
    /// [`tvar_with`](Self::tvar_with).
    fn window_tvar_with(&self, p_low: f64, p_high: f64, method: TvarMethod) -> Result<f64> {
        method.window_tvar(self.sorted(), p_low, p_high)
    }

    /// Distortion risk measure of the draws; see
    /// [`Distortion::apply_sorted`].
    ///
    /// ```
    /// use prospicio_prob::{Distortion, Empirical, Sampled};
    ///
    /// let s = Sampled::new(vec![3.0, 1.0, 4.0, 2.0]).unwrap();
    /// let tvar = Distortion::tvar(0.5).unwrap();
    /// assert_eq!(s.distortion(&tvar), s.tvar(0.5).unwrap());
    /// ```
    fn distortion(&self, d: &Distortion) -> f64 {
        d.apply_sorted(self.sorted())
    }
}

/// A distribution represented by `n` equally weighted draws.
///
/// Every [`Distribution`] method describes the empirical distribution of
/// the draws: `variance` divides by `n`, not `n - 1`, and `quantile` is
/// the inverse of the empirical distribution function (R `type = 1`).
/// `sample` resamples the draws with replacement.
///
/// # Example
///
/// ```
/// use prospicio_core::StreamRng;
/// use prospicio_prob::{Distribution, Empirical, Lognormal, Sampled};
///
/// let d = Lognormal::from_mean_cv(1000.0, 0.5).unwrap();
/// let s = Sampled::new(d.sample(&mut StreamRng::new(42, 0), 10_000)).unwrap();
/// assert!((s.mean() - 1000.0).abs() < 20.0);
/// assert!(s.tvar(0.99).unwrap() > s.var(0.99).unwrap());
/// ```
#[derive(Clone)]
pub struct Sampled {
    draws: Vec<f64>,
    /// The draws sorted ascending, built on first use: a caller that reads
    /// only the draws or the moments never pays for the sort.
    sorted: OnceLock<Vec<f64>>,
    mean: f64,
    variance: f64,
}

// Equality and the debug output are those of the draws; whether the sort
// has been built yet is not part of the value.
impl PartialEq for Sampled {
    fn eq(&self, other: &Self) -> bool {
        self.draws == other.draws && self.mean == other.mean && self.variance == other.variance
    }
}

impl std::fmt::Debug for Sampled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sampled")
            .field("draws", &self.draws)
            .field("mean", &self.mean)
            .field("variance", &self.variance)
            .finish()
    }
}

impl Sampled {
    /// The empirical distribution of `draws`.
    ///
    /// Fails if `draws` is empty or holds a value that is not finite.
    pub fn new(draws: Vec<f64>) -> Result<Self> {
        if draws.is_empty() {
            return Err(Error::InvalidParameter {
                name: "draws",
                value: 0.0,
                reason: "must not be empty",
            });
        }
        if let Some(&bad) = draws.iter().find(|x| !x.is_finite()) {
            return Err(Error::InvalidParameter {
                name: "draws",
                value: bad,
                reason: "must all be finite",
            });
        }
        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        // Two passes: the centred sum loses no precision to a large mean.
        let variance = draws.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        Ok(Self {
            draws,
            sorted: OnceLock::new(),
            mean,
            variance,
        })
    }

    fn sorted_draws(&self) -> &[f64] {
        self.sorted.get_or_init(|| {
            let mut sorted = self.draws.clone();
            sorted.sort_by(f64::total_cmp);
            sorted
        })
    }

    /// Number of draws.
    pub fn len(&self) -> usize {
        self.draws.len()
    }

    /// Always `false`: a `Sampled` holds at least one draw.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The draws, giving up ownership.
    pub fn into_draws(self) -> Vec<f64> {
        self.draws
    }
}

impl Distribution for Sampled {
    fn mean(&self) -> f64 {
        self.mean
    }

    fn variance(&self) -> f64 {
        self.variance
    }

    fn cdf(&self, x: f64) -> f64 {
        let sorted = self.sorted_draws();
        sorted.partition_point(|&d| d <= x) as f64 / sorted.len() as f64
    }

    fn quantile(&self, p: f64) -> Result<f64> {
        var_sorted(self.sorted_draws(), p)
    }
}

impl Empirical for Sampled {
    fn draws(&self) -> &[f64] {
        &self.draws
    }

    fn sorted(&self) -> &[f64] {
        self.sorted_draws()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prospicio_core::StreamRng;

    fn sampled(x: &[f64]) -> Sampled {
        Sampled::new(x.to_vec()).unwrap()
    }

    #[test]
    fn rejects_empty_and_non_finite() {
        assert!(Sampled::new(vec![]).is_err());
        assert!(Sampled::new(vec![1.0, f64::NAN]).is_err());
        assert!(Sampled::new(vec![f64::INFINITY]).is_err());
    }

    #[test]
    fn the_sort_is_lazy_and_not_part_of_the_value() {
        let (a, b) = (sampled(&[3.0, 1.0, 2.0]), sampled(&[3.0, 1.0, 2.0]));
        assert_eq!(a.quantile(0.5).unwrap(), 2.0);
        assert_eq!(a, b);
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
        assert_eq!(a.clone().sorted(), [1.0, 2.0, 3.0]);
        assert_eq!(b.sorted(), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn keeps_simulation_order() {
        let s = sampled(&[3.0, 1.0, 2.0]);
        assert_eq!(s.draws(), [3.0, 1.0, 2.0]);
        assert_eq!(s.sorted(), [1.0, 2.0, 3.0]);
        assert_eq!(s.len(), 3);
    }

    #[test]
    fn moments_are_those_of_the_draws() {
        let s = sampled(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
        assert_eq!(s.mean(), 5.0);
        assert_eq!(s.variance(), 4.0);
        assert_eq!(s.std_dev(), 2.0);
    }

    #[test]
    fn variance_survives_a_large_mean() {
        let s = sampled(&[1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0]);
        assert!((s.variance() - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn cdf_and_quantile_are_inverse() {
        let s = sampled(&[40.0, 10.0, 30.0, 20.0]);
        assert_eq!(s.cdf(5.0), 0.0);
        assert_eq!(s.cdf(10.0), 0.25);
        assert_eq!(s.cdf(25.0), 0.5);
        assert_eq!(s.cdf(40.0), 1.0);
        for x in [10.0, 20.0, 30.0, 40.0] {
            assert_eq!(s.quantile(s.cdf(x)), Ok(x));
        }
        assert!(s.quantile(1.5).is_err());
    }

    #[test]
    fn sample_resamples_the_draws() {
        let s = sampled(&[1.0, 2.0, 3.0]);
        let r = s.sample(&mut StreamRng::new(9, 0), 1000);
        assert!(r.iter().all(|x| [1.0, 2.0, 3.0].contains(x)));
        assert_eq!(r, s.sample(&mut StreamRng::new(9, 0), 1000));
    }

    #[test]
    fn lognormal_tail_measures_converge() {
        use crate::Lognormal;
        use prospicio_math::special::norm_cdf;

        let d = Lognormal::new(0.0, 0.5).unwrap();
        let s = Sampled::new(d.sample(&mut StreamRng::new(1, 0), 400_000)).unwrap();
        let p = 0.99;
        let q = d.quantile(p).unwrap();
        // Lognormal TVaR: E[X] * Phi(sdlog - z_p) / (1 - p).
        let z = (q.ln() - d.meanlog()) / d.sdlog();
        let tvar = d.mean() * norm_cdf(d.sdlog() - z) / (1.0 - p);
        let var_err = (s.var(p).unwrap() - q).abs() / q;
        let tvar_err = (s.tvar(p).unwrap() - tvar).abs() / tvar;
        assert!(var_err < 0.01, "VaR relative error {var_err}");
        assert!(tvar_err < 0.01, "TVaR relative error {tvar_err}");
    }
}
