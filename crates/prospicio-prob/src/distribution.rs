//! The trait shared by every distribution representation.

use prospicio_core::{Result, StreamRng};

/// A univariate loss distribution.
///
/// Only operations that are exact for every representation live here; see
/// `docs/design/distributions.md` for the representation-specific traits
/// that will join it.
pub trait Distribution {
    /// Expected value.
    fn mean(&self) -> f64;

    /// Variance.
    fn variance(&self) -> f64;

    /// Standard deviation.
    fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// `P(X <= x)`.
    fn cdf(&self, x: f64) -> f64;

    /// `P(X > x)`. Representations with a direct form override the
    /// default `1 - cdf(x)`, which loses all precision far in the tail.
    fn survival(&self, x: f64) -> f64 {
        1.0 - self.cdf(x)
    }

    /// Smallest `x` with `cdf(x) >= p`.
    ///
    /// Fails with [`prospicio_core::Error::InvalidProbability`] unless `p` is in
    /// `[0, 1]`.
    fn quantile(&self, p: f64) -> Result<f64>;

    /// One draw from stream `rng`, by inverse transform unless the family
    /// overrides it ([`crate::Gamma`] draws by Marsaglia and Tsang).
    ///
    /// Inverse transform keeps draws a pure function of `(seed, stream)` and
    /// preserves ordering under common random numbers. An override keeps
    /// the first but not the second; code that needs draws monotone in a
    /// uniform calls `quantile` itself.
    ///
    /// `k` calls give the same numbers, bit for bit, as one call of
    /// [`sample`](Self::sample) with `n = k` from the same stream, without
    /// the vector: a simulation that draws one value at a time (a process
    /// error per cell, a prior draw) calls this one (#972).
    fn sample_one(&self, rng: &mut StreamRng) -> f64 {
        self.quantile(rng.next_open01())
            .expect("next_open01 is always in (0, 1)")
    }

    /// `n` draws from stream `rng`: [`sample_one`](Self::sample_one) `n`
    /// times, unless the family overrides it with the same draws.
    fn sample(&self, rng: &mut StreamRng, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.sample_one(rng)).collect()
    }

    /// Whether the distribution may be evaluated on several threads at
    /// once. True for every native family; false for a [`crate::Custom`]
    /// whose callbacks must stay on the calling thread (an R function), so
    /// the parallel simulations run single-threaded when they meet one.
    fn is_parallel_safe(&self) -> bool {
        true
    }

    /// The lower end of the support, `quantile(0)`, and zero where that
    /// fails. It is zero or above for a loss severity, with some exceptions:
    /// an [`Affine`](crate::Affine) with a negative shift, a generalised
    /// Pareto from a negative location ([`Gpd::shifted`](crate::evt::Gpd::shifted))
    /// and a [`Kappa`](crate::Kappa) whose parameters put its lower end
    /// below zero, a [`Custom`](crate::Custom) law with signed support,
    /// and a mixture that holds one. A custom severity returns its supplied
    /// lower bound (zero by default) without calling its functions.
    ///
    /// ```
    /// use prospicio_prob::{Affine, Dist, Distribution, Lognormal, Pareto, SeverityDist};
    ///
    /// let x = SeverityDist::try_from(Dist::from(Lognormal::new(5.0, 0.5).unwrap())).unwrap();
    /// assert_eq!(x.lower_bound(), 0.0);
    /// assert_eq!(Pareto::new(100.0, 2.0).unwrap().lower_bound(), 100.0);
    /// assert_eq!(Affine::new(x, 1.0, -100.0).unwrap().lower_bound(), -100.0);
    /// ```
    fn lower_bound(&self) -> f64 {
        self.quantile(0.0).unwrap_or(0.0)
    }

    /// An error unless no loss is negative, [`lower_bound`](Self::lower_bound)
    /// being zero or above: the check of every function that takes a loss
    /// from zero up (a discretisation onto a grid from zero, a truncation,
    /// policy limits, an exposure curve). The error names `name`, the
    /// argument that holds the distribution, and gives the lower end as its
    /// value.
    ///
    /// ```
    /// use prospicio_prob::{Affine, Dist, Distribution, Lognormal, SeverityDist};
    ///
    /// let x = SeverityDist::try_from(Dist::from(Lognormal::new(5.0, 0.5).unwrap())).unwrap();
    /// assert!(x.require_non_negative("severity").is_ok());
    /// let shifted = Affine::new(x, 1.0, -100.0).unwrap();
    /// let error = shifted.require_non_negative("severity").unwrap_err();
    /// assert!(error.to_string().contains("severity = -100"));
    /// ```
    fn require_non_negative(&self, name: &'static str) -> Result<()> {
        let lower = self.lower_bound();
        if lower < 0.0 {
            return Err(prospicio_core::Error::InvalidParameter {
                name,
                value: lower,
                reason: "needs a loss that is not negative, and this distribution starts at \
                         the value given",
            });
        }
        Ok(())
    }
}

/// A boxed distribution (for example `Box<dyn Distribution>`) is one too,
/// so trait objects fit generic models.
impl<T: Distribution + ?Sized> Distribution for Box<T> {
    fn mean(&self) -> f64 {
        (**self).mean()
    }

    fn variance(&self) -> f64 {
        (**self).variance()
    }

    fn std_dev(&self) -> f64 {
        (**self).std_dev()
    }

    fn cdf(&self, x: f64) -> f64 {
        (**self).cdf(x)
    }

    fn survival(&self, x: f64) -> f64 {
        (**self).survival(x)
    }

    fn quantile(&self, p: f64) -> Result<f64> {
        (**self).quantile(p)
    }

    fn sample_one(&self, rng: &mut StreamRng) -> f64 {
        (**self).sample_one(rng)
    }

    fn sample(&self, rng: &mut StreamRng, n: usize) -> Vec<f64> {
        (**self).sample(rng, n)
    }

    fn is_parallel_safe(&self) -> bool {
        (**self).is_parallel_safe()
    }

    fn lower_bound(&self) -> f64 {
        (**self).lower_bound()
    }
}

/// Checks that `p` is a probability.
pub(crate) fn check_probability(p: f64) -> Result<()> {
    if (0.0..=1.0).contains(&p) {
        Ok(())
    } else {
        Err(prospicio_core::Error::InvalidProbability(p))
    }
}

/// The smallest `x >= lo` with `cdf(x) >= p` (`p` in `(0, 1)`), by
/// bisection: on the distribution function below the median and on the
/// survival function above it, so both tails keep their precision. The
/// bracket grows from `hi` by doubling, up to `top` (the end of the
/// support, or infinity).
pub(crate) fn bisect_quantile(
    p: f64,
    lo: f64,
    hi: f64,
    top: f64,
    cdf: impl Fn(f64) -> f64,
    survival: impl Fn(f64) -> f64,
) -> f64 {
    let below = |x: f64| {
        if p <= 0.5 {
            cdf(x) < p
        } else {
            survival(x) > 1.0 - p
        }
    };
    let mut hi = hi.min(top);
    while below(hi) && hi < top {
        hi = (2.0 * hi).min(top);
        if hi == f64::INFINITY {
            return f64::INFINITY;
        }
    }
    prospicio_math::roots::bisect(lo, hi, below)
}
