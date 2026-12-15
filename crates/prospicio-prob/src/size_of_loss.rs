//! A severity read from a size-of-loss table: claim counts and loss totals
//! by size band, as Werner and Modlin's *Basic Ratemaking* chapter 11 prices
//! increased limits and deductibles from them (#338).
//!
//! A table gives each band's count and total, not how the claims spread
//! inside it, so the severity puts each band's claims at the band's average.
//! Its limited expected value is then exact at every band edge, which is
//! where the book reads it: `LEV(b) = (Σ losses below b + b · claims above
//! b) / claims`, the limited average severity. Between edges it is the
//! value of that discrete distribution, with a kink at each band's average.
//! The mean is the table's average severity; the variance and higher
//! moments, which see only the band averages, understate the spread.
//!
//! The limited moments are sums over the bands, so the severity works with
//! [`Severity::lev`] and everything built on it (increased limit factors,
//! loss elimination ratios, layers).

use prospicio_core::{Error, Result};

use crate::distribution::{Distribution, check_probability};
use crate::severity::Severity;

/// Claim counts and loss totals by size band; see the [module](self).
///
/// ```
/// use prospicio_prob::{Distribution, Severity, SizeOfLoss};
///
/// // Werner and Modlin, Table 11.3: 5,000 claims up to 100K, 250K, 500K, 1M.
/// let t = SizeOfLoss::new(
///     &[0.0, 100e3, 250e3, 500e3, 1e6],
///     &[2_324.0, 1_923.0, 680.0, 73.0],
///     &[117_629_223.0, 307_599_929.0, 222_793_514.0, 43_047_470.0],
/// )
/// .unwrap();
/// assert!((t.lev(100e3) - 77_045.8446).abs() < 1e-3);
/// assert!((t.lev(250e3) / t.lev(100e3) - 1.5925).abs() < 1e-4);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SizeOfLoss {
    bounds: Vec<f64>,
    counts: Vec<f64>,
    losses: Vec<f64>,
    /// The bands with claims: their averages and probabilities.
    values: Vec<f64>,
    probs: Vec<f64>,
}

impl SizeOfLoss {
    /// `counts[k]` claims with `losses[k]` in total between `bounds[k]` and
    /// `bounds[k + 1]`. The bounds start at 0 or above and increase
    /// strictly; the last may be infinite (an open top band). Every band's
    /// average must lie within its bounds (a claim at the top bound, such
    /// as one capped at a policy limit, belongs to the band below it), and
    /// a band with no claims has no losses.
    pub fn new(bounds: &[f64], counts: &[f64], losses: &[f64]) -> Result<Self> {
        if counts.is_empty() || bounds.len() != counts.len() + 1 || losses.len() != counts.len() {
            return Err(Error::Data(format!(
                "{} counts need {} bounds and {} loss totals, not {} and {}",
                counts.len(),
                counts.len() + 1,
                counts.len(),
                bounds.len(),
                losses.len()
            )));
        }
        if bounds.iter().any(|b| b.is_nan())
            || bounds[0] < 0.0
            || bounds[..counts.len()].iter().any(|b| !b.is_finite())
            || bounds.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(Error::Data(
                "the bounds must start at 0 or above, be finite except the last, \
                 and increase strictly"
                    .into(),
            ));
        }
        if counts.iter().any(|c| !c.is_finite() || *c < 0.0) {
            return Err(Error::Data(
                "the counts must be finite and non-negative".into(),
            ));
        }
        let total: f64 = counts.iter().sum();
        if total <= 0.0 {
            return Err(Error::Data("the counts must have a positive total".into()));
        }
        let (mut values, mut probs) = (Vec::new(), Vec::new());
        for (k, (&n, &l)) in counts.iter().zip(losses).enumerate() {
            if !l.is_finite() || l < 0.0 {
                return Err(Error::Data(format!(
                    "the loss total of band {k} must be finite and non-negative, not {l}"
                )));
            }
            if n == 0.0 {
                if l != 0.0 {
                    return Err(Error::Data(format!(
                        "band {k} has no claims but losses of {l}"
                    )));
                }
                continue;
            }
            let (lo, hi) = (bounds[k], bounds[k + 1]);
            let mean = l / n;
            let slack = 1e-12 * if hi.is_finite() { hi } else { lo }.max(1.0);
            if mean < lo - slack || mean > hi + slack {
                return Err(Error::Data(format!(
                    "band {k}'s average {mean} lies outside its bounds {lo} to {hi}"
                )));
            }
            values.push(mean.clamp(lo, hi));
            probs.push(n / total);
        }
        Ok(Self {
            bounds: bounds.to_vec(),
            counts: counts.to_vec(),
            losses: losses.to_vec(),
            values,
            probs,
        })
    }

    /// The band bounds.
    pub fn bounds(&self) -> &[f64] {
        &self.bounds
    }

    /// The claim counts by band.
    pub fn counts(&self) -> &[f64] {
        &self.counts
    }

    /// The loss totals by band.
    pub fn losses(&self) -> &[f64] {
        &self.losses
    }

    /// The number of claims.
    pub fn claims(&self) -> f64 {
        self.counts.iter().sum()
    }

    pub(crate) fn points(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.values.iter().copied().zip(self.probs.iter().copied())
    }
}

impl Distribution for SizeOfLoss {
    fn mean(&self) -> f64 {
        self.losses.iter().sum::<f64>() / self.claims()
    }

    /// The variance of the band averages, which understates the claims'.
    fn variance(&self) -> f64 {
        let m = self.mean();
        self.points().map(|(x, p)| (x - m) * (x - m) * p).sum()
    }

    fn cdf(&self, x: f64) -> f64 {
        self.points()
            .filter(|&(v, _)| v <= x)
            .map(|(_, p)| p)
            .sum::<f64>()
            .min(1.0)
    }

    fn survival(&self, x: f64) -> f64 {
        self.points().filter(|&(v, _)| v > x).map(|(_, p)| p).sum()
    }

    /// The smallest band average with `F ≥ p`.
    fn quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        let mut running = 0.0;
        for (v, q) in self.points() {
            running += q;
            if running >= p * (1.0 - 1e-15) {
                return Ok(v);
            }
        }
        Ok(*self.values.last().expect("a table has a band with claims"))
    }
}

impl Severity for SizeOfLoss {
    fn lev(&self, limit: f64) -> f64 {
        if limit.is_nan() {
            return f64::NAN;
        }
        if limit <= 0.0 {
            return limit;
        }
        self.points().map(|(x, p)| x.min(limit) * p).sum()
    }

    fn stop_loss(&self, retention: f64) -> f64 {
        if retention.is_nan() {
            return f64::NAN;
        }
        if retention <= 0.0 {
            return self.mean() - retention;
        }
        self.points()
            .map(|(x, p)| (x - retention).max(0.0) * p)
            .sum()
    }

    /// `Σ p min((x - a)⁺, l)` over the points, exact however narrow the
    /// layer is against its attachment.
    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        if limit <= 0.0 {
            return 0.0;
        }
        self.points()
            .map(|(x, p)| (x - attachment).max(0.0).min(limit) * p)
            .sum()
    }

    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        if limit <= 0.0 {
            return 0.0;
        }
        let a = attachment.max(0.0);
        self.points()
            .map(|(x, p)| {
                let y = (x - a).clamp(0.0, limit);
                y * y * p
            })
            .sum()
    }

    fn layer_third_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        if limit <= 0.0 {
            return 0.0;
        }
        let a = attachment.max(0.0);
        self.points()
            .map(|(x, p)| (x - a).clamp(0.0, limit).powi(3) * p)
            .sum()
    }

    /// The band averages, each an atom: a wrapper that integrates the
    /// survival function (a truncation's third moment) splits there.
    fn breaks(&self) -> Vec<f64> {
        self.values.clone()
    }

    fn third_moment(&self) -> Option<f64> {
        Some(self.points().map(|(x, p)| x * x * x * p).sum())
    }

    fn fourth_moment(&self) -> Option<f64> {
        Some(self.points().map(|(x, p)| x.powi(4) * p).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table_11_3() -> SizeOfLoss {
        SizeOfLoss::new(
            &[0.0, 100e3, 250e3, 500e3, 1e6],
            &[2_324.0, 1_923.0, 680.0, 73.0],
            &[117_629_223.0, 307_599_929.0, 222_793_514.0, 43_047_470.0],
        )
        .unwrap()
    }

    #[test]
    fn a_layer_with_no_width_has_no_moments() {
        // An empty or negative width is an empty layer, as in `layer`, and
        // `clamp(0, limit)` would panic for a limit below zero.
        let t = table_11_3();
        for limit in [-1.0, -250e3, 0.0, f64::NEG_INFINITY] {
            for attachment in [0.0, 100e3, -5.0] {
                assert_eq!(t.layer(limit, attachment), 0.0);
                assert_eq!(t.layer_second_moment(limit, attachment), 0.0);
                assert_eq!(t.layer_third_moment(limit, attachment), 0.0);
            }
        }
        assert!(t.layer_second_moment(f64::NAN, 0.0).is_nan());
        assert!(t.layer_third_moment(-1.0, f64::NAN).is_nan());
    }

    #[test]
    fn the_lev_at_a_band_edge_is_the_tables_limited_average_severity() {
        let t = table_11_3();
        let want = (117_629_223.0 + 307_599_929.0 + 250e3 * (680.0 + 73.0)) / 5_000.0;
        assert!((t.lev(250e3) - want).abs() < 1e-8);
        assert!((t.lev(1e6) - t.mean()).abs() < 1e-8);
        assert!((t.lev(f64::INFINITY) - t.mean()).abs() < 1e-8);
        assert!((t.stop_loss(100e3) - (t.mean() - t.lev(100e3))).abs() < 1e-6);
        assert!((t.layer(150e3, 100e3) - (t.lev(250e3) - t.lev(100e3))).abs() < 1e-6);
        assert!((t.cdf(250e3) - (2_324.0 + 1_923.0) / 5_000.0).abs() < 1e-15);
    }

    #[test]
    fn an_open_top_band_and_empty_bands_are_allowed() {
        let t = SizeOfLoss::new(
            &[0.0, 10.0, 20.0, f64::INFINITY],
            &[2.0, 0.0, 1.0],
            &[10.0, 0.0, 50.0],
        )
        .unwrap();
        assert_eq!(t.lev(20.0), (10.0 + 20.0) / 3.0);
        assert_eq!(t.mean(), 20.0);
        assert_eq!(t.quantile(0.9).unwrap(), 50.0);
        assert_eq!(t.quantile(0.5).unwrap(), 5.0);
    }

    #[test]
    fn a_wrapper_integrates_between_the_band_averages() {
        use crate::{Affine, Dist, SeverityDist, Truncated};
        // Five bands with whole averages. A window from 100 to 19,000
        // keeps the first four, so the loss in it is on four points with
        // the probabilities 40, 30, 15 and 10 in 95, and every moment is a
        // sum over them. The quadrature of the window's survival function
        // across the atoms left the third moment 0.66% low and the
        // skewness at 1.539 for 1.577.
        let averages = [981.0, 1593.0, 3307.0, 5895.0, 19501.0];
        let counts = [40.0, 30.0, 15.0, 10.0, 5.0];
        let losses: Vec<f64> = counts.iter().zip(averages).map(|(n, x)| n * x).collect();
        let bounds = [0.0, 1000.0, 2000.0, 5000.0, 10_000.0, 20_000.0];
        let table = SizeOfLoss::new(&bounds, &counts, &losses).unwrap();
        let atoms = table.breaks();
        let inside = || averages.iter().zip(counts).take(4);
        let raw = |k: i32| inside().map(|(x, n)| n * x.powi(k)).sum::<f64>() / 95.0;
        let severity = SeverityDist::try_from(Dist::from(table)).unwrap();
        let window = Truncated::new(severity, 100.0, 19_000.0).unwrap();
        let third = window.third_moment().unwrap();
        let fourth = window.fourth_moment().unwrap();
        assert!((third / raw(3) - 1.0).abs() < 1e-12, "{third}");
        assert!((fourth / raw(4) - 1.0).abs() < 1e-12, "{fourth}");
        let mean = raw(1);
        let central = |k: i32| inside().map(|(x, n)| n * (x - mean).powi(k)).sum::<f64>() / 95.0;
        let skewness = central(3) / central(2).powf(1.5);
        let kurtosis = central(4) / central(2).powi(2) - 3.0;
        let dist = Dist::from(window.clone());
        assert!((dist.skewness() - skewness).abs() < 1e-9, "{skewness}");
        assert!(
            (dist.excess_kurtosis() - kurtosis).abs() < 1e-9,
            "{kurtosis}"
        );
        // Scaled and shifted, the atoms move with the loss: the layer from
        // 1000 is 2 X + 100 - 1000 on the points above 450.
        let scaled = Affine::new(SeverityDist::try_from(dist).unwrap(), 2.0, 100.0).unwrap();
        let above = |x: f64| (2.0 * x - 900.0).max(0.0);
        let layer = inside().map(|(&x, n)| n * above(x).powi(3)).sum::<f64>() / 95.0;
        let got = scaled.layer_third_moment(f64::INFINITY, 1000.0);
        assert!((got / layer - 1.0).abs() < 1e-12, "{got}");
        assert_eq!(atoms, averages);
    }

    #[test]
    fn a_band_average_outside_its_bounds_is_an_error() {
        assert!(SizeOfLoss::new(&[0.0, 10.0, 20.0], &[1.0, 1.0], &[11.0, 15.0]).is_err());
        assert!(SizeOfLoss::new(&[0.0, 10.0], &[0.0], &[0.0]).is_err());
        assert!(SizeOfLoss::new(&[0.0, 10.0, 20.0], &[1.0, 0.0], &[5.0, 3.0]).is_err());
        assert!(SizeOfLoss::new(&[0.0, 10.0, 5.0], &[1.0, 1.0], &[5.0, 6.0]).is_err());
        // A claim at the top bound, as one capped at a policy limit, is in.
        assert!(SizeOfLoss::new(&[0.0, 10.0], &[2.0], &[20.0]).is_ok());
    }
}
