//! Development factors: age-to-age factors, their variance parameters and
//! standard errors, estimated as the weighted regressions of Mack (1993,
//! 1999) used by R ChainLadder and chainladder-python.

use prospicio_math::linalg::line_fit;
use std::fmt;

use crate::error::{Error, Result};
use crate::pattern::{SelectedPattern, blend};
use crate::triangle::{Segment, Triangle};
use prospicio_core::{Lag, Month};

/// How individual link ratios are averaged into one factor per age.
///
/// Each is the weighted regression `C[k+1] = f C[k]` with weights
/// `C[k]^(alpha - 2)`, so `f = sum(C[k]^(alpha-1) C[k+1]) / sum(C[k]^alpha)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Average {
    /// `alpha = 1`: `sum(C[k+1]) / sum(C[k])`, the chain-ladder factor.
    #[default]
    Volume,
    /// `alpha = 0`: the mean of the individual link ratios.
    Simple,
    /// `alpha = 2`: ordinary least squares through the origin.
    Regression,
    /// The geometric mean of the individual link ratios, `exp(mean(ln r))`.
    /// It is not a weighted regression and Mack's model has no variance for
    /// it, so its sigma and standard errors are NaN and the methods built on
    /// Mack's model reject it.
    Geometric,
}

impl Average {
    /// Every name the Python, R and Excel front ends accept, with its
    /// average (#834). Excel lower-cases and trims its argument first.
    pub const NAMES: &'static [(&'static str, Self)] = &[
        ("volume", Self::Volume),
        ("simple", Self::Simple),
        ("regression", Self::Regression),
        ("geometric", Self::Geometric),
    ];

    /// The average named `name` ([`NAMES`](Self::NAMES)), or `None`.
    ///
    /// ```
    /// use prospicio_reserving::Average;
    ///
    /// assert_eq!(Average::from_name("geometric"), Some(Average::Geometric));
    /// assert_eq!(Average::from_name("harmonic"), None);
    /// ```
    pub fn from_name(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, a)| a)
    }

    /// The name: `"volume"`, `"simple"`, `"regression"` or `"geometric"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Volume => "volume",
            Self::Simple => "simple",
            Self::Regression => "regression",
            Self::Geometric => "geometric",
        }
    }
}

impl Average {
    /// Mack's `alpha`, or `None` for the geometric average, which is not a
    /// weighted regression.
    pub const fn alpha(self) -> Option<f64> {
        match self {
            Self::Volume => Some(1.0),
            Self::Simple => Some(0.0),
            Self::Regression => Some(2.0),
            Self::Geometric => None,
        }
    }
}

/// How a variance parameter `sigma_k` that cannot be estimated (an age with
/// a single link ratio) is filled in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SigmaInterpolation {
    /// Regress `ln(sigma_k)` on `k` over the estimated, positive sigmas and
    /// extrapolate. The default in R ChainLadder and chainladder-python.
    #[default]
    LogLinear,
    /// Mack (1993): `sigma_k^2 = min(sigma_{k-1}^4 / sigma_{k-2}^2,
    /// sigma_{k-2}^2, sigma_{k-1}^2)`.
    Mack,
}

impl SigmaInterpolation {
    /// Every name the Python, R and Excel front ends accept, with its
    /// rule, the canonical name of each first (#834).
    pub const NAMES: &'static [(&'static str, Self)] = &[
        ("log-linear", Self::LogLinear),
        ("loglinear", Self::LogLinear),
        ("log_linear", Self::LogLinear),
        ("mack", Self::Mack),
    ];

    /// The rule named `name` ([`NAMES`](Self::NAMES)), or `None`.
    ///
    /// ```
    /// use prospicio_reserving::SigmaInterpolation;
    ///
    /// assert_eq!(SigmaInterpolation::from_name("log_linear"), Some(SigmaInterpolation::LogLinear));
    /// assert_eq!(SigmaInterpolation::from_name("linear"), None);
    /// ```
    pub fn from_name(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, r)| r)
    }

    /// The canonical name, `"log-linear"` or `"mack"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::LogLinear => "log-linear",
            Self::Mack => "mack",
        }
    }
}

/// A link ratio, or a set of them, that the averages leave out
/// ([`Development::exclude`], `reserving-v02.md` decision 40): an outlying
/// link, a whole origin, or a calendar diagonal.
///
/// An origin is named by any month of its period (the January of an
/// accident year, say), and an age by the age in months that starts the
/// link: `Link { origin: 1982-01, age: 12 }` is accident year 1982's link
/// from 12 to 24 months. A valuation is a month, and names the link ratios
/// whose starting cell is valued then, as chainladder-python's
/// `drop_valuation` does: `Valuation(1988-12)` leaves out every link that
/// runs from the 1988 diagonal to the 1989 one.
///
/// ```
/// use prospicio_reserving::{Development, LinkExclusion, Month};
///
/// let dev = Development {
///     exclude: vec![LinkExclusion::Link { origin: Month::january(1982), age: 12 }],
///     ..Default::default()
/// };
/// assert_eq!(dev.exclude[0].to_string(), "the link of origin 1982-01 from age 12");
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LinkExclusion {
    /// One origin's link ratio from `age` (months) to the next age.
    Link { origin: Month, age: Lag },
    /// Every link ratio of the origin whose period holds this month.
    Origin(Month),
    /// Every link ratio whose starting cell is valued at this month.
    Valuation(Month),
}

/// As derived, with each month written `1982-01`, so that a bootstrap's
/// provenance and the mismatch error read as dates.
impl fmt::Debug for LinkExclusion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Link { origin, age } => write!(f, "Link {{ origin: {origin}, age: {age} }}"),
            Self::Origin(origin) => write!(f, "Origin({origin})"),
            Self::Valuation(valuation) => write!(f, "Valuation({valuation})"),
        }
    }
}

impl fmt::Display for LinkExclusion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Link { origin, age } => {
                write!(f, "the link of origin {origin} from age {age}")
            }
            Self::Origin(origin) => write!(f, "the links of origin {origin}"),
            Self::Valuation(valuation) => write!(f, "the links from valuation {valuation}"),
        }
    }
}

impl LinkExclusion {
    /// Whether this exclusion names the link ratio of origin `o` from
    /// position `age` of `segment`.
    fn names(&self, segment: &Segment, o: usize, age: usize) -> bool {
        let holds = |m: Month| {
            let period = segment.origins[o];
            period.start() <= m && m <= period.end()
        };
        match *self {
            Self::Link { origin, age: a } => holds(origin) && segment.ages[age] == a,
            Self::Origin(origin) => holds(origin),
            Self::Valuation(valuation) => segment.valuation_of(o, age) == valuation,
        }
    }
}

/// The reason of the [`Error::Factor`] at an age whose every observed link
/// ratio [`Development::exclude`] leaves out.
pub(crate) const ALL_EXCLUDED: &str = "every link ratio at this age is excluded";

/// Development-factor estimator.
///
/// ```
/// use prospicio_reserving::Development;
/// # use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, Triangle};
/// # let origin = [2020, 2020, 2021].map(Month::january);
/// # let tri = Triangle::from_long(&Long {
/// #     keys: &[],
/// #     origin: &origin,
/// #     development: DevelopmentColumn::Age(&[12, 24, 12]),
/// #     values: &[("paid", &[100.0, 150.0, 110.0])],
/// #     origin_grain: Grain::Year,
/// #     development_grain: Grain::Year,
/// #     cumulative: true,
/// # })
/// # .unwrap();
/// let fit = Development::default().fit(&tri, "paid").unwrap();
/// assert_eq!(fit.ldf, vec![1.5]);
/// ```
///
/// With a [`pattern`](Self::pattern) the fit also carries the selected
/// factors and their weights ([`DevelopmentFit::selected`],
/// [`DevelopmentFit::weight`]); its estimated fields stay the triangle's.
#[derive(Clone, PartialEq, Default)]
pub struct Development {
    pub average: Average,
    pub sigma_interpolation: SigmaInterpolation,
    /// Factors chosen by the user, which replace or blend with the
    /// estimated ones at the ages they give; `None` estimates every factor.
    /// See [`SelectedPattern`]: a selected factor carries no parameter
    /// error, so a pattern lowers the reported uncertainty.
    pub pattern: Option<SelectedPattern>,
    /// Average only the link ratios that start in the latest `n` origin
    /// periods of calendar time, that is, whose starting cell is valued no
    /// more than `n` origin periods before the segment's latest valuation;
    /// `None` uses every one. An age with fewer link ratios uses all of
    /// them. `Some(0)` is an error.
    pub n_periods: Option<usize>,
    /// Leave out the `drop_high` highest of the link ratios kept by
    /// `n_periods`, at each age. Link ratios are ranked by value, ties by
    /// the starting cell's value. At an age where the drops would leave no
    /// link ratio, none is dropped.
    pub drop_high: usize,
    /// Leave out the `drop_low` lowest of the link ratios kept by
    /// `n_periods`, at each age; see [`drop_high`](Self::drop_high).
    pub drop_low: usize,
    /// Link ratios to leave out by name: one origin's link, a whole origin
    /// or a calendar diagonal ([`LinkExclusion`]). They are left out first;
    /// `n_periods` then applies to the rest, and `drop_high` and `drop_low`
    /// rank only the link ratios still kept. The factor, sigma and volume,
    /// and with them Mack's standard errors and both bootstraps, use the
    /// link ratios kept ([`kept_links`](Self::kept_links) shows which).
    ///
    /// An exclusion that names no observed link ratio of the segment is an
    /// error ([`Error::LinkExclusion`]), and so is an age whose every link
    /// ratio is excluded, unless a selected pattern fully selects that age
    /// (its factor is then missing, as on a latest diagonal). Empty, the
    /// default, leaves out nothing.
    pub exclude: Vec<LinkExclusion>,
}

/// As derived, but without `pattern` when there is none and without the
/// link exclusions at their defaults, so that the settings recorded in a
/// bootstrap's provenance are as they were before them.
impl fmt::Debug for Development {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut d = f.debug_struct("Development");
        d.field("average", &self.average)
            .field("sigma_interpolation", &self.sigma_interpolation);
        if let Some(pattern) = &self.pattern {
            d.field("pattern", pattern);
        }
        if let Some(n) = &self.n_periods {
            d.field("n_periods", n);
        }
        if self.drop_high != 0 {
            d.field("drop_high", &self.drop_high);
        }
        if self.drop_low != 0 {
            d.field("drop_low", &self.drop_low);
        }
        if !self.exclude.is_empty() {
            d.field("exclude", &self.exclude);
        }
        d.finish()
    }
}

/// Estimated development pattern of one triangle segment.
#[derive(Debug, Clone, PartialEq)]
pub struct DevelopmentFit {
    /// Age of each development position; factor `k` links age `k` to `k + 1`.
    pub development: Vec<Lag>,
    /// Age-to-age factors `f_k`, one fewer than the ages.
    pub ldf: Vec<f64>,
    /// Variance parameters `sigma_k`, with unestimable ones interpolated.
    pub sigma: Vec<f64>,
    /// Standard error of each factor, `sigma_k / sqrt(volume_k)`.
    pub std_err: Vec<f64>,
    /// Total regression weight behind each factor, `sum(C[k]^alpha)` over
    /// the origins observed at both ages: with volume weighting, the sum of
    /// the earlier values.
    pub volume: Vec<f64>,
    /// Mack's common `alpha`, or NaN for mixed averages and for the
    /// geometric average.
    pub alpha: f64,
    /// The number of link ratios behind each factor, after `exclude`,
    /// `n_periods` and the drops.
    pub n_links: Vec<usize>,
    /// Whether `exclude`, `n_periods` or the drops left out a link ratio at
    /// some age.
    pub excluded: bool,
    /// The selected pattern's age-to-age factor of each link, after
    /// conversion; `None` where the pattern selects none (or there is no
    /// pattern).
    pub selected: Vec<Option<f64>>,
    /// The weight `w` on each selected factor; 0 where none is selected.
    pub weight: Vec<f64>,
}

impl DevelopmentFit {
    /// The factors before the tail: `w * selected + (1 - w) * ldf` where a
    /// factor is selected, the estimate `ldf` elsewhere.
    pub fn blended_ldf(&self) -> Vec<f64> {
        blend(&self.selected, &self.weight, &self.ldf)
    }

    /// Standard error of each blended factor, `(1 - w) * std_err`: a
    /// selected factor carries no estimation error (0, even where the
    /// estimate's is NaN), a blended one the estimate's share.
    pub fn blended_std_err(&self) -> Vec<f64> {
        self.std_err
            .iter()
            .zip(&self.weight)
            .map(|(s, w)| if *w == 1.0 { 0.0 } else { (1.0 - w) * s })
            .collect()
    }

    /// Whether a pattern selects any factor.
    pub fn has_pattern(&self) -> bool {
        self.selected.iter().any(Option::is_some)
    }

    /// Whether the triangle's own factor is missing at some age: the age is
    /// fully selected and its factor could not be estimated (the early ages
    /// of a sparse excess layer). Its `ldf` and `volume` are NaN and its
    /// `sigma` is interpolated; the blended factor and standard error are
    /// still defined.
    pub fn has_missing_factor(&self) -> bool {
        self.ldf.iter().any(|f| f.is_nan())
    }
}

/// An origin's index and the `(from, to)` values of one of its link ratios.
type KeptLink = (usize, f64, f64);

/// A complete factor estimator for one starting age in months (#1399).
/// Supply pairs of `(age, estimator)` to [`Development::fit_by_age`] or
/// the fit methods on the chain ladder, Mack and the two bootstraps.
/// An unlisted age keeps the model's usual settings. Named exclusions and
/// selected factors still apply to the whole fit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AgeEstimator {
    /// How to average the surviving ratios.
    pub average: Average,
    /// The latest origin periods to use, or all when absent.
    pub n_periods: Option<usize>,
    /// Highest ratios to leave out after the calendar cutoff.
    pub drop_high: usize,
    /// Lowest ratios to leave out after the calendar cutoff.
    pub drop_low: usize,
}

impl AgeEstimator {
    pub(crate) fn of(development: &Development) -> Self {
        Self {
            average: development.average,
            n_periods: development.n_periods,
            drop_high: development.drop_high,
            drop_low: development.drop_low,
        }
    }

    pub(crate) fn has_exclusions(self) -> bool {
        self.n_periods.is_some() || self.drop_high != 0 || self.drop_low != 0
    }
}

// Keep ordinary fits' records unchanged. Input order cannot change a model.
pub(crate) fn record_estimators(
    record: prospicio_prob::Provenance,
    by_age: &[(Lag, AgeEstimator)],
    default: impl Into<Option<AgeEstimator>>,
) -> prospicio_prob::Provenance {
    let default = default.into();
    let mut settings: Vec<_> = by_age.iter().filter(|(_, e)| Some(*e) != default).collect();
    if settings.is_empty() {
        return record;
    }
    settings.sort_unstable_by_key(|(age, _)| *age);
    record.param("by_age", format!("{settings:?}"))
}

impl Development {
    /// Estimates the development pattern of `column` in a single-segment
    /// triangle, from every origin observed at both ends of each link.
    pub fn fit(&self, triangle: &Triangle, column: &str) -> Result<DevelopmentFit> {
        self.fit_segment(&triangle.segment(column)?)
    }

    /// Estimate link ratios with overrides by starting age in months.
    /// An age must name exactly one observed development interval on the
    /// triangle's grid. The last age starts no interval.
    pub fn fit_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        by_age: &[(Lag, AgeEstimator)],
    ) -> Result<DevelopmentFit> {
        self.fit_segment_by_age(&triangle.segment(column)?, by_age)
    }

    fn settings(
        &self,
        segment: &Segment,
        by_age: &[(Lag, AgeEstimator)],
    ) -> Result<Vec<(AgeEstimator, Option<Month>)>> {
        let default = AgeEstimator::of(self);
        let cutoff = default.cutoff(segment)?;
        let n = segment.n_dev.saturating_sub(1);
        let mut result = vec![(default, cutoff); n];
        for (j, &(age, estimator)) in by_age.iter().enumerate() {
            let Some(index) = segment.ages[..n].iter().position(|&a| a == age) else {
                return Err(Error::InvalidSetting {
                    name: "by_age",
                    value: f64::from(age),
                    expected: "a starting age in months on the triangle's development grid",
                });
            };
            if by_age[..j].iter().any(|&(a, _)| a == age) {
                return Err(Error::InvalidSetting {
                    name: "by_age",
                    value: f64::from(age),
                    expected: "one estimator per age",
                });
            }
            result[index] = (estimator, estimator.cutoff(segment)?);
        }
        Ok(result)
    }

    pub(crate) fn regression_averages(
        &self,
        segment: &Segment,
        by_age: &[(Lag, AgeEstimator)],
        method: &'static str,
    ) -> Result<Vec<Average>> {
        let settings = self.settings(segment, by_age)?;
        if settings
            .iter()
            .any(|(e, _)| e.average == Average::Geometric)
        {
            return Err(Error::NotSupported {
                setting: "the geometric average",
                method,
                reason: "it is not a regression, so it has no variance",
            });
        }
        Ok(settings.into_iter().map(|(e, _)| e.average).collect())
    }

    /// Which link ratios of `column` in a single-segment triangle the
    /// averages use, by origin then link (link `k` runs from age `k` to
    /// `k + 1`), as [`DevelopmentExhibit::link_ratios`] lays them out: true
    /// where the link ratio is observed and kept by [`exclude`],
    /// `n_periods` and the drops, false where it is left out or not
    /// observed. An exhibit strikes out the observed ones that are false.
    /// An error wherever fitting the same triangle and column with these
    /// settings is one, such as an age whose every link ratio is excluded
    /// without a selected factor for it.
    ///
    /// [`DevelopmentExhibit::link_ratios`]: crate::DevelopmentExhibit::link_ratios
    /// [`exclude`]: Self::exclude
    ///
    /// ```
    /// use prospicio_reserving::Development;
    /// # use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, Triangle};
    /// # let origin = [2020, 2020, 2021].map(Month::january);
    /// # let tri = Triangle::from_long(&Long {
    /// #     keys: &[],
    /// #     origin: &origin,
    /// #     development: DevelopmentColumn::Age(&[12, 24, 12]),
    /// #     values: &[("paid", &[100.0, 150.0, 110.0])],
    /// #     origin_grain: Grain::Year,
    /// #     development_grain: Grain::Year,
    /// #     cumulative: true,
    /// # })
    /// # .unwrap();
    /// let all = Development::default().kept_links(&tri, "paid").unwrap();
    /// assert_eq!(all, vec![vec![true], vec![false]]);
    /// ```
    pub fn kept_links(&self, triangle: &Triangle, column: &str) -> Result<Vec<Vec<bool>>> {
        self.kept_links_by_age(triangle, column, &[])
    }

    /// The mask used by [`Self::fit_by_age`], after named exclusions, the
    /// age's calendar cutoff, and its drops.
    pub fn kept_links_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        by_age: &[(Lag, AgeEstimator)],
    ) -> Result<Vec<Vec<bool>>> {
        let segment = triangle.segment(column)?;
        // A setting the fit refuses (an age left with no link ratio and no
        // selected factor) has no averages to show: the same error.
        self.fit_segment_by_age(&segment, by_age)?;
        let n_links = segment.n_dev.saturating_sub(1);
        let mask = self.kept_mask_by_age(&segment, by_age)?;
        Ok(if n_links == 0 {
            vec![Vec::new(); segment.n_origins]
        } else {
            mask.chunks(n_links).map(<[bool]>::to_vec).collect()
        })
    }

    /// Whether any link ratio exclusion (`n_periods`, `drop_high`,
    /// `drop_low`, `exclude`) is set.
    pub(crate) fn has_exclusions(&self) -> bool {
        AgeEstimator::of(self).has_exclusions() || !self.exclude.is_empty()
    }

    /// After validation each override replaces one distinct link's estimator.
    /// Named exclusions apply even when no link uses the global estimator.
    pub(crate) fn has_exclusions_by_age(
        &self,
        n_links: usize,
        by_age: &[(Lag, AgeEstimator)],
    ) -> bool {
        !self.exclude.is_empty()
            || (by_age.len() < n_links && AgeEstimator::of(self).has_exclusions())
            || by_age.iter().any(|(_, e)| e.has_exclusions())
    }

    /// The link ratios [`exclude`](Self::exclude) names, indexed by
    /// `origin * (n_dev - 1) + link`; empty when it names none. An error if
    /// an exclusion names no observed link ratio of the segment.
    fn excluded_mask(&self, segment: &Segment) -> Result<Vec<bool>> {
        if self.exclude.is_empty() {
            return Ok(Vec::new());
        }
        let n_links = segment.n_dev.saturating_sub(1);
        let mut mask = vec![false; segment.n_origins * n_links];
        for exclusion in &self.exclude {
            let mut named = false;
            for age in 0..n_links {
                for (o, _, _) in segment.link_pairs_indexed(age) {
                    if exclusion.names(segment, o, age) {
                        mask[o * n_links + age] = true;
                        named = true;
                    }
                }
            }
            if !named {
                return Err(Error::LinkExclusion(format!(
                    "{exclusion} names no observed link ratio"
                )));
            }
        }
        Ok(mask)
    }

    /// Errors if the geometric average is set, for a method built on
    /// Mack's model, which has no variance for it.
    pub(crate) fn reject_geometric(&self, method: &'static str) -> Result<()> {
        if self.average == Average::Geometric {
            return Err(Error::NotSupported {
                setting: "the geometric average",
                method,
                reason: "it is not a regression, so it has no variance",
            });
        }
        Ok(())
    }
}

impl AgeEstimator {
    /// The oldest starting valuation `n_periods` keeps, `None` without it.
    /// An error if `n_periods` is zero.
    fn cutoff(&self, segment: &Segment) -> Result<Option<Month>> {
        if self.n_periods == Some(0) {
            return Err(Error::InvalidSetting {
                name: "n_periods",
                value: 0.0,
                expected: "at least 1, or none for every origin",
            });
        }
        Ok(
            match (
                self.n_periods,
                segment.latest_valuation(),
                segment.origins.first(),
            ) {
                (Some(n), Some(latest), Some(origin)) => {
                    // A million periods reach before any triangle's first
                    // cell, and keep the product far from overflow.
                    let n = n.min(1_000_000) as i64;
                    Some(latest.add_months(-(n * i64::from(origin.grain().months()))))
                }
                _ => None,
            },
        )
    }
}

impl Development {
    /// The link ratios the fit averages, indexed by `origin * (n_dev - 1) +
    /// link`: true where the link ratio is observed and kept by
    /// `n_periods` and the drops, the same ones [`fit_segment`] uses.
    pub(crate) fn kept_mask(&self, segment: &Segment) -> Result<Vec<bool>> {
        self.kept_mask_by_age(segment, &[])
    }

    pub(crate) fn kept_mask_by_age(
        &self,
        segment: &Segment,
        by_age: &[(Lag, AgeEstimator)],
    ) -> Result<Vec<bool>> {
        let settings = self.settings(segment, by_age)?;
        let excluded = self.excluded_mask(segment)?;
        let n_links = segment.n_dev.saturating_sub(1);
        let mut mask = vec![false; segment.n_origins * n_links];
        for (age, (estimator, cutoff)) in settings.into_iter().enumerate() {
            // An age with no link ratio keeps none; whether that is an error
            // is the fit's to say (a fully selected age, decision 15), as
            // for an age whose every link ratio is excluded (decision 40).
            if segment.link_pairs_indexed(age).is_empty() {
                continue;
            }
            let kept = match estimator.kept_at(segment, age, cutoff, &excluded) {
                Err(Error::Factor {
                    reason: ALL_EXCLUDED,
                    ..
                }) => continue,
                other => other?.0,
            };
            for (o, _, _) in kept {
                mask[o * n_links + age] = true;
            }
        }
        Ok(mask)
    }

    pub(crate) fn fit_segment(&self, segment: &Segment) -> Result<DevelopmentFit> {
        self.fit_segment_by_age(segment, &[])
    }

    pub(crate) fn fit_segment_by_age(
        &self,
        segment: &Segment,
        by_age: &[(Lag, AgeEstimator)],
    ) -> Result<DevelopmentFit> {
        Ok(self.fit_with_tail_scale(segment, by_age)?.0)
    }

    /// In a mixed fit, keep a second sigma series for extrapolating the tail.
    /// These variances all use the last link's regression exponent.
    pub(crate) fn fit_with_tail_scale(
        &self,
        segment: &Segment,
        by_age: &[(Lag, AgeEstimator)],
    ) -> Result<(DevelopmentFit, Option<Vec<f64>>)> {
        let settings = self.settings(segment, by_age)?;
        let first = settings.first().map_or(self.average, |s| s.0.average);
        let mixed = settings.iter().any(|(e, _)| e.average != first);
        let excluded_links = self.excluded_mask(segment)?;
        let n_links = segment.n_dev.saturating_sub(1);
        // The pattern is checked before the estimate, so that a bad pattern
        // is reported as such.
        let (selected, weight) = match &self.pattern {
            Some(p) => {
                let r = p.resolve(&segment.ages)?;
                (r.selected, r.weight)
            }
            None => (vec![None; n_links], vec![0.0; n_links]),
        };
        let mut ldf = Vec::with_capacity(n_links);
        let mut sigma = Vec::with_capacity(n_links);
        let mut volume = Vec::with_capacity(n_links);
        let mut counts = Vec::with_capacity(n_links);
        let mut excluded = false;
        let mut mixed_pairs = if mixed { vec![vec![]; n_links] } else { vec![] };
        for (age, &(estimator, cutoff)) in settings.iter().enumerate() {
            // At an age whose selected factor has weight 1 the triangle's
            // own factor is never used. Where it cannot be estimated (every
            // earlier value zero: a sparse excess layer's early ages,
            // `reserving-excess.md` decision 8; no origin observed at both
            // ages: a latest diagonal, `reserving-v02.md` decision 15) it is
            // left missing (NaN, no sigma, no volume) instead of an error;
            // where it can, it is estimated as always, so no existing
            // result changes.
            let fully_selected = selected[age].is_some() && weight[age] == 1.0;
            if fully_selected && segment.link_pairs_indexed(age).is_empty() {
                counts.push(0);
                ldf.push(f64::NAN);
                sigma.push(None);
                volume.push(f64::NAN);
                continue;
            }
            let (pairs, observed) = match estimator.kept_at(segment, age, cutoff, &excluded_links) {
                // A fully selected age whose every link ratio is excluded
                // is missing, as one with no link ratio is (decision 40).
                Err(Error::Factor {
                    reason: ALL_EXCLUDED,
                    ..
                }) if fully_selected => {
                    excluded = true;
                    counts.push(0);
                    ldf.push(f64::NAN);
                    sigma.push(None);
                    volume.push(f64::NAN);
                    continue;
                }
                other => other?,
            };
            excluded |= pairs.len() < observed;
            counts.push(pairs.len());
            let (f, s, v) = match estimator.estimate_age(&pairs, age) {
                Ok(estimate) => estimate,
                Err(Error::Factor { .. }) if fully_selected => (f64::NAN, None, f64::NAN),
                Err(e) => return Err(e),
            };
            ldf.push(f);
            sigma.push(s);
            volume.push(v);
            if mixed {
                mixed_pairs[age] = pairs;
            }
        }
        let mut tail_scale = None;
        let sigma = if mixed {
            // Sigma has units of amount^(alpha/2). To fill an age with
            // too few links, estimate its neighbours on that same scale,
            // retaining their cutoffs and drops.
            let mut filled = vec![f64::NAN; n_links];
            for average in [Average::Volume, Average::Simple, Average::Regression] {
                if !settings.iter().any(|(e, _)| e.average == average) {
                    continue;
                }
                let series: Vec<_> = settings
                    .iter()
                    .enumerate()
                    .map(|(k, &(mut e, _))| {
                        if e.average == average {
                            return sigma[k];
                        }
                        if mixed_pairs[k].len() < 2 {
                            return None;
                        }
                        e.average = average;
                        e.estimate_age(&mixed_pairs[k], k)
                            .ok()
                            .and_then(|(_, sd, _)| sd)
                    })
                    .collect();
                let series = interpolate_sigma(&series, self.sigma_interpolation);
                for (k, &sd) in series.iter().enumerate() {
                    if settings[k].0.average == average {
                        filled[k] = sd;
                    }
                }
                if settings.last().is_some_and(|(e, _)| e.average == average) {
                    tail_scale = Some(series);
                }
            }
            filled
        } else if first.alpha().is_some() {
            interpolate_sigma(&sigma, self.sigma_interpolation)
        } else {
            vec![f64::NAN; n_links]
        };
        let std_err = sigma
            .iter()
            .zip(&volume)
            .map(|(s, v)| s / v.sqrt())
            .collect();
        Ok((
            DevelopmentFit {
                development: segment.ages.clone(),
                ldf,
                sigma,
                std_err,
                volume,
                alpha: if mixed {
                    f64::NAN
                } else {
                    first.alpha().unwrap_or(f64::NAN)
                },
                n_links: counts,
                excluded,
                selected,
                weight,
            },
            tail_scale,
        ))
    }
}

impl AgeEstimator {
    /// The triangle's own factor at one age from its kept link ratios, with
    /// Mack's sigma (`None` unless two origins at a positive value inform
    /// it) and the regression volume (NaN for the geometric average).
    fn estimate_age(&self, pairs: &[KeptLink], age: usize) -> Result<(f64, Option<f64>, f64)> {
        let Some(alpha) = self.average.alpha() else {
            let pairs: Vec<(f64, f64)> = pairs.iter().map(|&(_, x, y)| (x, y)).collect();
            return Ok((geometric_mean(&pairs, age)?, None, f64::NAN));
        };
        let weight = |x: f64, power: f64| {
            let w = x.powf(power);
            if w.is_finite() {
                Ok(w)
            } else {
                Err(Error::Factor {
                    age,
                    reason: "a zero value gets an infinite weight",
                })
            }
        };
        let mut num = 0.0;
        let mut den = 0.0;
        for &(_, x, y) in pairs {
            num += weight(x, alpha - 1.0)? * y;
            den += weight(x, alpha)?;
        }
        if den == 0.0 {
            return Err(Error::Factor {
                age,
                reason: "earlier values sum to zero",
            });
        }
        let f = num / den;
        // An origin at zero says nothing about the variance given a
        // positive value, and its weight C^(alpha - 2) is infinite, so it
        // does not enter sigma, though under the volume weights its next
        // value enters the factor.
        let informative: Vec<(f64, f64)> = pairs
            .iter()
            .filter(|&&(_, x, _)| x != 0.0)
            .map(|&(_, x, y)| (x, y))
            .collect();
        let sigma = if informative.len() > 1 {
            // Every link ratio the same, and the factor made of them alone:
            // each lies on the factor, and the deviation is 0. `y - f x`
            // would leave the round-off of `f x` (the rounded 45/33 times
            // 11 is 14.999999999999998, not 15), a sigma near 1e-15 where
            // the ratios carry no variation. An origin at zero that moves
            // to a nonzero value adds `0^(alpha - 1) y` to the factor's
            // numerator (its `y` under the volume weights, nothing under
            // the regression weights), and then the equal ratios are not
            // on the factor: they keep the formula, as do ratios that
            // differ by however little.
            let (x0, y0) = informative[0];
            let only_informative = pairs
                .iter()
                .all(|&(_, x, y)| x != 0.0 || x.powf(alpha - 1.0) * y == 0.0);
            if only_informative && informative.iter().all(|&(x, y)| y / x == y0 / x0) {
                return Ok((f, Some(0.0), den));
            }
            // `y - f x` cancels where a ratio is within round-off of the
            // factor: `f x` can round to `y` itself though the ratios differ
            // (1.3 and 1.3000000000000003 over 1 and 26). There the residual
            // is taken fused, `y - f x` with one rounding, so a true
            // difference is not lost; every other residual is as before.
            let residual = |x: f64, y: f64| {
                let r = y - f * x;
                if r == 0.0 { (-f).mul_add(x, y) } else { r }
            };
            let ss: f64 = informative
                .iter()
                .map(|&(x, y)| x.powf(alpha - 2.0) * residual(x, y).powi(2))
                .sum();
            Some((ss / (informative.len() - 1) as f64).sqrt())
        } else {
            None
        };
        Ok((f, sigma, den))
    }

    /// The `(origin, from, to)` of the link ratios of one age that the
    /// averages use: those `excluded` (from [`excluded_mask`], empty for
    /// none) does not name, of them those starting at or after `cutoff`,
    /// less the `drop_high` highest and `drop_low` lowest by value (ties by
    /// the starting value) unless that would leave none. In origin order.
    ///
    /// [`excluded_mask`]: Development::excluded_mask
    fn kept_at(
        &self,
        segment: &Segment,
        age: usize,
        cutoff: Option<Month>,
        excluded: &[bool],
    ) -> Result<(Vec<KeptLink>, usize)> {
        let mut links = segment.link_pairs_indexed(age);
        if links.is_empty() {
            return Err(Error::Factor {
                age,
                reason: "no origin is observed at both ages",
            });
        }
        let observed = links.len();
        if !excluded.is_empty() {
            let n_links = segment.n_dev - 1;
            links.retain(|&(o, _, _)| !excluded[o * n_links + age]);
            if links.is_empty() {
                return Err(Error::Factor {
                    age,
                    reason: ALL_EXCLUDED,
                });
            }
        }
        if let Some(cutoff) = cutoff {
            links.retain(|&(o, _, _)| segment.valuation_of(o, age) >= cutoff);
            if links.is_empty() {
                return Err(Error::Factor {
                    age,
                    reason: "no link ratio is left after n_periods",
                });
            }
        }
        let drops = self.drop_high.saturating_add(self.drop_low);
        if drops > 0 {
            // Only link ratios with a finite value take part in the ranking
            // (a 0/0 or x/0 has no rank): they are never dropped and do not
            // count toward the number of links the drops must leave.
            let mut order: Vec<usize> = (0..links.len())
                .filter(|&i| (links[i].2 / links[i].1).is_finite())
                .collect();
            if order.len() > drops {
                order.sort_by(|&a, &b| {
                    let (_, xa, ya) = links[a];
                    let (_, xb, yb) = links[b];
                    (ya / xa).total_cmp(&(yb / xb)).then(xa.total_cmp(&xb))
                });
                let mut keep = vec![true; links.len()];
                for &i in &order[..self.drop_low] {
                    keep[i] = false;
                }
                for &i in &order[order.len() - self.drop_high..] {
                    keep[i] = false;
                }
                let mut flags = keep.into_iter();
                links.retain(|_| flags.next().unwrap_or(false));
            }
        }
        Ok((links, observed))
    }
}

/// `exp(mean(ln(y / x)))` over the link ratios of one age.
fn geometric_mean(pairs: &[(f64, f64)], age: usize) -> Result<f64> {
    let mut sum = 0.0;
    for &(x, y) in pairs {
        let ratio = y / x;
        if !(ratio > 0.0 && ratio.is_finite()) {
            return Err(Error::Factor {
                age,
                reason: "the geometric average needs positive, finite link ratios",
            });
        }
        sum += ratio.ln();
    }
    Ok((sum / pairs.len() as f64).exp())
}

/// Fills the sigmas that could not be estimated. Those that cannot be
/// filled either (too few estimated sigmas to extrapolate from) are NaN;
/// the chain ladder does not need them and Mack rejects them.
pub(crate) fn interpolate_sigma(sigma: &[Option<f64>], method: SigmaInterpolation) -> Vec<f64> {
    match method {
        SigmaInterpolation::LogLinear => {
            let points: Vec<(f64, f64)> = sigma
                .iter()
                .enumerate()
                .filter_map(|(k, s)| s.filter(|&s| s > 0.0).map(|s| (k as f64, s.ln())))
                .collect();
            // The points' x are distinct ages, so two of them fit a line.
            let (intercept, slope) =
                line_fit(&points).map_or((f64::NAN, f64::NAN), |f| (f.intercept, f.slope));
            sigma
                .iter()
                .enumerate()
                .map(|(k, s)| s.unwrap_or_else(|| (intercept + slope * k as f64).exp()))
                .collect()
        }
        SigmaInterpolation::Mack => {
            let mut out: Vec<f64> = Vec::with_capacity(sigma.len());
            for &s in sigma {
                let filled = match (s, &out[..]) {
                    (Some(s), _) => s,
                    (None, [.., a, b]) => {
                        let (a2, b2) = (a * a, b * b);
                        let floor = a2.min(b2);
                        let s2 = if a2 == 0.0 {
                            floor
                        } else {
                            (b2 * b2 / a2).min(floor)
                        };
                        s2.sqrt()
                    }
                    (None, _) => f64::NAN,
                };
                out.push(filled);
            }
            out
        }
    }
}

/// Age-to-ultimate factors: element `k` is `tail` times the product of
/// `ldf[k..]`, so the last element (the oldest age) is `tail` itself.
pub fn cumulative_factors(ldf: &[f64], tail: f64) -> Vec<f64> {
    let mut out = vec![tail; ldf.len() + 1];
    for k in (0..ldf.len()).rev() {
        out[k] = out[k + 1] * ldf[k];
    }
    out
}

#[cfg(test)]
mod tests {

    /// Every accepted name maps to its rule and each rule's canonical name
    /// is accepted (#834), here and for the paid-incurred chain's
    /// variance extrapolation.
    #[test]
    fn sigma_and_extrapolation_names_round_trip() {
        use crate::paid_incurred::VarianceExtrapolation;
        for &(name, r) in SigmaInterpolation::NAMES {
            assert_eq!(SigmaInterpolation::from_name(name), Some(r), "{name}");
        }
        for r in [SigmaInterpolation::LogLinear, SigmaInterpolation::Mack] {
            assert_eq!(SigmaInterpolation::from_name(r.name()), Some(r));
        }
        for &(name, r) in VarianceExtrapolation::NAMES {
            assert_eq!(VarianceExtrapolation::from_name(name), Some(r), "{name}");
        }
        for r in [
            VarianceExtrapolation::LogLinear,
            VarianceExtrapolation::Mack,
        ] {
            assert_eq!(VarianceExtrapolation::from_name(r.name()), Some(r));
        }
    }
    use super::*;
    use crate::triangle::tests::{annual, raa};

    fn close(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < tol, "got {got:?}, want {want:?}");
        }
    }

    #[test]
    fn raa_volume_factors() {
        // R ChainLadder: ata(RAA) vwtd.
        let fit = Development::default().fit(&raa(), "values").unwrap();
        close(
            &fit.ldf,
            &[
                2.999359, 1.623523, 1.270888, 1.171675, 1.113385, 1.041935, 1.033264, 1.016936,
                1.009217,
            ],
            1e-6,
        );
        assert_eq!(fit.development[0], 12);
    }

    #[test]
    fn raa_simple_factors() {
        // R ChainLadder: ata(RAA) smpl.
        let dev = Development {
            average: Average::Simple,
            ..Default::default()
        };
        close(
            &dev.fit(&raa(), "values").unwrap().ldf,
            &[
                8.206099, 1.695894, 1.314510, 1.182926, 1.126962, 1.043328, 1.034355, 1.017995,
                1.009217,
            ],
            1e-6,
        );
    }

    #[test]
    fn raa_sigma_both_interpolations() {
        // R ChainLadder: MackChainLadder(RAA, est.sigma = ...)$sigma.
        let head = [
            166.9834704,
            33.2945384,
            26.2952997,
            7.8249598,
            10.9288176,
            6.3890424,
            1.1590623,
            2.8077043,
        ];
        let log_linear = Development::default().fit(&raa(), "values").unwrap();
        close(&log_linear.sigma[..8], &head, 1e-6);
        close(&log_linear.sigma[8..], &[0.8033494], 1e-6);
        let mack = Development {
            sigma_interpolation: SigmaInterpolation::Mack,
            ..Default::default()
        }
        .fit(&raa(), "values")
        .unwrap();
        close(&mack.sigma[8..], &[1.159062], 1e-6);
    }

    #[test]
    fn mack_rule_cases() {
        let fill = |s: &[Option<f64>]| interpolate_sigma(s, SigmaInterpolation::Mack);
        close(
            &fill(&[Some(2.0), Some(1.0), None]),
            &[2.0, 1.0, 0.5],
            1e-12,
        );
        close(
            &fill(&[Some(1.0), Some(2.0), None]),
            &[1.0, 2.0, 1.0],
            1e-12,
        );
        close(
            &fill(&[Some(0.0), Some(2.0), None]),
            &[0.0, 2.0, 0.0],
            1e-12,
        );
        assert!(interpolate_sigma(&[Some(1.0), None], SigmaInterpolation::Mack)[1].is_nan());
        assert!(interpolate_sigma(&[Some(1.0), None], SigmaInterpolation::LogLinear)[1].is_nan());
    }

    #[test]
    fn simple_average_rejects_zero_origin_value() {
        let t = annual(2020, &[&[0.0, 5.0], &[4.0]]);
        let dev = Development {
            average: Average::Simple,
            ..Default::default()
        };
        assert!(matches!(
            dev.fit(&t, "values"),
            Err(Error::Factor { age: 0, .. })
        ));
        // Volume weighting keeps the zero origin's later value in the factor
        // (the regression formula) but leaves it out of sigma. R ChainLadder
        // fails on this input, so there is no reference value.
        let t = annual(2020, &[&[0.0, 5.0], &[4.0, 6.0], &[2.0, 4.0], &[1.0]]);
        let f = Development::default().fit(&t, "values").unwrap();
        close(&f.ldf, &[15.0 / 6.0], 1e-12);
        assert!(f.sigma[0].is_finite());
    }

    #[test]
    fn cumulative_factors_chain_to_tail() {
        close(
            &cumulative_factors(&[2.0, 1.5], 1.1),
            &[3.3, 1.65, 1.1],
            1e-12,
        );
        assert_eq!(cumulative_factors(&[], 1.05), vec![1.05]);
    }

    fn with_exclusions(n_periods: Option<usize>, drop_high: usize, drop_low: usize) -> Development {
        Development {
            n_periods,
            drop_high,
            drop_low,
            ..Default::default()
        }
    }

    #[test]
    fn default_settings_keep_the_debug_text_and_the_fit() {
        assert_eq!(
            format!("{:?}", Development::default()),
            "Development { average: Volume, sigma_interpolation: LogLinear }"
        );
        assert_eq!(
            format!("{:?}", with_exclusions(Some(3), 1, 0)),
            "Development { average: Volume, sigma_interpolation: LogLinear, n_periods: 3, drop_high: 1 }"
        );
        // A window past the triangle, and no drops, change nothing.
        let base = Development::default().fit(&raa(), "values").unwrap();
        let wide = with_exclusions(Some(50), 0, 0)
            .fit(&raa(), "values")
            .unwrap();
        assert_eq!(base, wide);
        assert_eq!(base.n_links, vec![9, 8, 7, 6, 5, 4, 3, 2, 1]);
        assert!(!base.excluded);
    }

    #[test]
    fn n_periods_keeps_the_link_ratios_of_the_latest_diagonals() {
        // Link 1: (10, 20), (20, 50), (30, 90) start on diagonals 2020,
        // 2021 and 2022; link 2: (20, 30), (50, 70); link 3: (30, 36).
        let t = annual(
            2020,
            &[
                &[10.0, 20.0, 30.0, 36.0],
                &[20.0, 50.0, 70.0],
                &[30.0, 90.0],
                &[40.0],
            ],
        );
        let fit = |n| with_exclusions(Some(n), 0, 0).fit(&t, "values").unwrap();
        let all = Development::default().fit(&t, "values").unwrap();
        assert_eq!(all.n_links, vec![3, 2, 1]);
        let two = fit(2);
        assert_eq!(two.n_links, vec![2, 2, 1]);
        close(&two.ldf, &[140.0 / 50.0, 100.0 / 70.0, 36.0 / 30.0], 1e-12);
        assert!(two.excluded);
        let one = fit(1);
        assert_eq!(one.n_links, vec![1, 1, 1]);
        close(&one.ldf, &[3.0, 1.4, 1.2], 1e-12);
        // One link ratio leaves no sigma to estimate.
        assert!(one.sigma.iter().all(|s| s.is_nan()));
        // A window past the triangle is every link ratio.
        assert_eq!(fit(3), all);
        assert!(!fit(3).excluded);
        assert_eq!(
            with_exclusions(Some(0), 0, 0).fit(&t, "values"),
            Err(Error::InvalidSetting {
                name: "n_periods",
                value: 0.0,
                expected: "at least 1, or none for every origin",
            })
        );
    }

    /// Annual origins from `first_year`, one row of cumulative values per
    /// origin as `(first age in months, values)` with ages every
    /// `step` months; `None` rows leave an origin out.
    fn long_triangle(
        first_year: i32,
        step: Lag,
        rows: &[Option<&[f64]>],
        quarterly: bool,
    ) -> Triangle {
        use crate::triangle::{DevelopmentColumn, Long};
        use prospicio_core::Grain;
        let (mut origin, mut ages, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for (k, row) in rows.iter().enumerate() {
            for (d, &v) in row.iter().flat_map(|r| r.iter()).enumerate() {
                origin.push(Month::january(first_year + k as i32));
                ages.push(step * (d as Lag + 1));
                values.push(v);
            }
        }
        Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("values", &values)],
            origin_grain: Grain::Year,
            development_grain: if quarterly {
                Grain::Quarter
            } else {
                Grain::Year
            },
            cumulative: true,
        })
        .unwrap()
    }

    /// Cumulative values of an origin, `len` cells.
    fn growing(origin: usize, len: usize) -> Vec<f64> {
        (0..len)
            .map(|d| (10.0 + 3.0 * origin as f64) * ((d + 1) as f64).powf(1.3))
            .collect()
    }

    #[test]
    fn n_periods_is_calendar_time_with_quarterly_development_in_annual_origins() {
        // Origins 2020 to 2024 with ages every quarter, all valued at
        // December 2024: 20, 16, 12, 8 and 4 cells, so 19 age-to-age
        // factors. Months from January 2020: a
        // link of origin o at age index k starts at 12 o + 3 (k + 1) - 1,
        // and the latest valuation is 59.
        let rows: Vec<Vec<f64>> = (0..5).map(|o| growing(o, 4 * (5 - o))).collect();
        let refs: Vec<Option<&[f64]>> = rows.iter().map(|r| Some(r.as_slice())).collect();
        let t = long_triangle(2020, 3, &refs, true);
        let fit = |n| with_exclusions(Some(n), 0, 0).fit(&t, "values").unwrap();
        // The latest year holds one link ratio per age: fewer link ratios
        // than origins at every age, where counting origins would keep
        // up to n. chainladder-python 0.10.1 gives the same counts (the
        // link ratios with weight w_ above 0), as long as n is below its
        // number of origins less one; at or past that it keeps every
        // link, where the calendar rule would still cut the earliest
        // quarters.
        assert_eq!(fit(1).n_links, vec![1; 19]);
        let two = [vec![2; 15], vec![1; 4]].concat();
        assert_eq!(fit(2).n_links, two);
        let three = [vec![3; 11], vec![2; 4], vec![1; 4]].concat();
        assert_eq!(fit(3).n_links, three);
        // chainladder-python's first factors with n_periods = 1.
        close(
            &fit(1).ldf[..4],
            &[
                2.4622888266898326,
                1.6940204031852832,
                1.4535178100924682,
                1.336543249988985,
            ],
            1e-9,
        );
        // Five years reach back to the first quarter: every link ratio.
        assert_eq!(fit(5), Development::default().fit(&t, "values").unwrap());
    }

    #[test]
    fn n_periods_follows_diagonals_on_a_sparse_triangle() {
        // 2021 has no rows and 2020 stops at December 2022, while the
        // latest valuation, December 2024, is held by 2022, 2023 and 2024.
        // Months from January 2020: the links start at 11 (2020, age
        // index 0), 23 (2020, 1), 35 (2022, 0), 47 (2022, 1) and 47 (2023,
        // 0); the latest valuation is 59. chainladder-python 0.10.1
        // cannot fit a triangle that is not a staircase, so these counts
        // are derived by hand from the rule.
        let (a, c, d, e) = (growing(0, 3), growing(2, 3), growing(3, 2), growing(4, 1));
        let t = long_triangle(
            2020,
            12,
            &[Some(&a), None, Some(&c), Some(&d), Some(&e)],
            false,
        );
        let fit = |n| with_exclusions(Some(n), 0, 0).fit(&t, "values").unwrap();
        // Counting origins instead would keep three link ratios at the
        // first age with three periods.
        assert_eq!(fit(1).n_links, vec![1, 1]);
        close(&fit(1).ldf, &[d[1] / d[0], c[2] / c[1]], 1e-12);
        assert_eq!(fit(2).n_links, vec![2, 1]);
        assert_eq!(fit(3).n_links, vec![2, 2]);
        assert_eq!(fit(4).n_links, vec![3, 2]);

        // With 2022 and 2023 one cell shorter, the latest valuation is 47
        // and one period reaches back to a start at 35: nothing starts
        // there at age index 1, so that age has no link ratio left.
        let (c, d) = (growing(2, 2), growing(3, 1));
        let t = long_triangle(2020, 12, &[Some(&a), None, Some(&c), Some(&d)], false);
        let one = with_exclusions(Some(1), 0, 0).fit(&t, "values");
        assert!(matches!(one, Err(Error::Factor { age: 1, .. })));
    }

    #[test]
    fn huge_settings_behave_as_more_than_there_are() {
        let base = Development::default().fit(&raa(), "values").unwrap();
        let fit = |n, high, low| with_exclusions(n, high, low).fit(&raa(), "values").unwrap();
        assert_eq!(fit(Some(usize::MAX), 0, 0), base);
        // The sum of the drops would overflow; it is more than any age has,
        // so every link ratio is kept.
        assert_eq!(fit(None, usize::MAX, 1), base);
        assert_eq!(fit(None, usize::MAX, usize::MAX), base);
        assert_eq!(fit(Some(usize::MAX), usize::MAX, 1), base);
    }

    #[test]
    fn link_ratios_without_a_finite_value_are_never_dropped_or_ranked() {
        // At the first age the link ratios are 2 (from 5), 3 (from 4),
        // 0/0 (from 0) and 1.5 (from 2).
        let t = annual(
            2020,
            &[
                &[5.0, 10.0, 12.0],
                &[4.0, 12.0],
                &[0.0, 0.0],
                &[2.0, 3.0],
                &[7.0],
            ],
        );
        let fit = |high, low| with_exclusions(None, high, low).fit(&t, "values").unwrap();
        let all = fit(0, 0);
        assert_eq!(all.n_links[0], 4);
        close(&all.ldf[..1], &[25.0 / 11.0], 1e-12);
        // The highest finite ratio, 3 (from 4), goes, and the 0/0 stays.
        let high = fit(1, 0);
        assert_eq!(high.n_links[0], 3);
        close(&high.ldf[..1], &[13.0 / 7.0], 1e-12);
        // The lowest finite ratio, 1.5 (from 2), goes, and the 0/0 stays.
        let low = fit(0, 1);
        assert_eq!(low.n_links[0], 3);
        close(&low.ldf[..1], &[22.0 / 9.0], 1e-12);
        // Three finite ratios: dropping three leaves none, so none goes
        // (the 0/0 does not count toward the three).
        assert_eq!(fit(2, 1).n_links[0], 4);
        assert_eq!(fit(1, 1).n_links[0], 2);
    }

    #[test]
    fn drops_rank_by_value_with_ties_by_starting_value_and_keep_one() {
        // Link ratios at the first age: 2 (from 5), 2 (from 3), 4 (from 1)
        // and 1 (from 2).
        let t = annual(
            2020,
            &[
                &[5.0, 10.0, 12.0, 14.0, 16.0],
                &[3.0, 6.0, 7.0, 8.0],
                &[1.0, 4.0, 5.0],
                &[2.0, 2.0],
                &[9.0],
            ],
        );
        let simple = |high, low| {
            Development {
                average: Average::Simple,
                drop_high: high,
                drop_low: low,
                ..Default::default()
            }
            .fit(&t, "values")
            .unwrap()
        };
        close(&simple(0, 0).ldf[..1], &[2.25], 1e-12);
        close(&simple(1, 0).ldf[..1], &[5.0 / 3.0], 1e-12);
        close(&simple(0, 1).ldf[..1], &[8.0 / 3.0], 1e-12);
        close(&simple(1, 1).ldf[..1], &[2.0], 1e-12);
        // Links with three, two and one ratios: the drops leave one, then
        // would leave none (all kept), then the single one stays.
        assert_eq!(simple(1, 1).n_links, vec![2, 1, 2, 1]);
        let all = simple(2, 2);
        assert_eq!(all.n_links, vec![4, 3, 2, 1]);
        assert!(!all.excluded);
        close(&all.ldf[..1], &[2.25], 1e-12);

        // Ratios 2 (from 5), 2 (from 3), 1 (from 4): the tie at the top is
        // broken by the starting value, so the 2 from 5 is the highest.
        let tied = annual(
            2020,
            &[
                &[5.0, 10.0, 12.0, 13.0],
                &[3.0, 6.0, 7.0],
                &[4.0, 4.0],
                &[9.0],
            ],
        );
        let volume = |high, low| {
            Development {
                drop_high: high,
                drop_low: low,
                ..Default::default()
            }
            .fit(&tied, "values")
            .unwrap()
            .ldf[0]
        };
        close(&[volume(1, 0)], &[10.0 / 7.0], 1e-12);
        close(&[volume(0, 1)], &[16.0 / 8.0], 1e-12);
    }

    #[test]
    fn an_excluded_zero_starting_value_no_longer_stops_the_simple_average() {
        let t = annual(2020, &[&[0.0, 5.0], &[4.0, 6.0], &[2.0, 4.0], &[1.0]]);
        let simple = |n_periods| Development {
            average: Average::Simple,
            n_periods,
            ..Default::default()
        };
        assert!(simple(None).fit(&t, "values").is_err());
        let f = simple(Some(2)).fit(&t, "values").unwrap();
        close(&f.ldf, &[(1.5 + 2.0) / 2.0], 1e-12);
        assert_eq!(f.n_links, vec![2]);
    }

    #[test]
    fn geometric_average_is_the_geometric_mean_without_a_variance() {
        let t = annual(2020, &[&[1.0, 2.0, 3.0], &[2.0, 8.0], &[5.0]]);
        let dev = Development {
            average: Average::Geometric,
            ..Default::default()
        };
        let f = dev.fit(&t, "values").unwrap();
        close(&f.ldf, &[8.0_f64.sqrt(), 1.5], 1e-12);
        assert!(f.sigma.iter().all(|s| s.is_nan()));
        assert!(f.std_err.iter().all(|s| s.is_nan()));
        assert!(f.alpha.is_nan());
        assert_eq!(f.n_links, vec![2, 1]);
        assert_eq!(Average::Geometric.alpha(), None);
        assert_eq!(Average::Volume.alpha(), Some(1.0));
        // The latest 1 is the latest link ratio, of the two.
        let latest = Development {
            n_periods: Some(1),
            ..dev.clone()
        };
        close(&latest.fit(&t, "values").unwrap().ldf[..1], &[4.0], 1e-12);
        // A link ratio of zero has no logarithm.
        let zero = annual(2020, &[&[1.0, 0.0, 3.0], &[2.0, 8.0], &[5.0]]);
        assert!(matches!(
            dev.fit(&zero, "values"),
            Err(Error::Factor { age: 0, .. })
        ));
        let from_zero = annual(2020, &[&[0.0, 2.0, 3.0], &[2.0, 8.0], &[5.0]]);
        assert!(dev.fit(&from_zero, "values").is_err());
    }

    #[test]
    fn methods_that_assume_every_link_or_a_variance_reject_the_new_settings() {
        use crate::{ChainLadder, Mack, MackBootstrap, OdpBootstrap, OneYearMethod};
        let geometric = Development {
            average: Average::Geometric,
            ..Default::default()
        };
        let trimmed = with_exclusions(Some(3), 0, 0);

        // Mack's lifetime view takes the exclusions, not the geometric
        // average; the chain ladder takes both.
        let mack = |development: Development| Mack {
            development,
            ..Default::default()
        };
        fn not_supported<T>(r: Result<T>) -> bool {
            matches!(r, Err(Error::NotSupported { .. }))
        }
        assert!(not_supported(mack(geometric.clone()).fit(&raa(), "values")));
        assert!(mack(trimmed.clone()).fit(&raa(), "values").is_ok());
        let cl = |development: Development| ChainLadder {
            development,
            ..Default::default()
        };
        assert!(cl(geometric.clone()).fit(&raa(), "values").is_ok());
        assert!(cl(trimmed.clone()).fit(&raa(), "values").is_ok());
        let message = mack(geometric.clone())
            .fit(&raa(), "values")
            .unwrap_err()
            .to_string();
        assert!(message.contains("geometric average"), "{message}");

        // Mack's bootstrap takes the exclusions in its lifetime view.
        let boot = |development: Development| MackBootstrap {
            n_sims: 10,
            development,
            ..Default::default()
        };
        assert!(not_supported(boot(geometric.clone()).fit(&raa(), "values")));
        assert!(boot(trimmed.clone()).fit(&raa(), "values").is_ok());
        assert!(
            boot(with_exclusions(None, 1, 0))
                .fit(&raa(), "values")
                .is_ok()
        );
        assert!(boot(Development::default()).fit(&raa(), "values").is_ok());
        // Its one-year view takes them, from the method or its own.
        let cl_method = OneYearMethod::ChainLadder(cl(trimmed.clone()));
        assert!(
            boot(trimmed.clone())
                .one_year(&raa(), "values", &cl_method)
                .is_ok()
        );
        assert!(
            boot(Development::default())
                .one_year(&raa(), "values", &cl_method)
                .is_ok()
        );

        // The one-year views, through the re-reserving method: the
        // geometric average is rejected, the exclusions are taken.
        let odp = OdpBootstrap {
            n_sims: 10,
            ..Default::default()
        };
        let method = OneYearMethod::ChainLadder(cl(geometric.clone()));
        assert!(not_supported(odp.one_year(&raa(), "values", &method)));
        assert!(not_supported(boot(Development::default()).one_year(
            &raa(),
            "values",
            &method
        )));
        assert!(odp.one_year(&raa(), "values", &cl_method).is_ok());

        // Merz and Wüthrich's closed form keeps its rejection and points
        // to the bootstrap's one-year view.
        let fit = mack(trimmed).fit(&raa(), "values").unwrap();
        let err = fit.claims_development_result().unwrap_err();
        assert!(matches!(
            err,
            Error::NotSupported {
                setting: "n_periods, drop_high, drop_low and exclude",
                ..
            }
        ));
        assert!(err.to_string().contains("MackBootstrap::one_year"), "{err}");
        // A window past the triangle removes nothing today but slides with
        // next year's diagonal, so any setting is rejected.
        let wide = mack(with_exclusions(Some(50), 0, 0))
            .fit(&raa(), "values")
            .unwrap();
        assert!(matches!(
            wide.claims_development_result(),
            Err(Error::NotSupported { .. })
        ));
    }

    /// The early ages of a sparse excess layer: every origin is zero at age
    /// 12, so the triangle's own first factor cannot be estimated.
    fn sparse() -> Triangle {
        annual(
            2020,
            &[
                &[0.0, 100.0, 150.0, 170.0, 175.0],
                &[0.0, 110.0, 155.0, 172.0],
                &[0.0, 120.0, 170.0],
                &[0.0, 105.0],
                &[0.0],
            ],
        )
    }

    fn selected_first(weight: f64) -> Development {
        use crate::{PatternKind, PatternWeight};
        Development {
            pattern: Some(
                SelectedPattern::new(PatternKind::AgeToAge, vec![(12, 4.0)])
                    .with_weight(PatternWeight::All(weight)),
            ),
            ..Default::default()
        }
    }

    #[test]
    fn a_fully_selected_sparse_age_is_missing_not_an_error() {
        let tri = sparse();
        // Without the selection, or with a blend, the zero age still errors.
        for dev in [Development::default(), selected_first(0.5)] {
            assert!(matches!(
                dev.fit(&tri, "values"),
                Err(Error::Factor { age: 0, .. })
            ));
        }
        let fit = selected_first(1.0).fit(&tri, "values").unwrap();
        assert!(fit.has_missing_factor());
        assert!(fit.ldf[0].is_nan() && fit.volume[0].is_nan());
        assert_eq!(fit.blended_ldf()[0], 4.0);
        assert_eq!(fit.blended_std_err()[0], 0.0);
        assert_eq!(fit.n_links[0], 4);
        // Sigma at the sparse age is extrapolated from the estimated ones.
        assert!(fit.sigma[0].is_finite() && fit.sigma[0] > 0.0);
        // The other ages are the triangle's own, as without the pattern.
        let rows: [&[f64]; 4] = [
            &[100.0, 150.0, 170.0, 175.0],
            &[110.0, 155.0, 172.0],
            &[120.0, 170.0],
            &[105.0],
        ];
        let alone = Development::default()
            .fit(&annual(2020, &rows), "values")
            .unwrap();
        assert_eq!(&fit.ldf[1..], &alone.ldf[..]);
        // The methods run on it, and the chain ladder uses the selection.
        let cl = crate::ChainLadder {
            development: selected_first(1.0),
            ..Default::default()
        }
        .fit(&tri, "values")
        .unwrap();
        assert_eq!(cl.ldf()[0], 4.0);
        let mack = crate::Mack {
            development: selected_first(1.0),
            ..Default::default()
        }
        .fit(&tri, "values")
        .unwrap();
        assert!(mack.total_standard_error.is_finite() && mack.total_standard_error > 0.0);
        // The closed form of the one-year view needs every own factor.
        assert!(matches!(
            mack.claims_development_result(),
            Err(Error::NotSupported { .. })
        ));
        // The bootstraps resample every age's own link ratios, so they
        // refuse the setting with the same variant (#580).
        let odp = crate::OdpBootstrap {
            n_sims: 10,
            pattern: selected_first(1.0).pattern,
            ..Default::default()
        }
        .fit(&tri, "values")
        .err();
        assert!(
            matches!(
                odp,
                Some(Error::NotSupported {
                    method: "the ODP bootstrap",
                    ..
                })
            ),
            "{odp:?}"
        );
        let mack_bootstrap = crate::MackBootstrap {
            n_sims: 10,
            development: selected_first(1.0),
            ..Default::default()
        }
        .fit(&tri, "values")
        .err();
        assert!(
            matches!(
                mack_bootstrap,
                Some(Error::NotSupported {
                    method: "Mack's bootstrap",
                    ..
                })
            ),
            "{mack_bootstrap:?}"
        );
    }

    #[test]
    fn a_fully_selected_age_with_an_estimable_factor_keeps_its_estimate() {
        // The only new branch fires where the old code returned an error:
        // here the estimate exists and is reported as before.
        let tri = annual(2020, &[&[100.0, 150.0, 170.0], &[110.0, 155.0], &[120.0]]);
        let with_pattern = selected_first(1.0).fit(&tri, "values").unwrap();
        let without = Development::default().fit(&tri, "values").unwrap();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&with_pattern.ldf), bits(&without.ldf));
        assert_eq!(bits(&with_pattern.sigma), bits(&without.sigma));
        assert_eq!(bits(&with_pattern.volume), bits(&without.volume));
        assert!(!with_pattern.has_missing_factor());
    }
}
