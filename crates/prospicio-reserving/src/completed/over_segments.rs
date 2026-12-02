//! The completed triangles of a fit over segments (`reserving-v02.md`
//! decision 38 item 20, #1250): each segment's, labelled as the fits, and
//! one long table with the key columns.

use std::borrow::Cow;

use super::{CellSummary, CompletedTriangle, DEFAULT_LEVELS, err, from_bootstrap, from_summary};
use crate::bootstrap::OdpBootstrapFits;
use crate::bootstrap_cells::segment_part;
use crate::chain_ladder::ChainLadderFit;
use crate::clark::ClarkFit;
use crate::error::Result;
use crate::expected_loss::{CapeCodFit, ExpectedLossFit};
use crate::mack::MackFit;
use crate::mack_bootstrap::MackBootstrapFits;
use crate::munich::MunichFit;
use crate::segments::{FitTable, SegmentFits, collect_labelled};
use crate::triangle::{Label, Triangle};
use prospicio_prob::PredictiveDistribution;

impl SegmentFits<CompletedTriangle> {
    /// One long table of every segment's completed triangle: the key
    /// columns, then each segment's rows as
    /// [`CompletedTriangle::to_long`] has them, segment after segment in
    /// index order. A value column that one segment lacks is NaN on its
    /// rows.
    pub fn to_long(&self) -> FitTable {
        let tables: Vec<FitTable> = self.fits.iter().map(CompletedTriangle::to_long).collect();
        let mut names: Vec<String> = Vec::new();
        for table in &tables {
            for (name, _) in &table.values {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
        }
        let rows: Vec<usize> = tables.iter().map(FitTable::n_rows).collect();
        let values = names
            .into_iter()
            .map(|name| {
                let column = tables
                    .iter()
                    .zip(&rows)
                    .flat_map(|(t, &n)| match t.column(&name) {
                        Some(v) => v.to_vec(),
                        None => vec![f64::NAN; n],
                    })
                    .collect();
                (name, column)
            })
            .collect();
        let (origin, age) = tables
            .iter()
            .map(|t| {
                (
                    t.origin.clone().unwrap_or_default(),
                    t.age.clone().unwrap_or_default(),
                )
            })
            .fold((Vec::new(), Vec::new()), |(mut o, mut a), (to, ta)| {
                o.extend(to);
                a.extend(ta);
                (o, a)
            });
        FitTable {
            keys: self.key_columns(|s| rows[s]),
            origin: Some(origin),
            age: Some(age),
            values,
        }
    }
}

/// The triangle of the segment labelled `label` of a fit over `key_names`:
/// `triangle` itself when it and the fit have one segment each (the
/// segment's own triangle, whatever its label), otherwise its index
/// position labelled `label`.
fn segment_triangle<'a>(
    triangle: &'a Triangle,
    key_names: &[String],
    label: &Label,
    n_fits: usize,
) -> Result<Cow<'a, Triangle>> {
    if n_fits == 1 && triangle.index().len() == 1 {
        return Ok(Cow::Borrowed(triangle));
    }
    if triangle.key_names() != key_names {
        return Err(err(format!(
            "the triangle's keys {:?} are not the fit's {key_names:?}: give the triangle the fit \
             was made on",
            triangle.key_names()
        )));
    }
    if !triangle.index().contains(label) {
        return Err(err(format!(
            "the triangle has no segment {:?}: give the triangle the fit was made on",
            label.parts()
        )));
    }
    let values: Vec<[&str; 1]> = label.parts().iter().map(|p| [p.as_str()]).collect();
    let conditions: Vec<(&str, &[&str])> = key_names
        .iter()
        .zip(&values)
        .map(|(k, v)| (k.as_str(), &v[..]))
        .collect();
    Ok(Cow::Owned(triangle.select(&conditions)?))
}

/// Each segment's completed triangle by `f` on its fit, its position and
/// its own triangle, labelled as the fits (a failure names its segment).
fn each<T>(
    fits: &SegmentFits<T>,
    triangle: &Triangle,
    mut f: impl FnMut(usize, &T, &Triangle) -> Result<CompletedTriangle>,
) -> Result<SegmentFits<CompletedTriangle>> {
    collect_labelled(
        &fits.key_names,
        &fits.labels,
        fits.fits
            .iter()
            .zip(&fits.labels)
            .enumerate()
            .map(|(s, (fit, label))| {
                let one = segment_triangle(triangle, &fits.key_names, label, fits.len())?;
                f(s, fit, &one)
            }),
    )
}

macro_rules! point_segments {
    ($($fit:ty),*) => {$(
        impl SegmentFits<$fit> {
            /// Each segment's completed triangle, as the fit of one
            /// segment's `completed`, labelled as the fits
            /// (`reserving-v02.md` decision 38 item 20): `triangle` is the
            /// one the fits were made on, each segment's read from it by
            /// label (a fit of one segment takes a triangle of one segment
            /// whatever its label). Pick a segment's with
            /// [`get`](SegmentFits::get) or
            /// [`position`](SegmentFits::position);
            /// [`to_long`](SegmentFits::to_long) gives one long table with
            /// the key columns.
            ///
            /// Fails with [`Error::Completed`](crate::Error::Completed)
            /// when the triangle has other keys or lacks a segment, and as
            /// each segment's `completed`, naming the segment.
            pub fn completed_segments(
                &self,
                triangle: &Triangle,
                column: &str,
            ) -> Result<SegmentFits<CompletedTriangle>> {
                each(self, triangle, |_, fit, one| fit.completed(one, column))
            }
        }
    )*};
}

point_segments!(
    ChainLadderFit,
    MackFit,
    ClarkFit,
    ExpectedLossFit,
    CapeCodFit
);

impl SegmentFits<MunichFit> {
    /// Each segment's completed triangle of paid, as
    /// [`MunichFit::completed_paid`], labelled as the fits and read from
    /// `triangle` as `completed_segments` on the chain ladder's fits reads
    /// it.
    pub fn completed_paid_segments(
        &self,
        triangle: &Triangle,
        column: &str,
    ) -> Result<SegmentFits<CompletedTriangle>> {
        each(self, triangle, |_, fit, one| {
            fit.completed_paid(one, column)
        })
    }

    /// Each segment's completed triangle of incurred, as
    /// [`MunichFit::completed_incurred`]; see
    /// [`completed_paid_segments`](Self::completed_paid_segments).
    pub fn completed_incurred_segments(
        &self,
        triangle: &Triangle,
        column: &str,
    ) -> Result<SegmentFits<CompletedTriangle>> {
        each(self, triangle, |_, fit, one| {
            fit.completed_incurred(one, column)
        })
    }
}

/// One segment's completed triangle of a simulation over segments: its
/// part of the kept `cells` or its summary, `s`-th of `summaries`. A
/// segment with no future cell among kept cells projects nothing.
#[allow(clippy::too_many_arguments)]
fn simulated_segment(
    chain_ladder: &ChainLadderFit,
    cells: Option<&PredictiveDistribution>,
    summaries: Option<&Vec<CellSummary>>,
    (s, label): (usize, &Label),
    n_sims: usize,
    levels: &[f64],
    triangle: &Triangle,
    column: &str,
    method: &'static str,
) -> Result<CompletedTriangle> {
    let summary = summaries.and_then(|all| all.get(s));
    let part = match cells {
        Some(cells) => segment_part(cells, label)?,
        None => None,
    };
    let covers = summary.is_some_and(|sm| levels.iter().all(|l| sm.levels.contains(l)));
    if cells.is_some() && part.is_none() && !covers {
        let levels = if levels.is_empty() {
            &DEFAULT_LEVELS[..]
        } else {
            levels
        };
        let empty = CellSummary::empty(levels, n_sims);
        return from_summary(chain_ladder, &empty, levels, triangle, column);
    }
    from_bootstrap(
        chain_ladder,
        part.as_ref(),
        summary,
        levels,
        triangle,
        column,
        method,
    )
}

impl OdpBootstrapFits {
    /// Each segment's completed triangle, as
    /// [`OdpBootstrapFit::completed`](crate::OdpBootstrapFit::completed),
    /// labelled as the segments (`reserving-v02.md` decision 38 item 20):
    /// from each segment's [`cell_summaries`](Self::cell_summaries) or its
    /// part of the cells of
    /// [`OdpBootstrap::fit_segments_with_cells`](crate::OdpBootstrap::fit_segments_with_cells),
    /// and `triangle` the one the fits were made on, each segment's read
    /// from it by label. [`to_long`](SegmentFits::to_long) gives one long
    /// table with the key columns.
    ///
    /// Fails as `completed_segments` on the chain ladder's fits and as
    /// [`OdpBootstrapFit::completed`](crate::OdpBootstrapFit::completed),
    /// naming the segment.
    pub fn completed_segments(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<SegmentFits<CompletedTriangle>> {
        each(&self.segments, triangle, |s, fit, one| {
            simulated_segment(
                &fit.chain_ladder,
                self.cells.as_ref(),
                self.cell_summaries.as_ref(),
                (s, &self.segments.labels[s]),
                self.reserves.n_sims(),
                levels,
                one,
                column,
                "OdpBootstrapFits::completed_segments",
            )
        })
    }
}

impl MackBootstrapFits {
    /// Each segment's completed triangle, as
    /// [`OdpBootstrapFits::completed_segments`], from each segment's
    /// [`cell_summaries`](Self::cell_summaries) or its part of the cells of
    /// [`MackBootstrap::fit_segments_with_cells`](crate::MackBootstrap::fit_segments_with_cells).
    pub fn completed_segments(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<SegmentFits<CompletedTriangle>> {
        each(&self.segments, triangle, |s, fit, one| {
            simulated_segment(
                &fit.mack.chain_ladder,
                self.cells.as_ref(),
                self.cell_summaries.as_ref(),
                (s, &self.segments.labels[s]),
                self.reserves.n_sims(),
                levels,
                one,
                column,
                "MackBootstrapFits::completed_segments",
            )
        })
    }
}

#[cfg(feature = "bayes")]
impl crate::bayes::BayesOdpFits {
    /// Each segment's completed triangle, as
    /// [`OdpBootstrapFits::completed_segments`], from each segment's
    /// [`cell_summaries`](Self::cell_summaries) or its part of the cells of
    /// [`BayesOdp::fit_segments_with_cells`](crate::bayes::BayesOdp::fit_segments_with_cells).
    pub fn completed_segments(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<SegmentFits<CompletedTriangle>> {
        each(&self.segments, triangle, |s, fit, one| {
            simulated_segment(
                &fit.chain_ladder,
                self.cells.as_ref(),
                self.cell_summaries.as_ref(),
                (s, &self.segments.labels[s]),
                self.reserves.n_sims(),
                levels,
                one,
                column,
                "BayesOdpFits::completed_segments",
            )
        })
    }
}

#[cfg(feature = "bayes")]
impl crate::bayes::MeyersFits {
    /// Each segment's completed triangle, as
    /// [`OdpBootstrapFits::completed_segments`], from each segment's
    /// [`cell_summaries`](Self::cell_summaries) or its part of the cells of
    /// [`Meyers::fit_segments_with_cells`](crate::bayes::Meyers::fit_segments_with_cells).
    pub fn completed_segments(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<SegmentFits<CompletedTriangle>> {
        each(&self.segments, triangle, |s, fit, one| {
            simulated_segment(
                &fit.chain_ladder,
                self.cells.as_ref(),
                self.cell_summaries.as_ref(),
                (s, &self.segments.labels[s]),
                self.reserves.n_sims(),
                levels,
                one,
                column,
                "MeyersFits::completed_segments",
            )
        })
    }
}

#[cfg(feature = "bayes")]
impl crate::bayes::CompartmentalFits {
    /// Each segment's completed triangle of one response, as
    /// [`CompartmentalFit::completed`](crate::bayes::CompartmentalFit::completed),
    /// labelled as the segments (`reserving-v02.md` decision 38 item 20);
    /// [`to_long`](SegmentFits::to_long) gives one long table with the key
    /// columns.
    pub fn completed_segments(
        &self,
        response: crate::bayes::CompartmentalResponse,
        levels: &[f64],
    ) -> Result<SegmentFits<CompletedTriangle>> {
        let segments = &self.segments;
        collect_labelled(
            &segments.key_names,
            &segments.labels,
            segments
                .fits
                .iter()
                .map(|s| s.fit.completed(response, levels)),
        )
    }
}
