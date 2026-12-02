//! The completed triangle of a fit of a latest diagonal (`reserving-v02.md`
//! decision 38 item 20, #1250): the diagonal's latest value of each origin
//! and the cells the fit projects on its grid, with no observed history.

use prospicio_core::Period;

use super::{CellStatus, CompletedTriangle, err, project};
use crate::chain_ladder::ChainLadderFit;
use crate::error::Result;
use crate::expected_loss::{CapeCodFit, ExpectedLossFit};
use crate::latest_diagonal::{LatestDiagonal, LatestDiagonals};
use crate::segments::{SegmentFits, collect_labelled};

/// The name of a diagonal's measure in its completed triangle.
const LATEST: &str = "latest";

/// The completed triangle of a fit of `diagonal`, each projected row
/// ending at `ultimate`: the latest cells alone, checked to be the ones
/// the fit was made on.
fn from_diagonal(
    fit: &ChainLadderFit,
    ultimate: &[f64],
    diagonal: &LatestDiagonal,
) -> Result<CompletedTriangle> {
    let ages = &fit.development.development;
    if diagonal.origins().len() != fit.origins.len() {
        return Err(err(format!(
            "the diagonal has {} origins, the fit {}: give the diagonal the fit was made on",
            diagonal.origins().len(),
            fit.origins.len()
        )));
    }
    let grain = diagonal.origin_grain();
    for ((&month, &age), &latest) in diagonal
        .origins()
        .iter()
        .zip(diagonal.ages())
        .zip(diagonal.latest())
    {
        let origin = Period::containing(month, grain);
        let same = fit
            .origins
            .iter()
            .position(|&o| o == origin)
            .is_some_and(|o| {
                fit.latest[o] == latest && ages.get(fit.latest_position[o]) == Some(&age)
            });
        if !same {
            return Err(err(format!(
                "origin {origin} at {age} months with latest value {latest} is not the fit's: \
                 give the diagonal the fit was made on"
            )));
        }
    }
    Ok(project(fit, ultimate, LATEST, |nd| {
        let mut values = vec![None; fit.origins.len() * nd];
        let mut status = vec![CellStatus::Missing; values.len()];
        for (o, (&l, &latest)) in fit.latest_position.iter().zip(&fit.latest).enumerate() {
            values[o * nd + l] = Some(latest);
            status[o * nd + l] = CellStatus::Observed;
        }
        (values, status)
    }))
}

impl ChainLadderFit {
    /// The completed triangle of a fit of a latest diagonal
    /// ([`ChainLadder::fit_diagonal`](crate::ChainLadder::fit_diagonal),
    /// `reserving-v02.md` decision 38 item 20): on the fit's grid (the
    /// diagonal's and the pattern's ages, decisions 16 and 18) each
    /// origin's latest value, the only observed cell, and after it the
    /// value developed by the fit's factors, as
    /// [`completed`](Self::completed) projects, ending at the ultimate
    /// (with a tail at one more age, one grid period past the last). There
    /// is no history: every cell before an origin's latest age is
    /// [`Missing`](CellStatus::Missing). The column is named `latest`.
    ///
    /// ```
    /// use prospicio_reserving::{
    ///     CellStatus, ChainLadder, Development, Grain, LatestDiagonal, Month, PatternKind,
    ///     SelectedPattern,
    /// };
    ///
    /// // Factors to ultimate at 12, 24 and 36 months; an origin at 18.
    /// let pattern =
    ///     SelectedPattern::new(PatternKind::AgeToUltimate, vec![(12, 4.0), (24, 2.0), (36, 1.0)]);
    /// let diagonal =
    ///     LatestDiagonal::new(Grain::Year, &[Month::january(2024)], &[18], &[100.0])?;
    /// let fit = ChainLadder {
    ///     development: Development { pattern: Some(pattern), ..Default::default() },
    ///     ..Default::default()
    /// }
    /// .fit_diagonal(&diagonal)?;
    /// let full = fit.completed_diagonal(&diagonal)?;
    /// // A half-year grid from 12 to 36 months.
    /// assert_eq!(full.development, [12, 18, 24, 30, 36]);
    /// assert_eq!(full.status(0, 0), CellStatus::Missing);
    /// assert_eq!(full.get(0, 1), Some(100.0));
    /// assert_eq!(full.get(0, 4), Some(fit.ultimate[0]));
    /// # Ok::<(), prospicio_reserving::Error>(())
    /// ```
    ///
    /// Fails with [`Error::Completed`](crate::Error::Completed) when
    /// `diagonal` is not the one the fit was made on (other origins, ages
    /// or latest values).
    pub fn completed_diagonal(&self, diagonal: &LatestDiagonal) -> Result<CompletedTriangle> {
        from_diagonal(self, &self.ultimate, diagonal)
    }
}

impl ExpectedLossFit {
    /// The completed triangle of a fit of a latest diagonal, as
    /// [`ChainLadderFit::completed_diagonal`], with this method's reserve
    /// emerging by the pattern as [`completed`](Self::completed) has it.
    pub fn completed_diagonal(&self, diagonal: &LatestDiagonal) -> Result<CompletedTriangle> {
        from_diagonal(&self.chain_ladder, &self.ultimate, diagonal)
    }
}

impl CapeCodFit {
    /// The completed triangle of a fit of a latest diagonal, as
    /// [`ExpectedLossFit::completed_diagonal`].
    pub fn completed_diagonal(&self, diagonal: &LatestDiagonal) -> Result<CompletedTriangle> {
        self.expected_loss.completed_diagonal(diagonal)
    }
}

/// Each segment's completed triangle of a fit of latest diagonals over
/// segments, labelled as the fits.
fn each_diagonal<T>(
    fits: &SegmentFits<T>,
    diagonals: &LatestDiagonals,
    f: impl Fn(&T, &LatestDiagonal) -> Result<CompletedTriangle>,
) -> Result<SegmentFits<CompletedTriangle>> {
    let one = fits.len() == 1 && diagonals.len() == 1;
    collect_labelled(
        &fits.key_names,
        &fits.labels,
        fits.fits.iter().zip(&fits.labels).map(|(fit, label)| {
            let diagonal = match diagonals.get(label) {
                Some(d) => d,
                None if one => &diagonals.diagonals()[0],
                None => {
                    return Err(err(format!(
                        "the diagonals have no segment {:?}: give the diagonals the fit was made on",
                        label.parts()
                    )));
                }
            };
            f(fit, diagonal)
        }),
    )
}

impl SegmentFits<ChainLadderFit> {
    /// Each segment's completed triangle of a fit of latest diagonals
    /// ([`ChainLadder::fit_diagonal_segments`](crate::ChainLadder::fit_diagonal_segments)),
    /// as [`ChainLadderFit::completed_diagonal`], each segment's from the
    /// diagonal of the same label (a fit of one segment takes a diagonal
    /// of one segment whatever its label); [`to_long`](SegmentFits::to_long)
    /// gives one long table with the key columns.
    pub fn completed_diagonal_segments(
        &self,
        diagonals: &LatestDiagonals,
    ) -> Result<SegmentFits<CompletedTriangle>> {
        each_diagonal(self, diagonals, ChainLadderFit::completed_diagonal)
    }
}

impl SegmentFits<ExpectedLossFit> {
    /// Each segment's completed triangle of a fit of latest diagonals, as
    /// the chain ladder's (`completed_diagonal_segments` on
    /// `SegmentFits<ChainLadderFit>`).
    pub fn completed_diagonal_segments(
        &self,
        diagonals: &LatestDiagonals,
    ) -> Result<SegmentFits<CompletedTriangle>> {
        each_diagonal(self, diagonals, ExpectedLossFit::completed_diagonal)
    }
}

impl SegmentFits<CapeCodFit> {
    /// Each segment's completed triangle of a fit of latest diagonals, as
    /// the chain ladder's (`completed_diagonal_segments` on
    /// `SegmentFits<ChainLadderFit>`).
    pub fn completed_diagonal_segments(
        &self,
        diagonals: &LatestDiagonals,
    ) -> Result<SegmentFits<CompletedTriangle>> {
        each_diagonal(self, diagonals, CapeCodFit::completed_diagonal)
    }
}
