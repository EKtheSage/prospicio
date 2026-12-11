//! Occurrence ids (#1383): losses of one simulated year with the same id
//! are one occurrence, a catastrophe event that hit several classes, say.
//!
//! The ids are local to a year. Each loss's occurrence is numbered within
//! its year by first appearance, once, when the ids are set, so a tower
//! reads the numbering without sorting anything per run.

use std::borrow::Cow;

use prospicio_core::{Error, Result};

use super::EventSet;

/// A loss without an id: an occurrence of its own. Never a valid id, since
/// ids are below 2^53.
pub(crate) const NO_ID: u64 = u64::MAX;

/// The bound on occurrence ids: every id is below 2^53, so that it stays
/// exact in R and JavaScript numbers and in JSON.
pub const OCCURRENCE_ID_BOUND: u64 = 1 << 53;

/// Each loss's occurrence id and, derived from the ids and the years, its
/// occurrence's index within its year.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Occurrences {
    /// One per loss, [`NO_ID`] for a loss that is its own occurrence.
    pub(crate) ids: Vec<u64>,
    /// One per loss: its occurrence's index within its year, from 0, in
    /// the order of each occurrence's first loss.
    pub(crate) of_loss: Vec<u32>,
    /// One per year: its number of occurrences.
    pub(crate) per_year: Vec<u32>,
}

/// One year's occurrences, when two of its losses share one: each loss's
/// occurrence and their number.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OccurrenceView<'a> {
    pub(crate) of: &'a [u32],
    pub(crate) n: usize,
}

impl Occurrences {
    /// The occurrences of losses with ids `ids` in years `offsets`.
    pub(crate) fn new(ids: Vec<u64>, offsets: &[usize]) -> Self {
        let mut of_loss = vec![0u32; ids.len()];
        let mut per_year = Vec::with_capacity(offsets.len().saturating_sub(1));
        let mut keyed: Vec<(u64, usize)> = Vec::new();
        // Each loss's first loss with the same id, as an index in the year.
        let mut first: Vec<usize> = Vec::new();
        for w in offsets.windows(2) {
            let (a, b) = (w[0], w[1]);
            first.clear();
            first.extend(0..b - a);
            keyed.clear();
            keyed.extend((a..b).filter(|&k| ids[k] != NO_ID).map(|k| (ids[k], k - a)));
            keyed.sort_unstable();
            for g in keyed.chunk_by(|x, y| x.0 == y.0) {
                for &(_, j) in g {
                    first[j] = g[0].1;
                }
            }
            let mut n = 0u32;
            for j in 0..b - a {
                of_loss[a + j] = if first[j] == j {
                    n += 1;
                    n - 1
                } else {
                    of_loss[a + first[j]]
                };
            }
            per_year.push(n);
        }
        Self {
            ids,
            of_loss,
            per_year,
        }
    }

    /// The number of losses that share their occurrence with another.
    pub(crate) fn shared(&self, offsets: &[usize]) -> usize {
        let mut size = Vec::new();
        let mut shared = 0;
        for (y, w) in offsets.windows(2).enumerate() {
            size.clear();
            size.resize(self.per_year[y] as usize, 0usize);
            for &o in &self.of_loss[w[0]..w[1]] {
                size[o as usize] += 1;
            }
            shared += size.iter().filter(|&&s| s > 1).sum::<usize>();
        }
        shared
    }
}

impl EventSet {
    /// The same events with occurrence ids: one per loss, years in order as
    /// [`events`](Self::events) lists them, `None` for a loss that is an
    /// occurrence of its own. Losses of one year with the same id are one
    /// occurrence, a catastrophe event that hit several classes of a deal,
    /// say: a layer on the loss basis in [`crate::Tower::apply`] reads the
    /// occurrence's total and splits its recovery back to the losses pro
    /// rata to their parts, so ceded and net by label still add up to the
    /// totals (#1383). The ids are local to a year: the same id in two
    /// years means nothing. Replaces any ids the set had.
    ///
    /// Fails for a number of ids other than the number of losses, and for
    /// an id at or above 2^53, which would not stay exact in R and
    /// JavaScript numbers and in JSON.
    ///
    /// ```
    /// use prospicio_aggregate::{EventSet, Layer, Tower};
    ///
    /// // One storm hits property (60) and marine (40): one occurrence of 100.
    /// let events = EventSet::from_years(vec![vec![60.0, 40.0]], 0)
    ///     .unwrap()
    ///     .with_occurrence_ids(vec![Some(7), Some(7)])
    ///     .unwrap();
    /// assert_eq!(events.occurrence_losses(0).as_ref(), [100.0]);
    /// let cat = Tower::new(vec![Layer::xol("50x50", 50.0, 50.0).unwrap()]).unwrap();
    /// let ceded = cat.ceded_events(&events, &["50x50"]).unwrap();
    /// assert_eq!(ceded.events(0), [30.0, 20.0]);
    /// ```
    pub fn with_occurrence_ids(mut self, ids: Vec<Option<u64>>) -> Result<Self> {
        if ids.len() != self.losses.len() {
            return Err(Error::Data(format!(
                "{} occurrence ids for {} losses",
                ids.len(),
                self.losses.len()
            )));
        }
        if let Some(k) = ids
            .iter()
            .position(|id| id.is_some_and(|i| i >= OCCURRENCE_ID_BOUND))
        {
            return Err(Error::Data(format!(
                "loss {}: the occurrence id {} is not below 2^53, so it would not stay exact in \
                 R and JavaScript numbers and in JSON",
                k + 1,
                ids[k].expect("an id")
            )));
        }
        let ids = ids.into_iter().map(|id| id.unwrap_or(NO_ID)).collect();
        self.occurrences = Some(Occurrences::new(ids, &self.offsets));
        Ok(self)
    }

    /// The same events without occurrence ids: each loss an occurrence of
    /// its own.
    pub fn without_occurrence_ids(mut self) -> Self {
        self.occurrences = None;
        self
    }

    /// Whether the losses carry occurrence ids.
    pub fn has_occurrence_ids(&self) -> bool {
        self.occurrences.is_some()
    }

    /// Year `sim`'s occurrence ids, one per loss (`None` for a loss that is
    /// its own occurrence), when the losses carry ids.
    pub fn occurrence_ids(&self, sim: usize) -> Option<Vec<Option<u64>>> {
        self.occurrences.as_ref().map(|o| {
            o.ids[self.offsets[sim]..self.offsets[sim + 1]]
                .iter()
                .map(|&id| (id != NO_ID).then_some(id))
                .collect()
        })
    }

    /// The number of occurrences in each year: [`counts`](Self::counts)
    /// without ids, fewer where losses share an id.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_years(vec![vec![1.0, 2.0, 3.0], vec![4.0]], 0)
    ///     .unwrap()
    ///     .with_occurrence_ids(vec![Some(1), None, Some(1), Some(1)])
    ///     .unwrap();
    /// assert_eq!(events.counts(), [3, 1]);
    /// assert_eq!(events.occurrence_counts(), [2, 1]);
    /// ```
    pub fn occurrence_counts(&self) -> Vec<usize> {
        match &self.occurrences {
            Some(o) => o.per_year.iter().map(|&n| n as usize).collect(),
            None => self.counts(),
        }
    }

    /// Year `sim`'s occurrence totals, in the order of each occurrence's
    /// first loss: each the sum of its losses in their order. Without ids,
    /// or in a year where no two losses share one, the year's losses as
    /// [`events`](Self::events) gives them, borrowed.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_years(vec![vec![1.0, 2.0, 3.0]], 0)
    ///     .unwrap()
    ///     .with_occurrence_ids(vec![Some(4), None, Some(4)])
    ///     .unwrap();
    /// assert_eq!(events.occurrence_losses(0).as_ref(), [4.0, 2.0]);
    /// ```
    pub fn occurrence_losses(&self, sim: usize) -> Cow<'_, [f64]> {
        let losses = self.events(sim);
        match self.occurrence_view(sim) {
            None => Cow::Borrowed(losses),
            Some(v) => {
                let mut out = vec![0.0; v.n];
                for (&x, &o) in losses.iter().zip(v.of) {
                    out[o as usize] += x;
                }
                Cow::Owned(out)
            }
        }
    }

    /// Year `sim`'s occurrences when two of its losses share one; `None`
    /// without ids or when every loss is its own occurrence, which is the
    /// signal to read the losses one by one as before #1383.
    pub(crate) fn occurrence_view(&self, sim: usize) -> Option<OccurrenceView<'_>> {
        let o = self.occurrences.as_ref()?;
        let (a, b) = (self.offsets[sim], self.offsets[sim + 1]);
        let n = o.per_year[sim] as usize;
        (n < b - a).then(|| OccurrenceView {
            of: &o.of_loss[a..b],
            n,
        })
    }

    /// Whether some year has two losses with the same occurrence id.
    pub(crate) fn shares_occurrences(&self) -> bool {
        self.occurrences.as_ref().is_some_and(|o| {
            o.per_year
                .iter()
                .zip(self.offsets.windows(2))
                .any(|(&n, w)| (n as usize) < w[1] - w[0])
        })
    }

    /// The number of losses that share their occurrence with another, when
    /// the losses carry ids.
    pub(crate) fn shared_losses(&self) -> Option<usize> {
        self.occurrences.as_ref().map(|o| o.shared(&self.offsets))
    }

    /// Each loss's occurrence as one index across every year (year `y`'s
    /// occurrences after those of the years before it), when the losses
    /// carry ids.
    pub(crate) fn global_occurrences(&self) -> Option<Vec<usize>> {
        let o = self.occurrences.as_ref()?;
        let mut out = Vec::with_capacity(o.ids.len());
        let mut base = 0usize;
        for (y, w) in self.offsets.windows(2).enumerate() {
            out.extend(o.of_loss[w[0]..w[1]].iter().map(|&j| base + j as usize));
            base += o.per_year[y] as usize;
        }
        Some(out)
    }

    /// The same events with each loss's id replaced by `base` plus its
    /// occurrence's index within its year, and the next free base: ids
    /// that no other set given a later base can share, for joining several
    /// accident years into one path without two years' ids meeting. A set
    /// without ids is returned as it is, with `base` unchanged.
    pub(crate) fn with_ids_from(mut self, base: u64) -> (Self, u64) {
        let Some(o) = &mut self.occurrences else {
            return (self, base);
        };
        for (id, &j) in o.ids.iter_mut().zip(&o.of_loss) {
            *id = base + u64::from(j);
        }
        let next = base + o.per_year.iter().copied().max().map_or(0, u64::from);
        (self, next)
    }

    /// The ids of the losses `keep` (indices among all the losses), years
    /// `offsets` of the result: for a transform that keeps each loss with
    /// its id.
    pub(crate) fn occurrences_of(&self, keep: &[usize], offsets: &[usize]) -> Option<Occurrences> {
        self.occurrences
            .as_ref()
            .map(|o| Occurrences::new(keep.iter().map(|&k| o.ids[k]).collect(), offsets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occurrences_are_numbered_by_first_appearance_within_each_year() {
        let ids = vec![5, NO_ID, 3, 5, 3, 9, 9, NO_ID, 5];
        let o = Occurrences::new(ids, &[0, 5, 5, 9]);
        assert_eq!(o.of_loss, [0, 1, 2, 0, 2, 0, 0, 1, 2]);
        assert_eq!(o.per_year, [3, 0, 3]);
        assert_eq!(o.shared(&[0, 5, 5, 9]), 6);
    }

    #[test]
    fn a_year_without_a_shared_id_has_no_view() {
        let e = EventSet::from_years(vec![vec![1.0, 2.0], vec![3.0, 4.0]], 0)
            .unwrap()
            .with_occurrence_ids(vec![Some(1), Some(2), Some(1), Some(1)])
            .unwrap();
        assert!(e.occurrence_view(0).is_none());
        assert_eq!(e.occurrence_view(1).unwrap().n, 1);
        assert!(matches!(e.occurrence_losses(0), Cow::Borrowed(_)));
        assert_eq!(e.occurrence_losses(1).as_ref(), [7.0]);
        assert_eq!(e.global_occurrences().unwrap(), [0, 1, 2, 2]);
        assert!(e.shares_occurrences());
    }

    #[test]
    fn ids_are_checked() {
        let e = EventSet::from_years(vec![vec![1.0, 2.0]], 0).unwrap();
        assert!(e.clone().with_occurrence_ids(vec![Some(1)]).is_err());
        let err = e
            .clone()
            .with_occurrence_ids(vec![None, Some(OCCURRENCE_ID_BOUND)])
            .unwrap_err()
            .to_string();
        assert!(err.contains("loss 2") && err.contains("2^53"), "{err}");
        assert!(
            e.with_occurrence_ids(vec![None, Some(OCCURRENCE_ID_BOUND - 1)])
                .is_ok()
        );
    }
}
