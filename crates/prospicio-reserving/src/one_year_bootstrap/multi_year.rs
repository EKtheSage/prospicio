//! Successive calendar years on one simulated run-off per replication.

use super::{
    Error, Failures, InputHasher, Month, Mutex, NextCells, NextYear, OneYearMethod,
    PredictiveDistribution, Prepared, Provenance, Result, Run, RunObserver, Segment, Sims,
    StreamRng, Triangle, YearCells,
};

/// A single segment's claims development results in successive twelve-month
/// periods. Each row is one path. Its bootstrap factors and any tail draw
/// are shared across years. After each year the method is refitted on all
/// observations and the simulated cells to date. The exposure history and
/// origin-specific priors stay fixed, while the valuation date advances.
///
/// Both distributions have dimensions `year` (one-based), then `origin`.
/// A positive result is a release: the previous ultimate exceeds the new
/// one. The first year uses the same random draws as the one-year view.
#[derive(Debug, Clone)]
pub struct MultiYearFit {
    /// Origin labels in the order used within each year.
    pub origins: Vec<prospicio_core::Period>,
    /// Opening ultimate for each origin, oldest first.
    pub opening_ultimate: Vec<f64>,
    /// Opening ultimate less the latest cumulative amount.
    pub opening_reserve: Vec<f64>,
    /// Annual change, previous ultimate minus the current ultimate.
    pub cdr: PredictiveDistribution,
    /// Result for years one through t, opening minus the current ultimate.
    pub cumulative_cdr: PredictiveDistribution,
}

impl<B: NextYear> Prepared<B> {
    /// Use exactly the one-year calendar for the first year. Carry the
    /// position of each origin forward and pay each tail only once.
    fn calendar(&self, years: usize) -> Vec<Vec<YearCells>> {
        let segment = &self.segment;
        let mut latest = self.fit.bootstrap.chain_ladder().latest_position.clone();
        let mut closed = vec![false; segment.n_origins];
        let mut opening = latest
            .iter()
            .enumerate()
            .map(|(o, &d)| segment.valuation_of(o, d))
            .max()
            .expect("a segment has an origin");
        let mut schedule = Vec::with_capacity(years);
        for t in 0..years {
            let mut year = if t == 0 {
                self.year.clone()
            } else {
                YearCells::after(
                    segment,
                    &latest,
                    |o, d| segment.valuation_of(o, d),
                    self.tailed,
                    opening,
                )
            };
            year.retain(|y| !closed[y.origin]);
            for y in &year {
                latest[y.origin] = y.last;
                closed[y.origin] = y.tail;
            }
            schedule.push(year);
            opening = opening.add_months(12);
        }
        schedule
    }

    fn cumulative_path(
        &self,
        method: &OneYearMethod,
        mut closing: Month,
        schedule: &[&[YearCells]],
        rng: &mut StreamRng,
        row: &mut [f64],
    ) -> Result<()> {
        let path = self
            .fit
            .bootstrap
            .draw_path(&self.draw, &self.segment, schedule, None, rng)?;
        let mut history = NextCells::default();
        for (next, result) in path
            .into_iter()
            .zip(row.chunks_exact_mut(self.segment.n_origins))
        {
            history.cells.extend(next.cells);
            history.closed.extend(next.closed);
            Run {
                prepared: self,
                method,
                closing,
                label: None,
            }
            .rereserve(&history, result)?;
            closing = closing.add_months(12);
        }
        Ok(())
    }
}

impl Sims<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multi_year<B: NextYear>(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        years: usize,
        observer: Option<&dyn RunObserver>,
        model: impl Fn(&Segment) -> Result<(B, B::Draw)>,
        provenance: impl FnOnce(InputHasher) -> Provenance,
    ) -> Result<MultiYearFit> {
        if years == 0 {
            return Err(Error::Bootstrap("years must be positive"));
        }
        let (p, method, closing, hasher) = self.prepare_single(triangle, column, method, model)?;
        let origins = &p.segment.origins;
        let n = origins.len();
        let width = years.checked_mul(n);
        if width.is_none_or(|v| v > crate::triangle::MAX_DENSE_CELLS)
            || width
                .and_then(|v| v.checked_mul(self.n_sims))
                .is_none_or(|v| std::alloc::Layout::array::<f64>(v).is_err())
            || i32::try_from(years)
                .ok()
                .and_then(|v| triangle.valuation().year().checked_add(v))
                .is_none()
        {
            return Err(Error::Bootstrap(
                "multi-year horizon or draw matrix is too large",
            ));
        }
        let calendar = p.calendar(years);
        let schedule: Vec<_> = calendar.iter().map(Vec::as_slice).collect();
        let keys = (1..=years)
            .flat_map(|t| {
                origins
                    .iter()
                    .map(move |&o| vec![(t as i64).into(), o.into()])
            })
            .collect();
        let mut audit = self
            .record(&method, provenance(hasher))
            .param("years", years);
        audit.model = audit.model.replace("_one_year", "_multi_year");
        let failures = Mutex::new(Failures::default());
        let cumulative_cdr = PredictiveDistribution::simulate_observed(
            true,
            vec!["year".into(), "origin".into()],
            keys,
            self.n_sims,
            self.seed,
            audit.param("cumulative", true),
            observer,
            |rng, row| {
                if let Err(e) = p.cumulative_path(&method, closing, &schedule, rng, row) {
                    row.fill(0.0);
                    failures.lock().unwrap_or_else(|e| e.into_inner()).record(e);
                }
            },
        )?;
        let failures = failures.into_inner().unwrap_or_else(|e| e.into_inner());
        if let Some((_, source)) = failures.first {
            return Err(Error::OneYear {
                failed: failures.count,
                n_sims: self.n_sims,
                source: Box::new(source),
            });
        }
        let mut annual = cumulative_cdr.draw_matrix().to_vec();
        for row in annual.chunks_exact_mut(cumulative_cdr.n_components()) {
            // Work backwards so the previous year's result is still cumulative.
            for j in (n..row.len()).rev() {
                row[j] -= row[j - n];
            }
        }
        let mut audit = cumulative_cdr.provenance().clone();
        audit.parameters.retain(|(key, _)| key != "cumulative");
        let cdr = PredictiveDistribution::from_draws(
            cumulative_cdr.dims().to_vec(),
            cumulative_cdr.components().to_vec(),
            annual,
            audit.param("cumulative", false),
        )?;
        Ok(MultiYearFit {
            origins: origins.clone(),
            opening_ultimate: p.fit.opening_ultimate,
            opening_reserve: p.fit.opening_reserve,
            cdr,
            cumulative_cdr,
        })
    }
}
