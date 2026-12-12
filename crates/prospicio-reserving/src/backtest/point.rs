//! Deterministic forecasts from a calendar prefix of the source triangle.

use super::{CellForecast, TriangleFrame, TriangleModel, data};
use crate::{Benktander, CompletedTriangle, OneYearMethod, Result, Triangle};
use prospicio_prob::{PredictiveDistribution, Provenance};

impl OneYearMethod {
    fn complete_training(
        &self,
        cells: &TriangleFrame,
        training: &Triangle,
    ) -> Result<CompletedTriangle> {
        let column = &cells.column;
        // Resolve positional priors before the cut discards recent origins.
        // The segment fit then looks them up by origin on the smaller grid.
        let fit = |m: &Benktander, exposure: &str| {
            m.fit_segment(
                &training.segment(column)?,
                &training.segment(exposure)?,
                exposure,
            )?
            .completed(training, column)
        };
        match self.keyed(&cells.source.origins())? {
            Self::ChainLadder(m) => m.fit(training, column)?.completed(training, column),
            Self::ExpectedLoss(m, e) => fit(&m.as_benktander(), &e),
            Self::BornhuetterFerguson(m, e) => fit(&m.as_benktander(), &e),
            Self::Benktander(m, e) => fit(&m, &e),
            Self::CapeCod(m, e) => m.fit(training, column, &e)?.completed(training, column),
        }
    }
}

impl TriangleModel for OneYearMethod {
    fn name(&self) -> &str {
        match self {
            Self::ChainLadder(_) => "chain_ladder",
            Self::ExpectedLoss(..) => "expected_loss",
            Self::BornhuetterFerguson(..) => "bornhuetter_ferguson",
            Self::Benktander(..) => "benktander",
            Self::CapeCod(..) => "cape_cod",
        }
    }

    fn is_point(&self) -> bool {
        true
    }

    fn forecast(
        &self,
        cells: &TriangleFrame,
        train: &[usize],
        test: &[usize],
        _n_sims: usize,
        _seed: u64,
    ) -> Result<CellForecast> {
        if train.is_empty()
            || test.is_empty()
            || train.iter().chain(test).any(|&r| r >= cells.n_rows())
        {
            return Err(data(
                "a point forecast needs valid nonempty training and test rows".into(),
            ));
        }
        let origin = |r| cells.origins()[cells.origin_of(r)];
        let age = |r| cells.ages()[cells.development_of(r)];
        let valuation = |r| origin(r).start().add_months(i64::from(age(r)) - 1);
        let cutoff = train.iter().map(|&r| valuation(r)).max().unwrap();
        // Refitting the whole prefix must never restore a row a caller withheld.
        let mut sorted = train.to_vec();
        sorted.sort_unstable();
        if !sorted.into_iter().eq(cells
            .observed()
            .iter()
            .copied()
            .filter(|&r| valuation(r) <= cutoff))
            || test.iter().any(|&r| valuation(r) <= cutoff)
        {
            return Err(data(
                "point methods require all observed training diagonals before the test rows".into(),
            ));
        }
        let training = cells.source.as_at(cutoff)?;
        let completed = self.complete_training(cells, &training)?;
        let mean = test
            .iter()
            .map(|&r| {
                let o = completed.origins.iter().position(|&x| x == origin(r));
                let d = completed.development.iter().position(|&x| x == age(r));
                o.zip(d)
                    .and_then(|(o, d)| completed.incremental(o, d))
                    .ok_or_else(|| {
                        data(format!(
                            "no projected increment for {} at age {}",
                            origin(r),
                            age(r)
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let keys = test.iter().map(|&r| vec![(r as i64).into()]).collect();
        let distribution = PredictiveDistribution::from_draws(
            vec!["row".into()],
            keys,
            mean.clone(),
            Provenance::new(self.name()),
        )?;
        Ok(CellForecast {
            mean,
            distribution,
            log_density: None,
            diagnostics: None,
        })
    }
}
