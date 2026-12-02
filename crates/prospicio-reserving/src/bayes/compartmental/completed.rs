//! The completed triangle of a compartmental fit (`reserving-v02.md`
//! decision 38 item 13, #1247): its observed cells and the posterior
//! predictive cells it always keeps.

use prospicio_core::{Lag, Period};
use prospicio_prob::{KeyValue, PredictiveDistribution};

use super::results::{CompartmentalFit, CompartmentalFits};
use super::settings::CompartmentalResponse;
use crate::completed::{
    CellStatus, CellSummary, CompletedTriangle, DEFAULT_LEVELS, Rows, fill_grid,
};
use crate::error::{Error, Result};

impl CompartmentalFit {
    /// The completed triangle of one response on the square's ages: the
    /// observed cells the fit was made on (amounts, the second response as
    /// fitted), and each future cell the mean of [`paid`](Self::paid) or
    /// [`outstanding`](Self::outstanding), with its standard deviation and
    /// percentiles at `levels` ([`DEFAULT_LEVELS`] when empty). The fit
    /// keeps every draw, so any level reads.
    ///
    /// Each row runs to the square's last age. An origin with no observed
    /// cell (drawn from the population) is projected from its first age,
    /// with `latest_position` 0 and its reserve its last value. Under
    /// [`Fitted::IncurredOnly`](super::Fitted::IncurredOnly) the paid
    /// cells are the expected paid of each draw, without observation
    /// noise, as in [`paid`](Self::paid). The paid triangle's last means
    /// are each origin's latest paid plus its mean reserve.
    ///
    /// Fails with [`Error::NotSupported`] for the second response of a fit
    /// of paid alone, and with [`Error::InvalidSetting`] for a level
    /// outside `[0, 1]`.
    pub fn completed(
        &self,
        response: CompartmentalResponse,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let levels = if levels.is_empty() {
            &DEFAULT_LEVELS[..]
        } else {
            levels
        };
        let data = &self.data;
        let (observed, draws, column) = match response {
            CompartmentalResponse::Paid => (&data.paid, &self.paid, "paid"),
            CompartmentalResponse::Second => match &self.outstanding {
                Some(draws) => (
                    &data.outstanding,
                    draws,
                    if self.model.response.incurred {
                        "incurred"
                    } else {
                        "outstanding"
                    },
                ),
                None => {
                    return Err(Error::NotSupported {
                        setting: "Fitted::PaidOnly",
                        method: "CompartmentalFit::completed",
                        reason: "a fit of paid alone has no second response",
                    });
                }
            },
        };
        let n = data.origins.len();
        let nd = data.n_ages;
        let mut values = vec![None; n * nd];
        let mut status = vec![CellStatus::Missing; n * nd];
        let mut starts = vec![0; n];
        let mut latest_position = vec![0; n];
        let mut latest = vec![0.0; n];
        for &(o, k, v) in observed {
            values[o * nd + k] = Some(v);
            status[o * nd + k] = CellStatus::Observed;
            if k + 1 > starts[o] {
                starts[o] = k + 1;
                latest_position[o] = k;
                latest[o] = v;
            }
        }
        let summary = summary(&data.origins, draws, levels)?;
        let rows = Rows {
            origins: &data.origins,
            latest: &latest,
            latest_position: &latest_position,
            development: (0..nd).map(|k| data.age(k)).collect(),
            has_tail_age: false,
        };
        fill_grid((values, status), &starts, rows, &summary, levels, column)
    }
}

impl CompartmentalFits {
    /// The completed triangle of one segment, chosen as in
    /// [`SegmentFits::position`](crate::segments::SegmentFits::position), and
    /// one response, as [`CompartmentalFit::completed`]: its cells are the
    /// segment's part of the joint simulations.
    pub fn completed(
        &self,
        keys: &[(&str, &str)],
        response: CompartmentalResponse,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let s = self.segments.position(keys)?;
        self.segments.fits[s].fit.completed(response, levels)
    }
}

/// The summary of a response's future cumulative cells, dimensions
/// `origin` and `age` (months).
fn summary(
    origins: &[Period],
    draws: &PredictiveDistribution,
    levels: &[f64],
) -> Result<CellSummary> {
    let keys = draws
        .components()
        .iter()
        .map(|key| match &key[..] {
            [.., KeyValue::Period(origin), KeyValue::Int(age)] => Ok((*origin, *age as Lag)),
            _ => Err(Error::Completed(
                "the compartmental cells are not keyed by origin and age".into(),
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    let n = draws.n_components();
    let rows = draws.draw_matrix();
    CellSummary::of_cumulative(
        origins,
        &keys,
        draws.n_sims(),
        |i, j| rows[i * n + j],
        levels,
    )
}

#[cfg(test)]
mod tests {
    use prospicio_core::Period;
    use prospicio_prob::{Distribution, KeyValue};

    use super::super::settings::{CompartmentalResponse, Outstanding};
    use super::super::tests::{PAID, lines, quick, segments_of, triangle};
    use crate::completed::CellStatus;
    use crate::error::Error;

    #[test]
    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "samples with NUTS; needs --features slow-tests"
    )]
    fn each_response_completes_to_the_last_age_of_the_square() {
        let tri = triangle(true);
        let fit = quick(1)
            .fit(&tri, "paid", Outstanding::Column("os"), "premium")
            .unwrap();
        let paid = fit.completed(CompartmentalResponse::Paid, &[]).unwrap();
        assert_eq!(paid.column, "paid");
        assert_eq!(
            paid.development,
            (1..=10).map(|a| 12 * a).collect::<Vec<_>>()
        );
        assert_eq!(paid.origins.len(), 10);
        assert!(!paid.has_tail_age);
        // The observed cells are the triangle's.
        assert_eq!(paid.get(0, 0), Some(PAID[0][0]));
        // 1988 is observed to age 9, its age 10 projected.
        assert_eq!(paid.status(0, 8), CellStatus::Observed);
        assert_eq!(paid.status(0, 9), CellStatus::Projected);
        // 1997 has no observed cell: projected from its first age.
        assert_eq!(paid.latest_position[9], 0);
        assert_eq!(paid.status(9, 0), CellStatus::Projected);
        // Each projected mean is the cell's, and each row's reserve the fit's.
        let reserves = paid.reserves();
        for (o, origin) in paid.origins.iter().enumerate() {
            let reserve = fit.reserves.marginal(&vec![(*origin).into()]).unwrap();
            let r = reserve.mean();
            assert!(
                (reserves[o] - r).abs() <= 1e-9 * r.abs().max(1.0),
                "{origin}"
            );
            for (d, &age) in paid.development.iter().enumerate() {
                if paid.status(o, d) != CellStatus::Projected {
                    continue;
                }
                let key = vec![(*origin).into(), KeyValue::Int(i64::from(age))];
                let cell = fit.paid.marginal(&key).unwrap().mean();
                let got = paid.get(o, d).unwrap();
                assert!((got - cell).abs() <= 1e-9 * cell.abs(), "{origin} {age}");
                let q = |l| paid.percentile(o, d, l).unwrap();
                assert!(q(0) <= q(1) && q(1) <= q(2));
            }
        }
        let n_projected = |c: &crate::completed::CompletedTriangle| {
            c.status
                .iter()
                .filter(|s| **s == CellStatus::Projected)
                .count()
        };
        assert_eq!(n_projected(&paid), fit.paid.n_components());
        // The second response, at any level, since every draw is kept.
        let os = fit
            .completed(CompartmentalResponse::Second, &[0.25])
            .unwrap();
        assert_eq!(os.column, "outstanding");
        assert_eq!(os.spread.as_ref().unwrap().levels, [0.25]);
        assert_eq!(
            n_projected(&os),
            fit.outstanding.as_ref().unwrap().n_components()
        );
        // A fit of paid alone has no second response; a level is in [0, 1].
        let mut paid_only = fit.clone();
        paid_only.outstanding = None;
        assert!(matches!(
            paid_only.completed(CompartmentalResponse::Second, &[]),
            Err(Error::NotSupported { .. })
        ));
        assert!(matches!(
            fit.completed(CompartmentalResponse::Paid, &[1.5]),
            Err(Error::InvalidSetting { .. })
        ));
        assert_eq!(fit.population_origins, [Period::year(1997)]);
    }

    #[test]
    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "samples with NUTS; needs --features slow-tests"
    )]
    fn over_segments_each_segment_completes_from_its_part() {
        let tri = lines(&["A", "B"], true);
        let fits = segments_of(&quick(1), &tri);
        for (k, lob) in ["A", "B"].into_iter().enumerate() {
            let one = fits
                .completed(&[("lob", lob)], CompartmentalResponse::Paid, &[])
                .unwrap();
            let own = fits.segments.fits[k]
                .fit
                .completed(CompartmentalResponse::Paid, &[])
                .unwrap();
            assert_eq!(one, own);
            let reserves = one.reserves();
            let fit = &fits.segments.fits[k].fit;
            for (o, origin) in one.origins.iter().enumerate() {
                let r = fit
                    .reserves
                    .marginal(&vec![KeyValue::from(lob.to_string()), (*origin).into()])
                    .or_else(|| fit.reserves.marginal(&vec![(*origin).into()]))
                    .unwrap()
                    .mean();
                assert!((reserves[o] - r).abs() <= 1e-9 * r.abs().max(1.0));
            }
        }
        assert!(
            fits.completed(&[("lob", "C")], CompartmentalResponse::Paid, &[])
                .is_err()
        );
        // Every segment's at once (#1250), with the key column in the long
        // table.
        let all = fits
            .completed_segments(CompartmentalResponse::Paid, &[])
            .unwrap();
        for (k, lob) in ["A", "B"].into_iter().enumerate() {
            let one = fits
                .completed(&[("lob", lob)], CompartmentalResponse::Paid, &[])
                .unwrap();
            assert_eq!(all.fits[k], one);
        }
        let long = all.to_long();
        assert_eq!(long.keys[0].0, "lob");
        assert_eq!(
            long.n_rows(),
            all.fits.iter().map(|f| f.to_long().n_rows()).sum::<usize>()
        );
    }
}
