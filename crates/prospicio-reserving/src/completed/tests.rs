use super::*;
use crate::triangle::tests::{annual, raa};
use crate::triangle::{DevelopmentColumn, Long};
use crate::{
    BornhuetterFerguson, ChainLadder, ExpectedLoss, Grain, Mack, MackBootstrap, OdpBootstrap,
};
use prospicio_core::Month;

fn close(got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "got {got}, want {want}");
}

/// Three origins of paid with a premium column, the hand example of the
/// module: factors 1.5 and 1.2.
fn with_premium() -> Triangle {
    let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
    Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&[12, 24, 36, 12, 24, 12]),
        values: &[
            ("paid", &[100.0, 150.0, 180.0, 120.0, 180.0, 90.0]),
            ("premium", &[300.0, 300.0, 300.0, 320.0, 320.0, 350.0]),
        ],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

#[test]
fn chain_ladder_by_hand() {
    let tri = with_premium();
    let fit = ChainLadder::default().fit(&tri, "paid").unwrap();
    assert_eq!(fit.ldf(), [1.5, 1.2]);
    let full = fit.completed(&tri, "paid").unwrap();
    assert_eq!(full.development, [12, 24, 36]);
    assert!(!full.has_tail_age && full.spread.is_none());
    // Observed cells are the triangle's, to the bit.
    assert_eq!(
        full.values[..5],
        [100.0, 150.0, 180.0, 120.0, 180.0].map(Some)
    );
    // latest × cdf(latest age) / cdf(age).
    close(full.get(1, 2).unwrap(), 216.0, 1e-12);
    close(full.get(2, 1).unwrap(), 135.0, 1e-12);
    close(full.get(2, 2).unwrap(), 162.0, 1e-12);
    use CellStatus::{Observed, Projected};
    assert_eq!(
        full.status,
        [
            Observed, Observed, Observed, Observed, Observed, Projected, Observed, Projected,
            Projected
        ]
    );
    close(full.incremental(2, 2).unwrap(), 27.0, 1e-12);
    // Each row ends at the ultimate exactly, and the reserves are the fit's.
    for (o, &ultimate) in fit.ultimate.iter().enumerate() {
        assert_eq!(full.get(o, 2), Some(ultimate));
    }
    assert_eq!(full.reserves(), fit.reserves());
    assert_eq!(full.std_dev(2, 2), None);
    assert_eq!(full.percentile(2, 2, 0), None);
}

#[test]
fn every_row_of_raa_ends_at_its_ultimate_with_and_without_a_tail() {
    let tri = raa();
    for tail in [1.0, 1.05] {
        let fit = ChainLadder {
            tail: tail.into(),
            ..Default::default()
        }
        .fit(&tri, "values")
        .unwrap();
        let full = fit.completed(&tri, "values").unwrap();
        assert_eq!(full.has_tail_age, tail != 1.0);
        assert_eq!(full.development.len(), if tail == 1.0 { 10 } else { 11 });
        let last = full.development.len() - 1;
        for o in 0..10 {
            assert_eq!(full.get(o, last), Some(fit.ultimate[o]));
            // The cells before the tail are the factors' projection.
            for (k, want) in fit.projection(o).iter().enumerate().skip(1) {
                let got = full.get(o, fit.latest_position[o] + k).unwrap();
                if fit.latest_position[o] + k < last {
                    close(got, *want, 1e-9 * want.abs());
                }
            }
        }
        if tail != 1.0 {
            assert_eq!(full.development[10], 132);
            // The oldest origin is observed to 120 months, then the tail.
            assert_eq!(full.status(0, 9), CellStatus::Observed);
            assert_eq!(full.status(0, 10), CellStatus::Projected);
        }
        // Mack's completed triangle is the chain ladder's, with each
        // projected cell's standard error beside it.
        let mack = Mack {
            tail: tail.into(),
            ..Default::default()
        }
        .fit(&tri, "values")
        .unwrap();
        let mut mack = mack.completed(&tri, "values").unwrap();
        assert!(mack.prediction_error.take().is_some());
        assert_eq!(mack, full);
    }
}

#[test]
fn bornhuetter_ferguson_by_the_formula() {
    let tri = with_premium();
    let fit = BornhuetterFerguson {
        apriori: 0.7.into(),
        ..Default::default()
    }
    .fit(&tri, "paid", "premium")
    .unwrap();
    let cl = &fit.chain_ladder;
    let full = fit.completed(&tri, "paid").unwrap();
    for o in 0..3 {
        let l = cl.latest_position[o];
        let expected = 0.7 * fit.exposure[o];
        for k in l + 1..3 {
            // latest + expected loss × (1/cdf(age) − 1/cdf(latest age)).
            let want = cl.latest[o] + expected * (1.0 / cl.cdf[k] - 1.0 / cl.cdf[l]);
            close(full.get(o, k).unwrap(), want, 1e-12 * want);
        }
        assert_eq!(full.get(o, 2), Some(fit.ultimate[o]));
    }
    // 2022: 90 + 245 × (1/1.2 − 1/1.8) at 24 months.
    close(
        full.get(2, 1).unwrap(),
        90.0 + 245.0 * (1.0 / 1.2 - 1.0 / 1.8),
        1e-12,
    );
    assert_eq!(full.ultimate, fit.ultimate);
}

#[test]
fn a_fully_developed_origin_keeps_its_latest_value() {
    // The expected loss method's ultimate of the oldest origin is not its
    // latest value, but the pattern has nothing left to emerge there.
    let tri = with_premium();
    let fit = ExpectedLoss {
        apriori: 0.7.into(),
        ..Default::default()
    }
    .fit(&tri, "paid", "premium")
    .unwrap();
    let full = fit.completed(&tri, "paid").unwrap();
    assert_eq!(full.get(0, 2), Some(180.0));
    assert_ne!(fit.ultimate[0], 180.0);
    assert_eq!(full.get(2, 2), Some(fit.ultimate[2]));
}

#[test]
fn a_hole_stays_missing() {
    let origin = [2019, 2019, 2019, 2020, 2020, 2021, 2021, 2022].map(Month::january);
    let tri = Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&[12, 24, 36, 12, 36, 12, 24, 12]),
        values: &[("paid", &[1.0, 2.0, 4.0, 1.0, 3.0, 1.0, 2.0, 1.0])],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap();
    let full = ChainLadder::default()
        .fit(&tri, "paid")
        .unwrap()
        .completed(&tri, "paid")
        .unwrap();
    assert_eq!(full.status(1, 1), CellStatus::Missing);
    assert_eq!(full.get(1, 1), None);
    assert_eq!(full.incremental(1, 2), None);
    assert_eq!(full.get(3, 2), Some(4.0));
    // The long table leaves the hole out and marks the projected rows.
    let long = full.to_long();
    assert_eq!(long.n_rows(), 11);
    assert_eq!(long.column("projected").unwrap().iter().sum::<f64>(), 3.0);
    assert!(long.column("std_dev").is_none());
}

#[test]
fn another_triangle_is_refused() {
    let tri = with_premium();
    let fit = ChainLadder::default().fit(&tri, "paid").unwrap();
    assert!(matches!(
        fit.completed(&tri, "premium"),
        Err(Error::Completed(_))
    ));
    let other = annual(2020, &[&[100.0, 200.0], &[100.0]]);
    assert!(matches!(
        fit.completed(&other, "values"),
        Err(Error::Completed(_))
    ));
    assert!(matches!(
        fit.completed(&tri, "x"),
        Err(Error::UnknownColumn(_))
    ));
}

/// The checks every bootstrap's completed triangle passes: the cells'
/// means, standard deviations and percentiles are those of the cumulated
/// cell draws, and each row's last mean is the latest plus the mean
/// reserve.
fn check_spread(
    full: &CompletedTriangle,
    cl: &ChainLadderFit,
    cells: &PredictiveDistribution,
    reserves: &PredictiveDistribution,
) {
    let spread = full.spread.as_ref().unwrap();
    assert_eq!(spread.levels, [0.25, 0.5, 0.995]);
    assert_eq!(spread.n_sims, cells.n_sims());
    let nd = full.development.len();
    let n = cells.n_components();
    let mut j = 0;
    for o in 0..full.origins.len() {
        let l = cl.latest_position[o];
        assert_eq!(full.std_dev(o, l), None);
        let mut running = vec![cl.latest[o]; cells.n_sims()];
        for k in l + 1..nd {
            for (i, x) in running.iter_mut().enumerate() {
                *x += cells.draw_matrix()[i * n + j];
            }
            let mut sorted = running.clone();
            sorted.sort_by(f64::total_cmp);
            let mean = running.iter().sum::<f64>() / running.len() as f64;
            close(full.get(o, k).unwrap(), mean, 1e-9 * mean.abs());
            assert_eq!(full.status(o, k), CellStatus::Projected);
            // The median is the middle draw; the percentiles rise.
            assert_eq!(full.percentile(o, k, 1), Some(sorted[sorted.len() / 2 - 1]));
            assert!(full.percentile(o, k, 0) <= full.percentile(o, k, 1));
            assert!(full.percentile(o, k, 1) <= full.percentile(o, k, 2));
            assert!(full.std_dev(o, k).unwrap() >= 0.0);
            assert_eq!(full.percentile(o, k, 3), None);
            j += 1;
        }
        let reserve: f64 = (0..reserves.n_sims())
            .map(|i| reserves.row(i).unwrap()[o])
            .sum::<f64>()
            / reserves.n_sims() as f64;
        close(
            full.ultimate[o],
            cl.latest[o] + reserve,
            1e-9 * full.ultimate[o].abs(),
        );
        assert_eq!(full.get(o, nd - 1), Some(full.ultimate[o]));
    }
    assert_eq!(j, n);
}

#[test]
fn odp_bootstrap_cells_have_a_spread() {
    let tri = raa();
    for tail in [1.0, 1.05] {
        let boot = OdpBootstrap {
            n_sims: 400,
            seed: 7,
            tail: tail.into(),
            ..Default::default()
        };
        let fit = boot.fit_with_cells(&tri, "values").unwrap();
        let full = fit.completed(&tri, "values", &[0.25, 0.5, 0.995]).unwrap();
        assert_eq!(full.has_tail_age, tail != 1.0);
        check_spread(
            &full,
            &fit.chain_ladder,
            fit.cells.as_ref().unwrap(),
            &fit.reserves,
        );
        let long = full.to_long();
        for name in ["std_dev", "q25", "q50", "q99.5"] {
            assert!(long.column(name).is_some(), "{name}");
        }
        // Observed rows carry no spread.
        assert!(long.column("q50").unwrap()[0].is_nan());
        // Without the cells or their summary there is nothing to read.
        let plain = OdpBootstrap {
            cell_levels: Vec::new(),
            ..boot.clone()
        }
        .fit(&tri, "values")
        .unwrap();
        assert!(
            plain
                .completed(&tri, "values", &DEFAULT_LEVELS)
                .unwrap_err()
                .is_not_supported()
        );
    }
}

#[test]
fn mack_bootstrap_cells_have_a_spread() {
    let tri = raa();
    for tail in [1.0, 1.05] {
        let fit = MackBootstrap {
            n_sims: 400,
            seed: 7,
            tail: tail.into(),
            ..Default::default()
        }
        .fit_with_cells(&tri, "values")
        .unwrap();
        let full = fit.completed(&tri, "values", &[0.25, 0.5, 0.995]).unwrap();
        check_spread(
            &full,
            &fit.mack.chain_ladder,
            fit.cells.as_ref().unwrap(),
            &fit.reserves,
        );
    }
}

#[test]
fn a_level_outside_the_unit_interval_is_refused() {
    let tri = raa();
    let fit = OdpBootstrap {
        n_sims: 50,
        ..Default::default()
    }
    .fit_with_cells(&tri, "values")
    .unwrap();
    assert!(matches!(
        fit.completed(&tri, "values", &[0.5, 1.5]),
        Err(Error::InvalidSetting { name: "levels", .. })
    ));
}

#[test]
fn level_names() {
    assert_eq!(level_name(0.05), "q05");
    assert_eq!(level_name(0.5), "q50");
    assert_eq!(level_name(0.95), "q95");
    assert_eq!(level_name(0.995), "q99.5");
    assert_eq!(level_name(0.025), "q02.5");
    assert_eq!(level_name(1.0), "q100");
    assert_eq!(level_name(0.0), "q00");
}

#[test]
fn the_printout_shows_the_grid() {
    let tri = with_premium();
    let full = ChainLadder::default()
        .fit(&tri, "paid")
        .unwrap()
        .completed(&tri, "paid")
        .unwrap();
    let text = full.to_string();
    assert!(text.starts_with("Completed triangle: paid (cumulative"));
    assert!(text.contains("216") && text.contains("162"));
    assert!(full.to_html(0, 0).contains("<table"));
}

/// RAA as two segments of key `lob`: `a` as published, `b` doubled.
pub(super) fn raa_by_lob() -> Triangle {
    let one = raa();
    let segment = one.segment("values").unwrap();
    let mut keys = Vec::new();
    let mut origin = Vec::new();
    let mut ages = Vec::new();
    let mut values = Vec::new();
    for (lob, scale) in [("a", 1.0), ("b", 2.0)] {
        for o in 0..segment.n_origins {
            for (d, &age) in segment.ages.iter().enumerate() {
                if let Some(v) = segment.get(o, d) {
                    keys.push(lob);
                    origin.push(Month::january(1981 + o as i32));
                    ages.push(age);
                    values.push(v * scale);
                }
            }
        }
    }
    Triangle::from_long(&Long {
        keys: &[("lob", &keys)],
        origin: &origin,
        development: DevelopmentColumn::Age(&ages),
        values: &[("values", &values)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

#[test]
fn a_bootstrap_over_segments_completes_one_segment() {
    let both = raa_by_lob();
    let odp = OdpBootstrap {
        n_sims: 300,
        seed: 3,
        tail: 1.05.into(),
        ..Default::default()
    }
    .fit_segments_with_cells(&both, "values")
    .unwrap();
    let mack = MackBootstrap {
        n_sims: 300,
        seed: 3,
        ..Default::default()
    }
    .fit_segments_with_cells(&both, "values")
    .unwrap();
    // Several segments: choose one first (#1250).
    assert!(matches!(
        odp.completed(&both, "values", &DEFAULT_LEVELS),
        Err(Error::Completed(_))
    ));
    assert!(matches!(
        mack.completed(&both, "values", &DEFAULT_LEVELS),
        Err(Error::Completed(_))
    ));
    let b = both.select(&[("lob", &["b"])]).unwrap();
    let levels = [0.25, 0.5, 0.995];
    let one = odp.segment(&[("lob", "b")]).unwrap();
    let full = one.completed(&b, "values", &levels).unwrap();
    assert!(full.has_tail_age);
    check_spread(
        &full,
        &one.segments.fits[0].chain_ladder,
        one.cells.as_ref().unwrap(),
        &one.reserves,
    );
    let one = mack.segment(&[("lob", "b")]).unwrap();
    let full = one.completed(&b, "values", &levels).unwrap();
    check_spread(
        &full,
        &one.segments.fits[0].mack.chain_ladder,
        one.cells.as_ref().unwrap(),
        &one.reserves,
    );
    // Without the cells or their summary there is nothing to read.
    let plain = OdpBootstrap {
        n_sims: 50,
        cell_levels: Vec::new(),
        ..Default::default()
    }
    .fit_segments(&raa(), "values")
    .unwrap();
    assert!(
        plain
            .completed(&raa(), "values", &DEFAULT_LEVELS)
            .unwrap_err()
            .is_not_supported()
    );
}

/// The summary a plain fit keeps is the one its cells give, bit for bit.
pub(super) fn same_spread(a: &CompletedTriangle, b: &CompletedTriangle) {
    assert_eq!(a, b);
    assert!(a.spread.is_some());
}

#[test]
fn a_plain_bootstrap_keeps_each_cells_summary_without_the_draws() {
    let tri = raa();
    for tail in [1.0, 1.05] {
        let odp = OdpBootstrap {
            n_sims: 400,
            seed: 11,
            tail: tail.into(),
            ..Default::default()
        };
        let plain = odp.fit(&tri, "values").unwrap();
        let kept = odp.fit_with_cells(&tri, "values").unwrap();
        let none = OdpBootstrap {
            cell_levels: Vec::new(),
            ..odp.clone()
        }
        .fit(&tri, "values")
        .unwrap();
        // The reserves and patterns do not move with the summary.
        assert_eq!(plain.reserves.draw_matrix(), none.reserves.draw_matrix());
        assert_eq!(plain.patterns, none.patterns);
        assert!(plain.cells.is_none() && none.cell_summary.is_none());
        let summary = plain.cell_summary.as_ref().unwrap();
        assert_eq!(summary.levels, DEFAULT_LEVELS);
        assert_eq!(summary.n_sims, 400);
        // From the summary and from the cells, the same triangle.
        same_spread(
            &plain.completed(&tri, "values", &[]).unwrap(),
            &kept.completed(&tri, "values", &DEFAULT_LEVELS).unwrap(),
        );
        // A subset of the kept levels, in another order.
        let two = plain.completed(&tri, "values", &[0.95, 0.05]).unwrap();
        assert_eq!(two.spread.as_ref().unwrap().levels, [0.95, 0.05]);
        assert_eq!(
            two.percentile(9, 9, 0),
            kept.completed(&tri, "values", &[0.95])
                .unwrap()
                .percentile(9, 9, 0)
        );
        // A level the summary lacks needs the cells.
        assert!(matches!(
            plain.completed(&tri, "values", &[0.995]),
            Err(Error::Completed(_))
        ));
        assert!(kept.completed(&tri, "values", &[0.995]).is_ok());

        let mack = MackBootstrap {
            n_sims: 400,
            seed: 11,
            tail: tail.into(),
            ..Default::default()
        };
        let plain = mack.fit(&tri, "values").unwrap();
        let kept = mack.fit_with_cells(&tri, "values").unwrap();
        assert!(plain.cells.is_none());
        same_spread(
            &plain.completed(&tri, "values", &[]).unwrap(),
            &kept.completed(&tri, "values", &[]).unwrap(),
        );
        let none = MackBootstrap {
            cell_levels: Vec::new(),
            ..mack.clone()
        }
        .fit(&tri, "values")
        .unwrap();
        assert_eq!(plain.reserves.draw_matrix(), none.reserves.draw_matrix());
        assert!(
            none.completed(&tri, "values", &[])
                .unwrap_err()
                .is_not_supported()
        );
    }
}

#[test]
fn cell_levels_of_its_own() {
    let tri = raa();
    let fit = OdpBootstrap {
        n_sims: 200,
        cell_levels: vec![0.75, 0.25],
        ..Default::default()
    }
    .fit(&tri, "values")
    .unwrap();
    let full = fit.completed(&tri, "values", &[]).unwrap();
    let spread = full.spread.as_ref().unwrap();
    assert_eq!(spread.levels, [0.75, 0.25]);
    assert!(full.percentile(9, 5, 1) <= full.percentile(9, 5, 0));
    assert!(matches!(
        OdpBootstrap {
            cell_levels: vec![1.5],
            ..Default::default()
        }
        .fit(&tri, "values"),
        Err(Error::InvalidSetting { name: "levels", .. })
    ));
}

#[test]
fn bootstraps_over_segments_keep_each_segments_summary() {
    let both = raa_by_lob();
    let odp = OdpBootstrap {
        n_sims: 300,
        seed: 3,
        tail: 1.05.into(),
        ..Default::default()
    };
    let plain = odp.fit_segments(&both, "values").unwrap();
    let kept = odp.fit_segments_with_cells(&both, "values").unwrap();
    assert_eq!(plain.cell_summaries.as_ref().unwrap().len(), 2);
    assert!(plain.cells.is_none());
    let b = both.select(&[("lob", &["b"])]).unwrap();
    let from_summary = plain.segment(&[("lob", "b")]).unwrap();
    assert_eq!(from_summary.cell_summaries.as_ref().unwrap().len(), 1);
    same_spread(
        &from_summary.completed(&b, "values", &[]).unwrap(),
        &kept
            .segment(&[("lob", "b")])
            .unwrap()
            .completed(&b, "values", &[])
            .unwrap(),
    );
    let mack = MackBootstrap {
        n_sims: 300,
        seed: 3,
        dependence: crate::SegmentDependence::Synchronized,
        ..Default::default()
    };
    let plain = mack.fit_segments(&both, "values").unwrap();
    let kept = mack.fit_segments_with_cells(&both, "values").unwrap();
    same_spread(
        &plain
            .segment(&[("lob", "a")])
            .unwrap()
            .completed(&both.select(&[("lob", &["a"])]).unwrap(), "values", &[])
            .unwrap(),
        &kept
            .segment(&[("lob", "a")])
            .unwrap()
            .completed(&both.select(&[("lob", &["a"])]).unwrap(), "values", &[])
            .unwrap(),
    );
    // A rank correlation reorders each segment's rows after the summary is
    // read, which a summary of each cell alone does not see.
    let correlated = OdpBootstrap {
        dependence: crate::SegmentDependence::RankCorrelation {
            spearman: vec![1.0, 0.6, 0.6, 1.0],
        },
        ..odp
    };
    let plain = correlated.fit_segments(&both, "values").unwrap();
    let kept = correlated.fit_segments_with_cells(&both, "values").unwrap();
    assert_eq!(plain.reserves.draw_matrix(), kept.reserves.draw_matrix());
    same_spread(
        &plain
            .segment(&[("lob", "b")])
            .unwrap()
            .completed(&b, "values", &[])
            .unwrap(),
        &kept
            .segment(&[("lob", "b")])
            .unwrap()
            .completed(&b, "values", &[])
            .unwrap(),
    );
}

#[test]
fn a_fully_developed_triangle_has_an_empty_summary() {
    // Every origin at the oldest age, no tail: no future cell, no error.
    let tri = annual(2020, &[&[100.0, 150.0], &[120.0, 180.0]]);
    let fit = OdpBootstrap {
        n_sims: 50,
        process: crate::ProcessDistribution::None,
        ..Default::default()
    }
    .fit(&tri, "values")
    .unwrap();
    assert!(fit.cell_summary.as_ref().unwrap().cells.is_empty());
    let full = fit.completed(&tri, "values", &[]).unwrap();
    assert!(full.status.iter().all(|&s| s == CellStatus::Observed));
}
