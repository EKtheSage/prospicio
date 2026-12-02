//! The completed triangles of the Bayesian models (#1247,
//! `reserving-v02.md` decision 38): each projected cell's summary kept by
//! default, the cells only on request, the reserves unchanged.

use super::tests::{raa_by_lob, same_spread};
use super::*;
use crate::Grain;
use crate::SegmentDependence;
use crate::bayes::{BayesBf, BayesBfNormalised, BayesOdp};
use crate::triangle::tests::raa;
use crate::triangle::{DevelopmentColumn, Long};
use prospicio_bayes::nuts::Sampler;
use prospicio_core::Month;

/// A short sampler: the tests compare a fit with itself, not with a
/// reference.
fn quick() -> BayesOdp {
    BayesOdp {
        sampler: Sampler {
            chains: 2,
            tune: 200,
            draws: 200,
            ..BayesOdp::default().sampler
        },
        n_sims: 400,
        seed: 5,
        ..BayesOdp::default()
    }
}

/// Each simulation's reserve of origin `w` is the sum of its cells'
/// increments, in the order the simulation drew them.
fn cells_sum_to_the_reserves(
    reserves: &PredictiveDistribution,
    cells: &PredictiveDistribution,
    origins: usize,
    from: usize,
) {
    let (n, m) = (reserves.n_components(), cells.n_components());
    let mut per_origin = vec![Vec::new(); origins];
    for (j, key) in cells.components().iter().enumerate() {
        let origin = &key[key.len() - 2];
        let w = (0..origins)
            .find(|&w| &reserves.components()[from + w][reserves.dims().len() - 1] == origin)
            .unwrap();
        per_origin[w].push(j);
    }
    for (i, row) in reserves.draw_matrix().chunks(n).enumerate() {
        let cell_row = &cells.draw_matrix()[i * m..(i + 1) * m];
        for (w, columns) in per_origin.iter().enumerate() {
            let sum: f64 = columns.iter().map(|&j| cell_row[j]).sum();
            assert_eq!(
                row[from + w].to_bits(),
                sum.to_bits(),
                "sim {i}, origin {w}"
            );
        }
    }
}

#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "samples with NUTS; needs --features slow-tests"
)]
fn bayes_odp_keeps_each_cells_summary_without_the_draws() {
    let tri = raa();
    let model = quick();
    let plain = model.fit(&tri, "values").unwrap();
    let kept = model.fit_with_cells(&tri, "values").unwrap();
    let none = BayesOdp {
        cell_levels: Vec::new(),
        ..model.clone()
    }
    .fit(&tri, "values")
    .unwrap();
    // The cells leave the reserves and patterns as they were.
    for other in [&kept, &none] {
        assert_eq!(plain.reserves.draw_matrix(), other.reserves.draw_matrix());
        assert_eq!(plain.patterns, other.patterns);
    }
    assert!(plain.cells.is_none() && none.cell_summary.is_none());
    let cells = kept.cells.as_ref().unwrap();
    assert_eq!(cells.dims(), ["origin", "development"]);
    // Nine origins with 45 future cells, no tail.
    assert_eq!(cells.n_components(), 45);
    cells_sum_to_the_reserves(&kept.reserves, cells, 10, 0);
    // From the summary and from the cells, the same triangle.
    let full = plain.completed(&tri, "values", &[]).unwrap();
    same_spread(
        &full,
        &kept.completed(&tri, "values", &DEFAULT_LEVELS).unwrap(),
    );
    assert!(!full.has_tail_age);
    // Each row ends at the latest value plus the mean simulated reserve.
    let means = component_means(&plain.reserves);
    for (o, row_end) in full.ultimate.iter().enumerate() {
        let want = plain.chain_ladder.latest[o] + means[o];
        assert!((row_end - want).abs() <= 1e-9 * want, "origin {o}");
    }
    // Another level needs the cells.
    assert!(matches!(
        plain.completed(&tri, "values", &[0.995]),
        Err(Error::Completed(_))
    ));
    assert!(kept.completed(&tri, "values", &[0.995]).is_ok());
    assert!(matches!(
        none.completed(&tri, "values", &[]),
        Err(Error::NotSupported { .. })
    ));
}

/// Each component's mean simulated value.
fn component_means(d: &PredictiveDistribution) -> Vec<f64> {
    let n = d.n_components();
    let mut sums = vec![0.0; n];
    for row in d.draw_matrix().chunks(n) {
        for (s, x) in sums.iter_mut().zip(row) {
            *s += x;
        }
    }
    sums.iter().map(|s| s / d.n_sims() as f64).collect()
}

#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "samples with NUTS; needs --features slow-tests"
)]
fn bayes_odp_over_segments_moves_the_cells_with_the_reserves() {
    let both = raa_by_lob();
    let model = BayesOdp {
        dependence: SegmentDependence::RankCorrelation {
            spearman: vec![1.0, 0.6, 0.6, 1.0],
        },
        ..quick()
    };
    let plain = model.fit_segments(&both, "values").unwrap();
    let kept = model.fit_segments_with_cells(&both, "values").unwrap();
    assert_eq!(plain.reserves.draw_matrix(), kept.reserves.draw_matrix());
    assert!(plain.cells.is_none());
    assert_eq!(plain.cell_summaries.as_ref().unwrap().len(), 2);
    let cells = kept.cells.as_ref().unwrap();
    assert_eq!(cells.dims(), ["lob", "origin", "development"]);
    // Row i of a segment's cells is still the simulation its reserves in
    // row i came from.
    for (s, lob) in ["a", "b"].into_iter().enumerate() {
        let part = kept.segment(&[("lob", lob)]).unwrap();
        cells_sum_to_the_reserves(&kept.reserves, part.cells.as_ref().unwrap(), 10, s * 10);
    }
    // The summary of one segment is its cells'.
    let b = both.select(&[("lob", &["b"])]).unwrap();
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
    assert!(matches!(
        plain.completed(&both, "values", &[]),
        Err(Error::Completed(_))
    ));
    // Every segment's completed triangle at once (#1250): each its own
    // segment's, from the summaries or from its part of the cells.
    for (fits, levels) in [(&plain, &[][..]), (&kept, &[][..]), (&kept, &[0.995][..])] {
        let all = fits.completed_segments(&both, "values", levels).unwrap();
        assert_eq!(all.len(), 2);
        for (s, lob) in ["a", "b"].into_iter().enumerate() {
            let one = both.select(&[("lob", &[lob])]).unwrap();
            let own = fits
                .segment(&[("lob", lob)])
                .unwrap()
                .completed(&one, "values", levels)
                .unwrap();
            assert_eq!(all.fits[s], own, "{lob} {levels:?}");
        }
        assert_eq!(all.to_long().keys[0].0, "lob");
    }
}

#[test]
fn bayes_odp_refuses_a_level_outside_the_unit_interval() {
    let model = BayesOdp {
        cell_levels: vec![1.5],
        ..quick()
    };
    assert!(matches!(
        model.fit(&raa(), "values"),
        Err(Error::InvalidSetting { .. })
    ));
}

/// RAA's paid with a premium of 20,000 in every origin.
fn raa_premium() -> Triangle {
    let one = raa();
    let segment = one.segment("values").unwrap();
    let (mut origin, mut ages, mut paid) = (vec![], vec![], vec![]);
    for o in 0..segment.n_origins {
        for (d, &age) in segment.ages.iter().enumerate() {
            if let Some(v) = segment.get(o, d) {
                origin.push(Month::january(1981 + o as i32));
                ages.push(age);
                paid.push(v);
            }
        }
    }
    let premium = vec![20_000.0; paid.len()];
    Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&ages),
        values: &[("paid", &paid), ("premium", &premium)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "samples with NUTS; needs --features slow-tests"
)]
fn bayes_bf_keeps_each_cells_summary_without_the_draws() {
    let tri = raa_premium();
    let model = BayesBf {
        apriori: 1.0,
        sampler: quick().sampler,
        n_sims: 400,
        seed: 5,
        ..BayesBf::default()
    };
    let plain = model.fit(&tri, "paid", "premium").unwrap();
    let kept = model.fit_with_cells(&tri, "paid", "premium").unwrap();
    let none = BayesBf {
        cell_levels: Vec::new(),
        ..model.clone()
    }
    .fit(&tri, "paid", "premium")
    .unwrap();
    for other in [&kept, &none] {
        assert_eq!(plain.reserves.draw_matrix(), other.reserves.draw_matrix());
        assert_eq!(plain.patterns, other.patterns);
    }
    assert!(plain.cells.is_none() && none.cell_summary.is_none());
    let cells = kept.cells.as_ref().unwrap();
    assert_eq!(cells.n_components(), 45);
    cells_sum_to_the_reserves(&kept.reserves, cells, 10, 0);
    let full = plain.completed(&tri, "paid", &[]).unwrap();
    same_spread(
        &full,
        &kept.completed(&tri, "paid", &DEFAULT_LEVELS).unwrap(),
    );
    let means = component_means(&plain.reserves);
    for (o, row_end) in full.ultimate.iter().enumerate() {
        let want = plain.chain_ladder.latest[o] + means[o];
        assert!((row_end - want).abs() <= 1e-9 * want, "origin {o}");
    }
    assert!(matches!(
        none.completed(&tri, "paid", &[]),
        Err(Error::NotSupported { .. })
    ));
    assert!(matches!(
        BayesBf {
            cell_levels: vec![-0.1],
            ..model
        }
        .fit(&tri, "paid", "premium"),
        Err(Error::InvalidSetting { .. })
    ));
}

#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "samples with NUTS; needs --features slow-tests"
)]
fn bayes_bf_normalised_keeps_each_cells_summary_without_the_draws() {
    let tri = raa_premium();
    let model = BayesBfNormalised {
        apriori: 1.0,
        sampler: quick().sampler,
        n_sims: 400,
        seed: 5,
        ..BayesBfNormalised::default()
    };
    let plain = model.fit(&tri, "paid", "premium").unwrap();
    let kept = model.fit_with_cells(&tri, "paid", "premium", None).unwrap();
    let none = BayesBfNormalised {
        cell_levels: Vec::new(),
        ..model.clone()
    }
    .fit(&tri, "paid", "premium")
    .unwrap();
    for other in [&kept, &none] {
        assert_eq!(plain.reserves.draw_matrix(), other.reserves.draw_matrix());
        assert_eq!(plain.patterns, other.patterns);
    }
    assert!(plain.cells.is_none() && none.cell_summary.is_none());
    let cells = kept.cells.as_ref().unwrap();
    cells_sum_to_the_reserves(&kept.reserves, cells, 10, 0);
    same_spread(
        &plain.completed(&tri, "paid", &[]).unwrap(),
        &kept.completed(&tri, "paid", &DEFAULT_LEVELS).unwrap(),
    );
    assert!(matches!(
        none.completed(&tri, "paid", &[]),
        Err(Error::NotSupported { .. })
    ));
}
