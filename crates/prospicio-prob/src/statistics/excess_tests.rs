//! The excess of a percentile and of a TVaR over the mean (#1343): on
//! draws, and as cells of the grid on each path that computes its cells.

use super::*;
use crate::{KeyValue, Provenance};

const QUANTILES: [QuantileMethod; 3] = [
    QuantileMethod::InvertedCdf,
    QuantileMethod::Linear,
    QuantileMethod::KthLargest,
];
const TVARS: [TvarMethod; 3] = [
    TvarMethod::Exact,
    TvarMethod::Linear,
    TvarMethod::WholeYears,
];

/// Simulations with ties, a heavy tail and negative values.
fn book(n: usize) -> Vec<f64> {
    let mut rng = StreamRng::new(11, 0);
    (0..n)
        .map(|i| {
            let u = rng.next_open01();
            if i % 7 == 0 {
                3.0
            } else {
                (1.0 - u).powf(-0.6) - 1.2
            }
        })
        .collect()
}

/// Percentiles and TVaRs with excess levels that are and are not among
/// them, the ends of the range included.
fn excess_grid() -> StatisticsGrid {
    StatisticsGrid::new(vec![0.0, 37.5, 90.0, 100.0])
        .unwrap()
        .var_excess_levels(vec![90.0, 99.5, 0.0, 100.0])
        .unwrap()
        .tvar_levels(vec![37.5, 99.0])
        .unwrap()
        .tvar_excess_levels(vec![99.0, 0.0, 50.0, 100.0])
        .unwrap()
        .sd_multiples(vec![2.0])
        .unwrap()
}

#[test]
fn the_excess_on_draws_is_the_two_calls_it_replaces() {
    // Sorted 1, 2, 3, 4, 5, 6, 7, 10, 22, 40: the sum is 100, the mean 10.
    let s = Sampled::new(vec![4.0, 1.0, 10.0, 2.0, 3.0, 40.0, 5.0, 6.0, 7.0, 22.0]).unwrap();
    assert_eq!(s.mean(), 10.0);
    // The ninth of ten draws is the 90th percentile.
    assert_eq!(s.var_excess(0.9), Ok(22.0 - 10.0));
    // The worst fifth is 22 and 40.
    assert!((s.tvar_excess(0.8).unwrap() - (31.0 - 10.0)).abs() < 1e-12);
    for p in [0.0, 0.25, 0.5, 0.8, 0.9, 0.995, 1.0] {
        assert_eq!(s.var_excess(p).unwrap(), s.var(p).unwrap() - s.mean());
        assert_eq!(s.tvar_excess(p).unwrap(), s.tvar(p).unwrap() - s.mean());
        for m in QUANTILES {
            assert_eq!(
                s.var_excess_with(p, m).unwrap(),
                s.var_with(p, m).unwrap() - s.mean(),
                "{m:?} at {p}"
            );
        }
        for m in TVARS {
            assert_eq!(
                s.tvar_excess_with(p, m).unwrap(),
                s.tvar_with(p, m).unwrap() - s.mean(),
                "{m:?} at {p}"
            );
        }
    }
    // The defaults are the default methods.
    assert_eq!(
        s.var_excess(0.9),
        s.var_excess_with(0.9, QuantileMethod::default())
    );
    assert_eq!(
        s.tvar_excess(0.8),
        s.tvar_excess_with(0.8, TvarMethod::default())
    );
    // A level outside [0, 1] fails as the measure itself does.
    assert!(s.var_excess(f64::NAN).is_err() && s.tvar_excess(f64::NAN).is_err());
    for p in [-0.1, 1.1] {
        assert_eq!(s.var_excess(p), s.var(p));
        assert_eq!(s.tvar_excess(p), s.tvar(p));
        assert!(s.var_excess(p).is_err() && s.tvar_excess(p).is_err());
        for m in QUANTILES {
            assert_eq!(s.var_excess_with(p, m), s.var_with(p, m));
        }
        for m in TVARS {
            assert_eq!(s.tvar_excess_with(p, m), s.tvar_with(p, m));
        }
    }
}

#[test]
fn a_predictive_distribution_reads_the_excess_of_its_total() {
    let pd = PredictiveDistribution::from_draws(
        vec!["line".into()],
        vec![vec![KeyValue::from("a")], vec![KeyValue::from("b")]],
        vec![1.0, 3.0, 2.0, 0.0, 3.0, 7.0, 4.0, 20.0],
        Provenance::new("test"),
    )
    .unwrap();
    // Totals 4, 2, 10 and 24: the mean is 10.
    assert_eq!(pd.var_excess(0.75), Ok(0.0));
    assert_eq!(pd.tvar_excess(0.75), Ok(14.0));
    assert_eq!(pd.var_excess(0.5), pd.total().var_excess(0.5));
    assert_eq!(pd.tvar_excess(0.5), pd.total().tvar_excess(0.5));
}

#[test]
fn the_excess_cells_follow_their_levels_and_equal_the_measures() {
    let s = Sampled::new(book(503)).unwrap();
    let names = [
        "Mean",
        "SD",
        "CoV",
        "Min",
        "Max",
        "Variance",
        "Percentile 0",
        "Percentile 37.5",
        "Percentile 90",
        "Percentile 100",
        "Percentile 90 - Mean",
        "Percentile 99.5 - Mean",
        "Percentile 0 - Mean",
        "Percentile 100 - Mean",
        "TVaR 37.5",
        "TVaR 99",
        "TVaR 99 - Mean",
        "TVaR 0 - Mean",
        "TVaR 50 - Mean",
        "TVaR 100 - Mean",
        "Mean + 2 SD",
        "Mean - 2 SD",
    ];
    for q in QUANTILES {
        for t in TVARS {
            let grid = excess_grid().quantile_method(q).tvar_method(t);
            let st = grid.of(&s);
            assert_eq!(st.names, names);
            assert_eq!(grid.names(), names);
            assert_eq!(st.values.len(), names.len());
            for level in [90.0, 99.5, 0.0, 100.0] {
                let cell = st.get(&format!("Percentile {level} - Mean")).unwrap();
                let direct = s.var_excess_with(level / 100.0, q).unwrap();
                assert_eq!(cell.to_bits(), direct.to_bits(), "{q:?} at {level}");
            }
            for level in [99.0, 0.0, 50.0, 100.0] {
                let cell = st.get(&format!("TVaR {level} - Mean")).unwrap();
                let direct = s.tvar_excess_with(level / 100.0, t).unwrap();
                assert_eq!(cell.to_bits(), direct.to_bits(), "{t:?} at {level}");
            }
            // The cell is its measure's cell less the mean's.
            let mean = st.get("Mean").unwrap();
            assert_eq!(
                st.get("Percentile 90 - Mean"),
                Some(st.get("Percentile 90").unwrap() - mean)
            );
            assert_eq!(
                st.get("TVaR 99 - Mean"),
                Some(st.get("TVaR 99").unwrap() - mean)
            );
            // The ends of the range are the minimum and the maximum.
            assert_eq!(
                st.get("Percentile 0 - Mean"),
                Some(st.get("Min").unwrap() - mean)
            );
            assert_eq!(
                st.get("Percentile 100 - Mean"),
                Some(st.get("Max").unwrap() - mean)
            );
            assert_eq!(
                st.get("TVaR 100 - Mean"),
                Some(st.get("Max").unwrap() - mean)
            );
        }
    }
}

#[test]
fn a_grid_without_excess_levels_is_unchanged() {
    let s = Sampled::new(book(503)).unwrap();
    let plain = StatisticsGrid::new(vec![50.0, 99.5])
        .unwrap()
        .tvar_levels(vec![99.0])
        .unwrap()
        .sd_multiples(vec![1.0])
        .unwrap();
    // The names every table had before the excess cells.
    let names = [
        "Mean",
        "SD",
        "CoV",
        "Min",
        "Max",
        "Variance",
        "Percentile 50",
        "Percentile 99.5",
        "TVaR 99",
        "Mean + 1 SD",
        "Mean - 1 SD",
    ];
    assert_eq!(plain.names(), names);
    assert_eq!(
        plain.co_names(),
        ["Mean", "Percentile 50", "Percentile 99.5", "TVaR 99"]
    );
    let before = plain.of(&s);
    assert_eq!(before.names, names);
    // Empty levels are the default.
    let empty = plain
        .clone()
        .var_excess_levels(vec![])
        .unwrap()
        .tvar_excess_levels(vec![])
        .unwrap();
    assert_eq!(empty, plain);
    // With the excess cells, every other cell keeps its value and order.
    let with = plain
        .clone()
        .var_excess_levels(vec![99.5])
        .unwrap()
        .tvar_excess_levels(vec![99.0])
        .unwrap();
    let after = with.of(&s);
    assert_eq!(after.names.len(), names.len() + 2);
    assert_eq!(after.names[8], "Percentile 99.5 - Mean");
    assert_eq!(after.names[10], "TVaR 99 - Mean");
    let kept: Vec<(&String, u64)> = after
        .names
        .iter()
        .zip(&after.values)
        .filter(|(n, _)| !n.ends_with(" - Mean"))
        .map(|(n, v)| (n, v.to_bits()))
        .collect();
    let was: Vec<(&String, u64)> = before
        .names
        .iter()
        .zip(&before.values)
        .map(|(n, v)| (n, v.to_bits()))
        .collect();
    assert_eq!(kept, was);
    // The bootstrap's errors of the other cells are unchanged too.
    let x = book(200);
    let se_before = plain.bootstrap_se(&[&x], 20, 5).unwrap();
    let se_after = with.bootstrap_se(&[&x], 20, 5).unwrap();
    for (name, v) in se_before[0].names.iter().zip(&se_before[0].values) {
        let w = se_after[0].get(name).unwrap();
        assert!(v.to_bits() == w.to_bits(), "{name}: {v} != {w}");
    }
}

#[test]
fn excess_levels_outside_a_percentage_are_refused() {
    let grid = StatisticsGrid::new(vec![50.0]).unwrap();
    assert_eq!(
        grid.clone().var_excess_levels(vec![99.5, 100.5]),
        Err(Error::InvalidParameter {
            name: "var_excess_levels",
            value: 100.5,
            reason: "must be percentages in [0, 100]",
        })
    );
    assert_eq!(
        grid.clone().tvar_excess_levels(vec![-1.0]),
        Err(Error::InvalidParameter {
            name: "tvar_excess_levels",
            value: -1.0,
            reason: "must be percentages in [0, 100]",
        })
    );
    assert!(grid.var_excess_levels(vec![f64::NAN]).is_err());
}

#[test]
fn a_single_draw_has_no_excess() {
    let s = Sampled::new(vec![7.0]).unwrap();
    for q in QUANTILES {
        for t in TVARS {
            let st = excess_grid().quantile_method(q).tvar_method(t).of(&s);
            for (name, v) in st.names.iter().zip(&st.values) {
                if name.ends_with(" - Mean") {
                    assert_eq!(*v, 0.0, "{name} {q:?} {t:?}");
                }
            }
        }
    }
}

#[test]
fn the_co_statistics_excess_is_the_reading_less_the_tables_mean() {
    // The doc example of `co_statistics`: the margin at the ULR's ranks.
    let ulr = [0.6, 0.9, 0.5, 0.7, 0.8];
    let margin = [0.30, 0.00, 0.40, 0.20, 0.10];
    let grid = StatisticsGrid::new(vec![62.5])
        .unwrap()
        .var_excess_levels(vec![62.5, 100.0])
        .unwrap()
        .tvar_levels(vec![62.5])
        .unwrap()
        .tvar_excess_levels(vec![62.5, 0.0])
        .unwrap();
    assert_eq!(
        grid.co_names(),
        [
            "Mean",
            "Percentile 62.5",
            "Percentile 62.5 - Mean",
            "Percentile 100 - Mean",
            "TVaR 62.5",
            "TVaR 62.5 - Mean",
            "TVaR 0 - Mean",
        ]
    );
    let co = &grid
        .co_statistics(&ulr, &[&margin], IndexRule::RoundHalfEven)
        .unwrap()[0];
    assert_eq!(co.names, grid.co_names());
    // The mean ULR is 0.7, where the margin is 0.20, as it is at the
    // percentile: no excess. At the largest ULR the margin is 0.
    assert_eq!(co.get("Mean"), Some(0.20));
    assert_eq!(co.get("Percentile 62.5 - Mean"), Some(0.0));
    assert_eq!(co.get("Percentile 100 - Mean"), Some(0.00 - 0.20));
    // The tail is the ULRs 0.8 and 0.9, margins 0.10 and 0: 0.05.
    assert!((co.get("TVaR 62.5 - Mean").unwrap() - (0.05 - 0.20)).abs() < 1e-15);
    // Over every simulation the margin averages 0.20, its value at the mean.
    assert!(co.get("TVaR 0 - Mean").unwrap().abs() < 1e-15);

    // Under each rule, on every item: the reading less the table's mean.
    let driver = book(101);
    let item: Vec<f64> = driver.iter().map(|x| (x * 1.7).sin() + 0.1 * x).collect();
    let levels = excess_grid();
    for rule in [IndexRule::RoundHalfEven, IndexRule::Floor, IndexRule::Ceil] {
        let co = levels
            .co_statistics(&driver, &[&item, &driver], rule)
            .unwrap();
        for st in &co {
            assert_eq!(st.names, levels.co_names());
            let mean = st.get("Mean").unwrap();
            assert_eq!(
                st.get("Percentile 90 - Mean"),
                Some(st.get("Percentile 90").unwrap() - mean)
            );
            assert_eq!(
                st.get("Percentile 0 - Mean"),
                Some(st.get("Percentile 0").unwrap() - mean)
            );
            assert_eq!(
                st.get("TVaR 99 - Mean"),
                Some(st.get("TVaR 99").unwrap() - mean)
            );
        }
        // A level that is not a percentile of the grid reads the same
        // simulation as a grid that has it.
        let other = StatisticsGrid::new(vec![99.5])
            .unwrap()
            .tvar_levels(vec![50.0])
            .unwrap()
            .co_statistics(&driver, &[&item], rule)
            .unwrap();
        let mean = co[0].get("Mean").unwrap();
        assert_eq!(other[0].get("Mean"), Some(mean));
        assert_eq!(
            co[0].get("Percentile 99.5 - Mean"),
            Some(other[0].get("Percentile 99.5").unwrap() - mean)
        );
        assert_eq!(
            co[0].get("TVaR 50 - Mean"),
            Some(other[0].get("TVaR 50").unwrap() - mean)
        );
    }
}

#[test]
fn co_components_carry_the_excess_cells() {
    let n = 200;
    let draws: Vec<f64> = (0..n)
        .flat_map(|i| [((i * 7919) % n) as f64, ((i * 104_729) % n) as f64 * 0.5])
        .collect();
    let pd = PredictiveDistribution::from_draws(
        vec!["lob".into()],
        vec![vec![KeyValue::from("a")], vec![KeyValue::from("b")]],
        draws,
        Provenance::new("test"),
    )
    .unwrap();
    let grid = StatisticsGrid::new(vec![50.0])
        .unwrap()
        .var_excess_levels(vec![50.0])
        .unwrap()
        .tvar_levels(vec![90.0])
        .unwrap()
        .tvar_excess_levels(vec![90.0])
        .unwrap();
    let co = grid
        .co_components(&pd, None, IndexRule::RoundHalfEven)
        .unwrap();
    assert_eq!(co.len(), 2);
    for (_, st) in &co {
        assert_eq!(st.names, grid.co_names());
        let mean = st.get("Mean").unwrap();
        assert_eq!(
            st.get("Percentile 50 - Mean"),
            Some(st.get("Percentile 50").unwrap() - mean)
        );
        assert_eq!(
            st.get("TVaR 90 - Mean"),
            Some(st.get("TVaR 90").unwrap() - mean)
        );
    }
    // The components' rows are the grid's of each marginal.
    for (key, st) in grid.components(&pd) {
        let m = pd.marginal(&key).unwrap();
        assert_eq!(st.get("Percentile 50 - Mean"), m.var_excess(0.5).ok());
        assert_eq!(st.get("TVaR 90 - Mean"), m.tvar_excess(0.9).ok());
    }
}

#[test]
fn a_resample_read_from_counts_has_the_excess_of_it_written_out() {
    let x = book(503);
    let column = SortedColumn::new(&x);
    for b in 0..5u64 {
        let mut rng = StreamRng::new(3, b);
        let mut counts = vec![0usize; x.len()];
        let mut written = Vec::new();
        for _ in 0..x.len() {
            let s = ((rng.next_open01() * x.len() as f64) as usize).min(x.len() - 1);
            counts[s] += 1;
            written.push(x[s]);
        }
        let written = Sampled::new(written).unwrap();
        for q in QUANTILES {
            for t in TVARS {
                let grid = excess_grid().quantile_method(q).tvar_method(t);
                let names = grid.names();
                let got = grid.of_resample(&Resample::new(&column, &counts));
                let want = grid.of(&written);
                assert_eq!(got.len(), names.len());
                for ((name, g), w) in names.iter().zip(&got).zip(&want.values) {
                    assert!(
                        (g - w).abs() <= 1e-10 * w.abs().max(1.0),
                        "{name} {q:?} {t:?}: {g} != {w}"
                    );
                }
                // Each excess cell is the resample's own statistic: its
                // measure's cell less its mean, and the measure on the
                // resample written out.
                let cell = |name: &str| got[names.iter().position(|n| n == name).unwrap()];
                assert_eq!(
                    cell("Percentile 90 - Mean"),
                    cell("Percentile 90") - cell("Mean")
                );
                assert_eq!(cell("TVaR 99 - Mean"), cell("TVaR 99") - cell("Mean"));
                for (name, direct) in [
                    (
                        "Percentile 99.5 - Mean",
                        written.var_excess_with(0.995, q).unwrap(),
                    ),
                    ("TVaR 50 - Mean", written.tvar_excess_with(0.5, t).unwrap()),
                ] {
                    let g = cell(name);
                    assert!(
                        (g - direct).abs() <= 1e-10 * direct.abs().max(1.0),
                        "{name} {q:?} {t:?}: {g} != {direct}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_bootstrap_error_of_an_excess_is_the_spread_of_each_resamples() {
    let x = book(400);
    let n = x.len();
    let (replicates, seed) = (40, 9);
    let grid = StatisticsGrid::new(vec![90.0])
        .unwrap()
        .var_excess_levels(vec![90.0, 99.5])
        .unwrap()
        .tvar_levels(vec![99.0])
        .unwrap()
        .tvar_excess_levels(vec![99.0])
        .unwrap()
        .quantile_method(QuantileMethod::Linear)
        .tvar_method(TvarMethod::Linear);
    let se = &grid.bootstrap_se(&[&x], replicates, seed).unwrap()[0];
    assert_eq!(se.names, grid.names());
    // Each replicate's resample written out, and the measure on it.
    let mut var_excess = Vec::new();
    let mut tvar_excess = Vec::new();
    for b in 0..replicates {
        let mut written = Vec::with_capacity(n);
        draw(seed, b, n, |s| written.push(x[s]));
        let written = Sampled::new(written).unwrap();
        var_excess.push(
            written
                .var_excess_with(0.995, QuantileMethod::Linear)
                .unwrap(),
        );
        tvar_excess.push(written.tvar_excess_with(0.99, TvarMethod::Linear).unwrap());
    }
    for (name, direct) in [
        ("Percentile 99.5 - Mean", sample_sd(&var_excess)),
        ("TVaR 99 - Mean", sample_sd(&tvar_excess)),
    ] {
        let got = se.get(name).unwrap();
        assert!(direct > 0.0);
        assert!(
            (got - direct).abs() <= 1e-9 * direct,
            "{name}: {got} != {direct}"
        );
    }
    // Holding nothing fixed sorts each replicate and agrees.
    let zero = vec![0.0; n];
    let held = &grid
        .bootstrap_se_holding(&[&x], &[&zero], replicates, seed)
        .unwrap()[0];
    assert_eq!(held.names, grid.names());
    for name in [
        "Percentile 90 - Mean",
        "Percentile 99.5 - Mean",
        "TVaR 99 - Mean",
    ] {
        let (a, b) = (se.get(name).unwrap(), held.get(name).unwrap());
        assert!((a - b).abs() <= 1e-9 * b, "{name}: {a} != {b}");
    }
}
