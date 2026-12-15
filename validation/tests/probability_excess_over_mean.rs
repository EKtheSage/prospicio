//! The excess of a percentile and of a TVaR over the mean (#1343): on ten
//! draws by hand, against the two calls each replaces, and as cells of the
//! statistics table. No reference file.

use prospicio_prob::statistics::{QuantileMethod, StatisticsGrid, TvarMethod};
use prospicio_prob::{Distribution, Empirical, Sampled};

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

/// Ten draws that sort to 1, 2, 3, 4, 5, 6, 7, 10, 22 and 40: their sum is
/// 100 and their mean 10.
fn ten() -> Sampled {
    Sampled::new(vec![4.0, 1.0, 10.0, 2.0, 3.0, 40.0, 5.0, 6.0, 7.0, 22.0]).unwrap()
}

/// The 90th percentile is the ninth draw, 22, under the inverted
/// distribution function; `22 + 0.1 (40 - 22) = 23.8` by linear
/// interpolation at `h = 0.9 * 9 = 8.1`; and the largest draw, 40, as the
/// `k`-th largest with `k = floor(0.1 * 10) = 1`.
///
/// The TVaR at 80% is the mean of 22 and 40, 31, both exactly and over the
/// two worst whole years. Under the linear quantile function it is its
/// mean from `h = 0.8 * 9 = 7.2` to 9: the function is 12.4 at 7.2, so the
/// integral is `0.8 (12.4 + 22) / 2 + (22 + 40) / 2 = 44.76`, over 1.8.
#[test]
fn the_excess_over_the_mean_on_ten_draws_by_hand() {
    let s = ten();
    assert_eq!(s.mean(), 10.0);
    assert_eq!(s.var_excess(0.9), Ok(12.0));
    for (method, excess) in QUANTILES.iter().zip([12.0, 13.8, 30.0]) {
        let got = s.var_excess_with(0.9, *method).unwrap();
        assert!((got - excess).abs() < 1e-12, "{method:?}: {got}");
    }
    assert!((s.tvar_excess(0.8).unwrap() - 21.0).abs() < 1e-12);
    for (method, excess) in TVARS.iter().zip([21.0, 44.76 / 1.8 - 10.0, 21.0]) {
        let got = s.tvar_excess_with(0.8, *method).unwrap();
        assert!((got - excess).abs() < 1e-12, "{method:?}: {got}");
    }
    // A percentile below the mean has a negative excess; the TVaR over the
    // whole distribution is the mean.
    assert_eq!(s.var_excess(0.5), Ok(5.0 - 10.0));
    assert!(s.tvar_excess(0.0).unwrap().abs() < 1e-12);
}

#[test]
fn each_excess_is_the_two_calls_it_replaces_under_every_method() {
    let s = ten();
    for p in [0.0, 0.1, 0.5, 0.8, 0.9, 0.995, 1.0] {
        assert_eq!(s.var_excess(p).unwrap(), s.var(p).unwrap() - s.mean());
        assert_eq!(s.tvar_excess(p).unwrap(), s.tvar(p).unwrap() - s.mean());
        for method in QUANTILES {
            assert_eq!(
                s.var_excess_with(p, method).unwrap(),
                s.var_with(p, method).unwrap() - s.mean(),
                "{method:?} at {p}"
            );
        }
        for method in TVARS {
            assert_eq!(
                s.tvar_excess_with(p, method).unwrap(),
                s.tvar_with(p, method).unwrap() - s.mean(),
                "{method:?} at {p}"
            );
        }
    }
    // A level outside [0, 1] is the error of the measure itself.
    assert_eq!(s.var_excess(1.5), s.var(1.5));
    assert_eq!(s.tvar_excess(-0.5), s.tvar(-0.5));
    assert!(s.var_excess(1.5).is_err() && s.tvar_excess(-0.5).is_err());
}

/// The excess cells follow the cells of their measure: the percentiles'
/// after the percentiles, the TVaRs' after the TVaRs, before mean ± k SD.
#[test]
fn the_table_has_the_excess_cells_after_their_measures() {
    let s = ten();
    let plain = StatisticsGrid::new(vec![50.0, 90.0])
        .unwrap()
        .tvar_levels(vec![80.0])
        .unwrap()
        .sd_multiples(vec![1.0])
        .unwrap();
    // The table as it was: these names, in this order.
    let before = plain.of(&s);
    assert_eq!(
        before.names,
        [
            "Mean",
            "SD",
            "CoV",
            "Min",
            "Max",
            "Variance",
            "Percentile 50",
            "Percentile 90",
            "TVaR 80",
            "Mean + 1 SD",
            "Mean - 1 SD",
        ]
    );
    for quantile in QUANTILES {
        for tvar in TVARS {
            let plain = plain.clone().quantile_method(quantile).tvar_method(tvar);
            let before = plain.of(&s);
            let grid = plain
                .clone()
                .var_excess_levels(vec![90.0, 99.5])
                .unwrap()
                .tvar_excess_levels(vec![80.0])
                .unwrap();
            let after = grid.of(&s);
            assert_eq!(
                after.names,
                [
                    "Mean",
                    "SD",
                    "CoV",
                    "Min",
                    "Max",
                    "Variance",
                    "Percentile 50",
                    "Percentile 90",
                    "Percentile 90 - Mean",
                    "Percentile 99.5 - Mean",
                    "TVaR 80",
                    "TVaR 80 - Mean",
                    "Mean + 1 SD",
                    "Mean - 1 SD",
                ]
            );
            assert_eq!(after.names, grid.names());
            // The new cells are the measures on the draws, bit for bit.
            for (name, direct) in [
                (
                    "Percentile 90 - Mean",
                    s.var_excess_with(90.0 / 100.0, quantile),
                ),
                (
                    "Percentile 99.5 - Mean",
                    s.var_excess_with(99.5 / 100.0, quantile),
                ),
                ("TVaR 80 - Mean", s.tvar_excess_with(80.0 / 100.0, tvar)),
            ] {
                assert_eq!(
                    after.get(name).map(f64::to_bits),
                    direct.ok().map(f64::to_bits),
                    "{name} {quantile:?} {tvar:?}"
                );
            }
            // Every cell the table had keeps its value, bit for bit.
            for (name, value) in before.names.iter().zip(&before.values) {
                assert_eq!(
                    after.get(name).map(f64::to_bits),
                    Some(value.to_bits()),
                    "{name} {quantile:?} {tvar:?}"
                );
            }
        }
    }
    // By hand, under the default conventions: 22 and 40 less the mean of
    // 10 at the 90th and 99.5th percentiles, 31 less 10 for the TVaR.
    let after = plain
        .var_excess_levels(vec![90.0, 99.5])
        .unwrap()
        .tvar_excess_levels(vec![80.0])
        .unwrap()
        .of(&s);
    assert_eq!(after.get("Percentile 90 - Mean"), Some(12.0));
    assert_eq!(after.get("Percentile 99.5 - Mean"), Some(30.0));
    assert!((after.get("TVaR 80 - Mean").unwrap() - 21.0).abs() < 1e-12);
}
