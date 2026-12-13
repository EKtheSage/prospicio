//! A single run-off, observed at several successive year ends.
use prospicio_reserving::{
    BornhuetterFerguson, ChainLadder, DevelopmentColumn, Grain, Long, Mack, MackBootstrap, Month,
    MultiYearFit, OdpBootstrap, OneYearMethod, Triangle,
};
use prospicio_validation::triangle;

fn check_path(fit: &MultiYearFit, first: &[f64], short: &MultiYearFit) {
    assert_eq!(fit.cdr.dims(), ["year", "origin"]);
    let n = fit.opening_ultimate.len();
    assert_eq!(fit.cdr.n_components(), 4 * n);
    assert_eq!(fit.cdr.components(), fit.cumulative_cdr.components());
    for (i, row) in fit.cdr.draw_matrix().chunks(4 * n).enumerate() {
        assert_eq!(&row[..n], &first[i * n..(i + 1) * n]);
        assert_eq!(&row[..2 * n], short.cdr.row(i).unwrap());
        let cumulative = fit.cumulative_cdr.row(i).unwrap();
        for o in 0..n {
            let mut sum = 0.0;
            for t in 0..4 {
                sum += row[t * n + o];
                assert!((sum - cumulative[t * n + o]).abs() <= 1e-8);
                // The oldest origin pays its tail once, in the first year.
                if t > o {
                    assert_eq!(row[t * n + o], 0.0);
                }
            }
        }
    }
}

#[test]
fn each_year_is_a_prefix_including_origins_closed_by_the_tail() {
    let tri = triangle("genins");
    let method = OneYearMethod::ChainLadder(ChainLadder {
        tail: 1.05.into(),
        ..Default::default()
    });
    let odp = OdpBootstrap {
        n_sims: 65,
        seed: 87,
        tail: 1.05.into(),
        ..Default::default()
    };
    let mack = MackBootstrap {
        n_sims: 65,
        seed: 87,
        tail: 1.05.into(),
        ..Default::default()
    };
    check_path(
        &odp.multi_year(&tri, "values", &method, 4).unwrap(),
        odp.one_year(&tri, "values", &method)
            .unwrap()
            .cdr
            .draw_matrix(),
        &odp.multi_year(&tri, "values", &method, 2).unwrap(),
    );
    check_path(
        &mack.multi_year(&tri, "values", &method, 4).unwrap(),
        mack.one_year(&tri, "values", &method)
            .unwrap()
            .cdr
            .draw_matrix(),
        &mack.multi_year(&tri, "values", &method, 2).unwrap(),
    );
    for years in [0, usize::MAX] {
        assert!(odp.multi_year(&tri, "values", &method, years).is_err());
        assert!(mack.multi_year(&tri, "values", &method, years).is_err());
    }
}

#[test]
fn bf_cumulative_results_reconcile_to_each_years_refitted_ultimate() {
    // Exact links of 2, 1.5, 1.25. The youngest origin develops
    // 16 -> 32 -> 48 -> 60 on every path. Its a priori ultimate is 40.
    let origin = [2020, 2020, 2020, 2020, 2021, 2021, 2021, 2022, 2022, 2023].map(Month::january);
    let tri = Triangle::from_long(&Long {
        origin: &origin,
        keys: &[],
        development: DevelopmentColumn::Age(&[12, 24, 36, 48, 12, 24, 36, 12, 24, 12]),
        values: &[
            ("paid", &[4., 8., 12., 15., 8., 16., 24., 12., 24., 16.]),
            ("premium", &[80.; 10]),
        ],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap();
    let method = OneYearMethod::BornhuetterFerguson(
        BornhuetterFerguson {
            apriori: 0.5.into(),
            ..Default::default()
        },
        "premium".into(),
    );
    let fit = OdpBootstrap {
        n_sims: 5,
        ..Default::default()
    }
    .multi_year(&tri, "paid", &method, 3)
    .unwrap();
    let u = [
        16. + 40. * (1. - 1. / 3.75),
        32. + 40. * (1. - 1. / 1.875),
        48. + 40. * 0.2,
        60.,
    ];
    for (annual, cumulative) in fit
        .cdr
        .draw_matrix()
        .chunks(12)
        .zip(fit.cumulative_cdr.draw_matrix().chunks(12))
    {
        for t in 0..3 {
            assert!((annual[4 * t + 3] - (u[t] - u[t + 1])).abs() < 1e-9);
            assert!((cumulative[4 * t + 3] - (u[0] - u[t + 1])).abs() < 1e-9);
        }
    }
}

#[test]
fn mack_volume_standard_errors_match_the_analytical_calendar_years() {
    let tri = triangle("genins");
    let method = OneYearMethod::ChainLadder(ChainLadder::default());
    let analytic = Mack::default()
        .fit(&tri, "values")
        .unwrap()
        .claims_development_result()
        .unwrap();
    let fit = MackBootstrap {
        n_sims: 5000,
        seed: 20_261_006,
        ..Default::default()
    }
    .multi_year(&tri, "values", &method, 3)
    .unwrap();
    let n = analytic.origins.len();
    for t in 0..3 {
        for o in 0..=n {
            let draws: Vec<_> = fit
                .cdr
                .draw_matrix()
                .chunks(3 * n)
                .map(|row| {
                    let year = &row[t * n..(t + 1) * n];
                    if o == n { year.iter().sum() } else { year[o] }
                })
                .collect();
            let want = if o == n {
                analytic.total_by_calendar_year[t]
            } else {
                analytic.by_calendar_year[t][o]
            };
            // Delta-method standard error of the sample standard deviation.
            let count = draws.len() as f64;
            let mean = draws.iter().sum::<f64>() / count;
            let m2 = draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count;
            let m4 = draws.iter().map(|x| (x - mean).powi(4)).sum::<f64>() / count;
            let sd = m2.sqrt();
            let se = if m2 == 0.0 {
                0.0
            } else {
                ((m4 - m2 * m2) / (4.0 * count * m2)).sqrt()
            };
            assert!(
                (sd - want).abs() <= 5.0 * se,
                "t={t}, o={o}: {sd} vs {want}, SE {se}"
            );
        }
    }
}
