//! Age-specific estimation for annual claims development (#1399, #1393).
use prospicio_reserving::{
    AgeEstimator, Average, ChainLadder, Development, DevelopmentColumn, Error, Grain, Long,
    MackBootstrap, Month, OdpBootstrap, OneYearMethod, ProcessDistribution, Triangle,
};
use prospicio_validation::triangle;

#[test]
fn a_mixed_opening_matches_the_ultimate_fit_and_each_horizon_uses_the_same_history() {
    let tri = triangle("genins");
    let settings = [
        (
            12,
            AgeEstimator {
                average: Average::Simple,
                n_periods: Some(5),
                drop_high: 1,
                drop_low: 1,
            },
        ),
        (
            24,
            AgeEstimator {
                average: Average::Regression,
                ..Default::default()
            },
        ),
    ];
    let cl = ChainLadder {
        tail: 1.05.into(),
        ..Default::default()
    };
    let opening = cl.fit_by_age(&tri, "values", &settings).unwrap();
    assert_ne!(opening.ultimate, cl.fit(&tri, "values").unwrap().ultimate);
    let method = OneYearMethod::ChainLadder(cl);
    let mack = MackBootstrap {
        n_sims: 48,
        seed: 1399,
        tail: 1.05.into(),
        ..Default::default()
    };
    let odp = OdpBootstrap {
        n_sims: 48,
        seed: 1399,
        tail: 1.05.into(),
        ..Default::default()
    };
    for (first, short, long) in [
        (
            mack.one_year_by_age(&tri, "values", &method, &settings)
                .unwrap()
                .cdr,
            mack.multi_year_by_age(&tri, "values", &method, 2, &settings)
                .unwrap(),
            mack.multi_year_by_age(&tri, "values", &method, 4, &settings)
                .unwrap(),
        ),
        (
            odp.one_year_by_age(&tri, "values", &method, &settings)
                .unwrap()
                .cdr,
            odp.multi_year_by_age(&tri, "values", &method, 2, &settings)
                .unwrap(),
            odp.multi_year_by_age(&tri, "values", &method, 4, &settings)
                .unwrap(),
        ),
    ] {
        assert_eq!(long.opening_ultimate, opening.ultimate);
        let n = opening.ultimate.len();
        for (i, row) in long.cdr.draw_matrix().chunks_exact(n * 4).enumerate() {
            assert_eq!(&row[..n], first.row(i).unwrap());
            assert_eq!(&row[..2 * n], short.cdr.row(i).unwrap());
            for t in 1..4 {
                assert_eq!(row[t * n], 0.);
            }
        }
        for pd in [&first, &long.cdr, &long.cumulative_cdr] {
            assert!(
                pd.provenance().parameters.iter().any(|(k, v)| k == "by_age"
                    && v.contains("Simple")
                    && v.contains("Regression"))
            );
        }
    }
}

#[test]
fn using_the_method_settings_at_every_age_repeats_the_opening_draws_and_moving_refits() {
    let tri = triangle("genins");
    let global = |average| Development {
        average,
        n_periods: Some(4),
        ..Default::default()
    };
    let method = |average| {
        OneYearMethod::ChainLadder(ChainLadder {
            development: global(average),
            ..Default::default()
        })
    };
    let settings = |average| {
        (1..10)
            .map(|j| {
                (
                    j * 12,
                    AgeEstimator {
                        average,
                        n_periods: Some(4),
                        ..Default::default()
                    },
                )
            })
            .collect::<Vec<_>>()
    };
    let default = OneYearMethod::ChainLadder(ChainLadder::default());
    let odp = OdpBootstrap {
        n_sims: 32,
        seed: 989,
        ..Default::default()
    };
    let uniform = settings(Average::Volume);
    let reference = odp
        .multi_year(&tri, "values", &method(Average::Volume), 3)
        .unwrap();
    let actual = odp
        .multi_year_by_age(&tri, "values", &default, 3, &uniform)
        .unwrap();
    assert_eq!(actual.cdr.draw_matrix(), reference.cdr.draw_matrix());
    assert_eq!(actual.opening_ultimate, reference.opening_ultimate);
    let same = odp
        .multi_year_by_age(&tri, "values", &method(Average::Volume), 3, &uniform)
        .unwrap();
    assert_eq!(same.cdr.to_json(), reference.cdr.to_json());
    for average in [Average::Volume, Average::Simple, Average::Regression] {
        let mack = MackBootstrap {
            n_sims: 32,
            seed: 989,
            ..Default::default()
        };
        let matched = MackBootstrap {
            development: global(average),
            ..mack.clone()
        };
        let reference = matched
            .multi_year(&tri, "values", &method(average), 3)
            .unwrap();
        let actual = mack
            .multi_year_by_age(&tri, "values", &default, 3, &settings(average))
            .unwrap();
        assert_eq!(actual.opening_ultimate, reference.opening_ultimate);
        assert_eq!(actual.cdr.draw_matrix(), reference.cdr.draw_matrix());
        let same = matched
            .multi_year_by_age(&tri, "values", &method(average), 3, &settings(average))
            .unwrap();
        assert_eq!(same.cdr.to_json(), reference.cdr.to_json());
    }
}

#[test]
fn an_age_override_that_only_changes_one_side_is_still_recorded() {
    let tri = triangle("genins");
    let method = OneYearMethod::ChainLadder(ChainLadder::default());
    let mack = MackBootstrap {
        n_sims: 16,
        seed: 515,
        development: Development {
            average: Average::Simple,
            ..Default::default()
        },
        ..Default::default()
    };
    let volume = (12, AgeEstimator::default());
    let simple = (
        24,
        AgeEstimator {
            average: Average::Simple,
            ..Default::default()
        },
    );
    // Volume at age 12 only changes the simulation. Simple at 24 only
    // changes the booking. The saved record must distinguish both from
    // the unmodified method, in a stable order.
    let fit = |ages: &[_]| {
        mack.one_year_segments_by_age(&tri, "values", &method, ages)
            .unwrap()
    };
    let reference = fit(&[]).cdr;
    for setting in [volume, simple] {
        let cdr = fit(&[setting]).cdr;
        assert_ne!(reference.draw_matrix(), cdr.draw_matrix());
        assert!(
            cdr.provenance()
                .parameters
                .iter()
                .any(|(k, _)| k == "by_age")
        );
    }
    assert_eq!(
        fit(&[volume, simple]).cdr.to_json(),
        fit(&[simple, volume]).cdr.to_json()
    );
    assert!(
        mack.one_year_by_age(&tri, "values", &method, &[volume, volume])
            .is_err()
    );
    let odp = OdpBootstrap {
        n_sims: 16,
        ..Default::default()
    };
    assert!(
        odp.multi_year_by_age(&tri, "values", &method, 2, &[simple, simple])
            .is_err()
    );
}

fn three_years(paid: &[f64; 6]) -> Triangle {
    Triangle::from_long(&Long {
        keys: &[],
        origin: &[2018, 2018, 2018, 2019, 2019, 2020].map(Month::january),
        development: DevelopmentColumn::Age(&[12, 24, 36, 12, 24, 12]),
        values: &[("paid", paid)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

#[test]
fn an_undefined_resampled_link_fails_every_horizon_before_the_process_draw() {
    // The observed links (2/1 and 0/2) are defined. The second row ends
    // at zero, so both fitted increments are zero in every resample.
    let tri = three_years(&[1.0, 2.0, 3.0, 2.0, 0.0, 3.0]);
    let settings = [(
        12,
        AgeEstimator {
            average: Average::Simple,
            ..Default::default()
        },
    )];
    let cl = ChainLadder::default();
    let fit = cl.fit_by_age(&tri, "paid", &settings).unwrap();
    assert_eq!(fit.development.ldf, [1.0, 1.5]);
    let method = OneYearMethod::ChainLadder(cl);
    for process in [ProcessDistribution::None, ProcessDistribution::Gamma] {
        let boot = OdpBootstrap {
            n_sims: 4,
            seed: 11,
            process,
            ..Default::default()
        };
        let lifetime = boot.fit_by_age(&tri, "paid", &settings).unwrap_err();
        assert!(
            matches!(lifetime, Error::TailRefit { failed: 4, n_sims: 4, source }
            if matches!(*source, Error::Factor { age: 0, .. }))
        );
        for error in [
            boot.one_year_by_age(&tri, "paid", &method, &settings)
                .unwrap_err(),
            boot.multi_year_by_age(&tri, "paid", &method, 2, &settings)
                .unwrap_err(),
        ] {
            assert!(
                matches!(error, Error::OneYear { failed: 4, n_sims: 4, source }
                if matches!(*source, Error::Factor { age: 0, .. }))
            );
        }
    }
}

#[test]
fn an_overflowing_gamma_shape_is_a_simulation_error_only_with_process_noise() {
    let tri = three_years(&[1e-20, 2e-20, 3e-20, 1e-20, 3e-20, 1e300]);
    let method = OneYearMethod::ChainLadder(ChainLadder::default());
    let mut boot = OdpBootstrap {
        n_sims: 1,
        seed: 11,
        process: ProcessDistribution::Gamma,
        ..Default::default()
    };
    let error = boot.multi_year(&tri, "paid", &method, 2).unwrap_err();
    assert!(
        matches!(error, Error::OneYear { failed: 1, n_sims: 1, source }
        if matches!(*source, Error::Bootstrap(why) if why.contains("gamma shape")))
    );
    boot.process = ProcessDistribution::None;
    boot.multi_year(&tri, "paid", &method, 2).unwrap();
}
