//! A selection by age still estimates a factor and its error from observations (#1399).

use prospicio_reserving::{
    AgeEstimator, Average, ChainLadder, Development, LinkExclusion, Mack, MackBootstrap, MackFit,
    Month, OdpBootstrap, ProcessDistribution,
};
use prospicio_validation::triangle;

fn estimator(average: Average) -> AgeEstimator {
    AgeEstimator {
        average,
        ..Default::default()
    }
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn specifying_the_global_estimator_at_every_age_preserves_every_draw() {
    let t = triangle("raa");
    let global = Development {
        n_periods: Some(5),
        ..Default::default()
    };
    let uniform: Vec<_> = (1..10)
        .map(|j| {
            (
                j * 12,
                AgeEstimator {
                    n_periods: Some(5),
                    ..Default::default()
                },
            )
        })
        .collect();
    let cl = ChainLadder {
        development: global.clone(),
        ..Default::default()
    };
    assert_eq!(
        cl.fit(&t, "values").unwrap().to_json(),
        ChainLadder::default()
            .fit_by_age(&t, "values", &uniform)
            .unwrap()
            .to_json()
    );
    for average in [Average::Volume, Average::Simple, Average::Regression] {
        let by_age: Vec<_> = uniform
            .iter()
            .map(|&(a, e)| (a, AgeEstimator { average, ..e }))
            .collect();
        let development = Development {
            average,
            ..global.clone()
        };
        let mack = Mack {
            development: development.clone(),
            ..Default::default()
        };
        let plain = mack.fit(&t, "values").unwrap();
        assert!(!plain.to_json().contains("alpha_by_age"));
        assert_eq!(
            plain.to_json(),
            Mack::default()
                .fit_by_age(&t, "values", &by_age)
                .unwrap()
                .to_json()
        );
        let boot = MackBootstrap {
            n_sims: 96,
            seed: 1399,
            ..Default::default()
        };
        let b = boot.fit_by_age(&t, "values", &by_age).unwrap();
        let a = MackBootstrap {
            development,
            ..boot
        }
        .fit(&t, "values")
        .unwrap();
        assert_eq!(
            bits(a.reserves.draw_matrix()),
            bits(b.reserves.draw_matrix())
        );
        assert_eq!(bits(&a.residuals), bits(&b.residuals));
    }
    let odp = OdpBootstrap {
        n_sims: 96,
        seed: 1399,
        ..Default::default()
    };
    let b = odp.fit_by_age(&t, "values", &uniform).unwrap();
    let a = OdpBootstrap {
        n_periods: Some(5),
        ..odp
    }
    .fit(&t, "values")
    .unwrap();
    assert_eq!(
        bits(a.reserves.draw_matrix()),
        bits(b.reserves.draw_matrix())
    );
    assert_eq!(bits(&a.residuals), bits(&b.residuals));
}

#[test]
fn each_age_uses_its_own_window_and_drops_after_named_exclusions() {
    let t = triangle("raa");
    let dev = Development {
        average: Average::Simple,
        exclude: vec![LinkExclusion::Origin(Month::january(1987))],
        ..Default::default()
    };
    let first = AgeEstimator {
        n_periods: Some(5),
        drop_high: 1,
        drop_low: 1,
        ..Default::default()
    };
    let by_age = [(12, first)];
    let mask = dev.kept_links_by_age(&t, "values", &by_age).unwrap();
    let fit = dev.fit_by_age(&t, "values", &by_age).unwrap();
    let global = dev.fit(&t, "values").unwrap();
    let window = Development {
        average: Average::Volume,
        n_periods: Some(5),
        drop_high: 1,
        drop_low: 1,
        ..dev.clone()
    };
    let other = window.fit(&t, "values").unwrap();
    let retained = window.kept_links(&t, "values").unwrap();
    assert_eq!(fit.n_links[0], 2);
    assert_eq!(fit.ldf[0], other.ldf[0]);
    assert_eq!(&fit.ldf[1..], &global.ldf[1..]);
    assert_eq!(fit.std_err[0], other.std_err[0]);
    assert!(fit.std_err[0] > 0.0);
    // The final single-pair link needs interpolation. The first age's
    // exclusions still apply when its sigma is remeasured on the simple scale.
    let same_kept = dev
        .fit_by_age(
            &t,
            "values",
            &[(
                12,
                AgeEstimator {
                    average: Average::Simple,
                    ..first
                },
            )],
        )
        .unwrap();
    assert_eq!(&fit.sigma[1..], &same_kept.sigma[1..]);
    for ((row, one), all) in mask
        .iter()
        .zip(retained)
        .zip(dev.kept_links(&t, "values").unwrap())
    {
        assert_eq!(row[0], one[0]);
        assert_eq!(&row[1..], &all[1..]);
    }
}

#[test]
fn mixed_mack_has_parameter_and_process_risk_on_each_ages_scale_after_json() {
    let t = triangle("genins");
    let by_age = [
        (12, estimator(Average::Simple)),
        (24, estimator(Average::Regression)),
        (108, estimator(Average::Simple)),
    ];
    let model = Mack {
        tail: 1.02.into(),
        ..Default::default()
    };
    let m = model.fit_by_age(&t, "values", &by_age).unwrap();
    let alpha = m.alpha_by_age();
    assert_eq!(alpha, [0., 2., 1., 1., 1., 1., 1., 1., 0.]);
    let dev = &m.chain_ladder.development;
    let mut comparable = Development {
        average: Average::Simple,
        ..Default::default()
    }
    .fit(&t, "values")
    .unwrap();
    assert_eq!(dev.sigma[8], comparable.sigma[8]);
    comparable.ldf.clone_from(&dev.ldf);
    let expected_tail = model.tail.fit(&comparable).unwrap();
    assert_eq!(m.chain_ladder.tail.sigma, expected_tail.sigma);
    assert!(m.total_parameter_risk > 0.0 && m.total_process_risk > 0.0);
    let stored = m.to_json();
    let restored = MackFit::from_json(&stored).unwrap();
    assert_eq!(restored.alpha_by_age(), alpha);
    let completed = restored.completed(&t, "values").unwrap();
    for (o, &k) in m.chain_ladder.latest_position.iter().enumerate() {
        if k >= alpha.len() {
            continue;
        }
        let c = m.chain_ladder.latest[o];
        let want =
            (dev.sigma[k].powi(2) * c.powf(2. - alpha[k]) + (c * dev.std_err[k]).powi(2)).sqrt();
        let got = completed.rmsep(o, k + 1).unwrap();
        assert!(
            (got - want).abs() < 1e-10 * want,
            "origin {o}: got {got}, expected {want}"
        );
    }
    let broken = stored.replace("alpha_by_age", "missing_alphas");
    assert!(MackFit::from_json(&broken).is_err());
}

#[test]
fn both_bootstraps_refit_the_estimated_pattern_including_mixed_ages() {
    let t = triangle("genins");
    let by_age = [
        (24, estimator(Average::Regression)),
        (12, estimator(Average::Simple)),
    ];
    let m = Mack::default().fit_by_age(&t, "values", &by_age).unwrap();
    let model = MackBootstrap {
        n_sims: 100,
        seed: 44,
        ..Default::default()
    };
    let b = model.fit_by_age(&t, "values", &by_age).unwrap();
    assert_eq!(b.mack.to_json(), m.to_json());
    let a = OdpBootstrap {
        n_sims: 100,
        seed: 44,
        process: ProcessDistribution::None,
        ..Default::default()
    };
    let f = a.fit_by_age(&t, "values", &by_age).unwrap();
    assert_eq!(
        f.chain_ladder.development.ldf,
        m.chain_ladder.development.ldf
    );
    let reversed = [by_age[1], by_age[0]];
    let fs = a.fit_segments_by_age(&t, "values", &reversed).unwrap();
    let bs = model.fit_segments_by_age(&t, "values", &reversed).unwrap();
    for (single, segmented) in [(&f.reserves, &fs.reserves), (&b.reserves, &bs.reserves)] {
        assert!(single.draw_matrix().iter().all(|v| v.is_finite()));
        assert_eq!(bits(single.draw_matrix()), bits(segmented.draw_matrix()));
        // The segmented run also records the dependence model and segment count.
        let settings = |p: &prospicio_prob::Provenance| {
            p.parameters
                .iter()
                .find(|(name, _)| name == "by_age")
                .unwrap()
                .1
                .clone()
        };
        assert_eq!(
            settings(single.provenance()),
            settings(segmented.provenance())
        );
    }
}

#[test]
fn invalid_or_non_regression_settings_do_not_silently_fall_back() {
    let t = triangle("raa");
    let volume = AgeEstimator::default();
    let geometric = [(12, estimator(Average::Geometric))];
    let dev = Development::default();
    for ages in [
        vec![(18, volume)],
        vec![(120, volume)],
        vec![(12, volume), (12, volume)],
        vec![(
            12,
            AgeEstimator {
                n_periods: Some(0),
                ..volume
            },
        )],
    ] {
        assert!(dev.fit_by_age(&t, "values", &ages).is_err());
        assert!(dev.kept_links_by_age(&t, "values", &ages).is_err());
    }
    assert!(dev.fit_by_age(&t, "values", &geometric).is_ok());
    assert!(
        Mack::default()
            .fit_by_age(&t, "values", &geometric)
            .is_err()
    );
    assert!(
        MackBootstrap::default()
            .fit_by_age(&t, "values", &geometric)
            .is_err()
    );
    assert!(
        OdpBootstrap::default()
            .fit_by_age(&t, "values", &geometric)
            .is_err()
    );
}

#[test]
fn only_effective_exclusions_block_the_analytical_result() {
    let t = triangle("raa");
    let all: Vec<_> = (1..10).map(|j| (12 * j, AgeEstimator::default())).collect();
    let mut model = Mack {
        development: Development {
            n_periods: Some(5),
            ..Default::default()
        },
        ..Default::default()
    };
    let raw = Mack::default().fit(&t, "values").unwrap();
    let full = model.fit_by_age(&t, "values", &all).unwrap();
    assert_eq!(
        full.claims_development_result()
            .unwrap()
            .total_by_calendar_year,
        raw.claims_development_result()
            .unwrap()
            .total_by_calendar_year
    );
    assert_eq!(full.to_json(), raw.to_json());
    let partial = model.fit_by_age(&t, "values", &all[1..]).unwrap();
    assert!(partial.claims_development_result().is_err());
    model
        .development
        .exclude
        .push(LinkExclusion::Origin(Month::january(1987)));
    let excluded = model.fit_by_age(&t, "values", &all).unwrap();
    assert!(excluded.claims_development_result().is_err());
}

#[test]
fn legacy_readers_refuse_mixed_mack_documents_even_inside_wrappers() {
    use prospicio_prob::serial::json::format_version;
    use prospicio_reserving::{MackBootstrapFit, MackBootstrapFits, SegmentFits};
    let t = triangle("genins");
    let model = Mack::default();
    let boot = MackBootstrap {
        n_sims: 12,
        seed: 44,
        ..Default::default()
    };
    let by_age = [(12, estimator(Average::Simple))];
    let check = |text: String, load: fn(&str) -> String| {
        let mut doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        let fields = doc.as_object().unwrap();
        assert!(format_version(fields, 1).is_err());
        assert_eq!(format_version(fields, 2).unwrap(), 2);
        assert_eq!(load(&text), text);
        doc["format_version"] = 1.into();
        doc.to_string()
    };
    let one = model.fit_by_age(&t, "values", &by_age).unwrap();
    let many = model.fit_segments_by_age(&t, "values", &by_age).unwrap();
    let sim = boot.fit_by_age(&t, "values", &by_age).unwrap();
    let sims = boot.fit_segments_by_age(&t, "values", &by_age).unwrap();
    let legacy = check(one.to_json(), |s| MackFit::from_json(s).unwrap().to_json());
    assert!(MackFit::from_json(&legacy).is_err());
    let legacy = check(many.to_json(), |s| {
        SegmentFits::<MackFit>::from_json(s).unwrap().to_json()
    });
    assert!(SegmentFits::<MackFit>::from_json(&legacy).is_err());
    let legacy = check(sim.to_json(), |s| {
        MackBootstrapFit::from_json(s).unwrap().to_json()
    });
    assert!(MackBootstrapFit::from_json(&legacy).is_err());
    let legacy = check(sims.to_json(), |s| {
        MackBootstrapFits::from_json(s).unwrap().to_json()
    });
    assert!(MackBootstrapFits::from_json(&legacy).is_err());
    for text in [
        model.fit(&t, "values").unwrap().to_json(),
        model.fit_segments(&t, "values").unwrap().to_json(),
        boot.fit(&t, "values").unwrap().to_json(),
        boot.fit_segments(&t, "values").unwrap().to_json(),
    ] {
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(format_version(doc.as_object().unwrap(), 1).unwrap(), 1);
    }
}
