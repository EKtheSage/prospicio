//! Attritional losses by class and the paid pattern of each simulation
//! (#1344): `attritional_losses` adds labels and provenance to
//! `copula::simulate` on the scaled loss ratios and no numbers of its own,
//! `PatternDraws::from_classes` is the loss-weighted average of the class
//! patterns, checked by hand, and a deal paid by it pays what its classes
//! pay by their own patterns.

use prospicio_aggregate::{AttritionalClass, EventSet, attritional_losses};
use prospicio_pricing::cashflow::{
    Base, CashflowTerms, MonthlyPatterns, PatternDraws, Requirement, Term,
};
use prospicio_prob::copula::{self, GaussianCopula};
use prospicio_prob::{
    Affine, Dist, Distribution, Empirical, Gamma, KeyValue, Lognormal, PredictiveDistribution,
    Provenance, SeverityDist,
};

fn lognormal(mean: f64, cv: f64) -> SeverityDist {
    SeverityDist::try_from(Dist::from(Lognormal::from_mean_cv(mean, cv).unwrap())).unwrap()
}

fn gamma(mean: f64, cv: f64) -> SeverityDist {
    SeverityDist::try_from(Dist::from(Gamma::from_mean_cv(mean, cv).unwrap())).unwrap()
}

/// Motor, property and liability with these premiums.
fn classes(premiums: [f64; 3]) -> Vec<AttritionalClass> {
    vec![
        AttritionalClass::new("motor", premiums[0], lognormal(0.65, 0.08)).unwrap(),
        AttritionalClass::new("property", premiums[1], lognormal(0.5, 0.3)).unwrap(),
        AttritionalClass::new("liability", premiums[2], gamma(0.7, 0.15)).unwrap(),
    ]
}

fn correlation() -> GaussianCopula {
    GaussianCopula::new(&[1.0, 0.5, 0.2, 0.5, 1.0, 0.3, 0.2, 0.3, 1.0], 3).unwrap()
}

#[test]
fn three_classes_under_a_gaussian_copula_are_copula_simulate_bit_for_bit() {
    let premiums = [500.0, 200.0, 300.0];
    let (n_sims, seed) = (20_000, 1344);
    let pd = attritional_losses(&classes(premiums), Some(&correlation()), n_sims, seed).unwrap();

    // The reference: the three scaled loss ratios through `copula::simulate`.
    let scaled = [
        Affine::new(lognormal(0.65, 0.08), 500.0, 0.0).unwrap(),
        Affine::new(lognormal(0.5, 0.3), 200.0, 0.0).unwrap(),
        Affine::new(gamma(0.7, 0.15), 300.0, 0.0).unwrap(),
    ];
    let marginals: Vec<&(dyn Distribution + Sync)> = scaled
        .iter()
        .map(|a| a as &(dyn Distribution + Sync))
        .collect();
    let names = ["motor", "property", "liability"];
    let keys: Vec<Vec<KeyValue>> = names.iter().map(|&n| vec![n.into()]).collect();
    let direct = copula::simulate(
        &correlation(),
        &marginals,
        vec!["class".into()],
        keys.clone(),
        n_sims,
        seed,
        Provenance::new("direct"),
    )
    .unwrap();
    assert_eq!(pd.draw_matrix(), direct.draw_matrix());

    // The labels are the class names in order, on the dimension "class".
    assert_eq!(pd.dims(), ["class"]);
    assert_eq!(pd.components(), keys);

    // Each class's mean is its premium times its expected loss ratio:
    // 325, 100 and 210, within five standard errors (sd / sqrt(20,000)).
    for (k, (mean, cv)) in [(325.0, 0.08), (100.0, 0.3), (210.0, 0.15)]
        .into_iter()
        .enumerate()
    {
        let draws = pd.marginal(&keys[k]).unwrap();
        let se = mean * cv / (n_sims as f64).sqrt();
        assert!((draws.mean() - mean).abs() < 5.0 * se, "{}", names[k]);
    }

    // The provenance: the model, the premiums, the copula and the random
    // number seed.
    let p = pd.provenance();
    assert_eq!(p.model, "attritional_losses");
    assert_eq!(p.seed, Some(seed));
    let param = |name: &str| {
        let found = p.parameters.iter().find(|(k, _)| k == name);
        found.map(|(_, v)| v.clone()).unwrap()
    };
    assert!(param("class:motor").starts_with("premium 500, loss ratio {"));
    assert!(param("class:property").starts_with("premium 200, loss ratio {"));
    assert!(param("class:liability").starts_with("premium 300, loss ratio {"));
    assert!(param("class:liability").contains("\"family\":\"gamma\""));
    // The copula is recorded by its document, the family and the factor.
    assert_eq!(param("copula"), correlation().to_json());
    assert!(param("copula").contains("\"family\":\"gaussian\""));

    // Other premiums are other inputs: another hash. The same inputs on
    // another random number seed are the same inputs.
    let hash = |premiums: [f64; 3], seed: u64| {
        let pd = attritional_losses(&classes(premiums), Some(&correlation()), 100, seed).unwrap();
        pd.provenance().input_hash.clone().unwrap()
    };
    assert_eq!(hash(premiums, 1), p.input_hash.clone().unwrap());
    assert_ne!(hash([500.0, 200.0, 301.0], seed), hash(premiums, seed));
    // Another correlation is another input, with other draws.
    let weaker = GaussianCopula::new(&[1.0, 0.5, 0.2, 0.5, 1.0, 0.1, 0.2, 0.1, 1.0], 3).unwrap();
    let other = attritional_losses(&classes(premiums), Some(&weaker), n_sims, seed).unwrap();
    assert_ne!(other.provenance().input_hash, p.input_hash);
    assert_ne!(other.draw_matrix(), pd.draw_matrix());
}

#[test]
fn the_classes_are_an_event_sets_aggregate_part() {
    // One column per class is what `with_aggregate_part` takes: the
    // totals of a set with no events are the classes added.
    let pd = attritional_losses(&classes([500.0, 200.0, 300.0]), None, 50, 3).unwrap();
    let events = EventSet::from_years(vec![vec![]; 50], 3)
        .unwrap()
        .with_aggregate_part(&pd)
        .unwrap();
    let totals = events.totals().unwrap();
    for (i, total) in Empirical::draws(&totals).iter().enumerate() {
        let row: f64 = pd.row(i).unwrap().iter().sum();
        assert!((total - row).abs() < 1e-9 * row);
    }
}

/// Losses of motor and liability, one simulation a row.
fn two_classes(rows: &[[f64; 2]]) -> PredictiveDistribution {
    PredictiveDistribution::from_draws(
        vec!["class".into()],
        vec![vec!["motor".into()], vec!["liability".into()]],
        rows.iter().flatten().copied().collect(),
        Provenance::new("by hand"),
    )
    .unwrap()
}

#[test]
fn two_classes_blend_to_the_hand_calculation() {
    // Motor pays [0.5, 1.0] and liability [0.2, 1.0]. A simulation with
    // loss in one class pays by that class. Losses of 100 and 100 pay
    // (100 × 0.5 + 100 × 0.2) / 200 = 0.35 in the first month. No loss at
    // all takes the fallback weights 3 and 1: (3 × 0.5 + 1 × 0.2) / 4 =
    // 0.425.
    let losses = two_classes(&[[100.0, 0.0], [0.0, 50.0], [100.0, 100.0], [0.0, 0.0]]);
    let (motor, liability) = ([0.5, 1.0], [0.2, 1.0]);
    let draws = PatternDraws::from_classes(
        &losses,
        "class",
        &[("motor", &motor), ("liability", &liability)],
        &[3.0, 1.0],
    )
    .unwrap();
    assert_eq!(draws.len(), 4);
    assert_eq!(draws.pattern(0), [0.5, 1.0]);
    assert_eq!(draws.pattern(1), [0.2, 1.0]);
    assert_eq!(draws.pattern(2), [0.35, 1.0]);
    assert!((draws.pattern(3)[0] - 0.425).abs() < 1e-15);
    assert_eq!(draws.pattern(3)[1], 1.0);
}

/// A cumulative pattern reaching 1 after `months` months, over 24.
fn ramp(months: f64) -> Vec<f64> {
    (1..=24).map(|t| (f64::from(t) / months).min(1.0)).collect()
}

/// A deal with this premium and paid pattern: written over 12 months,
/// earned over 18, collateral at the outstanding loss, commuting after 24
/// months.
fn deal(premium: f64, paid: &[f64]) -> CashflowTerms {
    let patterns = MonthlyPatterns::new(ramp(12.0), ramp(18.0), paid.to_vec()).unwrap();
    let requirement = Requirement::new(vec![Term::new(Base::Outstanding, 1.0)]);
    CashflowTerms::new(premium, 24, patterns, requirement).unwrap()
}

#[test]
fn a_deal_paid_by_the_blend_pays_what_its_classes_pay() {
    // Motor with premium 60 pays over 6 months, liability with premium 40
    // over 24. One deal holds both, premium 100, each simulation paid by
    // the blend of the two patterns at its own losses.
    let (fast, slow) = (ramp(6.0), ramp(24.0));
    let rows = [
        [45.0, 10.0],
        [0.0, 70.0],
        [30.0, 30.0],
        [80.0, 0.0],
        [0.0, 0.0],
    ];
    let losses = two_classes(&rows);
    let draws = PatternDraws::from_classes(
        &losses,
        "class",
        &[("motor", &fast), ("liability", &slow)],
        &[60.0, 40.0],
    )
    .unwrap();

    let whole = deal(100.0, &fast);
    let (motor, liability) = (deal(60.0, &fast), deal(40.0, &slow));
    let u: Vec<f64> = rows.iter().map(|r| (r[0] + r[1]) / 100.0).collect();
    let u_motor: Vec<f64> = rows.iter().map(|r| r[0] / 60.0).collect();
    let u_liability: Vec<f64> = rows.iter().map(|r| r[1] / 40.0).collect();
    let zero = vec![0.0; rows.len()];

    // The claims paid each month are the two classes' added.
    for j in 0..rows.len() {
        let together = whole
            .trace_with_pattern(u[j], 0.0, draws.pattern(j))
            .unwrap();
        let a = motor.trace(u_motor[j], 0.0).unwrap();
        let b = liability.trace(u_liability[j], 0.0).unwrap();
        for t in 0..24 {
            let sum = a.paid[t] + b.paid[t];
            assert!((together.paid[t] - sum).abs() < 1e-12, "{j} {t}");
        }
        let ultimate: f64 = together.paid.iter().sum();
        assert!((ultimate - (rows[j][0] + rows[j][1])).abs() < 1e-12);
    }

    // With collateral at the outstanding loss, funded and released each
    // month, the investor's flow is the premium collected less the claims
    // paid and the change in the outstanding loss, all linear in the
    // losses: the deal's flows are the two classes' flows added.
    let together = whole.run_with_patterns(&u, &zero, &draws).unwrap();
    let a = motor.run(&u_motor, &zero).unwrap();
    let b = liability.run(&u_liability, &zero).unwrap();
    for (i, flow) in together.flows().iter().enumerate() {
        let sum = a.flows()[i] + b.flows()[i];
        assert!((flow - sum).abs() < 1e-12, "{i}: {flow} against {sum}");
    }
}
