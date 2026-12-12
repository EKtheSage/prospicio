//! The investor buys the whole outwards programme (#1384). Check the
//! amounts, the signs in a deal book and the collateral accounts together.

use prospicio_aggregate::{DealScale, Deduction, EventSet, Layer, LossSensitivePremium, Tower};
use prospicio_pricing::book::{DealBook, DealRun};
use prospicio_pricing::cashflow::{Base, CashflowTerms, MonthlyPatterns, Requirement, Term};
use prospicio_prob::{Empirical, KeyValue};

fn outwards() -> Tower {
    let qs = Layer::quota_share("QS", 0.5)
        .unwrap()
        .deposit_premium(100.0)
        .unwrap()
        .ceding_commission(0.2)
        .unwrap()
        .brokerage(0.03)
        .unwrap()
        .deduction(Deduction::fixed("tax", 1.0).unwrap())
        .unwrap();
    let cat = Layer::xol("cat", 10.0, 10.0)
        .unwrap()
        .paid_reinstatements(2.0, vec![1.0])
        .unwrap();
    Tower::inuring(vec![vec![qs], vec![cat]]).unwrap()
}

fn years() -> EventSet {
    EventSet::from_years(
        vec![vec![], vec![30.0], vec![60.0], vec![30.0, 30.0, 60.0]],
        0,
    )
    .unwrap()
}

fn terms() -> CashflowTerms {
    let patterns = MonthlyPatterns::new(vec![1.0; 2], vec![0.5, 1.0], vec![0.25, 1.0]).unwrap();
    let mut terms = CashflowTerms::new(
        100.0,
        2,
        patterns,
        Requirement::new(vec![Term::new(Base::Written, 1.25)]),
    )
    .unwrap();
    terms.commutation_requirement = Requirement::new(vec![Term::new(Base::Outstanding, 1.0)]);
    terms.premium_flow.deduct_commission = true;
    terms.operating.opening_share = 0.1;
    terms
}

#[test]
fn gross_less_outwards_and_the_same_years_collateral() {
    let tower = outwards();
    let result = tower.apply(&years()).unwrap();
    let a = tower.investor_columns(&result, 100.0).unwrap();
    // The quota share leaves 0, 15, 30 and (15, 15, 30). The second
    // stage recovers 0, 5, 10 and 20 and reinstates at most one limit.
    let premiums = [48.0, 47.0, 46.0, 46.0];
    let losses = [0.0, 10.0, 20.0, 40.0];
    assert_eq!(a.premium, premiums);
    assert_eq!(a.reinstatement_premium, [0.0; 4]);
    assert_eq!(a.loss, losses);
    assert_eq!(a.deductions.len(), 1);
    assert_eq!(a.deductions[0].name, "ceding_commission");
    assert!(!a.deductions[0].outside_nmbf);
    assert_eq!(a.deductions[0].values, [-10.0; 4]);
    let deal = DealRun::from_columns("fund", a).unwrap();
    assert_eq!(deal.premium(), premiums);
    let (u, c) = deal.cashflow_rates().unwrap();
    let terms = terms();
    let flows = terms.run_deal(&deal).unwrap();
    let margins = [58.0, 47.0, 36.0, 16.0];
    for (j, &p) in premiums.iter().enumerate() {
        assert_eq!(u[j], losses[j] / p);
        assert_eq!(c[j], -10.0 / p);
        // Check against a single fixed-premium contract, including the
        // written-premium collateral, opening capital and loss payments.
        let mut fixed = terms.clone();
        fixed.premium = p;
        let one = fixed.run(&[losses[j] / p], &[-10.0 / p]).unwrap();
        let row = &flows.flows()[2 * j..2 * j + 2];
        assert_eq!(row, one.flows());
        assert_eq!(flows.opening()[j], 0.1 * p);
        assert_eq!(flows.funded()[j], one.funded()[0]);
        assert!((row.iter().sum::<f64>() - margins[j]).abs() < 1e-12);
    }
    let book = DealBook::new(vec![deal.cashflows(&terms, &flows).unwrap()]).unwrap();
    let amounts = book.amounts().unwrap();
    let margin = amounts
        .marginal(&vec!["margin".into(), "fund".into()])
        .unwrap();
    assert_eq!(margin.draws(), margins);
    // The very same results still give the written layer its premium
    // plus reinstatements and put its own costs on the debit side.
    let written = DealRun::from_tower("cat", &tower, &result, "cat").unwrap();
    assert_eq!(written.premium(), [2.0, 3.0, 4.0, 4.0]);
    assert_eq!(
        tower.deal_columns(&result, "QS").unwrap().deductions[0].values,
        [10.0; 4]
    );
}

#[test]
fn event_labels_and_timed_reinstatements_use_the_recorded_year() {
    let layer = Layer::xol("cat", 10.0, 10.0)
        .unwrap()
        .paid_reinstatements(4.0, vec![1.0])
        .unwrap()
        .pro_rata_as_to_time()
        .unwrap();
    let tower = Tower::new(vec![layer]).unwrap();
    let events = EventSet::from_years(vec![vec![15.0, 20.0], vec![15.0]], 0)
        .unwrap()
        .with_times(vec![0.25, 0.75, 0.5])
        .unwrap()
        .with_labels(vec![(
            "class".into(),
            vec!["a".into(), "b".into(), "a".into()],
        )])
        .unwrap();
    // Half a limit at 3/4 time and half at 1/4, then half at 1/2.
    let a = tower
        .investor_columns(&tower.apply(&events).unwrap(), 30.0)
        .unwrap();
    assert_eq!(a.premium, [24.0, 25.0]);
    assert_eq!(a.loss, [20.0, 10.0]);
    assert!(a.deductions.is_empty());
}

#[test]
fn swing_replaces_deposit_and_commissions_include_the_deal_once() {
    let a = Layer::stop_loss("A", 10.0, 0.0)
        .unwrap()
        .deposit_premium(10.0)
        .unwrap()
        .ceding_commission(0.2)
        .unwrap()
        .profit_commission(0.5, 0.0)
        .unwrap();
    let b = Layer::stop_loss("B", 10.0, 10.0)
        .unwrap()
        .deposit_premium(10.0)
        .unwrap()
        .no_claims_bonus(0.1, 1, 0.0)
        .unwrap();
    let c = Layer::stop_loss("C", 10.0, 20.0)
        .unwrap()
        .deposit_premium(9.0)
        .unwrap()
        .swing_rated(LossSensitivePremium::new(2.0, 1.0, None, None).unwrap())
        .unwrap();
    let scale = DealScale::new("AB", ["A", "B"])
        .unwrap()
        .sliding_scale(vec![(0.2, 0.0), (0.1, 1.0)])
        .unwrap()
        .brokerage(0.02)
        .unwrap();
    let tower = Tower::new(vec![a, b, c])
        .unwrap()
        .deal_scale(scale)
        .unwrap();
    let result = tower.apply_annual(&[0.0, 25.0]).unwrap();
    let a = tower.investor_columns(&result, 100.0).unwrap();
    assert_eq!(a.premium, [78.0, 73.0]);
    assert_eq!(a.deductions.len(), 3);
    for (line, (name, amounts)) in a.deductions.iter().zip([
        ("ceding_commission", [-6.0, -4.0]),
        ("profit_commission", [-5.0, 0.0]),
        ("no_claims_bonus", [-1.0, 0.0]),
    ]) {
        assert_eq!(line.name, name);
        assert_eq!(line.values, amounts);
    }
}

#[test]
fn incomplete_wrong_or_multi_year_results_cannot_mix_with_the_deposits() {
    let tower = outwards();
    let result = tower.apply(&years()).unwrap();
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(tower.investor_columns(&result, bad).is_err());
    }
    let by_kind = result.aggregate(&["kind"]).unwrap();
    assert!(tower.investor_columns(&by_kind, 100.0).is_err());
    let incomplete = result
        .select(
            "kind",
            &[
                "gross".into(),
                "net".into(),
                "ceded".into(),
                "ceding_commission".into(),
            ],
        )
        .unwrap();
    assert!(
        tower
            .investor_columns(&incomplete, 100.0)
            .unwrap_err()
            .to_string()
            .contains("reinstatement_premium")
    );
    let mut other = tower.clone();
    other.layers[0].premium = 40.0;
    assert!(other.investor_columns(&result, 100.0).is_err());
    let one_layer = Tower::new(vec![tower.layers[0].clone()]).unwrap();
    assert!(one_layer.investor_columns(&result, 100.0).is_err());
    // Hiding the XOL columns still leaves its recovery in the net loss.
    let subset = result
        .select(
            "layer",
            &["ground_up".into(), "retained".into(), "QS".into()],
        )
        .unwrap();
    assert!(one_layer.investor_columns(&subset, 100.0).is_err());
    let term = tower.apply_term(&[years(), years()]).unwrap();
    assert!(tower.investor_columns(&term, 100.0).is_err());
    let collapsed = term.aggregate(&["kind", "layer"]).unwrap();
    assert!(tower.investor_columns(&collapsed, 100.0).is_err());
    let second = term.select("year", &[KeyValue::Int(2)]).unwrap();
    assert_eq!(
        tower.investor_columns(&second, 100.0).unwrap(),
        tower.investor_columns(&result, 100.0).unwrap()
    );
}

#[test]
fn paid_reinstatements_can_exhaust_premium_but_ratios_need_positive_premiums() {
    let tower = outwards();
    let result = tower.apply(&years()).unwrap();
    let a = tower.investor_columns(&result, 53.0).unwrap();
    assert_eq!(a.premium, [1.0, 0.0, -1.0, -1.0]);
    let run = DealRun::from_columns("fund", a).unwrap();
    assert!(
        terms()
            .run_deal(&run)
            .unwrap_err()
            .to_string()
            .contains("simulation 1")
    );
    assert!(
        DealRun::new("bad", vec![f64::MIN_POSITIVE], vec![f64::MAX])
            .unwrap()
            .cashflow_rates()
            .is_err()
    );
}
