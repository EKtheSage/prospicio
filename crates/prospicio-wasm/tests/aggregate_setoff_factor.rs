//! The set-off, the default factor and the long payout in JavaScript
//! (#1243): builders and inspectors, a panel applied with the core's values
//! bit for bit, the Rust doc example, the seeded Student t and Clayton
//! defaults that the Python and R tests also carry, the JSON document, and
//! the arguments refused rather than converted.

mod common;

use common::{message, ok};
use js_sys::{Array, Float64Array};
use prospicio_aggregate as core;
use prospicio_wasm::{DefaultFactor, Panel, Payout, Predictive, Setoff, Tower};
use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

/// One component's draws, read through the JavaScript API.
fn column(p: &Predictive, key: &[&str]) -> Vec<f64> {
    let j = p
        .components()
        .iter()
        .position(|c| {
            let c: Vec<String> = Array::from(&c)
                .iter()
                .map(|v| v.as_string().unwrap())
                .collect();
            c == key
        })
        .unwrap_or_else(|| panic!("no component {key:?}"));
    let k = p.n_components();
    let draws = p.draws().to_vec();
    (0..p.n_sims()).map(|i| draws[i * k + j]).collect()
}

fn numbers(xs: &[f64]) -> JsValue {
    Float64Array::from(xs).into()
}

fn eight_years() -> (core::Tower, Predictive) {
    let tower = core::Tower::new(vec![core::Layer::xol("10x10", 10.0, 10.0).unwrap()]).unwrap();
    let js = ok(Tower::from_json(JsValue::from_str(&tower.to_json())));
    let years = ok(js.apply_annual(vec![5.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 40.0]));
    (tower, years)
}

fn native_panel() -> core::Panel {
    core::Panel::new(vec![
        core::Reinsurer::new("Re A", 0.3, 0.4)
            .unwrap()
            .correlation(0.5)
            .unwrap(),
        core::Reinsurer::new("Re B", 0.2, 0.2)
            .unwrap()
            .correlation(0.3)
            .unwrap()
            .collateral(1.0)
            .unwrap(),
    ])
    .unwrap()
    .line("Re A", "10x10", 0.6)
    .unwrap()
    .line("Re B", "10x10", 0.4)
    .unwrap()
}

fn panel() -> Panel {
    ok(Panel::from_json(JsValue::from_str(
        &native_panel().to_json(),
    )))
}

#[wasm_bindgen_test]
fn seeded_factor_defaults_match_the_core_and_the_other_front_ends() {
    let (tower, years) = eight_years();
    let native_years = tower
        .apply_annual(&[5.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 40.0])
        .unwrap();
    // Computed once from the Rust core (seed 7), as the Python and R tests.
    let cases = [
        (
            DefaultFactor::gaussian(),
            core::DefaultFactor::Gaussian,
            [0., 0., 0., 1., 1., 1., 1., 0.],
            [0.; 8],
        ),
        (
            ok(DefaultFactor::student_t(4.0.into())),
            core::DefaultFactor::student_t(4.0).unwrap(),
            [0., 0., 1., 0., 0., 1., 1., 1.],
            [0., 0., 0., 0., 0., 0., 1., 1.],
        ),
        (
            ok(DefaultFactor::clayton(2.0.into())),
            core::DefaultFactor::clayton(2.0).unwrap(),
            [0., 0., 0., 0., 0., 1., 1., 1.],
            [0., 0., 0., 0., 0., 0., 1., 1.],
        ),
    ];
    for (factor, native, a, b) in cases {
        let p = ok(panel().with_factor(&factor));
        assert!(p.factor().equals(&factor));
        let by = ok(p.by_reinsurer(&years, JsValue::from(7.0)));
        assert_eq!(column(&by, &["default", "Re A"]), a, "{}", factor.kind());
        assert_eq!(column(&by, &["default", "Re B"]), b, "{}", factor.kind());
        let want = native_panel()
            .factor(native)
            .unwrap()
            .apply(&native_years, 7)
            .unwrap();
        let after = ok(p.apply(&years, JsValue::from(7.0)));
        assert_eq!(after.draws().to_vec(), want.draw_matrix());
        // A one-period payout draws as apply does.
        let payout = ok(Payout::new(numbers(&[1.0])));
        let paid = ok(p.apply_payout(&years, &payout, JsValue::from(7.0)));
        assert_eq!(paid.draws().to_vec(), after.draws().to_vec());
    }
}

#[wasm_bindgen_test]
fn the_factor_inspectors_json_and_errors() {
    let g = DefaultFactor::gaussian();
    assert_eq!(
        (g.kind(), g.df(), g.theta()),
        ("gaussian".into(), None, None)
    );
    let t = ok(DefaultFactor::student_t(4.0.into()));
    assert_eq!(
        (t.kind(), t.df(), t.theta()),
        ("student_t".into(), Some(4.0), None)
    );
    let c = ok(DefaultFactor::clayton(0.5.into()));
    assert_eq!(
        (c.kind(), c.df(), c.theta()),
        ("clayton".into(), None, Some(0.5))
    );
    assert!(!t.equals(&c) && !t.equals(&ok(DefaultFactor::student_t(5.0.into()))));
    // A panel's factor is the Gaussian unless set; the Gaussian writes
    // nothing, a t factor is saved at version 3 as Rust writes it.
    assert!(panel().factor().equals(&g));
    assert_eq!(
        ok(panel().with_factor(&g)).to_json(),
        native_panel().to_json()
    );
    let with_t = ok(panel().with_factor(&t));
    let native_t = native_panel()
        .factor(core::DefaultFactor::student_t(4.0).unwrap())
        .unwrap();
    assert_eq!(with_t.to_json(), native_t.to_json());
    assert!(
        with_t
            .to_json()
            .contains("\"factor\":{\"df\":4.0,\"kind\":\"student_t\"}")
    );
    assert!(with_t.to_json().contains("\"format_version\":3"));
    let back = ok(Panel::from_json(JsValue::from_str(&native_t.to_json())));
    assert!(back.factor().equals(&t));
    // The boundaries are taken; below them and non-finite values are not.
    assert!(DefaultFactor::student_t(0.25.into()).is_ok());
    assert!(DefaultFactor::clayton(f64::MIN_POSITIVE.into()).is_ok());
    for bad in [0.24, 0.0, f64::NAN, f64::INFINITY] {
        let e = DefaultFactor::student_t(bad.into()).err().unwrap();
        assert!(message(e).contains("df"));
    }
    for bad in [0.0, -1.0, 1e-310, f64::NAN, f64::INFINITY] {
        let e = DefaultFactor::clayton(bad.into()).err().unwrap();
        assert!(message(e).contains("theta"));
    }
    for (bad, name) in [(JsValue::from_str("4"), "df"), (JsValue::NULL, "df")] {
        let e = DefaultFactor::student_t(bad).err().unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>());
        assert!(message(e).contains(&format!("{name} must be a number")));
    }
    let e = DefaultFactor::clayton(JsValue::TRUE).err().unwrap();
    assert!(e.is_instance_of::<js_sys::TypeError>());
}

#[wasm_bindgen_test]
fn the_rust_doc_example_and_a_setoff_applied_with_the_core_values() {
    // A reinstatement at 100% of a premium of 4: a loss of 5 owes 2.
    let layer = core::Layer::xol("10x10", 10.0, 10.0)
        .unwrap()
        .paid_reinstatements(4.0, vec![1.0])
        .unwrap();
    let native_tower = core::Tower::new(vec![layer]).unwrap();
    let tower = ok(Tower::from_json(JsValue::from_str(&native_tower.to_json())));
    let years = ok(tower.apply_annual(vec![15.0]));
    let certain = core::Panel::new(vec![core::Reinsurer::new("Re A", 1.0, 0.0).unwrap()])
        .unwrap()
        .line("Re A", "10x10", 1.0)
        .unwrap();
    let p = ok(Panel::from_json(JsValue::from_str(&certain.to_json())));
    assert!(p.setoff().is_none());
    let s = Setoff::per_layer().with_reinstatement_premiums();
    let with = p.with_setoff(&s);
    let after = ok(with.apply(&years, JsValue::from(7.0)));
    assert_eq!(column(&after, &["credit_loss", "10x10"]), [3.0]);
    let native = certain.setoff(core::Setoff::per_layer().reinstatement_premiums());
    let want = native
        .apply(&native_tower.apply_annual(&[15.0]).unwrap(), 7)
        .unwrap();
    assert_eq!(after.draws().to_vec(), want.draw_matrix());
    assert_eq!(with.to_json(), native.to_json());
    assert!(with.setoff().unwrap().equals(&s));
    // Read back, the panel keeps its set-off.
    let back = ok(Panel::from_json(JsValue::from_str(&native.to_json())));
    assert!(back.setoff().unwrap().equals(&s));
}

#[wasm_bindgen_test]
fn the_setoff_inspectors_and_checks() {
    let s = ok(ok(ok(Setoff::counterparty()
        .with_no_claims_bonuses()
        .with_reinstatement_premiums()
        .with_brokerage()
        .with_unpaid_premium("B".into(), 3.0.into()))
    .with_unpaid_premium("A".into(), 1.5.into()))
    .with_swing_paid("A".into(), 2.0.into()));
    assert_eq!(s.scope(), "counterparty");
    let counts: Vec<String> = s.counts().iter().map(|v| v.as_string().unwrap()).collect();
    assert_eq!(
        counts,
        ["reinstatement_premium", "brokerage", "no_claims_bonus"]
    );
    let unpaid: Vec<(String, f64)> = s
        .unpaid_premiums()
        .iter()
        .map(|o| {
            (
                common::get(&o, "layer").as_string().unwrap(),
                common::get(&o, "amount").as_f64().unwrap(),
            )
        })
        .collect();
    assert_eq!(unpaid, [("B".to_string(), 3.0), ("A".to_string(), 1.5)]);
    assert_eq!(s.swing_paid().length(), 1);
    let all = Setoff::per_layer()
        .with_reinstatement_premiums()
        .with_swing_premiums()
        .with_ceding_commissions()
        .with_brokerage()
        .with_profit_commissions()
        .with_no_claims_bonuses();
    assert_eq!(all.counts().length(), 6);
    assert_eq!(all.scope(), "per_layer");
    // The same as the core's builders.
    let native = core::Setoff::counterparty()
        .reinstatement_premiums()
        .brokerage()
        .no_claims_bonuses()
        .unpaid_premium("B", 3.0)
        .unwrap()
        .unpaid_premium("A", 1.5)
        .unwrap()
        .swing_paid("A", 2.0)
        .unwrap();
    let p = native_panel().setoff(native);
    assert_eq!(panel().with_setoff(&s).to_json(), p.to_json());
    // Rust's checks, and a TypeError for an amount that is not a number.
    let base = Setoff::per_layer();
    for amount in [-1.0, f64::NAN, f64::INFINITY] {
        let e = base
            .with_unpaid_premium("A".into(), amount.into())
            .err()
            .unwrap();
        assert!(message(e).contains("finite and non-negative"));
        let e = base
            .with_swing_paid("A".into(), amount.into())
            .err()
            .unwrap();
        assert!(message(e).contains("finite and non-negative"));
    }
    let e = base
        .with_unpaid_premium("".into(), 1.0.into())
        .err()
        .unwrap();
    assert!(message(e).contains("needs a layer name"));
    let twice = ok(base.with_swing_paid("A".into(), 1.0.into()));
    assert!(
        message(twice.with_swing_paid("A".into(), 1.0.into()).err().unwrap())
            .contains("already has")
    );
    for bad in [JsValue::from_str("1"), JsValue::NULL, JsValue::TRUE] {
        let e = base
            .with_unpaid_premium("A".into(), bad.clone())
            .err()
            .unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>());
        let e = base.with_swing_paid("A".into(), bad).err().unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>());
    }
    // A layer the tower lacks is refused on apply.
    let (_, years) = eight_years();
    let stray = panel().with_setoff(&ok(base.with_unpaid_premium("C".into(), 1.0.into())));
    assert!(message(stray.apply(&years, JsValue::UNDEFINED).err().unwrap()).contains("C"));
}

#[wasm_bindgen_test]
fn a_payout_applied_in_javascript_gives_the_core_values() {
    let (tower, years) = eight_years();
    let native_years = tower
        .apply_annual(&[5.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 40.0])
        .unwrap();
    let payout = ok(ok(Payout::new(numbers(&[0.25, 0.75]))).with_layer(
        "10x10".into(),
        serde_wasm_bindgen::to_value(&[0.1, 0.3, 0.4, 0.2]).unwrap(),
    ));
    assert_eq!(payout.periods(), 4);
    assert_eq!(payout.shares().to_vec(), [0.25, 0.75]);
    let layers = payout.layers();
    assert_eq!(layers.length(), 1);
    assert_eq!(
        common::get(&layers.get(0), "layer").as_string().unwrap(),
        "10x10"
    );
    assert_eq!(
        common::column(&layers.get(0), "shares"),
        [0.1, 0.3, 0.4, 0.2]
    );
    let native = core::Payout::new(vec![0.25, 0.75])
        .unwrap()
        .layer("10x10", vec![0.1, 0.3, 0.4, 0.2])
        .unwrap();
    let p = ok(panel().with_factor(&ok(DefaultFactor::clayton(2.0.into()))));
    let np = native_panel()
        .factor(core::DefaultFactor::clayton(2.0).unwrap())
        .unwrap();
    for seed in [0.0, 11.0] {
        let after = ok(p.apply_payout(&years, &payout, JsValue::from(seed)));
        let want = np
            .apply_payout(&native_years, &native, seed as u64)
            .unwrap();
        assert_eq!(after.draws().to_vec(), want.draw_matrix());
        let by = ok(p.by_reinsurer_payout(&years, &payout, JsValue::from(seed)));
        let want_by = np
            .by_reinsurer_payout(&native_years, &native, seed as u64)
            .unwrap();
        assert_eq!(by.draws().to_vec(), want_by.draw_matrix());
    }
    // The seed defaults to 0 and is checked as for apply.
    assert_eq!(
        ok(p.apply_payout(&years, &payout, JsValue::UNDEFINED))
            .draws()
            .to_vec(),
        ok(p.apply_payout(&years, &payout, JsValue::from(0.0)))
            .draws()
            .to_vec()
    );
    let e = p
        .apply_payout(&years, &payout, JsValue::from_str("1"))
        .err()
        .unwrap();
    assert!(e.is_instance_of::<js_sys::TypeError>());
    assert!(
        p.by_reinsurer_payout(&years, &payout, JsValue::from(1.5))
            .is_err()
    );
    // A payout on a layer the tower lacks is refused on apply.
    let stray = ok(ok(Payout::new(numbers(&[1.0]))).with_layer("other".into(), numbers(&[1.0])));
    assert!(p.apply_payout(&years, &stray, JsValue::UNDEFINED).is_err());
}

#[wasm_bindgen_test]
fn payout_patterns_are_checked() {
    for (bad, want) in [
        (numbers(&[]), "pattern"),
        (numbers(&[0.5, 0.4]), "sum"),
        (numbers(&[1.5, -0.5]), "negative"),
        (numbers(&[f64::NAN]), "finite"),
    ] {
        let e = Payout::new(bad).err().unwrap();
        let text = message(e);
        assert!(text.contains(want), "{text} does not mention {want}");
    }
    for bad in [
        Array::of2(&0.5.into(), &"0.5".into()).into(),
        JsValue::from_str("1"),
        JsValue::NULL,
    ] {
        let e = Payout::new(bad).err().unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>());
        assert!(message(e).contains("shares must be a Float64Array or an array of numbers"));
    }
    let one = ok(Payout::new(numbers(&[1.0])));
    assert!(
        message(one.with_layer("".into(), numbers(&[1.0])).err().unwrap()).contains("layer name")
    );
    let twice = ok(one.with_layer("A".into(), numbers(&[1.0])));
    assert!(
        message(twice.with_layer("A".into(), numbers(&[1.0])).err().unwrap())
            .contains("already has")
    );
    // Sums within 1e-9 of 1 are taken.
    assert!(Payout::new(numbers(&[0.3, 0.7 + 5e-10])).is_ok());
}

#[wasm_bindgen_test]
fn layer_names_must_be_strings_and_numbers_need_not_be_whole() {
    // The glue of a `&str` would stringify 1 and trap on some values: each
    // layer name is checked as a string primitive first.
    let payout = ok(Payout::new(numbers(&[1.0])));
    for (bad, kind) in [
        (JsValue::from(1.0), "number"),
        (JsValue::TRUE, "boolean"),
        (JsValue::NULL, "null"),
        (JsValue::UNDEFINED, "undefined"),
        (js_sys::Object::new().into(), "object"),
    ] {
        for e in [
            Setoff::per_layer()
                .with_unpaid_premium(bad.clone(), 1.0.into())
                .err()
                .unwrap(),
            Setoff::per_layer()
                .with_swing_paid(bad.clone(), 1.0.into())
                .err()
                .unwrap(),
            payout
                .with_layer(bad.clone(), numbers(&[1.0]))
                .err()
                .unwrap(),
        ] {
            assert!(e.is_instance_of::<js_sys::TypeError>());
            assert!(message(e).contains(&format!("layer must be a string, got {kind}")));
        }
    }
    // After a refused call, a normal name works.
    let s = ok(Setoff::per_layer().with_unpaid_premium("A".into(), 0.5.into()));
    assert_eq!(s.unpaid_premiums().length(), 1);
    assert_eq!(
        ok(payout.with_layer("A".into(), numbers(&[1.0])))
            .layers()
            .length(),
        1
    );
    // A continuous number's TypeError says a number, not a whole number.
    for e in [
        DefaultFactor::student_t("0.5".into()).err().unwrap(),
        DefaultFactor::clayton("0.5".into()).err().unwrap(),
        Setoff::per_layer()
            .with_unpaid_premium("A".into(), "0.5".into())
            .err()
            .unwrap(),
        Setoff::per_layer()
            .with_swing_paid("A".into(), "0.5".into())
            .err()
            .unwrap(),
    ] {
        assert!(e.is_instance_of::<js_sys::TypeError>());
        let text = message(e);
        assert!(text.contains("must be a number, got string"), "{text}");
        assert!(!text.contains("whole"), "{text}");
    }
    assert_eq!(ok(DefaultFactor::student_t(0.5.into())).df(), Some(0.5));
    assert_eq!(ok(DefaultFactor::clayton(0.5.into())).theta(), Some(0.5));
}
