//! The structural reinsurer panel in JavaScript (#1242): built from plain
//! objects, applied to one-year and term results with the core's values bit
//! for bit, a labelled result built in JavaScript, hand-worked values from
//! `docs/design/reinsurer-default-structural.md`, and the arguments that are
//! refused rather than converted.

mod common;

use common::{message, object, ok};
use js_sys::{Array, Float64Array};
use prospicio_aggregate as core;
use prospicio_wasm::{EventSet, Predictive, StructuralPanel, Tower};
use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

fn native_tower() -> core::Tower {
    core::Tower::new(vec![
        core::Layer::xol("first", 200.0, 100.0).unwrap(),
        core::Layer::xol("second", 700.0, 300.0).unwrap(),
    ])
    .unwrap()
}

fn tower() -> Tower {
    ok(Tower::from_json(JsValue::from_str(
        &native_tower().to_json(),
    )))
}

fn native_panel() -> core::StructuralPanel {
    core::StructuralPanel::new(vec![
        core::StructuralReinsurer::new("Re A", 0.05, 400.0, 0.4).unwrap(),
        core::StructuralReinsurer::new("Re B", 0.02, 300.0, 0.6)
            .unwrap()
            .collateral(50.0)
            .unwrap()
            .pro_rata_estate(true),
    ])
    .unwrap()
    .line("Re A", "first", 0.6)
    .unwrap()
    .line("Re B", "first", 0.4)
    .unwrap()
    .line("Re B", "second", 1.0)
    .unwrap()
}

fn reinsurer(name: &str, share: f64, capital: f64, recovery: f64) -> JsValue {
    object(&[
        ("name", name.into()),
        ("marketShare", share.into()),
        ("capital", capital.into()),
        ("recovery", recovery.into()),
    ])
}

fn panel() -> StructuralPanel {
    let a = reinsurer("Re A", 0.05, 400.0, 0.4);
    let b = object(&[
        ("name", "Re B".into()),
        ("marketShare", 0.02.into()),
        ("capital", 300.0.into()),
        ("recovery", 0.6.into()),
        ("collateral", 50.0.into()),
        ("proRataEstate", true.into()),
    ]);
    let p = ok(StructuralPanel::new(Array::of2(&a, &b).into()));
    let p = ok(p.with_line("Re A".into(), "first".into(), 0.6.into()));
    let p = ok(p.with_line("Re B".into(), "first".into(), 0.4.into()));
    ok(p.with_line("Re B".into(), "second".into(), 1.0.into()))
}

/// Deterministic years: losses that reach both layers, and an industry loss
/// that fails Re A (above 8000), Re B (above 15000), both or neither.
fn years(n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let years = (0..n)
        .map(|i| vec![(i * 97 % 1100) as f64, (i * 31 % 400) as f64])
        .collect();
    let industry = (0..n).map(|i| (i * 1301 % 20000) as f64).collect();
    (years, industry)
}

/// One component's draws, read through the JavaScript API: its index in
/// `components`, then every row of `draws`.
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

fn js_years(years: &[Vec<f64>]) -> JsValue {
    serde_wasm_bindgen::to_value(years).unwrap()
}

#[wasm_bindgen_test]
fn a_panel_applied_in_javascript_gives_the_core_values() {
    let (ys, industry) = years(400);
    let events = ok(EventSet::from_years(js_years(&ys), JsValue::UNDEFINED));
    let ceded = ok(tower().apply(&events));
    let want_ceded = native_tower()
        .apply(&core::EventSet::from_years(ys, 0).unwrap())
        .unwrap();
    let p = panel();
    // As a plain array and as a Float64Array.
    for loss in [
        serde_wasm_bindgen::to_value(&industry).unwrap(),
        Float64Array::from(industry.as_slice()).into(),
    ] {
        let after = ok(p.apply(&ceded, loss.clone()));
        let want = native_panel().apply(&want_ceded, &industry).unwrap();
        assert_eq!(after.draws().to_vec(), want.draw_matrix());
        assert_eq!(after.n_components(), want.n_components());
        let by = ok(p.by_reinsurer(&ceded, loss));
        let want_by = native_panel().by_reinsurer(&want_ceded, &industry).unwrap();
        assert_eq!(by.draws().to_vec(), want_by.draw_matrix());
    }
    // Both reinsurers default in some years and not in others, so the
    // check is not of zeros.
    let by = ok(p.by_reinsurer(&ceded, Float64Array::from(industry.as_slice()).into()));
    for name in ["Re A", "Re B"] {
        let defaults = column(&by, &["default", name]);
        assert!(defaults.contains(&1.0) && defaults.contains(&0.0), "{name}");
    }
}

#[wasm_bindgen_test]
fn the_rust_doc_example_and_its_getters() {
    let one = core::Tower::new(vec![core::Layer::xol("10 xs 10", 10.0, 10.0).unwrap()]).unwrap();
    let tower = ok(Tower::from_json(JsValue::from_str(&one.to_json())));
    let p = ok(StructuralPanel::new(
        Array::of1(&reinsurer("Re A", 0.1, 50.0, 0.25)).into(),
    ));
    let p = ok(p.with_line("Re A".into(), "10 xs 10".into(), 1.0.into()));
    let years = ok(tower.apply_annual(vec![5.0, 25.0, 25.0]));
    let after = ok(p.apply(
        &years,
        serde_wasm_bindgen::to_value(&[100.0, 100.0, 800.0]).unwrap(),
    ));
    assert_eq!(
        column(&after, &["credit_loss", "10 xs 10"]),
        [0.0, 0.0, 7.5]
    );
    // The reinsurers as objects, the defaults filled in.
    let rs = p.reinsurers();
    assert_eq!(rs.length(), 1);
    let r = rs.get(0);
    assert_eq!(common::get(&r, "name").as_string().unwrap(), "Re A");
    assert_eq!(common::get(&r, "marketShare").as_f64(), Some(0.1));
    assert_eq!(common::get(&r, "capital").as_f64(), Some(50.0));
    assert_eq!(common::get(&r, "recovery").as_f64(), Some(0.25));
    assert_eq!(common::get(&r, "collateral").as_f64(), Some(0.0));
    assert_eq!(common::get(&r, "proRataEstate").as_bool(), Some(false));
}

#[wasm_bindgen_test]
fn a_labelled_result_gets_an_empty_label() {
    // Built in JavaScript: the events labelled with `withLabels`, a tower
    // read from its document, then the panel; the result equals the one
    // built in Rust, components and draws alike.
    let one = core::Tower::new(vec![core::Layer::xol("10x10", 10.0, 10.0).unwrap()]).unwrap();
    let years = serde_wasm_bindgen::to_value(&[vec![15.0, 12.0], vec![25.0]]).unwrap();
    let events = ok(EventSet::from_years(years, JsValue::UNDEFINED));
    let labels = object(&[(
        "peril",
        Array::of3(&"wind".into(), &"flood".into(), &"wind".into()).into(),
    )]);
    let events = ok(events.with_labels(labels));
    let tower = ok(Tower::from_json(JsValue::from_str(&one.to_json())));
    let labelled = ok(tower.apply(&events));
    let native_events = core::EventSet::from_years(vec![vec![15.0, 12.0], vec![25.0]], 0)
        .unwrap()
        .with_labels(vec![(
            "peril".to_string(),
            vec!["wind".into(), "flood".into(), "wind".into()],
        )])
        .unwrap();
    let native = one.apply(&native_events).unwrap();
    assert_eq!(labelled.draws().to_vec(), native.draw_matrix());
    let p = ok(StructuralPanel::new(
        Array::of1(&reinsurer("Re A", 0.1, 50.0, 0.0)).into(),
    ));
    let p = ok(p.with_line("Re A".into(), "10x10".into(), 1.0.into()));
    let after = ok(p.apply(
        &labelled,
        serde_wasm_bindgen::to_value(&[600.0, 0.0]).unwrap(),
    ));
    let dims: Vec<String> = after
        .dims()
        .iter()
        .map(|v| v.as_string().unwrap())
        .collect();
    assert_eq!(dims, ["kind", "layer", "peril"]);
    let keys: Vec<Vec<String>> = after
        .components()
        .iter()
        .map(|c| {
            Array::from(&c)
                .iter()
                .map(|v| v.as_string().unwrap())
                .collect()
        })
        .collect();
    let want_native = core::StructuralPanel::new(vec![
        core::StructuralReinsurer::new("Re A", 0.1, 50.0, 0.0).unwrap(),
    ])
    .unwrap()
    .line("Re A", "10x10", 1.0)
    .unwrap()
    .apply(&native, &[600.0, 0.0])
    .unwrap();
    let want = Predictive::from(want_native.clone());
    let want_keys: Vec<Vec<String>> = want
        .components()
        .iter()
        .map(|c| {
            Array::from(&c)
                .iter()
                .map(|v| v.as_string().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(keys, want_keys);
    assert_eq!(after.draws().to_vec(), want_native.draw_matrix());
    // Year 1 cedes 5 (wind) and 2 (flood), summed across the labels.
    assert_eq!(column(&after, &["credit_loss", "10x10", ""]), [7.0, 0.0]);
    assert_eq!(column(&labelled, &["ceded", "10x10", "flood"]), [2.0, 0.0]);
    assert_eq!(column(&labelled, &["ceded", "10x10", "wind"]), [5.0, 10.0]);
}

#[wasm_bindgen_test]
fn labels_are_checked() {
    let years = serde_wasm_bindgen::to_value(&[vec![15.0, 12.0], vec![25.0]]).unwrap();
    let events = ok(EventSet::from_years(years, JsValue::UNDEFINED));
    for bad in [
        JsValue::NULL,
        JsValue::from_str("peril"),
        Array::new().into(),
    ] {
        let e = events.with_labels(bad).err().unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>());
        assert!(message(e).contains("labels must be an object"));
    }
    let e = events
        .with_labels(object(&[("peril", JsValue::from_str("wind"))]))
        .err()
        .unwrap();
    assert!(e.is_instance_of::<js_sys::TypeError>());
    let e = events
        .with_labels(object(&[(
            "peril",
            Array::of3(&"wind".into(), &1.0.into(), &"wind".into()).into(),
        )]))
        .err()
        .unwrap();
    assert!(e.is_instance_of::<js_sys::TypeError>());
    assert!(message(e).contains("labels.peril[1] must be a string, got number"));
    // The core's checks: one label per loss, a dimension named other than
    // "kind" and "layer", at least one dimension.
    let short = object(&[("peril", Array::of1(&"wind".into()).into())]);
    assert!(message(events.with_labels(short).err().unwrap()).contains("for 3 losses"));
    let kind = object(&[(
        "kind",
        Array::of3(&"a".into(), &"b".into(), &"c".into()).into(),
    )]);
    assert!(message(events.with_labels(kind).err().unwrap()).contains("\"kind\""));
    assert!(message(events.with_labels(object(&[])).err().unwrap()).contains("at least one"));
}

#[wasm_bindgen_test]
fn a_term_applied_in_javascript_gives_the_core_values() {
    let (n_paths, n_years) = (150, 3);
    let (ys, _) = years(n_paths * n_years);
    // Path-major industry losses, one per path-year.
    let industry: Vec<f64> = (0..n_paths * n_years)
        .map(|k| (k * 7919 % 20000) as f64)
        .collect();
    let events = ok(EventSet::from_years(js_years(&ys), JsValue::UNDEFINED));
    let term = ok(tower().apply_term(&events, JsValue::from(n_years as f64)));
    let want_term = native_tower()
        .apply_term(
            &core::EventSet::from_years(ys, 0)
                .unwrap()
                .term_years(n_years)
                .unwrap(),
        )
        .unwrap();
    let p = panel();
    let loss = || Float64Array::from(industry.as_slice()).into();
    let after = ok(p.apply_term(&term, JsValue::from(n_years as f64), loss()));
    let want = native_panel()
        .apply_term(&want_term, n_years, &industry)
        .unwrap();
    assert_eq!(after.draws().to_vec(), want.draw_matrix());
    let by = ok(p.by_reinsurer_term(&term, JsValue::from(n_years as f64), loss()));
    let want_by = native_panel()
        .by_reinsurer_term(&want_term, n_years, &industry)
        .unwrap();
    assert_eq!(by.draws().to_vec(), want_by.draw_matrix());
    let dims: Vec<String> = by.dims().iter().map(|v| v.as_string().unwrap()).collect();
    assert_eq!(dims, ["kind", "reinsurer", "year"]);
    assert!(want_by.draw_matrix().iter().any(|&x| x > 0.0));
    // nYears is checked as for Panel.applyTerm.
    let e = p
        .apply_term(&term, JsValue::from(0.0), loss())
        .err()
        .unwrap();
    assert!(message(e).contains("nYears must be at least 1"));
    let e = p
        .apply_term(&term, JsValue::from("3"), loss())
        .err()
        .unwrap();
    assert!(e.is_instance_of::<js_sys::TypeError>());
    // A one-year result is no term, and a term no one-year result.
    let e = p.apply(&term, loss()).err().unwrap();
    assert!(message(e).contains("apply_term"));
}

#[wasm_bindgen_test]
fn the_constructor_refuses_bad_reinsurers() {
    let refused = |rs: JsValue, want: &str| {
        let e = StructuralPanel::new(rs).err().unwrap();
        let text = message(e);
        assert!(text.contains(want), "{text} does not mention {want}");
    };
    refused(Array::new().into(), "at least one reinsurer");
    refused(JsValue::from_str("Re A"), "must be an array");
    refused(JsValue::NULL, "must be an array");
    let a = reinsurer("Re A", 0.1, 50.0, 0.2);
    refused(Array::of2(&a, &a).into(), "names must be unique");
    refused(
        Array::of1(&reinsurer("Re A", 1.5, 50.0, 0.2)).into(),
        "market_share",
    );
    refused(
        Array::of1(&reinsurer("Re A", 0.1, -1.0, 0.2)).into(),
        "capital",
    );
    refused(
        Array::of1(&reinsurer("Re A", 0.1, 50.0, 1.1)).into(),
        "recovery",
    );
    refused(
        Array::of1(&reinsurer("", 0.1, 50.0, 0.2)).into(),
        "needs a name",
    );
    let negative_collateral = object(&[
        ("name", "Re A".into()),
        ("marketShare", 0.1.into()),
        ("capital", 50.0.into()),
        ("recovery", 0.2.into()),
        ("collateral", (-1.0).into()),
    ]);
    refused(Array::of1(&negative_collateral).into(), "collateral");
    // A field given as text, a flag given as a number, an unknown or a
    // missing field are refused, not converted or defaulted.
    let as_text = object(&[
        ("name", "Re A".into()),
        ("marketShare", "0.1".into()),
        ("capital", 50.0.into()),
        ("recovery", 0.2.into()),
    ]);
    refused(Array::of1(&as_text).into(), "StructuralPanel reinsurer 0");
    let flag_number = object(&[
        ("name", "Re A".into()),
        ("marketShare", 0.1.into()),
        ("capital", 50.0.into()),
        ("recovery", 0.2.into()),
        ("proRataEstate", 1.0.into()),
    ]);
    refused(
        Array::of1(&flag_number).into(),
        "StructuralPanel reinsurer 0",
    );
    let typo = object(&[
        ("name", "Re A".into()),
        ("market_share", 0.1.into()),
        ("capital", 50.0.into()),
        ("recovery", 0.2.into()),
    ]);
    refused(Array::of1(&typo).into(), "unknown field \"market_share\"");
    let missing = object(&[
        ("name", "Re A".into()),
        ("marketShare", 0.1.into()),
        ("recovery", 0.2.into()),
    ]);
    refused(Array::of1(&missing).into(), "capital");
}

#[wasm_bindgen_test]
fn lines_and_industry_losses_are_checked() {
    let p = ok(StructuralPanel::new(
        Array::of1(&reinsurer("Re A", 0.1, 50.0, 0.2)).into(),
    ));
    assert!(
        message(
            p.with_line("Re Z".into(), "first".into(), 1.0.into())
                .err()
                .unwrap()
        )
        .contains("no reinsurer")
    );
    assert!(
        message(
            p.with_line("Re A".into(), "".into(), 1.0.into())
                .err()
                .unwrap()
        )
        .contains("layer name")
    );
    assert!(
        message(
            p.with_line("Re A".into(), "first".into(), 1.5.into())
                .err()
                .unwrap()
        )
        .contains("line")
    );
    let e = p
        .with_line("Re A".into(), "first".into(), "1".into())
        .err()
        .unwrap();
    assert!(e.is_instance_of::<js_sys::TypeError>());
    assert!(message(e).contains("line must be a number above 0 and at most 1, got string"));
    for bad in [0.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        let e = p
            .with_line("Re A".into(), "first".into(), bad.into())
            .err()
            .unwrap();
        assert!(e.is_instance_of::<js_sys::RangeError>(), "{bad}");
        assert!(message(e).contains("line must be above 0 and at most 1"));
    }
    // Names must be strings: the glue would have encoded 1 as "1".
    for (bad, kind) in [
        (JsValue::from(1.0), "number"),
        (JsValue::NULL, "null"),
        (JsValue::UNDEFINED, "undefined"),
        (JsValue::TRUE, "boolean"),
    ] {
        let e = p
            .with_line(bad.clone(), "first".into(), 1.0.into())
            .err()
            .unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>());
        assert!(message(e).contains(&format!("reinsurer must be a string, got {kind}")));
        let e = p.with_line("Re A".into(), bad, 1.0.into()).err().unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>());
        assert!(message(e).contains(&format!("layer must be a string, got {kind}")));
    }
    assert!(
        p.with_line("Re A".into(), "first".into(), 0.5.into())
            .is_ok()
    );
    let p = ok(p.with_line("Re A".into(), "first".into(), 1.0.into()));
    let e = p
        .with_line("Re A".into(), "first".into(), 1.0.into())
        .err()
        .unwrap();
    assert!(message(e).contains("already has a line"));
    let p = ok(p.with_line("Re A".into(), "second".into(), 1.0.into()));

    let ceded = ok(tower().apply_annual(vec![150.0, 900.0]));
    let wrong_length = p
        .apply(&ceded, serde_wasm_bindgen::to_value(&[1.0]).unwrap())
        .err()
        .unwrap();
    assert!(message(wrong_length).contains("2 simulated years"));
    let negative = p
        .by_reinsurer(&ceded, serde_wasm_bindgen::to_value(&[1.0, -1.0]).unwrap())
        .err()
        .unwrap();
    assert!(message(negative).contains("finite and non-negative"));
    let nan = p
        .apply(&ceded, Float64Array::from(&[f64::NAN, 1.0][..]).into())
        .err()
        .unwrap();
    assert!(message(nan).contains("finite and non-negative"));
    // What Number(x) would convert is a TypeError naming what it got.
    let with_text = Array::of2(&1.0.into(), &"2".into());
    for (bad, kind) in [
        (JsValue::from(with_text), "got string at index 1"),
        (
            Array::of2(&1.0.into(), &JsValue::NULL).into(),
            "got null at index 1",
        ),
        (JsValue::from_str("1,2"), "got string"),
        (JsValue::NULL, "got null"),
        (JsValue::from(2.0), "got number"),
    ] {
        let e = p.apply(&ceded, bad).err().unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>(), "{kind}");
        let text = message(e);
        assert!(text.contains("industryLoss must be a Float64Array or an array of numbers"));
        assert!(text.ends_with(kind), "{text}");
    }
}
