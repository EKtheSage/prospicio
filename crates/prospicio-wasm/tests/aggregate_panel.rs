//! A reinsurer panel in JavaScript: read from its own document or from a
//! tower's, and applied to a tower's simulated years with the core's draws
//! bit for bit (`docs/design/reinsurer-default.md`, `[reinsurer-default-json]`).

mod common;

use common::{message, object, ok};
use prospicio_aggregate as core;
use prospicio_prob::{Dist as CoreDist, Lognormal};
use prospicio_wasm::{Count, Dist, EventSet, Panel, Tower, simulate_events};
use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

fn native_tower() -> core::Tower {
    core::Tower::new(vec![
        core::Layer::xol("first", 200.0, 100.0).unwrap(),
        core::Layer::xol("second", 700.0, 300.0).unwrap(),
    ])
    .unwrap()
}

fn native_panel() -> core::Panel {
    core::Panel::new(vec![
        core::Reinsurer::new("Re A", 0.3, 0.4)
            .unwrap()
            .correlation(0.5)
            .unwrap(),
        core::Reinsurer::new("Re B", 0.1, 0.2)
            .unwrap()
            .collateral(50.0)
            .unwrap(),
    ])
    .unwrap()
    .line("Re A", "first", 0.6)
    .unwrap()
    .line("Re B", "first", 0.4)
    .unwrap()
    .line("Re B", "second", 1.0)
    .unwrap()
}

#[wasm_bindgen_test]
fn a_panel_from_json_round_trips_and_names_its_reinsurers() {
    let native = native_panel();
    let panel = ok(Panel::from_json(JsValue::from_str(&native.to_json())));
    assert_eq!(panel.to_json(), native.to_json());
    let names: Vec<String> = panel
        .reinsurers()
        .iter()
        .map(|v| v.as_string().unwrap())
        .collect();
    assert_eq!(names, ["Re A", "Re B"]);
    // As an object too.
    let parsed = js_sys::JSON::parse(&native.to_json()).unwrap();
    assert_eq!(ok(Panel::from_json(parsed)).to_json(), native.to_json());
    // A tower's document is no panel's, and the builders' checks hold.
    assert!(Panel::from_json(JsValue::from_str(&native_tower().to_json())).is_err());
    let bad = native
        .to_json()
        .replace("\"probability\":0.3", "\"probability\":2.0");
    let e = Panel::from_json(JsValue::from_str(&bad)).err().unwrap();
    assert!(message(e).contains("probability"));
}

#[wasm_bindgen_test]
fn a_tower_carries_its_panel_through_its_document() {
    let text = native_tower().to_json_with_panel(&native_panel());
    let tower = ok(Tower::from_json(JsValue::from_str(&text)));
    assert_eq!(tower.to_json(), text);
    assert_eq!(tower.panel().unwrap().to_json(), native_panel().to_json());
    // Without a panel, the document is the plain tower's.
    let plain = tower.without_panel();
    assert!(plain.panel().is_none());
    assert_eq!(plain.to_json(), native_tower().to_json());
    let plain = ok(Tower::from_json(JsValue::from_str(
        &native_tower().to_json(),
    )));
    assert!(plain.panel().is_none());
    let back = plain.with_panel(&tower.panel().unwrap());
    assert_eq!(back.to_json(), text);
    let not_object = text.replacen("\"panel\":{", "\"panel\":[{", 1);
    assert!(Tower::from_json(JsValue::from_str(&not_object)).is_err());
}

#[wasm_bindgen_test]
fn a_panel_applied_in_javascript_draws_what_the_core_draws() {
    let n = ok(Count::poisson(3.0));
    let native_sev = CoreDist::from(Lognormal::from_mean_cv(150.0, 2.0).unwrap());
    let sev = ok(Dist::from_json(JsValue::from_str(
        &native_sev.to_json().unwrap(),
    )));
    let events = ok(simulate_events(
        &n,
        &sev,
        object(&[("nSims", 1000.into()), ("seed", 5.into())]),
    ));
    let text = native_tower().to_json_with_panel(&native_panel());
    let tower = ok(Tower::from_json(JsValue::from_str(&text)));
    let ceded = ok(tower.apply(&events));
    let panel = tower.panel().unwrap();
    let after = ok(panel.apply(&ceded, Some(9.0)));

    let count = prospicio_prob::Poisson::new(3.0).unwrap();
    let want_events = core::simulate_events(&count, &native_sev, 1000, 5).unwrap();
    let want_ceded = native_tower().apply(&want_events).unwrap();
    let want = native_panel().apply(&want_ceded, 9).unwrap();
    assert_eq!(after.draws().to_vec(), want.draw_matrix());
    assert_eq!(after.n_components(), want.n_components());
    // Some year defaults, so the check is not of zeros.
    assert!(want.draw_matrix().iter().any(|&x| x > 0.0));
    let by = ok(panel.by_reinsurer(&ceded, Some(9.0)));
    let want_by = native_panel().by_reinsurer(&want_ceded, 9).unwrap();
    assert_eq!(by.draws().to_vec(), want_by.draw_matrix());
    // The seed defaults to 0, and must be a whole number.
    let zero = native_panel().apply(&want_ceded, 0).unwrap();
    assert_eq!(
        ok(panel.apply(&ceded, None)).draws().to_vec(),
        zero.draw_matrix()
    );
    assert!(panel.apply(&ceded, Some(1.5)).is_err());
    assert!(panel.apply(&ceded, Some(-1.0)).is_err());
    // A panel whose lines name no layer of the tower is refused on apply.
    let stray = core::Panel::new(vec![core::Reinsurer::new("Re C", 0.1, 0.4).unwrap()])
        .unwrap()
        .line("Re C", "third", 1.0)
        .unwrap();
    let stray = ok(Panel::from_json(JsValue::from_str(&stray.to_json())));
    assert!(stray.apply(&ceded, None).is_err());
}

/// The tower's document as a JavaScript object with its `"panel"` set to
/// `value`, or removed when `value` is `undefined`.
fn tower_document_with_panel(value: JsValue) -> JsValue {
    let text = native_tower().to_json_with_panel(&native_panel());
    let doc = js_sys::JSON::parse(&text).unwrap();
    let key = JsValue::from_str("panel");
    if value.is_undefined() {
        js_sys::Reflect::delete_property(doc.unchecked_ref::<js_sys::Object>(), &key).unwrap();
    } else {
        js_sys::Reflect::set(&doc, &key, &value).unwrap();
    }
    doc
}

/// The same document as text, as `JSON.stringify` writes it.
fn text_of(doc: &JsValue) -> JsValue {
    js_sys::JSON::stringify(doc).unwrap().into()
}

#[wasm_bindgen_test]
fn a_tower_document_reads_a_null_panel_as_none_and_refuses_other_values() {
    // Missing and null both read as no panel, given as an object or as
    // text; `JSON.stringify` drops a key whose value is undefined.
    for value in [JsValue::UNDEFINED, JsValue::NULL] {
        let doc = tower_document_with_panel(value);
        for given in [doc.clone(), text_of(&doc)] {
            let tower = ok(Tower::from_json(given));
            assert!(tower.panel().is_none());
            // Written back without a panel, at the plain tower's version.
            assert_eq!(tower.to_json(), native_tower().to_json());
        }
    }
    let text = native_tower().to_json_with_panel(&native_panel());
    let null = text_of(&tower_document_with_panel(JsValue::NULL))
        .as_string()
        .unwrap();
    assert!(null.contains("\"panel\":null"));
    assert_eq!(
        core::Tower::from_json_with_panel(&null).unwrap(),
        (native_tower(), None)
    );
    // Neither an object nor null: a number, a list, text, a boolean, and
    // the panel's object inside a list.
    let not_objects: [JsValue; 5] = [
        42.into(),
        js_sys::Array::new().into(),
        "abc".into(),
        true.into(),
        js_sys::Array::of1(&js_sys::JSON::parse(&native_panel().to_json()).unwrap()).into(),
    ];
    for value in not_objects {
        let doc = tower_document_with_panel(value);
        for given in [doc.clone(), text_of(&doc)] {
            let e = Tower::from_json(given).err().unwrap();
            assert!(
                message(e).contains("the panel must be a JSON object, or null for none"),
                "not refused as a non-object"
            );
        }
    }
    // A panel object with malformed fields is refused as the builders
    // refuse it.
    let malformed = [
        text.replacen("\"probability\":0.3", "\"probability\":\"x\"", 1),
        text.replacen("\"probability\":0.3", "\"probability\":1.5", 1),
        text.replacen("\"lines\":[", "\"lines\":3,\"x\":[", 1),
        text.replacen("\"reinsurer\":\"Re A\"", "\"reinsurer\":\"Re C\"", 1),
        text.replacen("\"name\":\"Re B\"", "\"name\":\"Re A\"", 1),
    ];
    for bad in malformed {
        assert_ne!(bad, text);
        assert!(Tower::from_json(JsValue::from_str(&bad)).is_err(), "{bad}");
    }
    // A newer tower version is refused, with a panel or without one.
    let newer = text.replacen("\"format_version\":11", "\"format_version\":12", 1);
    assert_ne!(newer, text);
    let e = Tower::from_json(JsValue::from_str(&newer)).err().unwrap();
    assert!(message(e).contains("format_version 12"));
    let plain = native_tower().to_json();
    let plain_newer = plain.replacen("\"format_version\":1", "\"format_version\":12", 1);
    assert_ne!(plain_newer, plain);
    assert!(Tower::from_json(JsValue::from_str(&plain_newer)).is_err());
    // The nested panel is versioned by the tower: the keys of a panel
    // document inside it are ignored, even a newer version.
    let nested = text.replacen(
        "\"panel\":{",
        "\"panel\":{\"format\":\"risk_rs.panel\",\"format_version\":2,",
        1,
    );
    assert_ne!(nested, text);
    let tower = ok(Tower::from_json(JsValue::from_str(&nested)));
    assert_eq!(tower.panel().unwrap().to_json(), native_panel().to_json());
    // A panel document of its own is refused at a newer version.
    let own = native_panel()
        .to_json()
        .replacen("\"format_version\":1", "\"format_version\":2", 1);
    let e = Panel::from_json(JsValue::from_str(&own)).err().unwrap();
    assert!(message(e).contains("format_version 2"));
}

/// `Number.MAX_SAFE_INTEGER`.
const MAX_SAFE: f64 = 9_007_199_254_740_991.0;

#[wasm_bindgen_test]
fn a_seed_is_a_safe_integer_from_zero() {
    let years: Vec<Vec<f64>> = vec![
        vec![150.0],
        vec![900.0],
        vec![40.0, 260.0],
        vec![],
        vec![520.0, 1200.0],
    ];
    let js_years = js_sys::JSON::parse(&format!("{years:?}")).unwrap();
    let events = ok(EventSet::from_years(js_years.clone(), None));
    let tower = ok(Tower::from_json(JsValue::from_str(
        &native_tower().to_json(),
    )));
    let ceded = ok(tower.apply(&events));
    let panel = ok(Panel::from_json(JsValue::from_str(
        &native_panel().to_json(),
    )));
    let want_ceded = native_tower()
        .apply(&core::EventSet::from_years(years, 0).unwrap())
        .unwrap();
    // The largest safe integer draws what the core draws with it.
    let want = native_panel()
        .apply(&want_ceded, 9_007_199_254_740_991)
        .unwrap();
    assert_eq!(
        ok(panel.apply(&ceded, Some(MAX_SAFE))).draws().to_vec(),
        want.draw_matrix()
    );
    let want_by = native_panel()
        .by_reinsurer(&want_ceded, 9_007_199_254_740_991)
        .unwrap();
    assert_eq!(
        ok(panel.by_reinsurer(&ceded, Some(MAX_SAFE)))
            .draws()
            .to_vec(),
        want_by.draw_matrix()
    );
    // Zero, minus zero and an omitted seed are the same seed.
    let zero = native_panel().apply(&want_ceded, 0).unwrap();
    for seed in [None, Some(0.0), Some(-0.0)] {
        assert_eq!(
            ok(panel.apply(&ceded, seed)).draws().to_vec(),
            zero.draw_matrix()
        );
    }
    // Past the safe integers (2^53 among them), fractions, negatives, NaN
    // and the infinities.
    let refused = [
        MAX_SAFE + 1.0,
        1e300,
        1.5,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for seed in refused {
        let e = panel.apply(&ceded, Some(seed)).err().unwrap();
        assert!(
            message(e).contains("seed must be a whole number from 0 to Number.MAX_SAFE_INTEGER"),
            "{seed}"
        );
        assert!(panel.by_reinsurer(&ceded, Some(seed)).is_err(), "{seed}");
        assert!(
            EventSet::from_years(js_years.clone(), Some(seed)).is_err(),
            "{seed}"
        );
    }
    assert!(EventSet::from_years(js_years, Some(MAX_SAFE)).is_ok());
}

#[wasm_bindgen_test]
fn a_term_applied_in_javascript_draws_what_the_core_draws() {
    let (n_paths, n_years) = (600, 3);
    let n = ok(Count::poisson(3.0));
    let native_sev = CoreDist::from(Lognormal::from_mean_cv(150.0, 2.0).unwrap());
    let sev = ok(Dist::from_json(JsValue::from_str(
        &native_sev.to_json().unwrap(),
    )));
    let events = ok(simulate_events(
        &n,
        &sev,
        object(&[
            ("nSims", ((n_paths * n_years) as u32).into()),
            ("seed", 5.into()),
        ]),
    ));
    let tower = ok(Tower::from_json(JsValue::from_str(
        &native_tower().to_json_with_panel(&native_panel()),
    )));
    let term = ok(tower.apply_term(&events, n_years as f64));

    let count = prospicio_prob::Poisson::new(3.0).unwrap();
    let want_events = core::simulate_events(&count, &native_sev, n_paths * n_years, 5).unwrap();
    let want_term = native_tower()
        .apply_term(&want_events.term_years(n_years).unwrap())
        .unwrap();
    assert_eq!(term.draws().to_vec(), want_term.draw_matrix());
    let dims: Vec<String> = term.dims().iter().map(|v| v.as_string().unwrap()).collect();
    assert_eq!(dims, ["kind", "layer", "year"]);
    assert_eq!(term.n_sims(), n_paths);

    // The panel over the term, and by reinsurer, with the core's draws.
    let panel = tower.panel().unwrap();
    let after = ok(panel.apply_term(&term, n_years as f64, Some(11.0)));
    let want = native_panel().apply_term(&want_term, n_years, 11).unwrap();
    assert_eq!(after.draws().to_vec(), want.draw_matrix());
    assert_eq!(after.n_components(), want.n_components());
    // Some path-year defaults, so the check is not of zeros.
    assert!(want.draw_matrix().iter().any(|&x| x > 0.0));
    let by = ok(panel.by_reinsurer_term(&term, n_years as f64, Some(11.0)));
    let want_by = native_panel()
        .by_reinsurer_term(&want_term, n_years, 11)
        .unwrap();
    assert_eq!(by.draws().to_vec(), want_by.draw_matrix());
    let dims: Vec<String> = by.dims().iter().map(|v| v.as_string().unwrap()).collect();
    assert_eq!(dims, ["kind", "reinsurer", "year"]);
    // The seed defaults to 0, and the largest safe integer is a seed.
    assert_eq!(
        ok(panel.apply_term(&term, n_years as f64, None))
            .draws()
            .to_vec(),
        native_panel()
            .apply_term(&want_term, n_years, 0)
            .unwrap()
            .draw_matrix()
    );
    assert_eq!(
        ok(panel.by_reinsurer_term(&term, n_years as f64, Some(MAX_SAFE)))
            .draws()
            .to_vec(),
        native_panel()
            .by_reinsurer_term(&want_term, n_years, 9_007_199_254_740_991)
            .unwrap()
            .draw_matrix()
    );

    // A driver, path-major (year t of path j at j * nYears + t), and
    // uneven, so that the path-years would rank differently in another
    // order.
    let driver: Vec<f64> = (0..n_paths * n_years)
        .map(|i| ((i * 7919) % 1013) as f64 / 3.0 + 1e-12 * i as f64)
        .collect();
    let driven = ok(panel.with_driver(driver.clone()));
    let native_driven = native_panel().driver(driver.clone()).unwrap();
    assert_eq!(driven.to_json(), native_driven.to_json());
    // The panel it came from keeps no driver.
    assert_eq!(panel.to_json(), native_panel().to_json());
    let after = ok(driven.apply_term(&term, n_years as f64, Some(11.0)));
    let want = native_driven.apply_term(&want_term, n_years, 11).unwrap();
    assert_eq!(after.draws().to_vec(), want.draw_matrix());
    assert_ne!(
        want.draw_matrix(),
        native_panel()
            .apply_term(&want_term, n_years, 11)
            .unwrap()
            .draw_matrix()
    );
    let by = ok(driven.by_reinsurer_term(&term, n_years as f64, Some(11.0)));
    let want_by = native_driven
        .by_reinsurer_term(&want_term, n_years, 11)
        .unwrap();
    assert_eq!(by.draws().to_vec(), want_by.draw_matrix());
    // The driver travels in the tower's document too.
    let back = ok(Tower::from_json(JsValue::from_str(
        &tower.with_panel(&driven).to_json(),
    )));
    assert_eq!(back.panel().unwrap().to_json(), native_driven.to_json());

    // A driver needs one value per path-year: one per path is too short
    // for the term, and the term's own is too long for a single year of
    // the paths.
    let one_year = ok(panel.with_driver(driver[..n_paths].to_vec()));
    let e = one_year
        .apply_term(&term, n_years as f64, None)
        .err()
        .unwrap();
    assert!(message(e).contains("driver"));
    assert!(
        one_year
            .by_reinsurer_term(&term, n_years as f64, None)
            .is_err()
    );
    let first_years = ok(EventSet::from_years(
        js_sys::JSON::parse(&format!(
            "{:?}",
            (0..n_paths)
                .map(|i| want_events.events(i).to_vec())
                .collect::<Vec<_>>()
        ))
        .unwrap(),
        None,
    ));
    let one = ok(tower.apply(&first_years));
    assert_eq!(one.n_sims(), n_paths);
    assert!(driven.apply(&one, None).is_err());
    assert!(one_year.apply(&one, None).is_ok());
    let ceded = ok(tower.apply(&events));
    // An empty or non-finite driver is refused at once.
    assert!(panel.with_driver(vec![]).is_err());
    assert!(panel.with_driver(vec![1.0, f64::NAN]).is_err());
    assert!(panel.with_driver(vec![f64::INFINITY]).is_err());

    // A term needs the number of years it was split into, and a term.
    assert!(panel.apply_term(&term, 2.0, None).is_err());
    assert!(panel.apply_term(&ceded, 1.0, None).is_err());
    assert!(panel.apply(&term, None).is_err());
    for bad in [0.0, 1.5, -1.0, f64::NAN, f64::INFINITY, MAX_SAFE + 1.0] {
        assert!(tower.apply_term(&events, bad).is_err(), "{bad}");
        assert!(panel.apply_term(&term, bad, None).is_err(), "{bad}");
        assert!(panel.by_reinsurer_term(&term, bad, None).is_err(), "{bad}");
    }
    let e = panel.apply_term(&term, 1.5, None).err().unwrap();
    assert!(message(e).contains("nYears must be a whole number"));
    // nSims not a multiple of nYears.
    assert!(tower.apply_term(&events, 7.0).is_err());
    // A bad seed is refused over a term too.
    assert!(panel.apply_term(&term, n_years as f64, Some(-1.0)).is_err());
    assert!(
        panel
            .by_reinsurer_term(&term, n_years as f64, Some(0.5))
            .is_err()
    );
}
