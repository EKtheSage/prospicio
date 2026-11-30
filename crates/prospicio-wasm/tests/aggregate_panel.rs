//! A reinsurer panel in JavaScript: read from its own document or from a
//! tower's, and applied to a tower's simulated years with the core's draws
//! bit for bit (`docs/design/reinsurer-default.md`, `[reinsurer-default-json]`).

mod common;

use common::{message, object, ok};
use prospicio_aggregate as core;
use prospicio_prob::{Dist as CoreDist, Lognormal};
use prospicio_wasm::{Count, Dist, Panel, Tower, simulate_events};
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
    let after = ok(panel.apply(&ceded, JsValue::from(9.0)));

    let count = prospicio_prob::Poisson::new(3.0).unwrap();
    let want_events = core::simulate_events(&count, &native_sev, 1000, 5).unwrap();
    let want_ceded = native_tower().apply(&want_events).unwrap();
    let want = native_panel().apply(&want_ceded, 9).unwrap();
    assert_eq!(after.draws().to_vec(), want.draw_matrix());
    assert_eq!(after.n_components(), want.n_components());
    // Some year defaults, so the check is not of zeros.
    assert!(want.draw_matrix().iter().any(|&x| x > 0.0));
    let by = ok(panel.by_reinsurer(&ceded, JsValue::from(9.0)));
    let want_by = native_panel().by_reinsurer(&want_ceded, 9).unwrap();
    assert_eq!(by.draws().to_vec(), want_by.draw_matrix());
    // The seed defaults to 0, and must be a whole number.
    let zero = native_panel().apply(&want_ceded, 0).unwrap();
    assert_eq!(
        ok(panel.apply(&ceded, JsValue::UNDEFINED)).draws().to_vec(),
        zero.draw_matrix()
    );
    assert!(panel.apply(&ceded, JsValue::from(1.5)).is_err());
    assert!(panel.apply(&ceded, JsValue::from(-1.0)).is_err());
    // A panel whose lines name no layer of the tower is refused on apply.
    let stray = core::Panel::new(vec![core::Reinsurer::new("Re C", 0.1, 0.4).unwrap()])
        .unwrap()
        .line("Re C", "third", 1.0)
        .unwrap();
    let stray = ok(Panel::from_json(JsValue::from_str(&stray.to_json())));
    assert!(stray.apply(&ceded, JsValue::UNDEFINED).is_err());
}
