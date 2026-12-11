//! A reinsurer panel saved and loaded (`[reinsurer-default-json]`,
//! `docs/design/reinsurer-default.md`): on its own (`"risk_rs.panel"`) and
//! in the tower's document (`"risk_rs.tower"` version 11). A loaded panel
//! equals the saved one bit for bit and draws the same defaults, on one
//! year and over a term; documents that the builders refuse, or of another
//! format or a newer version, are refused; and a tower's document without a
//! panel is what it was before.

use prospicio_aggregate::{EventSet, Layer, Panel, Reinsurer, Tower, simulate_events};
use prospicio_prob::{Lognormal, Poisson, PredictiveDistribution};
use serde_json::Value;

fn tower() -> Tower {
    Tower::inuring(vec![
        vec![Layer::quota_share("QS", 0.25).unwrap()],
        vec![
            Layer::xol("5x5", 5e6, 5e6)
                .unwrap()
                .reinstatements(1)
                .unwrap(),
            Layer::xol("10x10", 1e7, 1e7).unwrap().share(0.8).unwrap(),
        ],
    ])
    .unwrap()
}

/// Awkward numbers on purpose: none of them has a short decimal form.
fn panel() -> Panel {
    Panel::new(vec![
        Reinsurer::new("Re A", 0.1 + 0.2, 1.0 / 3.0)
            .unwrap()
            .correlation(0.35)
            .unwrap(),
        Reinsurer::new("Re B", 0.02, 0.45)
            .unwrap()
            .collateral(2.0f64.sqrt() * 1e6)
            .unwrap(),
        Reinsurer::new("Re C", 1e-7, 0.0).unwrap(),
    ])
    .unwrap()
    .line("Re A", "5x5", 0.6)
    .unwrap()
    .line("Re B", "10x10", 0.5)
    .unwrap()
    .line("Re B", "5x5", 0.4)
    .unwrap()
    .line("Re C", "10x10", 0.5)
    .unwrap()
}

fn events(n: usize) -> EventSet {
    simulate_events(
        &Poisson::new(2.0).unwrap(),
        &Lognormal::from_mean_cv(3e6, 2.5).unwrap(),
        n,
        17,
    )
    .unwrap()
}

fn bits(pd: &PredictiveDistribution) -> Vec<u64> {
    pd.draw_matrix().iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_loaded_panel_draws_the_same_defaults_bit_for_bit() {
    let years = tower().apply(&events(5000)).unwrap();
    let (tower_back, back) = Tower::from_json_with_panel(&tower().to_json_with_panel(&panel()))
        .unwrap();
    let back = back.unwrap();
    assert_eq!(tower_back, tower());
    assert_eq!(back, panel());
    let own = Panel::from_json(&panel().to_json()).unwrap();
    assert_eq!(own, panel());
    let want = panel().apply(&years, 3).unwrap();
    // Some years default, so the comparison is not of zeros.
    let credit: f64 = want.draw_matrix().iter().sum();
    assert!(credit > 0.0);
    let reyears = tower_back.apply(&events(5000)).unwrap();
    assert_eq!(bits(&back.apply(&reyears, 3).unwrap()), bits(&want));
    assert_eq!(bits(&own.apply(&years, 3).unwrap()), bits(&want));
    assert_eq!(
        bits(&back.by_reinsurer(&years, 3).unwrap()),
        bits(&panel().by_reinsurer(&years, 3).unwrap())
    );
}

#[test]
fn a_driver_and_a_term_survive_the_round_trip() {
    let n_paths = 400;
    let n_years = 3;
    let all = events(n_paths * n_years);
    let years: Vec<EventSet> = (0..n_years)
        .map(|t| {
            let block = (t * n_paths..(t + 1) * n_paths)
                .map(|i| all.events(i).to_vec())
                .collect();
            EventSet::from_years(block, 17).unwrap()
        })
        .collect();
    let term = tower().apply_term(&years).unwrap();
    // A driver with values that need every bit to round-trip.
    let driver: Vec<f64> = (0..n_paths * n_years)
        .map(|i| ((i * 7919) % 1013) as f64 / 3.0 + 1e-12 * i as f64)
        .collect();
    let driven = panel().driver(driver.clone()).unwrap();
    let text = tower().to_json_with_panel(&driven);
    let (_, back) = Tower::from_json_with_panel(&text).unwrap();
    let back = back.unwrap();
    assert_eq!(back, driven);
    assert_eq!(Panel::from_json(&driven.to_json()).unwrap(), driven);
    assert_eq!(
        bits(&back.apply_term(&term, n_years, 11).unwrap()),
        bits(&driven.apply_term(&term, n_years, 11).unwrap())
    );
    assert_eq!(
        bits(&back.by_reinsurer_term(&term, n_years, 11).unwrap()),
        bits(&driven.by_reinsurer_term(&term, n_years, 11).unwrap())
    );
}

#[test]
fn the_documents_have_the_documented_shape() {
    let doc: Value = serde_json::from_str(&tower().to_json_with_panel(&panel())).unwrap();
    assert_eq!(doc["format"], "risk_rs.tower");
    assert_eq!(doc["format_version"], 11);
    let p = &doc["panel"];
    let names: Vec<&str> = p["reinsurers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["Re A", "Re B", "Re C"]);
    assert_eq!(p["lines"][2]["reinsurer"], "Re B");
    assert_eq!(p["lines"][2]["layer"], "5x5");
    assert_eq!(p["lines"][2]["line"], 0.4);
    assert!(p.get("driver").is_none());
    let own: Value = serde_json::from_str(&panel().to_json()).unwrap();
    assert_eq!(own["format"], "risk_rs.panel");
    assert_eq!(own["format_version"], 1);
    assert_eq!(own["reinsurers"], p["reinsurers"]);
    assert_eq!(own["lines"], p["lines"]);
}

#[test]
fn a_tower_without_a_panel_keeps_its_document() {
    let plain = tower().to_json();
    assert!(!plain.contains("panel"));
    assert!(plain.contains("\"format_version\":1"));
    assert_eq!(Tower::from_json_with_panel(&plain).unwrap(), (tower(), None));
    // The tower alone reads a document with a panel and leaves it out.
    let with = tower().to_json_with_panel(&panel());
    assert_eq!(Tower::from_json(&with).unwrap(), tower());
    assert_eq!(Tower::from_json(&with).unwrap().to_json(), plain);
}

#[test]
fn refuses_what_the_builders_or_the_format_refuse() {
    let with = tower().to_json_with_panel(&panel());
    let own = panel().to_json();
    for (from, to) in [
        ("\"format_version\":11", "\"format_version\":99"),
        ("\"panel\":{", "\"panel\":\"x\",\"y\":{"),
        ("\"name\":\"Re C\"", "\"name\":\"Re A\""),
        ("\"layer\":\"10x10\"", "\"layer\":\"\""),
        ("\"line\":0.6", "\"line\":-0.6"),
        ("\"correlation\":0.35", "\"correlation\":\"inf\""),
        ("\"reinsurers\":[", "\"reinsurers\":[],\"x\":["),
    ] {
        assert!(with.contains(from), "{from}");
        assert!(
            Tower::from_json_with_panel(&with.replacen(from, to, 1)).is_err(),
            "{from} -> {to}"
        );
    }
    for (from, to) in [
        ("risk_rs.panel", "risk_rs.tower"),
        ("\"format_version\":1", "\"format_version\":4"),
        ("\"probability\":0.02", "\"probability\":-0.02"),
        ("\"recovery\":0.45", "\"recovery\":1.45"),
        ("\"reinsurer\":\"Re C\"", "\"reinsurer\":\"Re D\""),
    ] {
        assert!(own.contains(from), "{from}");
        assert!(Panel::from_json(&own.replacen(from, to, 1)).is_err(), "{from} -> {to}");
    }
    assert!(Panel::from_json(&with).is_err());
    assert!(Panel::from_json("{").is_err());
    // A panel that does not fit its tower loads, as one built in code
    // does, and is refused when applied.
    let stray = with.replacen("\"layer\":\"10x10\"", "\"layer\":\"20x20\"", 1);
    let (t, p) = Tower::from_json_with_panel(&stray).unwrap();
    let years = t.apply(&events(50)).unwrap();
    assert!(p.unwrap().apply(&years, 1).is_err());
}

/// The tower's document with its `"panel"` set to `value`, or without the
/// key when `value` is `None`.
fn with_panel_value(value: Option<Value>) -> String {
    let mut doc: Value = serde_json::from_str(&tower().to_json_with_panel(&panel())).unwrap();
    let top = doc.as_object_mut().unwrap();
    match value {
        Some(v) => {
            top.insert("panel".into(), v);
        }
        None => {
            top.remove("panel");
        }
    }
    serde_json::to_string(&doc).unwrap()
}

#[test]
fn the_panel_key_is_an_object_or_null_or_missing() {
    // Missing or null, the document has no panel, at version 11 or at the
    // plain tower's own version.
    assert_eq!(
        Tower::from_json_with_panel(&with_panel_value(None)).unwrap(),
        (tower(), None)
    );
    let null = with_panel_value(Some(Value::Null));
    assert!(null.contains("\"panel\":null") && null.contains("\"format_version\":11"));
    assert_eq!(Tower::from_json_with_panel(&null).unwrap(), (tower(), None));
    let plain_null = tower()
        .to_json()
        .replacen('{', "{\"panel\":null,", 1);
    assert_eq!(
        Tower::from_json_with_panel(&plain_null).unwrap(),
        (tower(), None)
    );
    // Neither an object nor null.
    for value in [
        serde_json::json!(42),
        serde_json::json!([]),
        serde_json::json!("abc"),
        serde_json::json!(true),
        serde_json::json!([serde_json::from_str::<Value>(&panel().to_json()).unwrap()]),
    ] {
        let e = Tower::from_json_with_panel(&with_panel_value(Some(value.clone())))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("the panel must be a JSON object, or null for none"),
            "{value}: {e}"
        );
        // The tower alone ignores the key, whatever it holds.
        assert_eq!(
            Tower::from_json(&with_panel_value(Some(value))).unwrap(),
            tower()
        );
    }
    // A panel object with malformed fields.
    let reinsurer = |r: Value| serde_json::json!({"reinsurers": [r], "lines": []});
    for value in [
        serde_json::json!({}),
        serde_json::json!({"reinsurers": []}),
        serde_json::json!({"reinsurers": [], "lines": {}}),
        reinsurer(serde_json::json!({"probability": 0.1, "recovery": 0.4})),
        reinsurer(serde_json::json!({"name": "Re A", "probability": "x", "recovery": 0.4})),
        reinsurer(serde_json::json!({"name": "Re A", "probability": 0.1})),
        reinsurer(serde_json::json!({"name": "Re A", "probability": 0.1, "recovery": 0.4, "collateral": -1.0})),
        serde_json::json!({"reinsurers": [], "lines": [], "driver": "x"}),
        serde_json::json!({"reinsurers": [], "lines": [], "driver": []}),
    ] {
        assert!(
            Tower::from_json_with_panel(&with_panel_value(Some(value.clone()))).is_err(),
            "{value}"
        );
    }
    // A null driver, collateral or correlation reads as none, as missing.
    let mut nulls: Value = serde_json::from_str(&panel().to_json()).unwrap();
    nulls["driver"] = Value::Null;
    nulls["reinsurers"][2]["collateral"] = Value::Null;
    nulls["reinsurers"][2]["correlation"] = Value::Null;
    let (_, back) = Tower::from_json_with_panel(&with_panel_value(Some(nulls))).unwrap();
    assert_eq!(back, Some(panel()));
    // A newer tower version is refused, with a panel or without one, null
    // or not.
    for text in [
        tower().to_json_with_panel(&panel()),
        with_panel_value(Some(Value::Null)),
    ] {
        let newer = text.replacen("\"format_version\":11", "\"format_version\":99", 1);
        assert_ne!(newer, text);
        let e = Tower::from_json_with_panel(&newer).unwrap_err().to_string();
        assert!(e.contains("format_version 99"), "{e}");
    }
    // The nested panel is versioned by the tower's document: the keys of a
    // panel document inside it, a newer version among them, are ignored.
    let mut nested: Value = serde_json::from_str(&panel().to_json()).unwrap();
    nested["format_version"] = Value::from(2);
    let (_, back) = Tower::from_json_with_panel(&with_panel_value(Some(nested))).unwrap();
    assert_eq!(back, Some(panel()));
    // A panel document of its own at a newer version is refused.
    let own = panel()
        .to_json()
        .replacen("\"format_version\":1", "\"format_version\":4", 1);
    let e = Panel::from_json(&own).unwrap_err().to_string();
    assert!(e.contains("format_version 4"), "{e}");
}
