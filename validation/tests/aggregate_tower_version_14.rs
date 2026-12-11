//! Tower document format version 14: a document is stamped 14 when a layer
//! allocates its limit pro rata (#1329), so that a reader from before the
//! key refuses it rather than apply the limit in event order; other
//! documents keep the version they had.

use prospicio_aggregate::{DefaultFactor, Layer, LimitAllocation, Panel, Reinsurer, Tower};
use serde_json::Value;

fn version(text: &str) -> u64 {
    let doc: Value = serde_json::from_str(text).unwrap();
    doc["format_version"].as_u64().unwrap()
}

fn with_version(text: &str, v: u64) -> String {
    let mut doc: Value = serde_json::from_str(text).unwrap();
    doc["format_version"] = Value::from(v);
    doc.to_string()
}

fn xol(name: &str) -> Layer {
    Layer::xol(name, 10.0, 5.0)
        .unwrap()
        .reinstatements(1)
        .unwrap()
}

fn pro_rata_tower() -> Tower {
    Tower::new(vec![
        xol("pro rata")
            .allocation(LimitAllocation::ProRata)
            .unwrap(),
        xol("event order"),
    ])
    .unwrap()
}

fn panel(factor: bool) -> Panel {
    let p = Panel::new(vec![Reinsurer::new("Re A", 0.02, 0.4).unwrap()])
        .unwrap()
        .line("Re A", "pro rata", 1.0)
        .unwrap();
    if factor {
        p.factor(DefaultFactor::student_t(4.0).unwrap()).unwrap()
    } else {
        p
    }
}

#[test]
fn a_pro_rata_layer_is_stamped_14_and_round_trips() {
    let tower = pro_rata_tower();
    let text = tower.to_json();
    assert_eq!(version(&text), 14);
    assert_eq!(Tower::from_json(&text).unwrap(), tower);
}

#[test]
fn a_pro_rata_layer_with_a_panel_is_stamped_14() {
    // The panel alone would give 11, or 13 with its factor: the tower's
    // own term needs the newer version.
    let tower = pro_rata_tower();
    for factor in [false, true] {
        let text = tower.to_json_with_panel(&panel(factor));
        assert_eq!(version(&text), 14);
        let (back, read) = Tower::from_json_with_panel(&text).unwrap();
        assert_eq!(back, tower);
        assert_eq!(read, Some(panel(factor)));
    }
}

#[test]
fn a_tower_without_a_version_14_term_keeps_its_version() {
    let plain = Tower::new(vec![xol("pro rata"), xol("event order")]).unwrap();
    assert_eq!(version(&plain.to_json()), 1);
    assert_eq!(version(&plain.to_json_with_panel(&panel(true))), 13);
    // Event order written out is the default and needs no newer version.
    let text = plain.to_json().replacen(
        "\"pro_rata_time\":false",
        "\"pro_rata_time\":false,\"allocation\":\"event_order\"",
        1,
    );
    assert_eq!(Tower::from_json(&text).unwrap(), plain);
}

#[test]
fn a_document_of_version_13_or_older_with_the_key_still_reads_it() {
    let tower = pro_rata_tower();
    for v in [1, 13] {
        let text = with_version(&tower.to_json(), v);
        assert_eq!(Tower::from_json(&text).unwrap(), tower, "version {v}");
    }
}

#[test]
fn version_15_is_refused() {
    let text = with_version(&pro_rata_tower().to_json(), 15);
    let e = Tower::from_json(&text).unwrap_err().to_string();
    assert!(
        e.contains("format_version 15; this build reads 1 to 14"),
        "{e}"
    );
    assert!(Tower::from_json_with_panel(&text).is_err());
}
