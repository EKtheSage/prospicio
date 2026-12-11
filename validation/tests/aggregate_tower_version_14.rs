//! Tower document format version 14: a document is stamped 14 when a layer
//! allocates its limit pro rata (#1329), so that a reader from before the
//! key refuses it rather than apply the limit in event order, or when a
//! deal has a flat commission (#1330), which such a reader would drop;
//! other documents keep the version they had.

use prospicio_aggregate::{
    Commission, DealScale, DefaultFactor, Layer, LimitAllocation, Panel, Reinsurer, Tower,
};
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

/// Two priced sections.
fn sections() -> Vec<Layer> {
    let priced = |name: &str, attachment: f64| {
        Layer::xol(name, 50.0, attachment)
            .unwrap()
            .premium_rate(1.0, 100.0)
            .unwrap()
    };
    vec![priced("A", 0.0), priced("B", 50.0)]
}

/// A deal over both sections with a flat commission of 20% (#1330).
fn flat_deal() -> DealScale {
    let mut deal = DealScale::new("deal", ["A", "B"]).unwrap();
    deal.commission = Some(Commission::Flat(0.2));
    deal
}

fn with_deal(deal: DealScale) -> Tower {
    Tower::new(sections()).unwrap().deal_scale(deal).unwrap()
}

#[test]
fn a_deal_with_a_flat_commission_is_stamped_14_and_round_trips() {
    let tower = with_deal(flat_deal());
    let text = tower.to_json();
    assert_eq!(version(&text), 14);
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(doc["deals"][0]["ceding_commission"], Value::from(0.2));
    assert!(doc["deals"][0].get("sliding_scale").is_none());
    let back = Tower::from_json(&text).unwrap();
    assert_eq!(back, tower);
    assert_eq!(back.deals[0].commission, Some(Commission::Flat(0.2)));
    // A carry over a term on the flat commission round trips too.
    let carried = with_deal(flat_deal().carry_forward(true, false, Some(2)).unwrap());
    assert_eq!(Tower::from_json(&carried.to_json()).unwrap(), carried);
}

#[test]
fn a_deal_with_a_sliding_scale_keeps_version_4() {
    let deal = DealScale::new("deal", ["A", "B"])
        .unwrap()
        .sliding_scale(vec![(0.35, 0.5), (0.15, 0.9)])
        .unwrap();
    assert_eq!(version(&with_deal(deal).to_json()), 4);
}

#[test]
fn a_bad_flat_deal_commission_is_refused() {
    let text = with_deal(flat_deal()).to_json();
    let change = |f: &dyn Fn(&mut Value)| {
        let mut doc: Value = serde_json::from_str(&text).unwrap();
        f(&mut doc["deals"][0]);
        Tower::from_json(&doc.to_string())
    };
    // Both commissions at once.
    let both = change(&|d| d["sliding_scale"] = serde_json::json!([[0.3, 0.6]]));
    assert!(both.unwrap_err().to_string().contains("one commission"));
    // Outside [0, 1], not finite, not a number.
    for bad in [
        Value::from(1.5),
        Value::from(-0.1),
        Value::from("inf"),
        Value::from("x"),
    ] {
        assert!(
            change(&|d| d["ceding_commission"] = bad.clone()).is_err(),
            "{bad}"
        );
    }
    // `null` reads as absent: a sliding scale beside it reads.
    let read = change(&|d| {
        d["ceding_commission"] = Value::Null;
        d["sliding_scale"] = serde_json::json!([[0.3, 0.6], [0.2, 0.7]]);
    })
    .unwrap();
    assert!(matches!(
        read.deals[0].commission,
        Some(Commission::SlidingScale(_))
    ));
}
