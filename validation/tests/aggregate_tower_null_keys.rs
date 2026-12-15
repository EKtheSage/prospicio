//! `null` reads as absent for every optional key of a tower document
//! (#1332): a writer that spells an unset option as `null`, as JavaScript's
//! `JSON.stringify` does, gives the same tower as one that leaves the key
//! out.

use prospicio_aggregate::pnl::ExpenseBasis;
use prospicio_aggregate::{DealScale, Deduction, Layer, Tower};
use serde_json::Value;

/// Every optional key of a layer object.
const LAYER_KEYS: [&str; 20] = [
    "pro_rata_time",
    "allocation",
    "loss_corridor",
    "ceding_commission",
    "sliding_scale",
    "profit_commission",
    "no_claims_bonus",
    "profit_commission_carry",
    "sliding_scale_carry",
    "swing",
    "brokerage",
    "brokerage_scale",
    "deductions",
    "scales_before_annual_terms",
    "brokerage_within_commission_range",
    "scope",
    "franchise",
    "disappearing",
    "nth_event",
    "drop_down",
];

/// Two priced layers under one deal, the first with a deduction.
fn tower() -> Tower {
    let priced = |name: &str, attachment: f64| {
        Layer::xol(name, 50.0, attachment)
            .unwrap()
            .premium_rate(1.0, 100.0)
            .unwrap()
    };
    let a = priced("A", 0.0)
        .deduction(Deduction::new("tax", ExpenseBasis::Premium, 0.01).unwrap())
        .unwrap();
    let deal = DealScale::new("deal", ["A", "B"])
        .unwrap()
        .sliding_scale(vec![(0.35, 0.5), (0.15, 0.9)])
        .unwrap();
    Tower::new(vec![a, priced("B", 50.0)])
        .unwrap()
        .deal_scale(deal)
        .unwrap()
}

fn doc() -> Value {
    serde_json::from_str(&tower().to_json()).unwrap()
}

/// The tower read from `doc` with `key` of the object at `pointer` left
/// out, and with it set to `null`; both must read.
fn without_and_null(pointer: &str, key: &str) -> (Tower, Tower) {
    let read = |change: &dyn Fn(&mut serde_json::Map<String, Value>)| {
        let mut d = doc();
        change(d.pointer_mut(pointer).unwrap().as_object_mut().unwrap());
        Tower::from_json(&d.to_string()).unwrap_or_else(|e| panic!("{pointer} {key}: {e}"))
    };
    let without = read(&|m| {
        m.remove(key);
    });
    let null = read(&|m| {
        m.insert(key.into(), Value::Null);
    });
    (without, null)
}

#[test]
fn a_null_layer_key_reads_as_the_key_left_out() {
    for key in LAYER_KEYS {
        let (without, null) = without_and_null("/stages/0/0", key);
        assert_eq!(null, without, "layer key {key}");
    }
}

#[test]
fn a_null_deal_tower_or_deduction_key_reads_as_the_key_left_out() {
    for key in [
        "ceding_commission",
        "carry",
        "brokerage",
        "brokerage_scale",
        "brokerage_within_commission_range",
    ] {
        let (without, null) = without_and_null("/deals/0", key);
        assert_eq!(null, without, "deal key {key}");
    }
    for key in ["deals", "cover_basis", "interlocking"] {
        let (without, null) = without_and_null("", key);
        assert_eq!(null, without, "tower key {key}");
    }
    let (without, null) = without_and_null("/stages/0/0/deductions/0", "inside_nmbf");
    assert_eq!(null, without, "deduction key inside_nmbf");
}

#[test]
fn the_keys_a_null_stands_for_are_those_the_writer_leaves_out() {
    // The layer keys written for the default terms are only these two,
    // and `null` reads as their defaults.
    let written = doc();
    let layer = written.pointer("/stages/0/1").unwrap().as_object().unwrap();
    let optional: Vec<&str> = LAYER_KEYS
        .into_iter()
        .filter(|k| layer.contains_key(*k))
        .collect();
    assert_eq!(optional, ["pro_rata_time"]);
    assert!(!tower().layers[1].pro_rata_time);
}

#[test]
fn a_required_key_still_refuses_null() {
    for (pointer, key) in [
        ("/stages/0/0", "limit"),
        ("/stages/0/0", "name"),
        ("/deals/0", "sections"),
        ("", "stages"),
    ] {
        let mut d = doc();
        d.pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(key.into(), Value::Null);
        assert!(Tower::from_json(&d.to_string()).is_err(), "{pointer} {key}");
    }
}
