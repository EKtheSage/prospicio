//! Occurrence ids (#1383) through JavaScript: a storm across two classes
//! ceded by a tower, against the core called directly, bit for bit.

mod common;

use common::{message, ok};
use js_sys::{Array, Float64Array};
use prospicio_aggregate as core;
use prospicio_wasm::{EventSet, Tower};
use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

/// Year 1: a storm (id 7) hits property for 60 and marine for 40, and a
/// property fire of 30 is a loss of its own. Year 2: id 7 again, a storm
/// of its own that year (property 20, marine 10), and a marine loss of 80
/// with id 3. Year 3: no losses.
const YEARS: [&[f64]; 3] = [&[60.0, 40.0, 30.0], &[20.0, 10.0, 80.0], &[]];
const CLASSES: [&str; 6] = [
    "property", "marine", "property", "property", "marine", "marine",
];
const IDS: [Option<u64>; 6] = [Some(7), Some(7), None, Some(7), Some(7), Some(3)];

fn years() -> JsValue {
    YEARS
        .iter()
        .map(|y| JsValue::from(Float64Array::from(*y)))
        .collect::<Array>()
        .into()
}

fn labels() -> JsValue {
    let o = js_sys::Object::new();
    let classes: Array = CLASSES.iter().map(|&c| JsValue::from_str(c)).collect();
    js_sys::Reflect::set(&o, &"class".into(), &classes).unwrap();
    o.into()
}

fn ids() -> JsValue {
    IDS.iter()
        .map(|id| id.map_or(JsValue::NULL, |i| JsValue::from_f64(i as f64)))
        .collect::<Array>()
        .into()
}

fn native_events() -> core::EventSet {
    core::EventSet::from_years(YEARS.iter().map(|y| y.to_vec()).collect(), 0)
        .unwrap()
        .with_labels(vec![(
            "class".into(),
            CLASSES.iter().map(|c| c.to_string()).collect(),
        )])
        .unwrap()
        .with_occurrence_ids(IDS.to_vec())
        .unwrap()
}

fn native_tower() -> core::Tower {
    core::Tower::new(vec![
        core::Layer::xol("50x50", 50.0, 50.0).unwrap(),
        core::Layer::xol("100x100", 100.0, 100.0).unwrap(),
    ])
    .unwrap()
}

#[wasm_bindgen_test]
fn a_tower_on_a_two_class_storm_cedes_what_the_core_cedes() {
    let native = native_tower();
    let tower = ok(Tower::from_json(JsValue::from_str(&native.to_json())));
    let plain = ok(EventSet::from_years(years(), JsValue::UNDEFINED));
    let labelled = ok(plain.with_labels(labels()));
    // Ids after labels and labels after ids give the same set.
    let events = ok(labelled.with_occurrence_ids(ids()));
    let other = ok(ok(plain.with_occurrence_ids(ids())).with_labels(labels()));
    let want_events = native_events();
    let want = native.apply(&want_events).unwrap();
    for set in [&events, &other] {
        let got = ok(tower.apply(set));
        assert_eq!(got.draws().to_vec(), want.draw_matrix());
        assert_eq!(got.n_components(), want.n_components());
    }
    // The storm of 100 is one occurrence: 50x50 cedes 50, split 30 and 20
    // to the classes, where each loss alone would cede 10 and nothing.
    let without = ok(tower.apply(&labelled));
    assert_ne!(
        without.draws().to_vec(),
        ok(tower.apply(&events)).draws().to_vec()
    );
    let ceded = native.ceded_events(&want_events, &["50x50"]).unwrap();
    // (The fire cedes nothing, so it is not among the ceded events.)
    assert_eq!(ceded.events(0), [30.0, 20.0]);
    // The accessors read the core.
    assert!(events.has_occurrence_ids() && !labelled.has_occurrence_ids());
    assert_eq!(events.occurrence_counts(), vec![2, 2, 0]);
    assert_eq!(labelled.occurrence_counts(), vec![3, 3, 0]);
    let year: Vec<JsValue> = Array::from(&ok(events.occurrence_ids(1))).to_vec();
    assert_eq!(year.len(), 3);
    assert_eq!(year[0].as_f64(), Some(7.0));
    assert_eq!(year[2].as_f64(), Some(3.0));
    let first: Vec<JsValue> = Array::from(&ok(events.occurrence_ids(0))).to_vec();
    assert!(first[2].is_null());
    assert!(ok(labelled.occurrence_ids(0)).is_undefined());
    assert!(message(events.occurrence_ids(3).err().unwrap()).contains("3 years"));
}

#[wasm_bindgen_test]
fn ids_are_whole_numbers_below_2_to_the_53() {
    let set = ok(EventSet::from_years(years(), JsValue::UNDEFINED));
    let with = |id: JsValue| {
        let a: Array = IDS.iter().map(|_| JsValue::NULL).collect();
        a.set(4, id);
        set.with_occurrence_ids(a.into())
    };
    // The largest safe integer is an id; it comes back as that number.
    let top = ok(with(JsValue::from_f64(9_007_199_254_740_991.0)));
    let back = Array::from(&ok(top.occurrence_ids(1))).get(1);
    assert_eq!(back.as_f64(), Some(9_007_199_254_740_991.0));
    for bad in [9_007_199_254_740_992.0, 1.5, -1.0, f64::NAN, f64::INFINITY] {
        let e: JsValue = with(JsValue::from_f64(bad)).err().unwrap();
        assert!(!e.is_instance_of::<js_sys::TypeError>(), "{bad}");
        let m = message(e);
        assert!(m.contains("ids[4]") && m.contains("whole number"), "{m}");
    }
    for bad in [
        JsValue::from_str("2"),
        JsValue::TRUE,
        js_sys::Object::new().into(),
    ] {
        let e: JsValue = with(bad).err().unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>());
        assert!(message(e).contains("ids[4]"));
    }
    for bad in [
        JsValue::NULL,
        JsValue::from_str("1, 2"),
        JsValue::from_f64(7.0),
    ] {
        let e: JsValue = set.with_occurrence_ids(bad).err().unwrap();
        assert!(e.is_instance_of::<js_sys::TypeError>());
    }
    // A Float64Array of ids, and a count of ids that is not the losses'.
    let typed = Float64Array::from([1.0, 1.0, 2.0, 3.0, 4.0, 4.0].as_slice());
    let by_typed = ok(set.with_occurrence_ids(typed.into()));
    assert_eq!(by_typed.occurrence_counts(), vec![2, 2, 0]);
    let short = Float64Array::from([1.0].as_slice());
    let e = set.with_occurrence_ids(short.into()).err().unwrap();
    assert!(message(e).contains("1 occurrence ids for 6 losses"));
}
