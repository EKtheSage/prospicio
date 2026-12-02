//! The completed triangles of the reserving fits as JavaScript calls them
//! (#1274), run under Node by `wasm-bindgen-test-runner`: each equal, bit
//! for bit, to the core's `completed_segments` on the same triangle.

mod common;

use common::{column, get, labels, message, object, ok};
use js_sys::{Array, Reflect};
use prospicio_reserving as core;
use prospicio_wasm::{
    Triangle, completed_bornhuetter_ferguson, completed_chain_ladder, completed_mack,
    completed_odp_bootstrap,
};
use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

/// GenIns (Taylor and Ashe), cumulative, annual, as a long table.
const GENINS: &str = include_str!("../../../validation/data/genins.csv");

/// A long table: origin years, ages in months, the paid values, and the
/// segment key of each row (empty for a triangle without keys).
struct Rows {
    origin: Vec<f64>,
    development: Vec<f64>,
    paid: Vec<f64>,
    lob: Vec<String>,
}

impl Rows {
    /// GenIns, with a premium of 5,000,000 a year added by `both`.
    fn genins() -> Self {
        let mut rows = Self {
            origin: Vec::new(),
            development: Vec::new(),
            paid: Vec::new(),
            lob: Vec::new(),
        };
        for line in GENINS.lines().filter(|l| !l.starts_with('#')).skip(1) {
            let f: Vec<f64> = line.split(',').map(|v| v.parse().unwrap()).collect();
            rows.origin.push(f[0]);
            rows.development.push(f[1]);
            rows.paid.push(f[2]);
        }
        rows
    }

    /// GenIns without the cell at its second origin and second age: a hole
    /// before that origin's latest age.
    fn genins_with_a_hole() -> Self {
        let mut rows = Self::genins();
        let second_origin = rows.origin.iter().copied().fold(f64::INFINITY, f64::min) + 1.0;
        let at = (0..rows.origin.len())
            .find(|&i| rows.origin[i] == second_origin && rows.development[i] == 24.0)
            .unwrap();
        for v in [&mut rows.origin, &mut rows.development, &mut rows.paid] {
            v.remove(at);
        }
        rows
    }

    /// GenIns twice, as the segments `lob` `"A"` and `"B"` (`B` doubled).
    fn two_segments() -> Self {
        let a = Self::genins();
        let mut rows = Self {
            origin: [a.origin.clone(), a.origin.clone()].concat(),
            development: [a.development.clone(), a.development.clone()].concat(),
            paid: [a.paid.clone(), a.paid.iter().map(|v| v * 2.0).collect()].concat(),
            lob: Vec::new(),
        };
        rows.lob = ["A", "B"]
            .iter()
            .flat_map(|s| std::iter::repeat_n(s.to_string(), a.origin.len()))
            .collect();
        rows
    }

    /// The triangle in JavaScript and in the core, with a `premium` column
    /// of 5,000,000 on every row.
    fn both(&self) -> (Triangle, core::Triangle) {
        let premium = vec![5_000_000.0; self.paid.len()];
        let mut entries = vec![
            ("origin", numbers(&self.origin)),
            ("development", numbers(&self.development)),
            (
                "values",
                object(&[
                    ("paid", numbers(&self.paid)),
                    ("premium", numbers(&premium)),
                ]),
            ),
        ];
        if !self.lob.is_empty() {
            let lob: Array = self.lob.iter().map(|s| JsValue::from_str(s)).collect();
            entries.push(("keys", object(&[("lob", lob.into())])));
        }
        let js = ok(Triangle::from_long(object(&entries)));
        let months: Vec<core::Month> = self
            .origin
            .iter()
            .map(|&y| core::Month::january(y as i32))
            .collect();
        let ages: Vec<u32> = self.development.iter().map(|&a| a as u32).collect();
        let lob: Vec<&str> = self.lob.iter().map(String::as_str).collect();
        let keys: Vec<(&str, &[&str])> = if lob.is_empty() {
            Vec::new()
        } else {
            vec![("lob", lob.as_slice())]
        };
        let native = core::Triangle::from_long(&core::Long {
            keys: &keys,
            origin: &months,
            development: core::DevelopmentColumn::Age(&ages),
            values: &[("paid", &self.paid), ("premium", &premium)],
            origin_grain: core::Grain::Year,
            development_grain: core::Grain::Year,
            cumulative: true,
        })
        .unwrap();
        (js, native)
    }
}

fn numbers(values: &[f64]) -> JsValue {
    values
        .iter()
        .map(|&v| JsValue::from_f64(v))
        .collect::<Array>()
        .into()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn cells(values: &[Option<f64>]) -> Vec<u64> {
    values
        .iter()
        .map(|v| v.unwrap_or(f64::NAN).to_bits())
        .collect()
}

/// A field that is `null`, or a `Float64Array` equal bit for bit to `want`.
fn same_optional(o: &JsValue, key: &str, want: Option<Vec<u64>>) {
    match want {
        None => assert!(get(o, key).is_null(), "{key} is not null"),
        Some(want) => assert_eq!(bits(&column(o, key)), want, "{key}"),
    }
}

/// The JavaScript result `got` holds `want`'s segments, field by field, and
/// its long table.
fn same(got: &JsValue, want: &core::SegmentFits<core::CompletedTriangle>) {
    let segments = Array::from(&get(got, "segments"));
    assert_eq!(segments.length() as usize, want.len());
    for ((s, c), label) in segments.iter().zip(&want.fits).zip(&want.labels) {
        let keys = get(&s, "keys");
        for (name, part) in want.key_names.iter().zip(label.parts()) {
            assert_eq!(get(&keys, name).as_string().as_deref(), Some(part.as_str()));
        }
        assert_eq!(
            js_sys::Object::keys(keys.unchecked_ref::<js_sys::Object>()).length() as usize,
            want.key_names.len()
        );
        assert_eq!(get(&s, "column").as_string().unwrap(), c.column);
        let (n_origins, n_ages) = (c.origins.len(), c.development.len());
        assert_eq!(column(&s, "shape"), [n_origins as f64, n_ages as f64]);
        let origins: Vec<String> = c.origins.iter().map(ToString::to_string).collect();
        assert_eq!(labels(&s, "origins"), origins);
        let ages: Vec<f64> = c.development.iter().map(|&a| f64::from(a)).collect();
        assert_eq!(column(&s, "development"), ages);
        assert_eq!(get(&s, "hasTailAge").as_bool(), Some(c.has_tail_age));
        let latest: Vec<f64> = c.latest_position.iter().map(|&p| p as f64).collect();
        assert_eq!(column(&s, "latestPosition"), latest);
        assert_eq!(bits(&column(&s, "values")), cells(&c.values));
        let status: Vec<String> = c
            .status
            .iter()
            .map(|s| format!("{s:?}").to_lowercase())
            .collect();
        assert_eq!(labels(&s, "status"), status);
        let incremental: Vec<Option<f64>> = (0..n_origins)
            .flat_map(|o| (0..n_ages).map(move |d| (o, d)))
            .map(|(o, d)| c.incremental(o, d))
            .collect();
        assert_eq!(bits(&column(&s, "incremental")), cells(&incremental));
        assert_eq!(bits(&column(&s, "ultimate")), bits(&c.ultimate));
        assert_eq!(bits(&column(&s, "reserves")), bits(&c.reserves()));
        let spread = c.spread.as_ref();
        same_optional(&s, "levels", spread.map(|p| bits(&p.levels)));
        match spread {
            None => assert!(get(&s, "nSims").is_null()),
            Some(p) => assert_eq!(get(&s, "nSims").as_f64(), Some(p.n_sims as f64)),
        }
        same_optional(&s, "stdDev", spread.map(|p| cells(&p.std_dev)));
        same_optional(&s, "percentiles", spread.map(|p| cells(&p.percentiles)));
        same_optional(
            &s,
            "predictionError",
            c.prediction_error.as_deref().map(cells),
        );
    }
    let long = want.to_long();
    let table = get(got, "cells");
    for (name, values) in &long.keys {
        assert_eq!(&labels(&table, name), values, "{name}");
    }
    let origins: Vec<String> = long
        .origin
        .as_ref()
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(labels(&table, "origin"), origins);
    let ages: Vec<f64> = long
        .age
        .as_ref()
        .unwrap()
        .iter()
        .map(|&a| f64::from(a))
        .collect();
    assert_eq!(column(&table, "age"), ages);
    for (name, values) in &long.values {
        assert_eq!(bits(&column(&table, name)), bits(values), "{name}");
    }
}

fn status_count(result: &JsValue, segment: u32, status: &str) -> usize {
    let s = Array::from(&get(result, "segments")).get(segment);
    labels(&s, "status").iter().filter(|x| *x == status).count()
}

fn tail(factor: f64) -> core::Tail {
    core::Tail::Constant(core::TailConstant {
        factor,
        ..Default::default()
    })
}

#[wasm_bindgen_test]
fn the_chain_ladders_completed_triangle_is_the_cores_with_and_without_a_tail() {
    let (js, native) = Rows::genins().both();
    let got = ok(completed_chain_ladder(&js, "paid", JsValue::UNDEFINED));
    let want = core::ChainLadder::default()
        .fit_segments(&native, "paid")
        .unwrap()
        .completed_segments(&native, "paid")
        .unwrap();
    same(&got, &want);
    // 10 × 10 GenIns: 55 observed cells, 45 projected, no spread.
    assert_eq!(status_count(&got, 0, "observed"), 55);
    assert_eq!(status_count(&got, 0, "projected"), 45);
    let s = Array::from(&get(&got, "segments")).get(0);
    assert_eq!(get(&s, "hasTailAge").as_bool(), Some(false));

    // A tail adds one age, where every row is at its ultimate.
    let got = ok(completed_chain_ladder(
        &js,
        "paid",
        object(&[("tail", 1.05.into())]),
    ));
    let want = core::ChainLadder {
        tail: tail(1.05),
        ..Default::default()
    }
    .fit_segments(&native, "paid")
    .unwrap()
    .completed_segments(&native, "paid")
    .unwrap();
    same(&got, &want);
    let s = Array::from(&get(&got, "segments")).get(0);
    assert_eq!(get(&s, "hasTailAge").as_bool(), Some(true));
    assert_eq!(column(&s, "shape"), [10.0, 11.0]);
}

#[wasm_bindgen_test]
fn mack_carries_each_projected_cells_prediction_error_and_no_percentiles() {
    let (js, native) = Rows::genins().both();
    for factor in [None, Some(1.05)] {
        let options = factor.map_or(JsValue::UNDEFINED, |f| object(&[("tail", f.into())]));
        let got = ok(completed_mack(&js, "paid", options));
        let want = core::Mack {
            tail: factor.map_or_else(core::Tail::default, tail),
            ..Default::default()
        }
        .fit_segments(&native, "paid")
        .unwrap()
        .completed_segments(&native, "paid")
        .unwrap();
        same(&got, &want);
        let s = Array::from(&get(&got, "segments")).get(0);
        assert!(get(&s, "percentiles").is_null() && get(&s, "stdDev").is_null());
        let error = column(&s, "predictionError");
        assert_eq!(error.iter().filter(|v| v.is_finite()).count(), {
            status_count(&got, 0, "projected")
        });
        assert!(labels(&get(&got, "cells"), "origin").len() > 55);
        assert!(Reflect::has(&get(&got, "cells"), &"rmsep".into()).unwrap());
    }
}

#[wasm_bindgen_test]
fn bornhuetter_fergusons_completed_triangle_is_the_cores() {
    let (js, native) = Rows::genins().both();
    let options = object(&[
        ("exposure", "premium".into()),
        ("apriori", 0.9.into()),
        ("tail", 1.02.into()),
    ]);
    let got = ok(completed_bornhuetter_ferguson(&js, "paid", options));
    let want = core::BornhuetterFerguson {
        apriori: core::Apriori::All(0.9),
        chain_ladder: core::ChainLadder {
            tail: tail(1.02),
            ..Default::default()
        },
    }
    .fit_segments(&native, "paid", "premium")
    .unwrap()
    .completed_segments(&native, "paid")
    .unwrap();
    same(&got, &want);
    // A required option missing is an error naming the call.
    let e = completed_bornhuetter_ferguson(&js, "paid", object(&[("apriori", 0.9.into())]))
        .unwrap_err();
    assert!(message(e).starts_with("completedBornhuetterFerguson options"));
}

#[wasm_bindgen_test]
fn the_odp_bootstraps_completed_triangle_is_the_cores_for_a_seed_and_levels() {
    let (js, native) = Rows::genins().both();
    // The default levels, 5%, 50% and 95%.
    let options = object(&[("nSims", 400.into()), ("seed", 7.into())]);
    let got = ok(completed_odp_bootstrap(&js, "paid", options));
    let want = core::OdpBootstrap {
        n_sims: 400,
        seed: 7,
        ..Default::default()
    }
    .fit_segments(&native, "paid")
    .unwrap()
    .completed_segments(&native, "paid", &[])
    .unwrap();
    same(&got, &want);
    let s = Array::from(&get(&got, "segments")).get(0);
    assert_eq!(column(&s, "levels"), [0.05, 0.5, 0.95]);
    assert_eq!(get(&s, "nSims").as_f64(), Some(400.0));
    assert!(get(&s, "predictionError").is_null());
    assert_eq!(column(&s, "percentiles").len(), 100 * 3);

    // Levels of the user's own, in the order given.
    let levels = numbers(&[0.99, 0.1]);
    let options = object(&[
        ("nSims", 300.into()),
        ("seed", 3.into()),
        ("levels", levels),
    ]);
    let got = ok(completed_odp_bootstrap(&js, "paid", options));
    let want = core::OdpBootstrap {
        n_sims: 300,
        seed: 3,
        cell_levels: vec![0.99, 0.1],
        ..Default::default()
    }
    .fit_segments(&native, "paid")
    .unwrap()
    .completed_segments(&native, "paid", &[])
    .unwrap();
    same(&got, &want);
    assert!(Reflect::has(&get(&got, "cells"), &"q99".into()).unwrap());
}

#[wasm_bindgen_test]
fn a_hole_stays_missing_and_segments_keep_their_labels() {
    let (js, native) = Rows::genins_with_a_hole().both();
    let got = ok(completed_chain_ladder(&js, "paid", JsValue::UNDEFINED));
    let want = core::ChainLadder::default()
        .fit_segments(&native, "paid")
        .unwrap()
        .completed_segments(&native, "paid")
        .unwrap();
    same(&got, &want);
    assert_eq!(status_count(&got, 0, "missing"), 1);
    let s = Array::from(&get(&got, "segments")).get(0);
    let at = 10 + 1; // second origin, second age
    assert!(column(&s, "values")[at].is_nan());
    assert_eq!(labels(&s, "status")[at], "missing");

    let (js, native) = Rows::two_segments().both();
    let got = ok(completed_mack(&js, "paid", JsValue::UNDEFINED));
    let want = core::Mack::default()
        .fit_segments(&native, "paid")
        .unwrap()
        .completed_segments(&native, "paid")
        .unwrap();
    same(&got, &want);
    let b = Array::from(&get(&got, "segments")).get(1);
    assert_eq!(
        get(&get(&b, "keys"), "lob").as_string().as_deref(),
        Some("B")
    );
    assert_eq!(labels(&get(&got, "cells"), "lob").len(), 2 * 100);
}

#[wasm_bindgen_test]
fn bad_input_is_a_javascript_error_with_the_cores_message() {
    let (js, _) = Rows::genins().both();
    let e =
        completed_odp_bootstrap(&js, "paid", object(&[("levels", numbers(&[1.5]))])).unwrap_err();
    assert!(message(e).contains("1.5"));
    let e = completed_odp_bootstrap(&js, "paid", object(&[("nSim", 10.into())])).unwrap_err();
    assert_eq!(
        message(e),
        "completedOdpBootstrap options: unknown field \"nSim\"; the fields are nSims, seed, levels"
    );
    let e = completed_chain_ladder(&js, "incurred", JsValue::UNDEFINED).unwrap_err();
    assert!(message(e).contains("incurred"));
    let e = completed_mack(&js, "paid", object(&[("tail", "long".into())])).unwrap_err();
    assert!(message(e).starts_with("completedMack options"));
}
