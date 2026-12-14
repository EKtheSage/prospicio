//! JavaScript gets the original severity's moment check for both forms of fft.
mod common;
use common::{object, ok};
use prospicio_prob::{Dist as CoreDist, Gamma};
use prospicio_wasm::{Count, Dist, fft};
use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn coarse_and_fine_grids_report_the_moment_checks() {
    let n = ok(Count::poisson(50.0));
    let native = CoreDist::from(Gamma::new(4.0, 2.5).unwrap());
    let sev = ok(Dist::from_json(JsValue::from_str(
        &native.to_json().unwrap(),
    )));
    let build = |h: f64, k: u32| {
        ok(fft(
            &n,
            &sev,
            object(&[("step", h.into()), ("points", k.into())]),
        ))
    };
    let g = build(4.0, 512);
    assert_eq!(g.validation_passes(), Some(false));
    assert_eq!(
        g.validation_flags().unwrap(),
        ["SEV_MEAN", "SEV_CV", "SEV_SKEW", "AGG_MEAN", "AGG_CV"]
    );
    assert!(g.validation_description().unwrap().contains("SEV_CV"));
    let fine = build(0.5, 2048);
    assert_eq!(fine.validation_passes(), Some(true));
    assert!(fine.validation_flags().unwrap().is_empty());
    let auto = ok(fft(&n, &sev, JsValue::UNDEFINED));
    assert!(auto.validation_description().is_some());
}
