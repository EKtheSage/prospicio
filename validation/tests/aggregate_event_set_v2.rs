//! Version 2 of the event set document (#1322): the stream scheme and the
//! crate versions that drew the years, and the random number seed written
//! as a string so that it stays exact above 2^53.

use prospicio_aggregate::{EventSet, Layer, Tower, simulate_events};
use prospicio_prob::provenance::SIM_INDEX_SCHEME;
use prospicio_prob::{Lognormal, Poisson};
use serde_json::Value;

fn doc(e: &EventSet) -> Value {
    serde_json::from_str(&e.to_json()).unwrap()
}

#[test]
fn a_simulated_set_keeps_its_stream_scheme_and_versions_through_the_document() {
    let freq = Poisson::new(3.0).unwrap();
    let sev = Lognormal::from_mean_cv(100.0, 1.0).unwrap();
    let events = simulate_events(&freq, &sev, 50, 11).unwrap();
    // Recorded as the provenance of its results records them.
    let provenance = events.totals().unwrap().provenance().clone();
    assert_eq!(events.stream_scheme(), provenance.stream_scheme.as_deref());
    assert_eq!(events.stream_scheme(), Some(SIM_INDEX_SCHEME));
    assert_eq!(events.versions(), Some(&provenance.versions[..]));

    let d = doc(&events);
    assert_eq!(d["format_version"], 2);
    assert_eq!(d["stream_scheme"], SIM_INDEX_SCHEME);
    assert_eq!(d["versions"][1][0], "prospicio-aggregate");
    assert_eq!(d["seed"], "11");
    let back = EventSet::from_json(&events.to_json()).unwrap();
    assert_eq!(back, events);
    assert_eq!(back.stream_scheme(), events.stream_scheme());
    assert_eq!(back.versions(), events.versions());
}

#[test]
fn years_from_elsewhere_record_neither() {
    let e = EventSet::from_years(vec![vec![1.0], vec![]], 3).unwrap();
    assert_eq!((e.stream_scheme(), e.versions()), (None, None));
    let d = doc(&e);
    assert!(d["stream_scheme"].is_null() && d["versions"].is_null());
    assert_eq!(EventSet::from_json(&e.to_json()).unwrap(), e);
}

#[test]
fn a_seed_above_2_pow_53_round_trips_exactly() {
    // 2^53 + 1 is the first integer an f64 (and so JavaScript's JSON.parse)
    // cannot hold: written as a string, it comes back as itself.
    let seed = (1u64 << 53) + 1;
    let e = EventSet::from_years(vec![vec![1.0, 2.0]], seed).unwrap();
    assert_eq!(doc(&e)["seed"], "9007199254740993");
    assert_eq!(EventSet::from_json(&e.to_json()).unwrap().seed(), seed);
    let top = EventSet::from_years(vec![vec![1.0]], u64::MAX).unwrap();
    assert_eq!(EventSet::from_json(&top.to_json()).unwrap().seed(), u64::MAX);
}

/// The document of `e` with `key` set to `value`.
fn with(e: &EventSet, key: &str, value: Value) -> String {
    let mut d = doc(e);
    d[key] = value;
    d.to_string()
}

#[test]
fn a_seed_written_as_a_json_number_still_reads() {
    let e = EventSet::from_years(vec![vec![1.0, 2.0], vec![3.0]], 42).unwrap();
    // A version 1 document as version 1 wrote it: no stream scheme or
    // versions, the seed a JSON number.
    let mut v1 = doc(&e);
    let top = v1.as_object_mut().unwrap();
    top.remove("stream_scheme");
    top.remove("versions");
    top.insert("format_version".into(), Value::from(1));
    top.insert("seed".into(), Value::from(42u64));
    assert_eq!(EventSet::from_json(&v1.to_string()).unwrap(), e);
    // A version 2 reader takes a number too, as the rule for every
    // document says.
    let read = EventSet::from_json(&with(&e, "seed", Value::from(42u64))).unwrap();
    assert_eq!(read, e);
}

#[test]
fn a_seed_that_is_not_a_u64_is_refused() {
    let e = EventSet::from_years(vec![vec![1.0]], 1).unwrap();
    for bad in [
        Value::from("18446744073709551616"), // 2^64
        Value::from("-1"),
        Value::from("1.5"),
        Value::from(""),
        Value::from(" 1"),
        // Not the string the writer gives back: a sign or leading zeros.
        Value::from("+1"),
        Value::from("01"),
        Value::from(-1),
        Value::from(1.5),
        Value::Null,
    ] {
        let err = EventSet::from_json(&with(&e, "seed", bad.clone()))
            .expect_err("the seed is refused")
            .to_string();
        assert!(err.contains("\"seed\""), "{bad}: {err}");
    }
}

#[test]
fn version_2_checks_the_new_keys() {
    let e = EventSet::from_years(vec![vec![1.0]], 1).unwrap();
    // In version 2 a stream scheme that is not a string, or versions that
    // are not pairs of strings, are refused.
    assert!(EventSet::from_json(&with(&e, "stream_scheme", Value::from(1))).is_err());
    let not_pairs = serde_json::json!([["prospicio-prob"]]);
    assert!(EventSet::from_json(&with(&e, "versions", not_pairs.clone())).is_err());
    // A version 2 document needs both keys, null when not recorded.
    let mut missing = doc(&e);
    missing.as_object_mut().unwrap().remove("versions");
    assert!(EventSet::from_json(&missing.to_string()).is_err());
}

#[test]
fn a_newer_version_is_refused() {
    let e = EventSet::from_years(vec![vec![1.0]], 1).unwrap();
    let err = EventSet::from_json(&with(&e, "format_version", Value::from(99)))
        .expect_err("version 99 is newer than this build")
        .to_string();
    assert!(err.contains("format_version 99; this build reads 1 to"), "{err}");
}

#[test]
fn the_provenance_reader_takes_the_seed_in_either_form() {
    use prospicio_prob::Provenance;
    let p = Provenance::new("m").seed((1 << 53) + 1, SIM_INDEX_SCHEME);
    let mut d: Value = serde_json::from_str(&p.to_json()).unwrap();
    assert_eq!(d["seed"], "9007199254740993");
    d["seed"] = Value::from(42u64);
    assert_eq!(Provenance::from_json(&d.to_string()).unwrap().seed, Some(42));
    d["seed"] = Value::from(-1);
    assert!(Provenance::from_json(&d.to_string()).is_err());
    d["seed"] = Value::from("+42");
    assert!(Provenance::from_json(&d.to_string()).is_err());
    d["seed"] = Value::from("042");
    assert!(Provenance::from_json(&d.to_string()).is_err());
    d["seed"] = Value::from(1.5);
    assert!(Provenance::from_json(&d.to_string()).is_err());
}

fn simulated(seed: u64) -> EventSet {
    let freq = Poisson::new(3.0).unwrap();
    let sev = Lognormal::from_mean_cv(100.0, 1.0).unwrap();
    simulate_events(&freq, &sev, 20, seed).unwrap()
}

#[test]
fn a_merge_keeps_them_only_when_both_sets_agree() {
    let a = simulated(5);
    let both = a.merge(&simulated(6)).unwrap();
    assert_eq!(both.stream_scheme(), Some(SIM_INDEX_SCHEME));
    assert_eq!(both.versions(), a.versions());
    // Years from elsewhere record neither, so the merge records neither,
    // whichever side they are on.
    let elsewhere = EventSet::from_years(vec![vec![1.0]; 20], 5).unwrap();
    for m in [a.merge(&elsewhere).unwrap(), elsewhere.merge(&a).unwrap()] {
        assert_eq!((m.stream_scheme(), m.versions()), (None, None));
    }
}

#[test]
fn a_results_amounts_clear_them() {
    // A tower's ceded losses are amounts computed from the draws, not
    // draws: the set of them records no stream scheme or versions, as it
    // records no samplers.
    let a = simulated(5);
    let layer = Layer::xol("50x50", 50.0, 50.0).unwrap();
    let ceded = Tower::new(vec![layer])
        .unwrap()
        .ceded_events(&a, &["50x50"])
        .unwrap();
    assert_eq!(ceded.samplers(), None);
    assert_eq!((ceded.stream_scheme(), ceded.versions()), (None, None));
}

#[test]
fn a_set_drawn_by_hand_in_this_build_records_them() {
    let drawn = EventSet::from_years(vec![vec![1.0]], 2)
        .unwrap()
        .drawn_by_this_build();
    let sim = simulated(2);
    assert_eq!(drawn.samplers(), sim.samplers());
    assert_eq!(drawn.stream_scheme(), sim.stream_scheme());
    assert_eq!(drawn.versions(), sim.versions());
    // Its results' provenance names the set's stream scheme.
    let p = drawn.totals().unwrap().provenance().clone();
    assert_eq!(p.stream_scheme.as_deref(), Some(SIM_INDEX_SCHEME));
}
