//! Merged runs record all the original input streams (#1395).

use prospicio_aggregate::EventSet;
use prospicio_prob::{
    PredictiveDistribution, Provenance, portfolio::Pairing, provenance::SIM_INDEX_SCHEME,
};
use serde_json::{Value, json};

fn years(number: u64) -> EventSet {
    EventSet::from_years(vec![vec![1.0], vec![2.0]], number)
        .unwrap()
        .drawn_by_this_build()
        .with_input_hash(Some(format!("input-{number}")))
}

#[test]
fn merged_sources_are_flat_ordered_and_exact_through_all_documents() {
    let a = years(u64::MAX);
    let b = years((1u64 << 53) + 1);
    let joined = a.merge(&b).unwrap().merge(&a).unwrap();
    assert_eq!(joined.seed(), u64::MAX);
    let expected = joined.sources();
    assert_eq!(expected.len(), 3);
    for (record, input) in expected.iter().zip([&a, &b, &a]) {
        assert_eq!(record.seed, Some(input.seed()));
        assert_eq!(record.stream_scheme.as_deref(), Some(SIM_INDEX_SCHEME));
        assert_eq!(record.samplers.as_deref(), input.samplers());
        assert_eq!(record.versions.as_slice(), input.versions().unwrap());
        assert_eq!(record.input_hash.as_deref(), input.input_hash());
        assert!(record.source_records().is_empty());
    }
    assert_eq!(a.merge(&b.merge(&a).unwrap()).unwrap().sources(), expected);
    let text = joined.to_json();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(doc["sources"][0]["seed"], u64::MAX.to_string());
    let restored = EventSet::from_json(&text).unwrap();
    assert_eq!(restored, joined);
    assert_eq!(
        restored
            .with_uniform_times()
            .grouped(72.)
            .unwrap()
            .sources(),
        expected
    );
    let totals = joined.totals().unwrap();
    assert_eq!(totals.provenance().seed, None);
    for p in [
        Provenance::from_json(&totals.provenance().to_json()).unwrap(),
        PredictiveDistribution::from_json(&totals.to_json())
            .unwrap()
            .provenance()
            .clone(),
        Provenance::new("applied").draws_from(totals.provenance()),
    ] {
        assert_eq!(p.source_records(), expected);
        assert!(p.replays_same_draws(totals.provenance()));
    }
    #[cfg(feature = "arrow")]
    {
        let mut bytes = vec![];
        totals.write_ipc(&mut bytes).unwrap();
        let read = PredictiveDistribution::read_ipc(std::io::Cursor::new(bytes)).unwrap();
        assert_eq!(read.provenance().source_records(), expected);
    }
}

#[test]
fn sharing_even_a_later_stream_prevents_independent_pairing() {
    let a = years(17);
    let b = years(55);
    let both = a.merge(&b).unwrap().totals().unwrap();
    let swapped = b.merge(&a).unwrap().totals().unwrap();
    let other = years(19).totals().unwrap();
    let b = b.totals().unwrap();
    assert!(both.provenance().shares_streams(b.provenance()));
    assert!(b.provenance().shares_streams(both.provenance()));
    assert!(!both.provenance().replays_same_draws(b.provenance()));
    assert!(!both.provenance().replays_same_draws(swapped.provenance()));
    assert!(!both.provenance().shares_streams(other.provenance()));
    for parts in [[("both", &both), ("b", &b)], [("b", &b), ("both", &both)]] {
        let error = PredictiveDistribution::join(&parts, "part", Pairing::Independent).unwrap_err();
        assert!(error.to_string().contains("reuses seed 55"), "{error}");
    }
    let combined = PredictiveDistribution::join(
        &[("both", &both), ("other", &other)],
        "part",
        Pairing::Independent,
    )
    .unwrap();
    assert_eq!(
        combined
            .provenance()
            .source_records()
            .iter()
            .map(|p| p.seed.unwrap())
            .collect::<Vec<_>>(),
        [17, 55, 19]
    );
}

#[test]
fn imported_sets_keep_unknown_metadata_and_malformed_sources_are_rejected() {
    let imported = EventSet::from_years(vec![vec![], vec![1.0]], 99).unwrap();
    assert!(!imported.to_json().contains("\"sources\""));
    assert_eq!(EventSet::from_json(&imported.to_json()).unwrap(), imported);
    let mixed = imported.merge(&years(13)).unwrap();
    let src = &mixed.sources()[0];
    assert_eq!(src.seed, Some(99));
    assert_eq!(src.stream_scheme, None);
    assert!(src.versions.is_empty() && src.samplers.is_none());
    let totals = mixed.totals().unwrap();
    assert!(!totals.provenance().replays_same_draws(totals.provenance()));
    let mut doc: Value = serde_json::from_str(&mixed.to_json()).unwrap();
    let original = doc["sources"].clone();
    for malformed in [
        json!("bad"),
        json!([]),
        json!([original[0]]),
        json!([{}, {}]),
        json!([original[1], original[0]]),
    ] {
        doc["sources"] = malformed;
        assert!(EventSet::from_json(&doc.to_string()).is_err());
    }
}

#[test]
fn component_numbers_match_an_independent_blake3_implementation() {
    // Python blake3 with little-endian type and length framing (docs/design/rng.md).
    for (run, labels, expected) in [
        (
            1395,
            &["attritional", "property"][..],
            8_578_253_984_056_555_508,
        ),
        (1395, &["cat"][..], 18_287_528_724_739_682_162),
        (u64::MAX, &["ab", "c"][..], 1_573_094_448_897_504_790),
        (u64::MAX, &["a", "bc"][..], 15_204_397_813_043_134_964),
    ] {
        assert_eq!(Provenance::derive_seed(run, labels), expected);
    }
}

#[test]
fn sources_keep_build_ids_but_ignore_them_in_equality_and_reject_bad_documents() {
    let mut a = Provenance::new("cat").seed(55, SIM_INDEX_SCHEME);
    a.build = Some("build-a".into());
    let mut b = a.clone();
    b.build = Some("build-b".into());
    let bundle = |source| Provenance::new("combined").sources(vec![source]);
    let (x, y) = (bundle(a), bundle(b));
    assert_eq!(x, y);
    let restored = Provenance::from_json(&x.to_json()).unwrap();
    assert_eq!(
        restored.source_records()[0].build.as_deref(),
        Some("build-a")
    );
    let mut doc: Value = serde_json::from_str(&x.to_json()).unwrap();
    for bad in ["{".to_string(), x.to_json()] {
        doc["parameters"][0][1] = Value::String(bad);
        assert!(Provenance::from_json(&doc.to_string()).is_err());
    }
}
