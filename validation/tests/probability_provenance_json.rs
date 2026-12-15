//! The provenance record as a JSON document of its own (#1321), through the
//! public API: a full record and an empty one read back equal, the largest
//! random number seed is exact, a missing optional key reads as `null`, and
//! malformed documents are refused.

use prospicio_prob::Provenance;
use prospicio_prob::provenance::{InputHasher, SIM_INDEX_SCHEME};

fn full() -> Provenance {
    Provenance::new("collective")
        .param("layer", "1m xs 1m")
        .param("layer", "2m xs 2m")
        .seed(u64::MAX, SIM_INDEX_SCHEME)
        .version("prospicio-aggregate", "0.6.0")
        .input_hash(InputHasher::new().str("events").finish())
}

#[test]
fn a_record_reads_back_equal_and_writes_the_same_text() {
    for p in [full(), Provenance::new("x")] {
        let text = p.to_json();
        let back = Provenance::from_json(&text).unwrap();
        assert_eq!(back, p);
        assert_eq!(back.to_json(), text);
    }
    // Both parameters named `layer` are kept, in order.
    let back = Provenance::from_json(&full().to_json()).unwrap();
    assert_eq!(back.parameters[0], ("layer".into(), "1m xs 1m".into()));
    assert_eq!(back.parameters[1], ("layer".into(), "2m xs 2m".into()));
}

#[test]
fn the_largest_random_number_seed_is_exact() {
    let text = full().to_json();
    assert!(text.contains(r#""seed":"18446744073709551615""#), "{text}");
    assert_eq!(Provenance::from_json(&text).unwrap().seed, Some(u64::MAX));
}

#[test]
fn a_missing_optional_key_reads_as_null() {
    let head = r#""format": "risk_rs.provenance", "format_version": 1, "model": "m",
        "parameters": [], "versions": [["prospicio-prob", "0.6.0"]]"#;
    let missing = Provenance::from_json(&format!("{{{head}}}")).unwrap();
    let null = Provenance::from_json(&format!(
        r#"{{{head}, "seed": null, "stream_scheme": null, "samplers": null, "input_hash": null}}"#
    ))
    .unwrap();
    assert_eq!(missing, null);
    assert_eq!(missing.seed, None);
    assert_eq!(missing.samplers, None);
}

#[test]
fn malformed_documents_are_refused() {
    let text = full().to_json();
    for bad in [
        "not json".to_string(),
        text.replace("risk_rs.provenance", "risk_rs.predictive_distribution"),
        text.replace(r#""format_version":1"#, r#""format_version":0"#),
        text.replace(r#""format_version":1"#, r#""format_version":2"#),
        text.replace(r#""format_version":1,"#, ""),
        text.replace(
            r#"[["gamma","#,
            r#"[["zeta","z"],["gamma","#,
        ),
        text.replace(r#"["layer","1m xs 1m"]"#, r#"["layer",1]"#),
    ] {
        assert_ne!(bad, text);
        assert!(Provenance::from_json(&bad).is_err(), "{bad}");
    }
}
