//! [`Provenance`] as a JSON document of its own: [`to_json`] and
//! [`from_json`], so a record can be kept apart from the draws it
//! describes (#1321).
//!
//! The document is the object that the predictive distribution document
//! nests under `provenance` (and the Arrow IPC file under its
//! `risk_rs.provenance` metadata key), with `format` and `format_version`
//! added at the top:
//!
//! ```json
//! {"format": "risk_rs.provenance", "format_version": 1,
//!  "model": "odp_bootstrap", "parameters": [["n_sims", "10000"]],
//!  "seed": "42", "stream_scheme": "chacha20/sim-index/v1",
//!  "samplers": [["gamma", "marsaglia-tsang/2026-10"]],
//!  "versions": [["prospicio-prob", "0.6.0"]], "input_hash": null}
//! ```
//!
//! The nested object does not carry the two envelope keys, so documents
//! saved before this one existed keep their text. A record with a known
//! [`Provenance::build`] adds `"build": "git:..."`; one without writes no
//! such key.
//!
//! [`to_json`]: Provenance::to_json
//! [`from_json`]: Provenance::from_json

use prospicio_core::{Error, Result};
use serde_json::Value;

use crate::predictive_json::{provenance_record, provenance_to_json};
use crate::provenance::Provenance;
use crate::serial::json::{format_version, object};

/// Value of the `format` field.
const FORMAT: &str = "risk_rs.provenance";
/// The format version this build writes and the newest it reads.
const FORMAT_VERSION: u64 = 1;

impl Provenance {
    /// This record as a JSON document of its own (`risk_rs.provenance`,
    /// version 1): the object the predictive distribution document nests,
    /// with `format` and `format_version` added. The random number seed is
    /// written as a decimal string, so every `u64` is exact;
    /// [`from_json`](Self::from_json) reads the document back to an equal
    /// record.
    ///
    /// ```
    /// use prospicio_prob::Provenance;
    /// use prospicio_prob::provenance::SIM_INDEX_SCHEME;
    ///
    /// let p = Provenance::new("odp_bootstrap")
    ///     .param("n_sims", 10_000)
    ///     .seed(u64::MAX, SIM_INDEX_SCHEME);
    /// let text = p.to_json();
    /// assert!(text.contains("\"seed\":\"18446744073709551615\""));
    /// assert_eq!(Provenance::from_json(&text).unwrap(), p);
    /// ```
    pub fn to_json(&self) -> String {
        let mut doc = provenance_to_json(self);
        let map = doc
            .as_object_mut()
            .expect("the provenance object is a JSON object");
        map.insert("format".into(), Value::from(FORMAT));
        map.insert("format_version".into(), Value::from(FORMAT_VERSION));
        serde_json::to_string(&doc).expect("a JSON value serializes")
    }

    /// Reads a document written by [`to_json`](Self::to_json). A missing
    /// or `null` optional key (`seed`, `stream_scheme`, `samplers`,
    /// `input_hash`, `build`) reads as not recorded.
    ///
    /// # Errors
    ///
    /// [`Error::Data`] for text that is not JSON, another `format`, a
    /// `format_version` that is missing, 0 or newer than 1, a random number
    /// seed that is not a `u64` (in a string, as written, or a JSON
    /// number), samplers not strictly sorted
    /// by family, or a `parameters` or `versions` entry that is not a pair
    /// of strings.
    pub fn from_json(text: &str) -> Result<Self> {
        Self::read_record(text, false)
    }

    pub(crate) fn read_record(text: &str, leaf: bool) -> Result<Self> {
        let bad = |msg: String| Error::Data(format!("provenance JSON: {msg}"));
        let doc: Value =
            serde_json::from_str(text).map_err(|e| bad(format!("not a JSON document: {e}")))?;
        let inner = |e: Error| match e {
            Error::Data(msg) => bad(msg),
            other => other,
        };
        let top = object(&doc, "document").map_err(inner)?;
        if top.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err(bad(format!("format is not {FORMAT:?}")));
        }
        format_version(top, FORMAT_VERSION).map_err(inner)?;
        provenance_record(&doc, leaf).map_err(bad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::{InputHasher, SIM_INDEX_SCHEME};

    fn full() -> Provenance {
        Provenance::new("collective")
            .param("layer", "1m xs 1m")
            .param("layer", "2m xs 2m")
            .param("note", "a \"quoted\" value")
            .seed(u64::MAX, SIM_INDEX_SCHEME)
            .version("prospicio-aggregate", "0.6.0")
            .input_hash(InputHasher::new().str("events").finish())
    }

    #[test]
    fn round_trips_a_full_record_and_an_empty_one() {
        for p in [full(), Provenance::new("x")] {
            let text = p.to_json();
            let back = Provenance::from_json(&text).unwrap();
            assert_eq!(back, p);
            assert_eq!(back.to_json(), text);
        }
        let empty: Value = serde_json::from_str(&Provenance::new("x").to_json()).unwrap();
        for key in ["seed", "stream_scheme", "samplers", "input_hash"] {
            assert_eq!(empty[key], Value::Null, "{key}");
        }
        assert_eq!(empty["format"], "risk_rs.provenance");
        assert_eq!(empty["format_version"], 1);
    }

    #[test]
    fn keeps_the_largest_random_number_seed_exactly() {
        let text = full().to_json();
        assert!(text.contains("\"seed\":\"18446744073709551615\""), "{text}");
        assert_eq!(Provenance::from_json(&text).unwrap().seed, Some(u64::MAX));
    }

    #[test]
    fn missing_optional_keys_read_as_null_ones() {
        let missing = r#"{"format": "risk_rs.provenance", "format_version": 1,
            "model": "m", "parameters": [["a", "1"]], "versions": [["prospicio-prob", "0.6.0"]]}"#;
        let null = r#"{"format": "risk_rs.provenance", "format_version": 1,
            "model": "m", "parameters": [["a", "1"]], "versions": [["prospicio-prob", "0.6.0"]],
            "seed": null, "stream_scheme": null, "samplers": null, "input_hash": null}"#;
        let a = Provenance::from_json(missing).unwrap();
        assert_eq!(a, Provenance::from_json(null).unwrap());
        assert_eq!(
            (a.seed, a.stream_scheme, a.samplers, a.input_hash),
            (None, None, None, None)
        );
    }

    #[test]
    fn refuses_other_documents() {
        let text = full().to_json();
        let edit = |f: &dyn Fn(&mut serde_json::Map<String, Value>)| {
            let mut doc: Value = serde_json::from_str(&text).unwrap();
            f(doc.as_object_mut().unwrap());
            doc.to_string()
        };
        let bad = [
            "not json".to_string(),
            "[1, 2]".to_string(),
            edit(&|m| {
                m.insert("format".into(), "risk_rs.predictive_distribution".into());
            }),
            edit(&|m| {
                m.remove("format");
            }),
            edit(&|m| {
                m.insert("format_version".into(), 0.into());
            }),
            edit(&|m| {
                m.insert("format_version".into(), 2.into());
            }),
            edit(&|m| {
                m.remove("format_version");
            }),
            edit(&|m| {
                m.insert(
                    "samplers".into(),
                    serde_json::json!([["gamma", "a"], ["beta", "b"]]),
                );
            }),
            edit(&|m| {
                m.insert("parameters".into(), serde_json::json!([["n_sims", 10000]]));
            }),
            edit(&|m| {
                m.insert("seed".into(), serde_json::json!(-42));
            }),
            edit(&|m| {
                m.insert("seed".into(), "18446744073709551616".into());
            }),
            edit(&|m| {
                m.remove("model");
            }),
        ];
        for doc in bad {
            match Provenance::from_json(&doc) {
                Err(Error::Data(msg)) => assert!(msg.starts_with("provenance JSON: "), "{msg}"),
                other => panic!("{doc}: {other:?}"),
            }
        }
    }
}
