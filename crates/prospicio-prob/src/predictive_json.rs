//! [`PredictiveDistribution`] as a JSON document: [`to_json`] and
//! [`from_json`], for saving a distribution without the `arrow` feature
//! and for Python's `pickle` (#978).
//!
//! The document holds the dimension names, each component's key and the
//! provenance in the same JSON forms as the Arrow IPC file's metadata
//! (`crate::ipc`, the `arrow` feature), and the draws simulation-major.
//! Numbers round-trip bit for bit.
//!
//! ```json
//! {"format": "risk_rs.predictive_distribution", "format_version": 1,
//!  "dims": ["lob"], "components": [[{"text": "motor"}]],
//!  "provenance": {"model": "…", …}, "n_sims": 2, "draws": [1.0, 2.0]}
//! ```
//!
//! [`to_json`]: PredictiveDistribution::to_json
//! [`from_json`]: PredictiveDistribution::from_json

use prospicio_core::{Error, Grain, Month, Period, Result};
use serde_json::{Value, json};

use crate::predictive::{ComponentKey, KeyValue, PredictiveDistribution};
use crate::provenance::Provenance;

/// Value of the `format` field.
const FORMAT: &str = "risk_rs.predictive_distribution";
/// The format version this build writes and the newest it reads.
const FORMAT_VERSION: u64 = 1;

impl PredictiveDistribution {
    /// This distribution as a JSON document;
    /// [`from_json`](Self::from_json) reads it back to an equal
    /// distribution, draws, keys and provenance bit for bit.
    ///
    /// ```
    /// use prospicio_prob::PredictiveDistribution;
    /// use prospicio_prob::predictive::KeyValue;
    /// use prospicio_prob::provenance::Provenance;
    ///
    /// let pd = PredictiveDistribution::from_draws(
    ///     vec!["lob".into()],
    ///     vec![vec![KeyValue::Text("motor".into())], vec![KeyValue::Text("home".into())]],
    ///     vec![1.0, 2.0, 0.1, 0.3],
    ///     Provenance::new("example"),
    /// )
    /// .unwrap();
    /// let back = PredictiveDistribution::from_json(&pd.to_json()).unwrap();
    /// assert_eq!(back.draw_matrix(), pd.draw_matrix());
    /// assert_eq!(back.components(), pd.components());
    /// ```
    pub fn to_json(&self) -> String {
        let doc = json!({
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "dims": self.dims(),
            "components": self
                .components()
                .iter()
                .map(|key| Value::Array(key.iter().map(key_value_to_json).collect()))
                .collect::<Vec<_>>(),
            "provenance": provenance_to_json(self.provenance()),
            "n_sims": self.n_sims(),
            "draws": self.draw_matrix(),
        });
        serde_json::to_string(&doc).expect("a JSON value serializes")
    }

    /// Reads a document written by [`to_json`](Self::to_json). Fails on
    /// malformed JSON, another format, a newer format version, or data
    /// that [`from_draws`](Self::from_draws) refuses.
    pub fn from_json(text: &str) -> Result<Self> {
        let bad = |msg: String| Error::Data(format!("predictive distribution JSON: {msg}"));
        let doc: Value =
            serde_json::from_str(text).map_err(|e| bad(format!("not a JSON document: {e}")))?;
        if doc.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err(bad(format!("format is not {FORMAT:?}")));
        }
        let top = doc
            .as_object()
            .ok_or_else(|| bad("not a JSON object".into()))?;
        crate::serial::json::format_version(top, FORMAT_VERSION).map_err(|e| match e {
            Error::Data(msg) => bad(msg),
            e => e,
        })?;
        let dims: Vec<String> = doc
            .get("dims")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().map(|d| d.as_str().map(String::from)).collect())
            .ok_or_else(|| bad("dims is not an array of strings".into()))?;
        let components: Vec<ComponentKey> = doc
            .get("components")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("components is not an array".into()))?
            .iter()
            .map(component_key_from_json)
            .collect::<std::result::Result<_, _>>()
            .map_err(bad)?;
        let provenance = provenance_from_json(
            doc.get("provenance")
                .ok_or_else(|| bad("no provenance".into()))?,
        )
        .map_err(bad)?;
        let draws: Vec<f64> = doc
            .get("draws")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().map(Value::as_f64).collect())
            .ok_or_else(|| bad("draws is not an array of numbers".into()))?;
        let n_sims = doc.get("n_sims").and_then(Value::as_u64);
        if n_sims
            .and_then(|n| usize::try_from(n).ok())
            .and_then(|n| n.checked_mul(components.len()))
            != Some(draws.len())
        {
            return Err(bad(
                "n_sims times the components is not the number of draws".into(),
            ));
        }
        PredictiveDistribution::from_draws(dims, components, draws, provenance)
    }
}

/// Spelled out rather than taken from `Grain`'s `Display`, so the file
/// format cannot change with it.
fn grain_code(grain: Grain) -> &'static str {
    match grain {
        Grain::Month => "M",
        Grain::Quarter => "Q",
        Grain::Semester => "S",
        Grain::Year => "Y",
    }
}

pub(crate) fn key_value_to_json(v: &KeyValue) -> Value {
    match v {
        KeyValue::Int(i) => json!({ "int": i }),
        KeyValue::Text(s) => json!({ "text": s }),
        KeyValue::Period(p) => json!({ "period": {
            "start": p.start().to_string(),
            "grain": grain_code(p.grain()),
        }}),
    }
}

pub(crate) fn component_key_from_json(v: &Value) -> std::result::Result<ComponentKey, String> {
    v.as_array()
        .ok_or_else(|| String::from("a component key is not an array"))?
        .iter()
        .map(key_value_from_json)
        .collect()
}

fn key_value_from_json(v: &Value) -> std::result::Result<KeyValue, String> {
    let bad = || format!("{v} is not a key value");
    let obj = v.as_object().filter(|o| o.len() == 1).ok_or_else(bad)?;
    let (tag, inner) = obj.iter().next().ok_or_else(bad)?;
    match tag.as_str() {
        "int" => inner.as_i64().map(KeyValue::Int).ok_or_else(bad),
        "text" => inner
            .as_str()
            .map(|s| KeyValue::Text(s.into()))
            .ok_or_else(bad),
        "period" => {
            let start = inner.get("start").and_then(Value::as_str).ok_or_else(bad)?;
            let grain = match inner.get("grain").and_then(Value::as_str) {
                Some("M") => Grain::Month,
                Some("Q") => Grain::Quarter,
                Some("S") => Grain::Semester,
                Some("Y") => Grain::Year,
                _ => return Err(bad()),
            };
            let (year, month) = start.rsplit_once('-').ok_or_else(bad)?;
            let month = Month::new(
                year.parse().map_err(|_| bad())?,
                month.parse().map_err(|_| bad())?,
            )
            .map_err(|_| bad())?;
            let period = Period::containing(month, grain);
            if period.start() != month {
                return Err(format!(
                    "period start {start} is not the first month of a {grain} period"
                ));
            }
            Ok(KeyValue::Period(period))
        }
        _ => Err(bad()),
    }
}

fn pairs_to_json(pairs: &[(String, String)]) -> Value {
    pairs.iter().map(|(k, v)| json!([k, v])).collect()
}

fn pairs_from_json(
    v: Option<&Value>,
    what: &str,
) -> std::result::Result<Vec<(String, String)>, String> {
    let bad = || format!("provenance {what} is not an array of [name, value]");
    v.and_then(Value::as_array)
        .ok_or_else(bad)?
        .iter()
        .map(|pair| match pair.as_array().map(Vec::as_slice) {
            Some([Value::String(k), Value::String(v)]) => Ok((k.clone(), v.clone())),
            _ => Err(bad()),
        })
        .collect()
}

pub(crate) fn provenance_to_json(p: &Provenance) -> Value {
    let mut v = json!({
        "model": p.model,
        "parameters": pairs_to_json(&p.model_parameters()),
        "seed": p.seed.map(|s| s.to_string()),
        "stream_scheme": p.stream_scheme,
        "samplers": p.samplers.as_deref().map(pairs_to_json),
        "versions": pairs_to_json(&p.versions),
        "input_hash": p.input_hash,
    });
    // Written only when known, so a record without a build writes the text
    // it wrote before the field existed (#1323).
    let sources = p.source_records();
    if !sources.is_empty() {
        v["sources"] = Value::Array(sources.iter().map(provenance_to_json).collect());
    }
    if let Some(build) = &p.build {
        v.as_object_mut()
            .expect("the provenance object is a JSON object")
            .insert("build".into(), Value::from(build.as_str()));
    }
    v
}

pub(crate) fn provenance_from_json(v: &Value) -> std::result::Result<Provenance, String> {
    provenance_record(v, false)
}

/// Source entries must be complete, flat input records. Reject malformed
/// data here, before a missing stream could make a pairing look independent.
pub(crate) fn provenance_record(v: &Value, leaf: bool) -> std::result::Result<Provenance, String> {
    let optional_str = |name: &str| -> std::result::Result<Option<String>, String> {
        match v.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(_) => Err(format!("provenance {name} is not a string")),
        }
    };
    let model = v
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| String::from("provenance has no model"))?
        .to_string();
    // Written as a string of decimal digits (no sign, no leading zeros:
    // the string must be the one the writer gives back); a JSON number
    // that is a `u64` is read too, as every document's reader takes it
    // (`docs/architecture.md`, "Random number seeds in documents").
    let seed = match v.get("seed") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(
            s.parse::<u64>()
                .ok()
                .filter(|n| n.to_string() == *s)
                .ok_or_else(|| format!("provenance seed {s:?} is not a u64"))?,
        ),
        Some(n) => Some(
            n.as_u64()
                .ok_or_else(|| format!("provenance seed {n} is not a u64"))?,
        ),
    };
    // Absent from files written before samplers were recorded
    // (2026-10-08). Families must be strictly increasing, one id each, as
    // written, so that records equal as sets compare equal in
    // `Provenance::replays_same_draws`.
    let samplers = match v.get("samplers") {
        None | Some(Value::Null) => None,
        Some(s) => {
            let pairs = pairs_from_json(Some(s), "samplers")?;
            if !pairs.windows(2).all(|w| w[0].0 < w[1].0) {
                return Err(String::from(
                    "provenance samplers are not sorted by family, one id per family",
                ));
            }
            Some(pairs)
        }
    };
    let parameters = pairs_from_json(v.get("parameters"), "parameters")?
        .into_iter()
        .map(|(name, value)| crate::provenance::stored_parameter(name, value))
        .collect();
    let sources = match v.get("sources") {
        None => Vec::new(),
        Some(_) if leaf => return Err("a source cannot contain another source".into()),
        Some(Value::Array(items)) if !items.is_empty() => items
            .iter()
            .map(|item| {
                provenance_record(item, true).map_err(|e| format!("invalid provenance source: {e}"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?,
        _ => return Err("sources must be a non-empty array of provenance records".into()),
    };
    Ok(Provenance {
        model,
        parameters,
        seed,
        stream_scheme: optional_str("stream_scheme")?,
        samplers,
        versions: pairs_from_json(v.get("versions"), "versions")?,
        input_hash: optional_str("input_hash")?,
        // Absent from records without a known build and from files written
        // before the field (#1323).
        build: optional_str("build")?,
    }
    .sources(sources))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::{InputHasher, SIM_INDEX_SCHEME};

    fn sample() -> PredictiveDistribution {
        let q = |y, m| Period::containing(Month::new(y, m).unwrap(), Grain::Quarter);
        PredictiveDistribution::from_draws(
            vec!["lob".into(), "origin".into(), "layer".into()],
            vec![
                vec!["Auto".into(), q(2020, 1).into(), 1.into()],
                vec!["Auto".into(), q(2020, 4).into(), 1.into()],
                vec!["Home".into(), Period::year(2019).into(), 2.into()],
            ],
            vec![
                1.0,
                0.1 + 0.2,
                -0.0,
                f64::MIN_POSITIVE,
                5e-324,
                6.25,
                7.0,
                f64::MAX,
                9.0e12,
                std::f64::consts::PI,
                11.0,
                -12.5,
            ],
            Provenance::new("test")
                .param("note", "a \"quoted\" value")
                .seed(u64::MAX, SIM_INDEX_SCHEME)
                .input_hash(InputHasher::new().str("tri").finish()),
        )
        .unwrap()
    }

    #[test]
    fn round_trips_bit_for_bit() {
        let pd = sample();
        let back = PredictiveDistribution::from_json(&pd.to_json()).unwrap();
        assert_eq!(back.dims(), pd.dims());
        assert_eq!(back.components(), pd.components());
        assert_eq!(back.n_sims(), pd.n_sims());
        let bits = |p: &PredictiveDistribution| -> Vec<u64> {
            p.draw_matrix().iter().map(|x| x.to_bits()).collect()
        };
        assert_eq!(bits(&back), bits(&pd));
        assert_eq!(back.provenance(), pd.provenance());
        assert_eq!(back.to_json(), pd.to_json());
    }

    /// The standalone provenance document (#1321) left the nested object
    /// as it was: no envelope keys, and the predictive document's text is
    /// the one written before it existed (the crate version and the sampler
    /// ids are this build's).
    #[test]
    fn the_nested_provenance_is_the_standalone_document_without_its_envelope() {
        let pd = sample();
        let doc: Value = serde_json::from_str(&pd.to_json()).unwrap();
        let mut standalone: Value = serde_json::from_str(&pd.provenance().to_json()).unwrap();
        let envelope = standalone.as_object_mut().unwrap();
        assert_eq!(envelope.remove("format"), Some("risk_rs.provenance".into()));
        assert_eq!(envelope.remove("format_version"), Some(1.into()));
        assert_eq!(doc["provenance"], standalone);

        let before = format!(
            concat!(
                r#"{{"components":[[{{"text":"Auto"}},{{"period":{{"grain":"Q","start":"2020-01"}}}},{{"int":1}}],"#,
                r#"[{{"text":"Auto"}},{{"period":{{"grain":"Q","start":"2020-04"}}}},{{"int":1}}],"#,
                r#"[{{"text":"Home"}},{{"period":{{"grain":"Y","start":"2019-01"}}}},{{"int":2}}]],"#,
                r#""dims":["lob","origin","layer"],"#,
                r#""draws":[1.0,0.30000000000000004,-0.0,2.2250738585072014e-308,5e-324,6.25,7.0,"#,
                r#"1.7976931348623157e+308,9000000000000.0,3.141592653589793,11.0,-12.5],"#,
                r#""format":"risk_rs.predictive_distribution","format_version":1,"n_sims":4,"#,
                r#""provenance":{{"input_hash":"blake3:d6a6a9c1554558c074153a6de420d5bcbdda9983276f2df0a45ed8e93d3abd04","#,
                r#""model":"test","parameters":[["note","a \"quoted\" value"]],"#,
                r#""samplers":[["gamma","{sampler}"],["hawkes_event_set","{hawkes}"]],"#,
                r#""seed":"18446744073709551615","#,
                r#""stream_scheme":"chacha20/sim-index/v1","versions":[["prospicio-prob","{version}"]]}}}}"#,
            ),
            sampler = crate::provenance::GAMMA_SAMPLER,
            hawkes = crate::provenance::HAWKES_EVENT_SET_SAMPLER,
            version = env!("CARGO_PKG_VERSION"),
        );
        assert_eq!(pd.to_json(), before);
    }

    /// `==` leaves the build out, so each round trip compares it on its
    /// own: through the predictive document and the standalone one, with
    /// and without a build. The key is written only when known (#1323).
    #[test]
    fn the_build_round_trips_and_is_written_only_when_known() {
        let hex = "0123456789abcdef0123456789abcdef01234567";
        for build in [None, Some(format!("git:{hex}"))] {
            let base = sample();
            let mut p = base.provenance().clone();
            p.build = build.clone();
            let pd = PredictiveDistribution::from_draws(
                base.dims().to_vec(),
                base.components().to_vec(),
                base.draw_matrix().to_vec(),
                p.clone(),
            )
            .unwrap();
            let text = pd.to_json();
            assert_eq!(text.contains("\"build\""), build.is_some(), "{text}");
            let back = PredictiveDistribution::from_json(&text).unwrap();
            assert_eq!(back.provenance().build, build);
            assert_eq!(back.to_json(), text);

            let standalone = p.to_json();
            assert_eq!(standalone.contains("\"build\""), build.is_some());
            let back = Provenance::from_json(&standalone).unwrap();
            assert_eq!(back.build, build);
            assert_eq!(back.to_json(), standalone);
        }
        let null = sample()
            .to_json()
            .replace("\"model\":", "\"build\":null,\"model\":");
        let back = PredictiveDistribution::from_json(&null).unwrap();
        assert_eq!(back.provenance().build, None);
        let number = sample()
            .to_json()
            .replace("\"model\":", "\"build\":1,\"model\":");
        assert!(PredictiveDistribution::from_json(&number).is_err());
    }

    #[test]
    fn refuses_other_documents() {
        let text = sample().to_json();
        for bad in [
            "not json".to_string(),
            text.replace("risk_rs.predictive_distribution", "risk_rs.distribution"),
            text.replace("\"format_version\":1", "\"format_version\":2"),
            text.replace("\"n_sims\":4", "\"n_sims\":5"),
        ] {
            assert!(PredictiveDistribution::from_json(&bad).is_err(), "{bad}");
        }
    }
}
