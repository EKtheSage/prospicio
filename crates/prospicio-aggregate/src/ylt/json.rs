//! A year loss table as a JSON document: [`YearLossTable::to_json`] and
//! [`YearLossTable::from_json`] (`docs/design/cat-inputs.md`, "Saved loss
//! tables").
//!
//! The document holds what the constructor and the builders take: each
//! row's year (from 1) and loss, the table's number of years, and, only
//! when set, the rows' slots, times and labels and the source hash. An
//! absent key and `null` both read as not set. Numbers round-trip bit for
//! bit; labels are a list of `{"dimension": ..., "values": [...]}` objects,
//! so that their order is kept. Loading rebuilds the table through
//! [`YearLossTable::new`] and the `with_*` builders, so a document they
//! refuse is refused with their message. A table built by
//! [`YearLossTable::from_negative_losses`] holds its losses with the sign
//! flipped, as a table built by `new` from those losses, so its document
//! needs no flag for it.
//!
//! Version 2 (#1383) added `"occurrence_ids"`, one per row: a whole number
//! below 2^53 or `null` for a row that is an occurrence of its own. The
//! writer stamps the oldest version that reads the document, so a table
//! without ids is written as version 1, byte for byte as before, and
//! version 2 only with ids; its reader requires the key, which version 1
//! may not hold.
//!
//! ```json
//! {"format": "risk_rs.year_loss_table", "format_version": 1,
//!  "years": [2, 1, 2], "losses": [5.0, 1.0, 7.0], "n_years": 3,
//!  "slots": [9, 1, 3], "times": [0.5, 0.25, 0.75],
//!  "labels": [{"dimension": "peril", "values": ["wind", "quake", "wind"]}],
//!  "source_hash": "blake3:..."}
//! ```

use prospicio_core::{Error, Result};
use prospicio_prob::serial::json::{self, num, object, to_f64};
use serde_json::{Map, Value, json};

use super::YearLossTable;

/// Value of the `format` field.
const FORMAT: &str = "risk_rs.year_loss_table";
/// The format version this build writes and the newest it reads.
const FORMAT_VERSION: u64 = 2;

impl YearLossTable {
    /// The table as a JSON document, `risk_rs.year_loss_table` version 1,
    /// or 2 when the rows carry occurrence ids;
    /// [`from_json`](Self::from_json) reads it back to an equal table,
    /// every number bit for bit.
    ///
    /// ```
    /// use prospicio_aggregate::ylt::YearLossTable;
    ///
    /// let ylt = YearLossTable::new(&[2, 1, 2], &[5.0, 1.0, 7.0])
    ///     .unwrap()
    ///     .with_slots(vec![9, 1, 3])
    ///     .unwrap()
    ///     .with_n_years(10)
    ///     .unwrap()
    ///     .with_source_hash("abc");
    /// assert_eq!(YearLossTable::from_json(&ylt.to_json()).unwrap(), ylt);
    /// ```
    pub fn to_json(&self) -> String {
        let floats = |xs: &[f64]| Value::Array(xs.iter().map(|&x| num(x)).collect());
        let mut doc = Map::new();
        doc.insert("format".into(), json!(FORMAT));
        // The oldest version that reads the document: 2 only with ids.
        let version = if self.occurrence_ids.is_some() {
            FORMAT_VERSION
        } else {
            1
        };
        doc.insert("format_version".into(), json!(version));
        doc.insert("years".into(), json!(self.years()));
        doc.insert("losses".into(), floats(&self.losses));
        doc.insert("n_years".into(), json!(self.n_years));
        if let Some(slots) = &self.slots {
            doc.insert("slots".into(), json!(slots));
        }
        if let Some(times) = &self.times {
            doc.insert("times".into(), floats(times));
        }
        if !self.labels.is_empty() {
            let labels: Vec<Value> = self
                .labels
                .iter()
                .map(|(dim, values)| json!({"dimension": dim, "values": values}))
                .collect();
            doc.insert("labels".into(), Value::Array(labels));
        }
        if let Some(hash) = &self.source_hash {
            doc.insert("source_hash".into(), json!(hash));
        }
        if let Some(ids) = &self.occurrence_ids {
            doc.insert("occurrence_ids".into(), json!(ids));
        }
        serde_json::to_string(&Value::Object(doc)).expect("a JSON value serializes")
    }

    /// Reads a document written by [`to_json`](Self::to_json), rebuilding
    /// the table through [`new`](Self::new) and the `with_*` builders.
    /// Fails on malformed JSON, another format, a `format_version` other
    /// than 1 or 2, a missing or mistyped key, or a table that the
    /// constructor or a builder refuses (with its message).
    pub fn from_json(text: &str) -> Result<Self> {
        let doc: Value = serde_json::from_str(text)
            .map_err(|e| Error::Data(format!("not a JSON document: {e}")))?;
        let top = object(&doc, "document")?;
        match top.get("format").and_then(Value::as_str) {
            Some(FORMAT) => {}
            other => {
                return Err(Error::Data(format!(
                    "not a year loss table document: format {other:?}, expected {FORMAT:?}"
                )));
            }
        }
        let version = json::format_version(top, FORMAT_VERSION)?;
        let required = |name: &str| {
            top.get(name)
                .ok_or_else(|| Error::Data(format!("{name} is missing")))
        };
        let optional = |name: &str| top.get(name).filter(|v| !v.is_null());

        let years = counts(required("years")?, "years")?
            .into_iter()
            .map(|y| {
                usize::try_from(y).map_err(|_| Error::Data(format!("the year {y} is too large")))
            })
            .collect::<Result<Vec<_>>>()?;
        let losses = floats(required("losses")?, "losses")?;
        let n_years = required("n_years")?
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| Error::Data("n_years must be a whole number".into()))?;
        let mut ylt = Self::new(&years, &losses)?;
        if let Some(v) = optional("slots") {
            ylt = ylt.with_slots(counts(v, "slots")?)?;
        }
        if let Some(v) = optional("times") {
            ylt = ylt.with_times(floats(v, "times")?)?;
        }
        if let Some(v) = optional("labels") {
            let labels = v
                .as_array()
                .ok_or_else(|| Error::Data("labels must be a list".into()))?
                .iter()
                .map(|l| {
                    let l = object(l, "label")?;
                    let dim = l.get("dimension").and_then(Value::as_str).ok_or_else(|| {
                        Error::Data("a label's dimension must be a string".into())
                    })?;
                    let values = l
                        .get("values")
                        .and_then(Value::as_array)
                        .ok_or_else(|| Error::Data(format!("label {dim:?} has no values list")))?
                        .iter()
                        .map(|s| {
                            s.as_str().map(str::to_owned).ok_or_else(|| {
                                Error::Data(format!(
                                    "label {dim:?} holds a value that is not a string"
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok((dim.to_owned(), values))
                })
                .collect::<Result<Vec<_>>>()?;
            ylt = ylt.with_labels(labels)?;
        }
        ylt = ylt.with_n_years(n_years)?;
        if let Some(v) = optional("source_hash") {
            let hash = v
                .as_str()
                .ok_or_else(|| Error::Data("source_hash must be a string".into()))?;
            ylt = ylt.with_source_hash(hash);
        }
        // Version 2 (#1383) holds the ids, and is written only with them.
        match (version >= 2, optional("occurrence_ids")) {
            (false, None) => {}
            (false, Some(_)) => {
                return Err(Error::Data(
                    "occurrence_ids is not part of format_version 1; it came in 2".into(),
                ));
            }
            (true, None) => return Err(Error::Data("occurrence_ids is missing".into())),
            (true, Some(v)) => {
                let ids = v
                    .as_array()
                    .ok_or_else(|| Error::Data("occurrence_ids must be a list".into()))?
                    .iter()
                    .enumerate()
                    .map(|(k, x)| match x {
                        Value::Null => Ok(None),
                        _ => x.as_u64().map(Some).ok_or_else(|| {
                            Error::Data(format!(
                                "occurrence_ids holds {x} at row {}, not a whole number or null",
                                k + 1
                            ))
                        }),
                    })
                    .collect::<Result<Vec<_>>>()?;
                ylt = ylt.with_occurrence_ids(ids)?;
            }
        }
        Ok(ylt)
    }
}

fn floats(v: &Value, name: &str) -> Result<Vec<f64>> {
    v.as_array()
        .ok_or_else(|| Error::Data(format!("{name} must be a list of numbers")))?
        .iter()
        .map(|x| to_f64(x, name))
        .collect()
}

fn counts(v: &Value, name: &str) -> Result<Vec<u64>> {
    v.as_array()
        .ok_or_else(|| Error::Data(format!("{name} must be a list of whole numbers")))?
        .iter()
        .map(|x| {
            x.as_u64()
                .ok_or_else(|| Error::Data(format!("{name} holds {x}, not a whole number")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_reads_as_absent() {
        let ylt = YearLossTable::new(&[1, 3], &[2.0, 4.0]).unwrap();
        let text = ylt.to_json();
        assert!(
            !text.contains("slots") && !text.contains("source_hash"),
            "{text}"
        );
        let with_nulls = text.replace(
            "\"n_years\":3",
            "\"n_years\":3,\"slots\":null,\"times\":null,\"labels\":null,\"source_hash\":null",
        );
        assert_eq!(YearLossTable::from_json(&with_nulls).unwrap(), ylt);
    }
}
