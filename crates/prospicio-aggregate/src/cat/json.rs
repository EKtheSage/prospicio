//! Event loss tables as JSON documents: [`EventLossTable::to_json`] and
//! [`UnitEventLossTables::to_json`], with their readers
//! (`docs/design/cat-inputs.md`, "Saved loss tables").
//!
//! A document holds the columns the constructor takes, one value per row,
//! numbers bit for bit (a non-finite value would be written as `"NaN"`,
//! `"inf"` or `"-inf"`, as in the other documents, though the constructors
//! refuse one). Loading rebuilds the table through its constructor, so a
//! document with a row the constructor refuses is refused with the
//! constructor's message.
//!
//! ```json
//! {"format": "risk_rs.event_loss_table", "format_version": 1,
//!  "rates": [0.01, 0.05], "means": [800.0, 200.0],
//!  "sd_independent": [200.0, 0.0], "sd_correlated": [100.0, 0.0],
//!  "exposures": [2000.0, 500.0]}
//! ```
//!
//! The tables of several units are one long table, as
//! [`UnitEventLossTables::new`] takes it: the same five columns, one value
//! per event and unit, beside each row's `"event_ids"` and `"units"`, under
//! the format `risk_rs.unit_event_loss_tables`. The five columns are read
//! by one function for both formats.

use prospicio_core::{Error, Result};
use prospicio_prob::serial::json::{self, num, object, to_f64};
use serde_json::{Map, Value, json};

use super::{EventLossTable, UnitEventLossTables};

/// Value of the `format` field of one table.
const FORMAT: &str = "risk_rs.event_loss_table";
/// Value of the `format` field of the tables of several units.
const UNITS_FORMAT: &str = "risk_rs.unit_event_loss_tables";
/// The format version this build writes and the newest it reads, of both.
const FORMAT_VERSION: u64 = 1;

/// The five numeric columns' keys, in the constructors' order.
const COLUMNS: [&str; 5] = [
    "rates",
    "means",
    "sd_independent",
    "sd_correlated",
    "exposures",
];

impl EventLossTable {
    /// The table as a JSON document, `risk_rs.event_loss_table` version 1:
    /// the columns [`new`](Self::new) takes, every number bit for bit.
    ///
    /// ```
    /// use prospicio_aggregate::cat::EventLossTable;
    ///
    /// let elt = EventLossTable::new(
    ///     &[0.01, 0.05],
    ///     &[800.0, 200.0],
    ///     &[200.0, 0.0],
    ///     &[100.0, 0.0],
    ///     &[2000.0, 500.0],
    /// )
    /// .unwrap();
    /// assert_eq!(EventLossTable::from_json(&elt.to_json()).unwrap(), elt);
    /// ```
    pub fn to_json(&self) -> String {
        let mut doc = envelope(FORMAT);
        put_columns(
            &mut doc,
            [
                &self.rates,
                &self.means,
                &self.sd_independent,
                &self.sd_correlated,
                &self.exposures,
            ],
        );
        serde_json::to_string(&Value::Object(doc)).expect("a JSON value serializes")
    }

    /// Reads a document written by [`to_json`](Self::to_json), rebuilding
    /// the table through [`new`](Self::new). Fails on malformed JSON,
    /// another format, a `format_version` other than 1, a missing or
    /// non-numeric column, or a table that `new` refuses (with its
    /// message).
    pub fn from_json(text: &str) -> Result<Self> {
        let doc = parse(text)?;
        let top = object(&doc, "document")?;
        check_format(top, FORMAT, "an event loss table document")?;
        let [r, m, si, sc, e] = columns(top)?;
        Self::new(&r, &m, &si, &sc, &e)
    }
}

impl UnitEventLossTables {
    /// The tables as a JSON document, `risk_rs.unit_event_loss_tables`
    /// version 1: the long table [`new`](Self::new) takes
    /// ([`long_columns`](Self::long_columns)), every number bit for bit.
    ///
    /// ```
    /// use prospicio_aggregate::UnitEventLossTables;
    ///
    /// let t = UnitEventLossTables::new(
    ///     &["1", "2", "1"],
    ///     &["A", "A", "B"],
    ///     &[0.01, 0.05, 0.01],
    ///     &[800.0, 200.0, 300.0],
    ///     &[200.0, 0.0, 50.0],
    ///     &[100.0, 0.0, 40.0],
    ///     &[2000.0, 500.0, 1000.0],
    /// )
    /// .unwrap();
    /// assert_eq!(UnitEventLossTables::from_json(&t.to_json()).unwrap(), t);
    /// ```
    pub fn to_json(&self) -> String {
        let (events, units, [r, m, si, sc, e]) = self.long_columns();
        let mut doc = envelope(UNITS_FORMAT);
        doc.insert("event_ids".into(), json!(events));
        doc.insert("units".into(), json!(units));
        put_columns(&mut doc, [&r, &m, &si, &sc, &e]);
        serde_json::to_string(&Value::Object(doc)).expect("a JSON value serializes")
    }

    /// Reads a document written by [`to_json`](Self::to_json), rebuilding
    /// the tables through [`new`](Self::new). Fails as
    /// [`EventLossTable::from_json`] does, and on `"event_ids"` or
    /// `"units"` that are not lists of strings.
    pub fn from_json(text: &str) -> Result<Self> {
        let doc = parse(text)?;
        let top = object(&doc, "document")?;
        check_format(top, UNITS_FORMAT, "a document of unit event loss tables")?;
        let events = strings(top, "event_ids")?;
        let units = strings(top, "units")?;
        let [r, m, si, sc, e] = columns(top)?;
        let ev: Vec<&str> = events.iter().map(String::as_str).collect();
        let un: Vec<&str> = units.iter().map(String::as_str).collect();
        Self::new(&ev, &un, &r, &m, &si, &sc, &e)
    }
}

fn envelope(format: &str) -> Map<String, Value> {
    let mut doc = Map::new();
    doc.insert("format".into(), json!(format));
    doc.insert("format_version".into(), json!(FORMAT_VERSION));
    doc
}

fn put_columns(doc: &mut Map<String, Value>, cols: [&[f64]; 5]) {
    for (name, col) in COLUMNS.iter().zip(cols) {
        doc.insert(
            (*name).into(),
            Value::Array(col.iter().map(|&x| num(x)).collect()),
        );
    }
}

fn parse(text: &str) -> Result<Value> {
    serde_json::from_str(text).map_err(|e| Error::Data(format!("not a JSON document: {e}")))
}

fn check_format(top: &Map<String, Value>, format: &str, what: &str) -> Result<()> {
    match top.get("format").and_then(Value::as_str) {
        Some(f) if f == format => {}
        other => {
            return Err(Error::Data(format!(
                "not {what}: format {other:?}, expected {format:?}"
            )));
        }
    }
    json::format_version(top, FORMAT_VERSION)?;
    Ok(())
}

/// The five numeric columns of either format, by the keys of [`COLUMNS`].
fn columns(top: &Map<String, Value>) -> Result<[Vec<f64>; 5]> {
    let column = |name: &str| -> Result<Vec<f64>> {
        top.get(name)
            .ok_or_else(|| Error::Data(format!("{name} is missing")))?
            .as_array()
            .ok_or_else(|| Error::Data(format!("{name} must be a list of numbers")))?
            .iter()
            .map(|v| to_f64(v, name))
            .collect()
    };
    Ok([
        column(COLUMNS[0])?,
        column(COLUMNS[1])?,
        column(COLUMNS[2])?,
        column(COLUMNS[3])?,
        column(COLUMNS[4])?,
    ])
}

fn strings(top: &Map<String, Value>, name: &str) -> Result<Vec<String>> {
    top.get(name)
        .ok_or_else(|| Error::Data(format!("{name} is missing")))?
        .as_array()
        .ok_or_else(|| Error::Data(format!("{name} must be a list of strings")))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| Error::Data(format!("{name} must be a list of strings")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_split_of_the_deviations_is_kept() {
        let a = EventLossTable::new(&[0.1], &[50.0], &[10.0], &[5.0], &[100.0]).unwrap();
        let back = EventLossTable::from_json(&a.to_json()).unwrap();
        assert_eq!(back.sd_independent(), &[10.0]);
        assert_eq!(back.sd_correlated(), &[5.0]);
        assert_eq!(back, a);
    }

    #[test]
    fn one_format_is_not_read_as_the_other() {
        let a = EventLossTable::new(&[0.1], &[50.0], &[10.0], &[5.0], &[100.0]).unwrap();
        let msg = UnitEventLossTables::from_json(&a.to_json())
            .unwrap_err()
            .to_string();
        assert!(msg.contains("risk_rs.unit_event_loss_tables"), "{msg}");
    }
}
