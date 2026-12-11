//! What the saved documents of pricing inputs share (#1320): the envelope
//! of a `format` tag and a `format_version`, and readers of the keys inside
//! it. The documents are [`PaymentPattern::to_json`](crate::payout::PaymentPattern::to_json),
//! [`MonthlyPatterns::to_json`](crate::cashflow::MonthlyPatterns::to_json),
//! [`CashflowTerms::to_json`](crate::cashflow::CashflowTerms::to_json) and
//! [`CatBond::to_json`](crate::ils::CatBond::to_json).
//!
//! Numbers are written by `prospicio_prob::serial::json::num`, so they read
//! back bit for bit, and a value that is not finite is written as text and
//! read back for the constructor to refuse. A key that holds an `Option` may
//! be missing or `null` for `None`; every other key must be present.

use prospicio_core::{Error, Result};
use prospicio_prob::serial::json::{self, to_f64};
use serde_json::{Map, Value};

/// The newest format version of every pricing input document.
pub(crate) const FORMAT_VERSION: u64 = 1;

/// The document `{"format": format, "format_version": 1, key: body}`.
pub(crate) fn envelope(format: &str, key: &str, body: Value) -> String {
    let mut doc = Map::new();
    doc.insert("format".into(), format.into());
    doc.insert("format_version".into(), FORMAT_VERSION.into());
    doc.insert(key.into(), body);
    Value::Object(doc).to_string()
}

/// The body under `key` of a `format` document: the text must be JSON, of
/// that format and of a version from 1 to [`FORMAT_VERSION`].
pub(crate) fn body(text: &str, format: &str, key: &str) -> Result<Value> {
    let mut doc: Value = serde_json::from_str(text)
        .map_err(|e| Error::Data(format!("a {format} document is not JSON: {e}")))?;
    let top = doc
        .as_object_mut()
        .ok_or_else(|| Error::Data(format!("a {format} document must be a JSON object")))?;
    if top.get("format").and_then(Value::as_str) != Some(format) {
        return Err(Error::Data(format!("not a {format} document")));
    }
    json::format_version(top, FORMAT_VERSION)?;
    top.remove(key)
        .ok_or_else(|| Error::Data(format!("the {format} document has no {key:?}")))
}

/// The value under `key`, which must be present.
pub(crate) fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    o.get(key)
        .ok_or_else(|| Error::Data(format!("{key:?} is missing")))
}

/// The value under `key`, or `None` when it is missing or `null`.
pub(crate) fn optional<'a>(o: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    o.get(key).filter(|v| !v.is_null())
}

/// `v` as an object; `what` names it in the error.
pub(crate) fn object<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>> {
    json::object(v, what)
}

/// The object under `key`.
pub(crate) fn child<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Map<String, Value>> {
    object(field(o, key)?, key)
}

/// The number under `key`.
pub(crate) fn float(o: &Map<String, Value>, key: &str) -> Result<f64> {
    to_f64(field(o, key)?, key)
}

/// The list of numbers under `key`.
pub(crate) fn floats(o: &Map<String, Value>, key: &str) -> Result<Vec<f64>> {
    list(o, key)?.iter().map(|v| to_f64(v, key)).collect()
}

/// The whole number under `key`.
pub(crate) fn uint(o: &Map<String, Value>, key: &str) -> Result<usize> {
    to_uint(field(o, key)?, key)
}

/// `v` as a whole number; `key` names it in the error.
pub(crate) fn to_uint(v: &Value, key: &str) -> Result<usize> {
    v.as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| Error::Data(format!("{key} must be a whole number")))
}

/// The true or false under `key`.
pub(crate) fn boolean(o: &Map<String, Value>, key: &str) -> Result<bool> {
    field(o, key)?
        .as_bool()
        .ok_or_else(|| Error::Data(format!("{key} must be true or false")))
}

/// The text under `key`.
pub(crate) fn text<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a str> {
    field(o, key)?
        .as_str()
        .ok_or_else(|| Error::Data(format!("{key} must be text")))
}

/// The list under `key`.
pub(crate) fn list<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Vec<Value>> {
    field(o, key)?
        .as_array()
        .ok_or_else(|| Error::Data(format!("{key} must be a list")))
}

/// The numbers `xs` as a JSON list, each written by `num`.
pub(crate) fn nums(xs: &[f64]) -> Value {
    Value::Array(xs.iter().map(|&x| json::num(x)).collect())
}

/// An unknown name under `key`, with the names this build reads.
pub(crate) fn unknown(key: &str, name: &str, known: &[&str]) -> Error {
    Error::Data(format!(
        "unknown {key} {name:?}; this build reads {}",
        known
            .iter()
            .map(|n| format!("{n:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    ))
}
