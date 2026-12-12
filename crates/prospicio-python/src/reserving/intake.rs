//! The intake report of a triangle (#1386, `docs/design/triangle.md`
//! decision 7): the findings of `Triangle.validate` and
//! `Triangle.from_long_report` as a table.

use super::*;
use prospicio_reserving::{Finding, FindingKind, FindingSeverity};

/// The columns of the findings table after the key columns.
const COLUMNS: [&str; 6] = ["column", "origin", "age", "severity", "kind", "message"];

fn severity_name(severity: FindingSeverity) -> &'static str {
    severity.as_str()
}

fn kind_name(kind: FindingKind) -> &'static str {
    kind.as_str()
}

/// The findings as a table (a DataFrame when pandas is installed, a dict of
/// lists otherwise): one column per key, then `COLUMNS`. Errors for a key
/// named as one of `COLUMNS`.
pub(crate) fn findings_table<'py>(
    py: Python<'py>,
    key_names: &[String],
    findings: &[Finding],
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(k) = key_names.iter().find(|k| COLUMNS.contains(&k.as_str())) {
        return Err(PyValueError::new_err(format!(
            "key {k:?} clashes with the {k:?} column of the findings"
        )));
    }
    let out = PyDict::new(py);
    for (k, name) in key_names.iter().enumerate() {
        let values: Vec<&str> = findings
            .iter()
            .map(|f| f.segment.parts()[k].as_str())
            .collect();
        out.set_item(name, values)?;
    }
    out.set_item(
        "column",
        findings
            .iter()
            .map(|f| f.column.as_str())
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "origin",
        findings
            .iter()
            .map(|f| f.origin.map(|p| p.to_string()))
            .collect::<Vec<_>>(),
    )?;
    out.set_item("age", findings.iter().map(|f| f.age).collect::<Vec<_>>())?;
    out.set_item(
        "severity",
        findings
            .iter()
            .map(|f| severity_name(f.severity))
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "kind",
        findings
            .iter()
            .map(|f| kind_name(f.kind))
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "message",
        findings
            .iter()
            .map(|f| f.message.as_str())
            .collect::<Vec<_>>(),
    )?;
    match pandas(py)? {
        Some(pd) => {
            // Ages stay whole numbers, a missing one `<NA>`, not a float nan.
            // The column is typed before the frame is built: setting it on the
            // frame afterwards warns under pandas 3 (copy on write).
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", "Int64")?;
            let age = pd.call_method("array", (out.get_item("age")?,), Some(&kwargs))?;
            out.set_item("age", age)?;
            pd.call_method1("DataFrame", (out,))
        }
        None => Ok(out.into_any()),
    }
}
