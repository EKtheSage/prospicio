//! `validate_triangle()` and `triangle_report()`: what an intake check
//! finds in a triangle (#1386, `docs/design/triangle.md` decision 7), over
//! `Triangle::validate`, `validate_paid_incurred` and `from_long_report`.
//! The findings come back as a list of columns that the R side turns into a
//! data.frame.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_reserving::{Finding, FindingKind, FindingSeverity, Triangle as TriangleInner};

use crate::reserving::{Triangle, to_r, with_long};

fn severity_name(severity: FindingSeverity) -> &'static str {
    severity.as_str()
}

fn kind_name(kind: FindingKind) -> &'static str {
    kind.as_str()
}

/// The findings as named columns: `segment` (one list entry per finding,
/// the key values), `column`, `origin` (`NA` when absent), `age` (`NA`
/// when absent), `severity`, `kind` and `message`.
fn findings_list(findings: &[Finding]) -> List {
    let segment: Vec<Robj> = findings
        .iter()
        .map(|f| Robj::from(f.segment.parts().to_vec()))
        .collect();
    let column: Vec<&str> = findings.iter().map(|f| f.column.as_str()).collect();
    let origin: Vec<Option<String>> = findings
        .iter()
        .map(|f| f.origin.map(|p| p.to_string()))
        .collect();
    let age: Vec<Option<i32>> = findings.iter().map(|f| f.age.map(|a| a as i32)).collect();
    let severity: Vec<&str> = findings.iter().map(|f| severity_name(f.severity)).collect();
    let kind: Vec<&str> = findings.iter().map(|f| kind_name(f.kind)).collect();
    let message: Vec<&str> = findings.iter().map(|f| f.message.as_str()).collect();
    list!(
        segment = List::from_values(segment),
        column = column,
        origin = origin,
        age = age,
        severity = severity,
        kind = kind,
        message = message
    )
}

/// `validate_triangle()`: the findings of `triangle`, with paid above
/// incurred on the columns `paid` and `incurred` when both are given.
#[extendr]
fn triangle_validate_rust(
    triangle: Robj,
    paid: Nullable<String>,
    incurred: Nullable<String>,
) -> Result<List> {
    let tri = &<&Triangle>::try_from(&triangle)
        .map_err(|_| Error::Other("triangle must be a triangle".into()))?
        .inner;
    let findings = match (paid, incurred) {
        (Nullable::Null, Nullable::Null) => tri.validate(),
        (Nullable::NotNull(paid), Nullable::NotNull(incurred)) => {
            tri.validate_paid_incurred(&paid, &incurred).map_err(to_r)?
        }
        _ => {
            return Err(Error::Other(
                "give both paid and incurred, or neither".into(),
            ));
        }
    };
    Ok(findings_list(&findings))
}

/// `triangle_report()`: the triangle `Triangle$from_long()` builds from the
/// same arguments, and its findings, as `list(triangle, findings)`.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn triangle_report_rust(
    key_names: Vec<String>,
    keys: Vec<String>,
    origin_year: &[i32],
    origin_month: &[i32],
    ages: &[f64],
    valuation_year: &[i32],
    valuation_month: &[i32],
    development_is_valuation: bool,
    names: Vec<String>,
    values: &[f64],
    origin_grain: &str,
    development_grain: &str,
    cumulative: bool,
) -> Result<List> {
    let (inner, findings) = with_long(
        key_names,
        keys,
        origin_year,
        origin_month,
        ages,
        valuation_year,
        valuation_month,
        development_is_valuation,
        names,
        values,
        origin_grain,
        development_grain,
        cumulative,
        TriangleInner::from_long_report,
    )?;
    Ok(list!(
        triangle = Triangle { inner },
        findings = findings_list(&findings)
    ))
}

extendr_module! {
    mod reserving_intake;
    fn triangle_validate_rust;
    fn triangle_report_rust;
}
