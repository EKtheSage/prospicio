//! The intake report of a triangle (#1386, `docs/design/triangle.md`
//! decision 7): `Triangle::validate`, `validate_paid_incurred` and
//! `from_long_report`, one test for each kind of finding, a clean triangle
//! that gives none, and the report's triangle equal to `from_long`'s.

use prospicio_reserving::{
    DevelopmentColumn, Error, Finding, FindingKind, FindingSeverity, Grain, Label, Lag, Long,
    Month, Period, Triangle,
};
use prospicio_validation::{triangle, triangle_columns};

/// A long table of annual origins and ages under the key `lob`, reported
/// with `from_long_report`; the triangle is checked equal to `from_long`'s.
fn report(
    lob: &[&str],
    years: &[i32],
    ages: &[Lag],
    values: &[(&str, &[f64])],
    cumulative: bool,
) -> (Triangle, Vec<Finding>) {
    let origin: Vec<Month> = years.iter().map(|&y| Month::january(y)).collect();
    let keys = [("lob", lob)];
    let long = Long {
        keys: if lob.is_empty() { &[] } else { &keys },
        origin: &origin,
        development: DevelopmentColumn::Age(ages),
        values,
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative,
    };
    let (tri, findings) = Triangle::from_long_report(&long).unwrap();
    assert_eq!(tri, Triangle::from_long(&long).unwrap());
    (tri, findings)
}

fn kinds(findings: &[Finding]) -> Vec<FindingKind> {
    findings.iter().map(|f| f.kind).collect()
}

fn year(y: i32) -> Option<Period> {
    Some(Period::containing(Month::january(y), Grain::Year))
}

/// Origins 2020 to 2022 at ages 12 to 36, valued at 2022.
const YEARS: [i32; 6] = [2020, 2020, 2020, 2021, 2021, 2022];
const AGES: [Lag; 6] = [12, 24, 36, 12, 24, 12];
const PAID: [f64; 6] = [100.0, 150.0, 170.0, 110.0, 160.0, 120.0];
const INCURRED: [f64; 6] = [200.0, 210.0, 205.0, 190.0, 200.0, 220.0];

#[test]
fn a_clean_triangle_has_no_findings() {
    let values: [(&str, &[f64]); 2] = [("paid", &PAID), ("incurred", &INCURRED)];
    let (tri, findings) = report(&[], &YEARS, &AGES, &values, true);
    // The incurred drop from 210 to 205 is a negative increment; the rest
    // is clean, paid at or below incurred everywhere.
    assert_eq!(kinds(&findings), [FindingKind::NegativeIncrement]);
    assert_eq!(findings[0].column, "incurred");
    assert_eq!(findings[0].message, "incremental value -5");
    let (_, paid_only) = report(&[], &YEARS, &AGES, &values[..1], true);
    assert!(paid_only.is_empty(), "{paid_only:?}");
    assert_eq!(tri.validate(), findings);

    // Incremental input: the same, with no cell reported missing.
    let increments = [100.0, 50.0, 20.0, 110.0, 50.0, 120.0];
    let (_, findings) = report(&[], &YEARS, &AGES, &[("paid", &increments)], false);
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn raa_and_mcl_give_only_their_known_drops() {
    // RAA (Mack 1993): the one cumulative drop, 1982 from 15,599 at age 72
    // to 15,496 at age 84.
    let raa = triangle("raa").validate();
    let at: Vec<_> = raa.iter().map(|f| (f.kind, f.origin, f.age)).collect();
    assert_eq!(at, [(FindingKind::NegativeIncrement, year(1982), Some(84))]);
    assert_eq!(raa[0].message, "incremental value -103");
    // Quarg and Mack's paid and incurred: five incurred drops (case
    // reserve releases), paid never above incurred.
    let mcl = triangle_columns("mcl", &["paid", "incurred"]).validate();
    assert_eq!(mcl.len(), 5, "{mcl:?}");
    assert!(
        mcl.iter()
            .all(|f| f.kind == FindingKind::NegativeIncrement && f.column == "incurred"),
        "{mcl:?}"
    );
}

#[test]
fn summed_rows_are_a_note_on_their_cell() {
    // Origin 2021 at age 24 twice for paid; the second row has no incurred.
    let years = [2020, 2020, 2020, 2021, 2021, 2021, 2022];
    let ages = [12, 24, 36, 12, 24, 24, 12];
    let paid = [100.0, 150.0, 170.0, 110.0, 60.0, 100.0, 120.0];
    let incurred = [200.0, 210.0, 215.0, 190.0, 200.0, f64::NAN, 220.0];
    let values: [(&str, &[f64]); 2] = [("paid", &paid), ("incurred", &incurred)];
    let (tri, findings) = report(&[], &years, &ages, &values, true);
    assert_eq!(tri.get(0, 0, 1, 1), Some(160.0));
    assert_eq!(findings.len(), 1, "{findings:?}");
    let f = &findings[0];
    assert_eq!(f.kind, FindingKind::DuplicateRows);
    assert_eq!(f.severity, FindingSeverity::Note);
    assert_eq!(
        (f.segment.clone(), f.column.as_str(), f.origin, f.age),
        (Label::default(), "paid", year(2021), Some(24))
    );
    assert_eq!(f.message, "2 rows summed into one cell");
    assert_eq!(
        f.to_string(),
        "note: Total, paid, origin 2021, age 24: 2 rows summed into one cell"
    );
    // A built triangle no longer knows its rows.
    assert!(tri.validate().is_empty());

    // Incremental rows of a claims extract: three rows in one cell.
    let years = [2020, 2020, 2020, 2021];
    let ages = [12, 12, 12, 12];
    let paid = [1.0, 2.0, 3.0, 4.0];
    let (tri, findings) = report(&[], &years, &ages, &[("paid", &paid)], false);
    assert_eq!(tri.get(0, 0, 0, 0), Some(6.0));
    assert_eq!(kinds(&findings), [FindingKind::DuplicateRows]);
    assert_eq!(findings[0].message, "3 rows summed into one cell");
}

#[test]
fn negative_increments_are_found_in_either_form() {
    let paid = [100.0, 90.0, 170.0, 110.0, 160.0, -5.0];
    let (_, findings) = report(&[], &YEARS, &AGES, &[("paid", &paid)], true);
    let at: Vec<_> = findings.iter().map(|f| (f.kind, f.origin, f.age)).collect();
    assert_eq!(
        at,
        [
            (FindingKind::NegativeIncrement, year(2020), Some(24)),
            (FindingKind::NegativeIncrement, year(2022), Some(12)),
        ]
    );
    assert_eq!(findings[0].severity, FindingSeverity::Warning);
    assert_eq!(findings[0].message, "incremental value -10");

    let increments = [100.0, -10.0, 80.0, 110.0, 50.0, 120.0];
    let (_, findings) = report(&[], &YEARS, &AGES, &[("paid", &increments)], false);
    assert_eq!(kinds(&findings), [FindingKind::NegativeIncrement]);
    assert_eq!((findings[0].origin, findings[0].age), (year(2020), Some(24)));
}

#[test]
fn a_hole_inside_a_row_is_missing_and_a_late_start_is_not() {
    // Origin 2020 observed at 12 and 36, not 24; origin 2021 starts at 24.
    let years = [2020, 2020, 2021, 2022];
    let ages = [12, 36, 24, 12];
    let paid = [100.0, 170.0, 160.0, 120.0];
    let (_, findings) = report(&[], &years, &ages, &[("paid", &paid)], true);
    assert_eq!(kinds(&findings), [FindingKind::InteriorMissing]);
    assert_eq!((findings[0].origin, findings[0].age), (year(2020), Some(24)));

    // Incremental: a missing row is a period without movement.
    let (_, findings) = report(&[], &years, &ages, &[("paid", &paid)], false);
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn an_origin_without_values_is_empty_in_its_segment() {
    // Auto has no 2021 row; Home has every origin.
    let lob = ["Auto", "Auto", "Home", "Home", "Home"];
    let years = [2020, 2022, 2020, 2021, 2022];
    let ages = [36, 12, 36, 24, 12];
    let paid = [170.0, 120.0, 17.0, 16.0, 12.0];
    let (_, findings) = report(&lob, &years, &ages, &[("paid", &paid)], true);
    assert_eq!(findings.len(), 1, "{findings:?}");
    let f = &findings[0];
    assert_eq!(f.kind, FindingKind::EmptyOrigin);
    assert_eq!(
        (f.segment.clone(), f.origin, f.age),
        (Label::from("Auto"), year(2021), None)
    );
    assert_eq!(
        f.to_string(),
        "warning: Auto, paid, origin 2021: no observed value in this origin"
    );
}

#[test]
fn paid_above_incurred_is_found_by_name_or_as_named() {
    let incurred = [200.0, 210.0, 215.0, 190.0, 150.0, 220.0];
    let values: [(&str, &[f64]); 2] = [("Paid", &PAID), ("INCURRED", &incurred)];
    let (tri, findings) = report(&[], &YEARS, &AGES, &values, true);
    // Origin 2021 at age 24: paid 160, incurred 150 (a negative incurred
    // increment there too).
    let at: Vec<_> = findings
        .iter()
        .map(|f| (f.kind, f.column.as_str(), f.origin, f.age))
        .collect();
    assert_eq!(
        at,
        [
            (FindingKind::PaidAboveIncurred, "Paid", year(2021), Some(24)),
            (FindingKind::NegativeIncrement, "INCURRED", year(2021), Some(24)),
        ]
    );
    assert_eq!(findings[0].message, "cumulative Paid 160 above INCURRED 150");

    // Other names: only when named.
    let values: [(&str, &[f64]); 2] = [("cum_paid", &PAID), ("reported", &incurred)];
    let (tri2, findings) = report(&[], &YEARS, &AGES, &values, true);
    assert_eq!(kinds(&findings), [FindingKind::NegativeIncrement]);
    let named = tri2.validate_paid_incurred("cum_paid", "reported").unwrap();
    assert_eq!(
        kinds(&named),
        [FindingKind::PaidAboveIncurred, FindingKind::NegativeIncrement]
    );
    assert!(matches!(
        tri2.validate_paid_incurred("paid", "reported"),
        Err(Error::UnknownColumn(_))
    ));
    assert!(matches!(
        tri.validate_paid_incurred("Paid", "Paid"),
        Err(Error::DuplicateColumn(_))
    ));

    // Incremental input is compared on its running sums.
    let paid = [100.0, 50.0, 20.0, 110.0, 50.0, 120.0];
    let incurred = [200.0, 10.0, 5.0, 190.0, -40.0, 220.0];
    let values: [(&str, &[f64]); 2] = [("paid", &paid), ("incurred", &incurred)];
    let (_, findings) = report(&[], &YEARS, &AGES, &values, false);
    let paid_above: Vec<_> = findings
        .iter()
        .filter(|f| f.kind == FindingKind::PaidAboveIncurred)
        .map(|f| (f.origin, f.age))
        .collect();
    assert_eq!(paid_above, [(year(2021), Some(24))]);
}

#[test]
fn a_cell_after_the_latest_diagonal_is_found() {
    // Origins 2019 to 2022 valued at 2022, and one stray row of origin
    // 2021 at age 36, valued at 2023.
    let years = [2019, 2019, 2019, 2019, 2020, 2020, 2020, 2021, 2021, 2021, 2022];
    let ages = [12, 24, 36, 48, 12, 24, 36, 12, 24, 36, 12];
    let paid = [
        90.0, 140.0, 165.0, 175.0, 100.0, 150.0, 170.0, 110.0, 160.0, 180.0, 120.0,
    ];
    let (tri, findings) = report(&[], &years, &ages, &[("paid", &paid)], true);
    assert_eq!(tri.valuation(), Month::new(2023, 12).unwrap());
    assert_eq!(kinds(&findings), [FindingKind::ValuationAfterDiagonal]);
    assert_eq!((findings[0].origin, findings[0].age), (year(2021), Some(36)));
    assert_eq!(
        findings[0].message,
        "valued at 2023-12, after the latest diagonal at 2022-12 that two origins or more reach"
    );

    // Incremental: the report reads the rows, while the built triangle
    // filled every row up to 2023 and shows nothing.
    let increments = [90.0, 50.0, 25.0, 10.0, 100.0, 50.0, 20.0, 110.0, 50.0, 20.0, 120.0];
    let (tri, findings) = report(&[], &years, &ages, &[("paid", &increments)], false);
    assert_eq!(kinds(&findings), [FindingKind::ValuationAfterDiagonal]);
    assert!(tri.validate().is_empty());
}

#[test]
fn findings_are_sorted_by_segment_column_origin_and_age() {
    let lob = ["B", "B", "A", "A", "A"];
    let years = [2020, 2020, 2020, 2020, 2021];
    let ages = [12, 24, 12, 24, 12];
    let paid = [10.0, 5.0, 10.0, 4.0, 3.0];
    let incurred = [10.0, -1.0, 10.0, 12.0, 3.0];
    let values: [(&str, &[f64]); 2] = [("paid", &paid), ("incurred", &incurred)];
    let (_, findings) = report(&lob, &years, &ages, &values, true);
    let at: Vec<_> = findings
        .iter()
        .map(|f| (f.segment.to_string(), f.column.as_str(), f.origin, f.kind))
        .collect();
    assert_eq!(
        at,
        [
            ("A".to_string(), "paid", year(2020), FindingKind::NegativeIncrement),
            ("B".to_string(), "paid", year(2020), FindingKind::NegativeIncrement),
            ("B".to_string(), "paid", year(2020), FindingKind::PaidAboveIncurred),
            ("B".to_string(), "paid", year(2021), FindingKind::EmptyOrigin),
            ("B".to_string(), "incurred", year(2020), FindingKind::NegativeIncrement),
            ("B".to_string(), "incurred", year(2021), FindingKind::EmptyOrigin),
        ]
    );
}

#[test]
fn sparse_incremental_rows_keep_the_diagonal_with_the_young_origins() {
    // A claims extract: the mature origins 2018 and 2019 stop moving early
    // (last rows valued 2019 and 2020), the young ones move every year to
    // the diagonal at 2022.
    let years = [2018, 2018, 2019, 2019, 2020, 2020, 2020, 2021, 2021, 2022];
    let ages = [12, 24, 12, 24, 12, 24, 36, 12, 24, 12];
    let paid = [90.0, 50.0, 95.0, 40.0, 100.0, 50.0, 20.0, 110.0, 50.0, 120.0];
    let (_, findings) = report(&[], &years, &ages, &[("paid", &paid)], false);
    assert!(findings.is_empty(), "{findings:?}");

    // The known limit (decision 7): when each origin after 2019 has its
    // first row only, the latest valuation two origins share is 2020, and
    // the rows of 2021 and 2022 are reported, as a stray row would be.
    let years = [2018, 2018, 2019, 2019, 2020, 2021, 2022];
    let ages = [12, 24, 12, 24, 12, 12, 12];
    let paid = [90.0, 50.0, 95.0, 40.0, 100.0, 110.0, 120.0];
    let (_, findings) = report(&[], &years, &ages, &[("paid", &paid)], false);
    let at: Vec<_> = findings.iter().map(|f| (f.kind, f.origin, f.age)).collect();
    assert_eq!(
        at,
        [
            (FindingKind::ValuationAfterDiagonal, year(2021), Some(12)),
            (FindingKind::ValuationAfterDiagonal, year(2022), Some(12)),
        ]
    );
}
