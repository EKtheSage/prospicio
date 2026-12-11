//! What an intake check finds in a triangle (#1386,
//! `docs/design/triangle.md` decision 7): [`Triangle::validate`],
//! [`Triangle::validate_paid_incurred`] and [`Triangle::from_long_report`].
//!
//! A finding is not an error: the triangle is built and every finding is
//! listed, so an intake screen can show them all before a user accepts
//! the triangle. The hard errors stay errors of [`Triangle::from_long`].

use std::fmt;

use super::{Label, Long, Triangle};
use crate::error::{Error, Result};
use prospicio_core::{Lag, Month, Period};

/// How much a [`Finding`] matters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum FindingSeverity {
    /// Worth knowing, often as intended: rows of a claims extract summed
    /// into one cell.
    Note,
    /// Likely a problem of the data, to be checked before the triangle is
    /// used.
    Warning,
}

impl FindingSeverity {
    /// The name the bindings use: `"note"` or `"warning"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Note => "note",
            Self::Warning => "warning",
        }
    }
}

impl fmt::Display for FindingSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a [`Finding`] is about. More kinds may follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum FindingKind {
    /// Several rows of the long table with a value in one cell, summed
    /// ([`Triangle::from_long_report`] only: a built triangle no longer
    /// knows its rows).
    DuplicateRows,
    /// A negative incremental value: a cumulative value below the one
    /// observed before it in its row, or a negative value of an
    /// incremental triangle.
    NegativeIncrement,
    /// An unobserved cell between the first and the last observed cell of
    /// its origin's row.
    InteriorMissing,
    /// An origin period with no observed value in the segment and column.
    EmptyOrigin,
    /// A cumulative paid value above the cumulative incurred value of the
    /// same cell.
    PaidAboveIncurred,
    /// An observed cell valued after the latest diagonal of its segment and
    /// column: the latest valuation at which two origins or more are
    /// observed.
    ValuationAfterDiagonal,
}

impl FindingKind {
    /// The name the bindings use: `"duplicate_rows"`,
    /// `"negative_increment"`, `"interior_missing"`, `"empty_origin"`,
    /// `"paid_above_incurred"` or `"valuation_after_diagonal"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DuplicateRows => "duplicate_rows",
            Self::NegativeIncrement => "negative_increment",
            Self::InteriorMissing => "interior_missing",
            Self::EmptyOrigin => "empty_origin",
            Self::PaidAboveIncurred => "paid_above_incurred",
            Self::ValuationAfterDiagonal => "valuation_after_diagonal",
        }
    }

    /// How much the kind matters: a note for [`DuplicateRows`], a warning
    /// for the others.
    ///
    /// [`DuplicateRows`]: Self::DuplicateRows
    pub fn severity(self) -> FindingSeverity {
        match self {
            Self::DuplicateRows => FindingSeverity::Note,
            _ => FindingSeverity::Warning,
        }
    }
}

impl fmt::Display for FindingKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One thing an intake check found in a triangle: its severity and kind,
/// where it is, and a message that says it in words.
///
/// ```
/// use prospicio_reserving::{DevelopmentColumn, FindingKind, Grain, Long, Month, Triangle};
///
/// let origin = [2020, 2020, 2020, 2021].map(Month::january);
/// let (tri, findings) = Triangle::from_long_report(&Long {
///     keys: &[],
///     origin: &origin,
///     development: DevelopmentColumn::Age(&[12, 24, 24, 12]),
///     values: &[("paid", &[100.0, 60.0, 90.0, 110.0])],
///     origin_grain: Grain::Year,
///     development_grain: Grain::Year,
///     cumulative: true,
/// })
/// .unwrap();
/// assert_eq!(tri.get(0, 0, 0, 1), Some(150.0));
/// assert_eq!(findings.len(), 1);
/// assert_eq!(findings[0].kind, FindingKind::DuplicateRows);
/// assert_eq!(findings[0].age, Some(24));
/// assert_eq!(
///     findings[0].to_string(),
///     "note: Total, paid, origin 2020, age 24: 2 rows summed into one cell"
/// );
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Finding {
    /// How much it matters ([`FindingKind::severity`]).
    pub severity: FindingSeverity,
    /// What it is about.
    pub kind: FindingKind,
    /// The segment's label.
    pub segment: Label,
    /// The measure column (the paid column for
    /// [`FindingKind::PaidAboveIncurred`]).
    pub column: String,
    /// The origin period, where the finding is about one.
    pub origin: Option<Period>,
    /// The development age in months, where the finding is about one cell.
    pub age: Option<Lag>,
    /// The finding in words, with the values involved.
    pub message: String,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}, {}", self.severity, self.segment, self.column)?;
        if let Some(origin) = self.origin {
            write!(f, ", origin {origin}")?;
        }
        if let Some(age) = self.age {
            write!(f, ", age {age}")?;
        }
        write!(f, ": {}", self.message)
    }
}

/// A finding at axis positions, sorted before it is named.
struct Found {
    index: usize,
    column: usize,
    origin: Option<usize>,
    dev: Option<usize>,
    kind: FindingKind,
    message: String,
}

impl Triangle {
    /// Lists what an intake check finds in the triangle, sorted by segment,
    /// column, origin, age and kind; empty for a clean triangle. See
    /// [`FindingKind`] for the kinds. Paid above incurred is checked when
    /// the triangle has a column named `paid` and one named `incurred`
    /// (in any case); [`Triangle::validate_paid_incurred`] names them.
    ///
    /// Summed rows ([`FindingKind::DuplicateRows`]) are found only by
    /// [`Triangle::from_long_report`], since a built triangle no longer
    /// knows its rows. On an incremental triangle from
    /// [`Triangle::from_long`] a late valuation cannot be seen either:
    /// every row was filled with zero increments up to it.
    ///
    /// ```
    /// use prospicio_reserving::{DevelopmentColumn, FindingKind, Grain, Long, Month, Triangle};
    ///
    /// let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
    /// let tri = Triangle::from_long(&Long {
    ///     keys: &[],
    ///     origin: &origin,
    ///     development: DevelopmentColumn::Age(&[12, 24, 36, 12, 24, 12]),
    ///     values: &[("paid", &[100.0, 90.0, 120.0, 110.0, 150.0, 120.0])],
    ///     origin_grain: Grain::Year,
    ///     development_grain: Grain::Year,
    ///     cumulative: true,
    /// })
    /// .unwrap();
    /// let kinds: Vec<_> = tri.validate().iter().map(|f| f.kind).collect();
    /// assert_eq!(kinds, [FindingKind::NegativeIncrement]);
    /// ```
    pub fn validate(&self) -> Vec<Finding> {
        self.findings(self.paid_incurred_by_name(), &self.mask, &[])
    }

    /// [`Triangle::validate`], with paid above incurred checked on the
    /// columns `paid` and `incurred`. Errors for a column the triangle does
    /// not have, or the same column named twice.
    pub fn validate_paid_incurred(&self, paid: &str, incurred: &str) -> Result<Vec<Finding>> {
        let pair = self.paid_incurred(paid, incurred)?;
        Ok(self.findings(Some(pair), &self.mask, &[]))
    }

    /// [`Triangle::from_long`], with what an intake check finds: the
    /// findings of [`Triangle::validate`] and the cells into which several
    /// rows with a value were summed ([`FindingKind::DuplicateRows`], with
    /// the number of rows). The triangle is the one `from_long` builds, and
    /// the hard errors are its errors. A late valuation is found from the
    /// rows, so in incremental input too.
    pub fn from_long_report(long: &Long<'_>) -> Result<(Self, Vec<Finding>)> {
        let (tri, rows) = Self::from_long_counted(long, true)?;
        let observed: Vec<bool> = rows.iter().map(|&n| n > 0).collect();
        let findings = tri.findings(tri.paid_incurred_by_name(), &observed, &rows);
        Ok((tri, findings))
    }

    /// The positions of the columns named `paid` and `incurred` in any
    /// case, when the triangle has both.
    fn paid_incurred_by_name(&self) -> Option<(usize, usize)> {
        let find = |name: &str| {
            self.columns
                .iter()
                .position(|c| c.eq_ignore_ascii_case(name))
        };
        Some((find("paid")?, find("incurred")?))
    }

    fn paid_incurred(&self, paid: &str, incurred: &str) -> Result<(usize, usize)> {
        let p = self.column_position(paid)?;
        let i = self.column_position(incurred)?;
        if p == i {
            return Err(Error::DuplicateColumn(paid.to_string()));
        }
        Ok((p, i))
    }

    /// Every finding, sorted. `observed` is the mask the late valuations
    /// are read from (the rows' cells, before the incremental fill, for a
    /// report) and `rows` the number of rows summed into each cell (empty
    /// when unknown).
    fn findings(
        &self,
        pair: Option<(usize, usize)>,
        observed: &[bool],
        rows: &[u32],
    ) -> Vec<Finding> {
        let [ni, nc, no, nd] = self.shape;
        let cum = (pair.is_some() && !self.cumulative).then(|| self.to_cumulative());
        let cum = cum.as_ref().unwrap_or(self);
        let mut found: Vec<Found> = Vec::new();
        let mut add = |index, column, origin, dev, kind, message| {
            found.push(Found {
                index,
                column,
                origin,
                dev,
                kind,
                message,
            })
        };
        for i in 0..ni {
            for c in 0..nc {
                for o in 0..no {
                    let at = self.offset(i, c, o, 0);
                    let mask = &self.mask[at..at + nd];
                    let values = &self.values[at..at + nd];
                    let (Some(first), Some(last)) =
                        (mask.iter().position(|&m| m), mask.iter().rposition(|&m| m))
                    else {
                        add(
                            i,
                            c,
                            Some(o),
                            None,
                            FindingKind::EmptyOrigin,
                            "no observed value in this origin".to_string(),
                        );
                        continue;
                    };
                    let mut previous = 0.0;
                    for d in first..=last {
                        if !mask[d] {
                            add(
                                i,
                                c,
                                Some(o),
                                Some(d),
                                FindingKind::InteriorMissing,
                                "not observed, between observed ages of this origin".to_string(),
                            );
                            continue;
                        }
                        let v = values[d];
                        let increment = if self.cumulative { v - previous } else { v };
                        previous = v;
                        if increment < 0.0 {
                            add(
                                i,
                                c,
                                Some(o),
                                Some(d),
                                FindingKind::NegativeIncrement,
                                format!("incremental value {increment}"),
                            );
                        }
                    }
                    if let Some(rows) = rows.get(at..at + nd) {
                        for (d, &n) in rows.iter().enumerate() {
                            if n > 1 {
                                add(
                                    i,
                                    c,
                                    Some(o),
                                    Some(d),
                                    FindingKind::DuplicateRows,
                                    format!("{n} rows summed into one cell"),
                                );
                            }
                        }
                    }
                }
                if let Some(diagonal) = self.common_diagonal(i, c, observed) {
                    for o in 0..no {
                        for d in 0..nd {
                            let valued = self.valuation_of(o, d);
                            if observed[self.offset(i, c, o, d)] && valued > diagonal {
                                add(
                                    i,
                                    c,
                                    Some(o),
                                    Some(d),
                                    FindingKind::ValuationAfterDiagonal,
                                    format!(
                                        "valued at {valued}, after the latest diagonal at \
                                         {diagonal} that two origins or more reach"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            if let Some((p, inc)) = pair {
                for o in 0..no {
                    for d in 0..nd {
                        let (Some(paid), Some(incurred)) =
                            (cum.get(i, p, o, d), cum.get(i, inc, o, d))
                        else {
                            continue;
                        };
                        // A relative margin for the rounding of summed rows.
                        if paid > incurred + 1e-9 * paid.abs().max(incurred.abs()) {
                            add(
                                i,
                                p,
                                Some(o),
                                Some(d),
                                FindingKind::PaidAboveIncurred,
                                format!(
                                    "cumulative {} {paid} above {} {incurred}",
                                    self.columns[p], self.columns[inc]
                                ),
                            );
                        }
                    }
                }
            }
        }
        found.sort_by_key(|f| (f.index, f.column, f.origin, f.dev, f.kind));
        let origins = self.origins();
        found
            .into_iter()
            .map(|f| Finding {
                severity: f.kind.severity(),
                kind: f.kind,
                segment: self.index[f.index].clone(),
                column: self.columns[f.column].clone(),
                origin: f.origin.map(|o| origins[o]),
                age: f.dev.map(|d| self.development[d]),
                message: f.message,
            })
            .collect()
    }

    /// The latest diagonal of segment `i` and column `c`: the latest
    /// valuation at which two origins or more have an observed cell (in
    /// `observed`), or the latest valuation of any cell when none has two
    /// (so nothing is after it); `None` when no cell is observed.
    ///
    /// Each origin counts once at each valuation, since its ages differ.
    /// Counting cells rather than each origin's latest cell keeps the
    /// diagonal where the young origins are in incremental rows, where a
    /// mature origin without movement has no recent row.
    fn common_diagonal(&self, i: usize, c: usize, observed: &[bool]) -> Option<Month> {
        let [_, _, no, nd] = self.shape;
        let mut valued: Vec<Month> = Vec::new();
        for o in 0..no {
            let at = self.offset(i, c, o, 0);
            for d in 0..nd {
                if observed[at + d] {
                    valued.push(self.valuation_of(o, d));
                }
            }
        }
        valued.sort();
        let latest = *valued.last()?;
        let shared = valued
            .chunk_by(|a, b| a == b)
            .filter(|run| run.len() >= 2)
            .map(|run| run[0])
            .next_back();
        Some(shared.unwrap_or(latest))
    }
}
