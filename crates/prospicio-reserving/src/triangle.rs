//! The loss triangle: index × column × origin × development, dense and masked.
//!
//! Axes and semantics follow chainladder-python. See
//! `docs/design/triangle.md`.

use std::collections::BTreeMap;
use std::fmt;

use crate::error::{Error, Result};
use prospicio_core::{Grain, Lag, Month, Period};

pub(crate) mod intake;
pub(crate) mod json;

/// A position on the index axis (a segment such as a company or line of
/// business): one value per key of the triangle, in key order. A triangle
/// without keys has one segment with an empty label, displayed as `Total`.
///
/// ```
/// use prospicio_reserving::Label;
///
/// let l = Label::new(["Auto", "CA"]);
/// assert_eq!(l.parts(), ["Auto", "CA"]);
/// assert_eq!(l.to_string(), "Auto / CA");
/// assert!(Label::default().parts().is_empty());
/// assert_eq!(Label::default().to_string(), "Total");
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Label(Vec<String>);

impl Label {
    /// A label with the given parts.
    pub fn new<S: Into<String>>(parts: impl IntoIterator<Item = S>) -> Self {
        Self(parts.into_iter().map(Into::into).collect())
    }

    /// The label's values, one per key, in key order.
    pub fn parts(&self) -> &[String] {
        &self.0
    }
}

impl From<&str> for Label {
    fn from(s: &str) -> Self {
        Self(vec![s.to_string()])
    }
}

impl From<String> for Label {
    fn from(s: String) -> Self {
        Self(vec![s])
    }
}

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            f.write_str("Total")
        } else {
            f.write_str(&self.0.join(" / "))
        }
    }
}

/// The development column of a long table: ages, or valuation months.
#[derive(Debug, Clone, Copy)]
pub enum DevelopmentColumn<'a> {
    /// Months from the start of the origin period (12, 24, ...).
    Age(&'a [Lag]),
    /// Valuation month of each row; ages are derived from it.
    Valuation(&'a [Month]),
}

impl DevelopmentColumn<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Age(a) => a.len(),
            Self::Valuation(v) => v.len(),
        }
    }
}

/// A long table borrowed from the caller: one row per (keys, origin,
/// development) with one or more measure columns. This is the shape of a
/// claims extract and of the Arrow tables the bindings pass in.
#[derive(Debug, Clone, Copy)]
pub struct Long<'a> {
    /// Key columns as `(name, values)`, one value per row, such as
    /// `("lob", ...)` and `("state", ...)`. Each distinct combination of
    /// key values is a segment. No keys (`&[]`) puts every row in one
    /// segment with an empty label.
    pub keys: &'a [(&'a str, &'a [&'a str])],
    /// Any month inside each row's origin period.
    pub origin: &'a [Month],
    /// Development age or valuation of each row.
    pub development: DevelopmentColumn<'a>,
    /// Measure columns as `(name, values)`. NaN marks a missing value.
    pub values: &'a [(&'a str, &'a [f64])],
    /// Length of an origin period.
    pub origin_grain: Grain,
    /// Spacing of development ages. Must divide the origin grain.
    pub development_grain: Grain,
    /// Whether the values are cumulative (otherwise incremental).
    pub cumulative: bool,
}

/// A long table owned by the caller, as returned by [`Triangle::to_long`].
#[derive(Debug, Clone, PartialEq)]
pub struct LongTable {
    /// Key columns as `(name, values)`, in the triangle's key order; empty
    /// for a triangle without keys.
    pub keys: Vec<(String, Vec<String>)>,
    /// Start month of each row's origin period.
    pub origin: Vec<Month>,
    pub development: Vec<Lag>,
    /// Measure columns; NaN where a measure is not observed on a row.
    pub values: Vec<(String, Vec<f64>)>,
}

/// A loss triangle with four axes, in chainladder-python's order:
/// index (segment) × column (measure) × origin × development (age).
///
/// Values are stored densely with a separate observation mask, so a zero is
/// a valid observation and a hole in the middle of a row is representable.
/// The development axis always holds ages in months; valuation dates are
/// derived ([`Triangle::dev_to_val`]).
///
/// ```
/// use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, Triangle};
///
/// let origin = [2020, 2020, 2021].map(Month::january);
/// let tri = Triangle::from_long(&Long {
///     keys: &[("lob", &["Auto", "Auto", "Home"])],
///     origin: &origin,
///     development: DevelopmentColumn::Age(&[12, 24, 12]),
///     values: &[("paid", &[100.0, 150.0, 110.0])],
///     origin_grain: Grain::Year,
///     development_grain: Grain::Year,
///     cumulative: true,
/// })
/// .unwrap();
/// assert_eq!(tri.key_names(), ["lob"]);
/// assert_eq!(tri.shape(), [2, 1, 2, 2]);
/// assert_eq!(tri.index()[1].parts(), ["Home"]);
/// assert_eq!(tri.get(0, 0, 0, 1), Some(150.0));
/// assert_eq!(tri.get(1, 0, 1, 0), Some(110.0));
/// assert_eq!(tri.get(1, 0, 0, 0), None);
/// assert_eq!(tri.valuation(), Month::new(2021, 12).unwrap());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Triangle {
    values: Vec<f64>,
    mask: Vec<bool>,
    shape: [usize; 4],
    /// Names of the key columns; each index label has one part per key.
    keys: Vec<String>,
    index: Vec<Label>,
    columns: Vec<String>,
    /// Start month of each origin period. A valuation cut can omit empty periods.
    origins: Vec<Month>,
    origin_grain: Grain,
    /// Ages in months. A valuation cut can omit empty ages.
    development: Vec<Lag>,
    development_grain: Grain,
    valuation: Month,
    cumulative: bool,
}

impl Triangle {
    /// Builds a triangle from a long table.
    ///
    /// Origins span every period from the earliest to the latest row, and
    /// ages every development period from the youngest to the oldest.
    /// Rows with the same (keys, origin, age) are summed. NaN values are
    /// treated as missing. Key names must differ from each other and from
    /// the measure names.
    ///
    /// Cumulative input: periods with no rows are unobserved. Incremental
    /// input: as in chainladder-python, a missing row is a period without
    /// movement, so in every (index, column, origin) with any value, cells
    /// up to the valuation are zero increments, and ages run to the oldest
    /// origin's age at the valuation.
    ///
    /// [`Triangle::from_long_report`] builds the same triangle and lists
    /// what an intake check finds in it, the summed rows included.
    pub fn from_long(long: &Long<'_>) -> Result<Self> {
        Self::from_long_counted(long, false).map(|(tri, _)| tri)
    }

    /// [`Triangle::from_long`], and with `count` the number of rows with a
    /// value that landed in each cell (in the triangle's cell order, before
    /// the incremental fill); an empty vector without `count`.
    pub(crate) fn from_long_counted(long: &Long<'_>, count: bool) -> Result<(Self, Vec<u32>)> {
        let n = long.origin.len();
        if n == 0 || long.values.is_empty() {
            return Err(Error::Empty);
        }
        if !long.origin_grain.is_multiple_of(long.development_grain) {
            return Err(Error::InvalidGrain(
                "development grain must divide the origin grain",
            ));
        }
        let check_len = |column: &str, found: usize| {
            if found == n {
                Ok(())
            } else {
                Err(Error::LengthMismatch {
                    column: column.to_string(),
                    expected: n,
                    found,
                })
            }
        };
        let mut keys: Vec<String> = Vec::with_capacity(long.keys.len());
        for (name, values) in long.keys {
            check_len(name, values.len())?;
            if keys.iter().any(|k| k == name) {
                return Err(Error::DuplicateKey(name.to_string()));
            }
            keys.push(name.to_string());
        }
        check_len("development", long.development.len())?;
        let mut columns: Vec<String> = Vec::with_capacity(long.values.len());
        for (name, values) in long.values {
            check_len(name, values.len())?;
            if columns.iter().any(|c| c == name) {
                return Err(Error::DuplicateColumn(name.to_string()));
            }
            if let Some(row) = values.iter().position(|v| v.is_infinite()) {
                return Err(Error::NonFinite {
                    column: name.to_string(),
                    row,
                });
            }
            if keys.iter().any(|k| k == name) {
                return Err(Error::KeyClash(name.to_string()));
            }
            columns.push(name.to_string());
        }

        let starts: Vec<Month> = long
            .origin
            .iter()
            .map(|m| m.floor(long.origin_grain))
            .collect();
        let ages: Vec<i64> = match long.development {
            DevelopmentColumn::Age(ages) => ages.iter().map(|&a| a as i64).collect(),
            DevelopmentColumn::Valuation(vals) => vals
                .iter()
                .zip(&starts)
                .map(|(v, s)| v.months_since(*s) + 1)
                .collect(),
        };
        if let Some(row) = ages.iter().position(|&a| a <= 0) {
            return Err(Error::NonPositiveAge { row });
        }

        let row_labels: Vec<Label> = (0..n)
            .map(|row| Label::new(long.keys.iter().map(|(_, values)| values[row])))
            .collect();
        let mut index = row_labels.clone();
        index.sort();
        index.dedup();

        let first = *starts.iter().min().expect("n > 0");
        let last = *starts.iter().max().expect("n > 0");
        let step = long.origin_grain.months() as i64;
        let n_origins = (last.months_since(first) / step + 1) as usize;
        let origins: Vec<Month> = (0..n_origins)
            .map(|k| first.add_months(k as i64 * step))
            .collect();

        let has_value = |row: usize| long.values.iter().any(|(_, v)| !v[row].is_nan());
        let valuation = (0..n)
            .filter(|&row| has_value(row))
            .map(|row| starts[row].add_months(ages[row] - 1))
            .max()
            .ok_or(Error::Empty)?;

        let youngest = *ages.iter().min().expect("n > 0");
        let mut oldest = *ages.iter().max().expect("n > 0");
        let dev_step = long.development_grain.months() as i64;
        for (row, &age) in ages.iter().enumerate() {
            if (age - youngest) % dev_step != 0 {
                return Err(Error::OffGrid {
                    row,
                    age: age as u32,
                });
            }
        }
        if !long.cumulative {
            // Missing incremental rows are periods without movement, so the
            // grid runs to the oldest origin's age at the valuation.
            let at_valuation = valuation.months_since(first) + 1;
            oldest = oldest.max(youngest + (at_valuation - youngest) / dev_step * dev_step);
        }
        let n_dev = ((oldest - youngest) / dev_step + 1) as usize;
        let development: Vec<Lag> = (0..n_dev)
            .map(|k| (youngest + k as i64 * dev_step) as Lag)
            .collect();

        let shape = [index.len(), columns.len(), n_origins, n_dev];
        let size = checked_size(&shape, n).map_err(|refused| match refused {
            Refused::Span(span) => Error::TooLarge(format!(
                "origins from {} to {} ({n_origins} {} periods) and ages from {youngest} to \
                 {oldest} months ({n_dev} development periods) make {span} cells in each \
                 segment's grid, for {n} rows in all; check the earliest and latest origin and \
                 valuation, since one far from the others spreads the grid this far",
                origins[0],
                origins[n_origins - 1],
                format!("{:?}", long.origin_grain).to_lowercase(),
            )),
            Refused::Total(total) => Error::TooLarge(format!(
                "{} segments by {} columns, each a grid of {n_origins} origins by {n_dev} ages, \
                 make {total} cells for {n} rows in all, more than a triangle holds; a key \
                 column that is close to unique (a claim or policy id) makes a segment of each \
                 row, so key on the segment (line, state) only, or read the segments in \
                 separate triangles",
                shape[0], shape[1],
            )),
        })?;
        let mut tri = Self {
            values: vec![0.0; size],
            mask: vec![false; size],
            shape,
            keys,
            index,
            columns,
            origins,
            origin_grain: long.origin_grain,
            development,
            development_grain: long.development_grain,
            valuation,
            cumulative: long.cumulative,
        };
        let mut rows = if count { vec![0u32; size] } else { Vec::new() };

        for row in 0..n {
            let i = tri
                .index
                .binary_search(&row_labels[row])
                .expect("label collected above");
            let o = (starts[row].months_since(first) / step) as usize;
            let d = ((ages[row] - youngest) / dev_step) as usize;
            for (c, (_, values)) in long.values.iter().enumerate() {
                let v = values[row];
                if v.is_nan() {
                    continue;
                }
                let at = tri.offset(i, c, o, d);
                tri.values[at] += v;
                tri.mask[at] = true;
                if count {
                    rows[at] = rows[at].saturating_add(1);
                }
            }
        }
        if !long.cumulative {
            tri.fill_missing_increments();
        }
        Ok((tri, rows))
    }

    /// Marks every unobserved cell up to the valuation as a zero increment,
    /// in each (index, column, origin) row that has any observation, as
    /// chainladder-python does: a claims extract has no row for a period
    /// without payments.
    fn fill_missing_increments(&mut self) {
        let [ni, nc, no, nd] = self.shape;
        for i in 0..ni {
            for c in 0..nc {
                for o in 0..no {
                    let row = self.offset(i, c, o, 0);
                    if !self.mask[row..row + nd].contains(&true) {
                        continue;
                    }
                    for d in 0..nd {
                        if !self.mask[row + d] && self.valuation_of(o, d) <= self.valuation {
                            self.mask[row + d] = true;
                        }
                    }
                }
            }
        }
    }

    /// One-segment triangles stacked as the segments of one triangle, under
    /// the key `key` with each triangle's name as its value (the programs of
    /// [`HierarchicalBf`](crate::HierarchicalBf), say), through each one's
    /// long table: the measure columns `columns` (each kept once), at the
    /// triangles' common grains and cumulative state.
    ///
    /// Errors ([`Error::Stack`]) for no triangles, a name that is empty or
    /// used twice, a triangle with several segments or without one of the
    /// columns, grains or cumulative states that differ from the first's,
    /// and a column named `key` (#838: one rule for Python and R).
    ///
    /// ```
    /// use prospicio_core::{Grain, Lag, Month};
    /// use prospicio_reserving::{DevelopmentColumn, Long, Triangle};
    ///
    /// let one = |v: f64| {
    ///     let origin = [Month::new(2020, 1).unwrap(); 2];
    ///     let age: [Lag; 2] = [12, 24];
    ///     Triangle::from_long(&Long {
    ///         keys: &[],
    ///         origin: &origin,
    ///         development: DevelopmentColumn::Age(&age),
    ///         values: &[("paid", &[v, 2.0 * v])],
    ///         origin_grain: Grain::Year,
    ///         development_grain: Grain::Year,
    ///         cumulative: true,
    ///     })
    ///     .unwrap()
    /// };
    /// let (a, b) = (one(100.0), one(50.0));
    /// let stacked = Triangle::stack(&[("A", &a), ("B", &b)], "program", &["paid"]).unwrap();
    /// assert_eq!(stacked.shape()[0], 2);
    /// assert!(Triangle::stack(&[("A", &a), ("A", &b)], "program", &["paid"]).is_err());
    /// assert!(Triangle::stack(&[("A", &a)], "paid", &["paid"]).is_err());
    /// ```
    pub fn stack(triangles: &[(&str, &Triangle)], key: &str, columns: &[&str]) -> Result<Triangle> {
        let stack = |why: String| Error::Stack(why);
        if triangles.is_empty() {
            return Err(stack("no triangles to stack".into()));
        }
        let mut cols: Vec<&str> = Vec::with_capacity(columns.len());
        for c in columns {
            if !cols.contains(c) {
                cols.push(c);
            }
        }
        if cols.contains(&key) {
            return Err(stack(format!(
                "a column named {key:?} clashes with the key of the stacked triangle"
            )));
        }
        let mut names: Vec<&str> = Vec::new();
        let (mut origin, mut development) = (Vec::new(), Vec::new());
        let mut values: Vec<Vec<f64>> = vec![Vec::new(); cols.len()];
        let mut seen: Vec<&str> = Vec::with_capacity(triangles.len());
        let (first_name, first) = triangles[0];
        for &(name, t) in triangles {
            if name.is_empty() {
                return Err(stack(format!("a {key} has an empty name")));
            }
            if seen.contains(&name) {
                return Err(stack(format!("{key} name {name:?} is used twice")));
            }
            seen.push(name);
            if t.shape[0] != 1 {
                return Err(stack(format!(
                    "{key} {name:?} has {} segments; each {key} is a triangle with one",
                    t.shape[0]
                )));
            }
            for c in &cols {
                if t.column_position(c).is_err() {
                    return Err(stack(format!("{key} {name:?} has no column {c:?}")));
                }
            }
            if (t.origin_grain(), t.development_grain(), t.is_cumulative())
                != (
                    first.origin_grain(),
                    first.development_grain(),
                    first.is_cumulative(),
                )
            {
                return Err(stack(format!(
                    "{key} {name:?} differs from {first_name:?} in its grains or its cumulative state"
                )));
            }
            let long = t.to_long();
            names.extend(std::iter::repeat_n(name, long.origin.len()));
            origin.extend(long.origin);
            development.extend(long.development);
            for (c, out) in cols.iter().zip(&mut values) {
                let (_, v) = long
                    .values
                    .iter()
                    .find(|(n, _)| n == c)
                    .expect("checked above");
                out.extend_from_slice(v);
            }
        }
        let values: Vec<(&str, &[f64])> = cols
            .iter()
            .zip(&values)
            .map(|(c, v)| (*c, v.as_slice()))
            .collect();
        let mut stacked = Triangle::from_long(&Long {
            keys: &[(key, &names)],
            origin: &origin,
            development: DevelopmentColumn::Age(&development),
            values: &values,
            origin_grain: first.origin_grain(),
            development_grain: first.development_grain(),
            cumulative: first.is_cumulative(),
        })?;
        if !first.is_cumulative() {
            // `from_long` fills every unobserved incremental up to the
            // latest valuation of all programs with an observed zero. A
            // program valued earlier, or missing a cell of its own, never
            // observed those cells (#942): give each back its own mask.
            for &(name, t) in triangles {
                let i = stacked
                    .index
                    .binary_search(&Label::new([name]))
                    .expect("every program is a segment");
                for (c, col) in cols.iter().enumerate() {
                    let tc = t.column_position(col).expect("checked above");
                    for (o, start) in stacked.origins.iter().enumerate() {
                        let to = t.origins.iter().position(|s| s == start);
                        for (d, age) in stacked.development.iter().enumerate() {
                            let td = t.development.iter().position(|a| a == age);
                            let seen = match (to, td) {
                                (Some(to), Some(td)) => t.mask[t.offset(0, tc, to, td)],
                                _ => false,
                            };
                            if !seen {
                                let at = stacked.offset(i, c, o, d);
                                stacked.mask[at] = false;
                                stacked.values[at] = 0.0;
                            }
                        }
                    }
                }
            }
        }
        Ok(stacked)
    }

    /// The triangle as a long table: one row per (segment, origin, age) with
    /// at least one observed measure, in axis order, with the segment's key
    /// values as named columns.
    pub fn to_long(&self) -> LongTable {
        let [ni, nc, no, nd] = self.shape;
        let mut out = LongTable {
            keys: self.keys.iter().map(|k| (k.clone(), Vec::new())).collect(),
            origin: Vec::new(),
            development: Vec::new(),
            values: self
                .columns
                .iter()
                .map(|c| (c.clone(), Vec::new()))
                .collect(),
        };
        for i in 0..ni {
            for o in 0..no {
                for d in 0..nd {
                    if !(0..nc).any(|c| self.mask[self.offset(i, c, o, d)]) {
                        continue;
                    }
                    for ((_, column), part) in out.keys.iter_mut().zip(self.index[i].parts()) {
                        column.push(part.clone());
                    }
                    out.origin.push(self.origins[o]);
                    out.development.push(self.development[d]);
                    for (c, (_, column)) in out.values.iter_mut().enumerate() {
                        column.push(self.get(i, c, o, d).unwrap_or(f64::NAN));
                    }
                }
            }
        }
        out
    }

    fn offset(&self, i: usize, c: usize, o: usize, d: usize) -> usize {
        let [_, nc, no, nd] = self.shape;
        ((i * nc + c) * no + o) * nd + d
    }

    /// Axis lengths: `[index, column, origin, development]`.
    pub fn shape(&self) -> [usize; 4] {
        self.shape
    }

    /// Names of the key columns, in the order supplied to
    /// [`Triangle::from_long`]; empty for a triangle without keys.
    pub fn key_names(&self) -> &[String] {
        &self.keys
    }

    /// Labels of the index axis, one part per key, sorted.
    pub fn index(&self) -> &[Label] {
        &self.index
    }

    /// Names of the measure columns, in the order supplied.
    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    /// Position of the column named `name`.
    pub fn column_position(&self, name: &str) -> Result<usize> {
        self.columns
            .iter()
            .position(|c| c == name)
            .ok_or_else(|| Error::UnknownColumn(name.to_string()))
    }

    /// The origin periods, oldest first.
    pub fn origins(&self) -> Vec<Period> {
        self.origins
            .iter()
            .map(|&m| Period::containing(m, self.origin_grain))
            .collect()
    }

    /// Length of an origin period.
    pub fn origin_grain(&self) -> Grain {
        self.origin_grain
    }

    /// Development ages in months, youngest first.
    pub fn development(&self) -> &[Lag] {
        &self.development
    }

    /// Spacing of the development ages.
    pub fn development_grain(&self) -> Grain {
        self.development_grain
    }

    /// Month of the latest diagonal (the latest observed valuation).
    pub fn valuation(&self) -> Month {
        self.valuation
    }

    /// Whether the values are cumulative (otherwise incremental).
    pub fn is_cumulative(&self) -> bool {
        self.cumulative
    }

    /// The value at the given axis positions, if observed.
    pub fn get(&self, index: usize, column: usize, origin: usize, dev: usize) -> Option<f64> {
        let [ni, nc, no, nd] = self.shape;
        if index >= ni || column >= nc || origin >= no || dev >= nd {
            return None;
        }
        let at = self.offset(index, column, origin, dev);
        self.mask[at].then_some(self.values[at])
    }

    /// Valuation month of the cell at `origin`, `dev`.
    pub fn valuation_of(&self, origin: usize, dev: usize) -> Month {
        self.origins[origin].add_months(self.development[dev] as i64 - 1)
    }

    /// Applies `f` to each (index, column, origin) row of values and mask.
    fn map_rows(&self, mut f: impl FnMut(&mut [f64], &[bool])) -> Self {
        let mut out = self.clone();
        let nd = self.shape[3];
        for (values, mask) in out
            .values
            .chunks_exact_mut(nd)
            .zip(self.mask.chunks_exact(nd))
        {
            f(values, mask);
        }
        out
    }

    /// Incremental values: each observed value minus the previous observed
    /// value in its row. Unobserved cells stay unobserved, so the increment
    /// after a hole covers the whole gap.
    pub fn to_incremental(&self) -> Self {
        if !self.cumulative {
            return self.clone();
        }
        let mut out = self.map_rows(|values, mask| {
            let mut previous = 0.0;
            for (v, &seen) in values.iter_mut().zip(mask) {
                if seen {
                    let current = *v;
                    *v -= previous;
                    previous = current;
                }
            }
        });
        out.cumulative = false;
        out
    }

    /// Cumulative values: running sums of the observed increments.
    pub fn to_cumulative(&self) -> Self {
        if self.cumulative {
            return self.clone();
        }
        let mut out = self.map_rows(|values, mask| {
            let mut total = 0.0;
            for (v, &seen) in values.iter_mut().zip(mask) {
                if seen {
                    total += *v;
                    *v = total;
                }
            }
        });
        out.cumulative = true;
        out
    }

    /// The latest observed value of every (index, column, origin).
    pub fn latest_diagonal(&self) -> Diagonal {
        let nd = self.shape[3];
        let cells = self
            .values
            .chunks_exact(nd)
            .zip(self.mask.chunks_exact(nd))
            .map(|(values, mask)| {
                let d = mask.iter().rposition(|&seen| seen)?;
                Some((self.development[d], values[d]))
            })
            .collect();
        Diagonal {
            cells,
            shape: [self.shape[0], self.shape[1], self.shape[2]],
        }
    }

    /// Age-to-age link ratios of the cumulative values. Development position
    /// `d` holds the ratio from age `d` to age `d + 1`, observed only where
    /// both ages are observed and the earlier value is non-zero. The result
    /// is marked as not cumulative.
    pub fn link_ratios(&self) -> Self {
        let cum = self.to_cumulative();
        let [ni, nc, no, nd] = self.shape;
        let nl = nd.saturating_sub(1);
        let mut out = Self {
            values: vec![0.0; ni * nc * no * nl],
            mask: vec![false; ni * nc * no * nl],
            shape: [ni, nc, no, nl],
            development: self.development[..nl].to_vec(),
            cumulative: false,
            ..self.clone()
        };
        for i in 0..ni {
            for c in 0..nc {
                for o in 0..no {
                    for d in 0..nl {
                        let (Some(from), Some(to)) = (cum.get(i, c, o, d), cum.get(i, c, o, d + 1))
                        else {
                            continue;
                        };
                        if from != 0.0 {
                            let at = out.offset(i, c, o, d);
                            out.values[at] = to / from;
                            out.mask[at] = true;
                        }
                    }
                }
            }
        }
        out
    }

    /// The segments whose key values satisfy every condition: each
    /// `(key, values)` keeps segments whose value of `key` is one of
    /// `values`, and conditions combine with AND. Segments keep their order;
    /// no conditions keep every segment.
    ///
    /// Errors: a key that does not exist or is named twice, a value that no
    /// segment has or that is given twice, an empty value list, and a
    /// selection that matches no segment.
    ///
    /// ```
    /// use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, Triangle};
    ///
    /// let tri = Triangle::from_long(&Long {
    ///     keys: &[("lob", &["Auto", "Auto", "Home"]), ("state", &["CA", "NY", "NY"])],
    ///     origin: &[Month::january(2020); 3],
    ///     development: DevelopmentColumn::Age(&[12, 12, 12]),
    ///     values: &[("paid", &[1.0, 2.0, 3.0])],
    ///     origin_grain: Grain::Year,
    ///     development_grain: Grain::Year,
    ///     cumulative: true,
    /// })
    /// .unwrap();
    /// let ny = tri.select(&[("state", &["NY"])]).unwrap();
    /// assert_eq!(ny.shape()[0], 2);
    /// let auto_ny = tri.select(&[("lob", &["Auto"]), ("state", &["NY"])]).unwrap();
    /// assert_eq!(auto_ny.get(0, 0, 0, 0), Some(2.0));
    /// ```
    pub fn select(&self, conditions: &[(&str, &[&str])]) -> Result<Self> {
        let mut seen: Vec<usize> = Vec::with_capacity(conditions.len());
        for (key, values) in conditions {
            let k = self.key_position(key)?;
            if seen.contains(&k) {
                return Err(Error::DuplicateKey(key.to_string()));
            }
            seen.push(k);
            if values.is_empty() {
                return Err(Error::EmptySelection);
            }
            for (n, value) in values.iter().enumerate() {
                if values[..n].contains(value) {
                    return Err(Error::DuplicateKeyValue {
                        key: key.to_string(),
                        value: value.to_string(),
                    });
                }
                if !self.index.iter().any(|l| l.parts()[k] == *value) {
                    return Err(Error::UnknownKeyValue {
                        key: key.to_string(),
                        value: value.to_string(),
                    });
                }
            }
        }
        let index_pos: Vec<usize> = (0..self.shape[0])
            .filter(|&i| {
                let parts = self.index[i].parts();
                conditions
                    .iter()
                    .zip(&seen)
                    .all(|((_, values), &k)| values.contains(&parts[k].as_str()))
            })
            .collect();
        if index_pos.is_empty() {
            return Err(Error::NoSegments);
        }
        let column_pos: Vec<usize> = (0..self.shape[1]).collect();
        Ok(self.take(&index_pos, &column_pos))
    }

    /// The named measure columns, in the order given. Naming a column twice,
    /// one that does not exist, or none is an error.
    pub fn select_columns(&self, columns: &[&str]) -> Result<Self> {
        if columns.is_empty() {
            return Err(Error::EmptySelection);
        }
        let column_pos: Vec<usize> = columns
            .iter()
            .map(|n| self.column_position(n))
            .collect::<Result<_>>()?;
        if let Some(k) = (1..column_pos.len()).find(|&k| column_pos[..k].contains(&column_pos[k])) {
            return Err(Error::DuplicateColumn(self.columns[column_pos[k]].clone()));
        }
        let index_pos: Vec<usize> = (0..self.shape[0]).collect();
        Ok(self.take(&index_pos, &column_pos))
    }

    /// Return a copy with `name` appended as the sum of each named
    /// measure times its coefficient, in the supplied order.
    ///
    /// Every term must be observed at a cell for the result to be
    /// observed there, even a term with coefficient zero. An observed
    /// zero remains a value. Inputs keep their cumulative or incremental
    /// basis. Terms must be nonempty and coefficients and results finite.
    pub fn with_linear_column(&self, name: &str, terms: &[(&str, f64)]) -> Result<Self> {
        if terms.is_empty() {
            return Err(Error::EmptySelection);
        }
        if self.keys.iter().any(|k| k == name) {
            return Err(Error::KeyClash(name.to_string()));
        }
        let terms = terms
            .iter()
            .map(|&(column, weight)| {
                if !weight.is_finite() {
                    return Err(Error::InvalidSetting {
                        name: "coefficient",
                        value: weight,
                        expected: "a finite number",
                    });
                }
                Ok((self.column_position(column)?, weight))
            })
            .collect::<Result<Vec<_>>>()?;
        self.append_measure(name, |i, o, d| {
            let value = terms.iter().try_fold(0.0, |sum, &(c, w)| {
                self.get(i, c, o, d).map(|x| sum + w * x)
            });
            if value.is_some_and(|x| !x.is_finite()) {
                return Err(Error::NonFinite {
                    column: name.to_string(),
                    row: (i * self.shape[2] + o) * self.shape[3] + d,
                });
            }
            Ok(value)
        })
    }

    /// A copy with one more measure column `name`: the cells of column
    /// `source`, each multiplied by the factor of its origin (`factors`, one
    /// per origin of the triangle, the same in every index position). The
    /// mask is the source's, and the values keep the source's basis
    /// (cumulative or incremental), so a factor per origin scales both alike.
    pub(crate) fn with_scaled_column(
        &self,
        source: &str,
        name: &str,
        factors: &[f64],
    ) -> Result<Self> {
        let src = self.column_position(source)?;
        if self.columns.iter().any(|c| c == name) {
            return Err(Error::DuplicateColumn(name.to_string()));
        }
        let [ni, nc, no, nd] = self.shape;
        if factors.len() != no {
            return Err(Error::LengthMismatch {
                column: name.to_string(),
                expected: no,
                found: factors.len(),
            });
        }
        let block = no * nd;
        let mut values = Vec::with_capacity(ni * (nc + 1) * block);
        let mut mask = Vec::with_capacity(values.capacity());
        for i in 0..ni {
            let at = self.offset(i, 0, 0, 0);
            values.extend_from_slice(&self.values[at..at + nc * block]);
            mask.extend_from_slice(&self.mask[at..at + nc * block]);
            let at = self.offset(i, src, 0, 0);
            for (o, factor) in factors.iter().enumerate() {
                let row = at + o * nd;
                values.extend(self.values[row..row + nd].iter().map(|v| v * factor));
                mask.extend_from_slice(&self.mask[row..row + nd]);
            }
        }
        let mut columns = self.columns.clone();
        columns.push(name.to_string());
        Ok(Self {
            values,
            mask,
            shape: [ni, nc + 1, no, nd],
            columns,
            ..self.clone()
        })
    }

    fn append_measure(
        &self,
        name: &str,
        cell: impl Fn(usize, usize, usize) -> Result<Option<f64>>,
    ) -> Result<Self> {
        if self.columns.iter().any(|c| c == name) {
            return Err(Error::DuplicateColumn(name.to_string()));
        }
        let [ni, nc, no, nd] = self.shape;
        let block = no * nd;
        let mut values = Vec::with_capacity(ni * (nc + 1) * block);
        let mut mask = Vec::with_capacity(values.capacity());
        for i in 0..ni {
            let at = self.offset(i, 0, 0, 0);
            values.extend_from_slice(&self.values[at..at + nc * block]);
            mask.extend_from_slice(&self.mask[at..at + nc * block]);
            for o in 0..no {
                for d in 0..nd {
                    let value = cell(i, o, d)?;
                    values.push(value.unwrap_or_default());
                    mask.push(value.is_some());
                }
            }
        }
        let mut columns = self.columns.clone();
        columns.push(name.to_string());
        Ok(Self {
            values,
            mask,
            shape: [ni, nc + 1, no, nd],
            columns,
            ..self.clone()
        })
    }

    /// A copy with the increments of `column` each multiplied by
    /// `factor(valuation month of its cell)`, in the triangle's basis: a
    /// cumulative row is differenced, scaled and cumulated again, touching
    /// no other column, in every index position. The mask is unchanged; an
    /// increment after a hole is scaled at its own cell's month
    /// (`reserving-inflation.md` decision 2).
    pub(crate) fn scale_increments(
        &self,
        column: &str,
        mut factor: impl FnMut(Month) -> Result<f64>,
    ) -> Result<Self> {
        let c = self.column_position(column)?;
        let [ni, _, no, nd] = self.shape;
        let mut out = self.clone();
        for i in 0..ni {
            for o in 0..no {
                let (mut before, mut total) = (0.0, 0.0);
                for d in 0..nd {
                    let at = self.offset(i, c, o, d);
                    if !self.mask[at] {
                        continue;
                    }
                    let value = self.values[at];
                    let increment = if self.cumulative {
                        value - before
                    } else {
                        value
                    };
                    before = value;
                    let scaled = increment * factor(self.valuation_of(o, d))?;
                    total += scaled;
                    out.values[at] = if self.cumulative { total } else { scaled };
                }
            }
        }
        Ok(out)
    }

    /// The cumulative cells of `column` in the only index position, origin
    /// by origin (each row one value per development age, `None` where
    /// unobserved), over every origin and age of the triangle. The count and
    /// severity methods (`frequency_severity`, `berquist_sherman`) read their
    /// columns with it.
    pub(crate) fn cells(&self, column: &str) -> Result<Vec<Vec<Option<f64>>>> {
        if self.shape[0] != 1 {
            return Err(Error::MultipleSegments(self.shape[0]));
        }
        let c = self.column_position(column)?;
        let cum = self.to_cumulative();
        let [_, _, no, nd] = self.shape;
        Ok((0..no)
            .map(|o| (0..nd).map(|d| cum.get(0, c, o, d)).collect())
            .collect())
    }

    /// A cumulative copy of a single-segment triangle with the column `name`
    /// holding `rows` (one row per origin, one value per age, `None` where
    /// unobserved): the column is replaced when it exists and added last
    /// otherwise.
    pub(crate) fn with_cells(&self, name: &str, rows: &[Vec<Option<f64>>]) -> Result<Self> {
        if self.shape[0] != 1 {
            return Err(Error::MultipleSegments(self.shape[0]));
        }
        let [_, nc, no, nd] = self.shape;
        if rows.len() != no || rows.iter().any(|r| r.len() != nd) {
            return Err(Error::LengthMismatch {
                column: name.to_string(),
                expected: no * nd,
                found: rows.iter().map(Vec::len).sum(),
            });
        }
        let mut out = self.to_cumulative();
        let c = match out.columns.iter().position(|n| n == name) {
            Some(c) => c,
            None => {
                let block = no * nd;
                out.values.extend(std::iter::repeat_n(0.0, block));
                out.mask.extend(std::iter::repeat_n(false, block));
                out.columns.push(name.to_string());
                out.shape = [1, nc + 1, no, nd];
                nc
            }
        };
        for (o, row) in rows.iter().enumerate() {
            for (d, v) in row.iter().enumerate() {
                let at = out.offset(0, c, o, d);
                match v {
                    Some(v) if v.is_finite() => {
                        out.values[at] = *v;
                        out.mask[at] = true;
                    }
                    _ => {
                        out.values[at] = 0.0;
                        out.mask[at] = false;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Sums the segments that share the values of `keys`, dropping the other
    /// keys. The result has `keys` as its keys, in the order given, and its
    /// segments sorted by them; `&[]` sums everything into one segment
    /// without keys.
    ///
    /// Cumulative values are summed cell by cell, and a cell is observed if
    /// any of its members is. An incremental triangle is summed as
    /// cumulative values and returned incremental. Unknown or repeated keys
    /// are an error.
    ///
    /// ```
    /// use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, Triangle};
    ///
    /// let tri = Triangle::from_long(&Long {
    ///     keys: &[("lob", &["Auto", "Auto", "Home"]), ("state", &["CA", "NY", "NY"])],
    ///     origin: &[Month::january(2020); 3],
    ///     development: DevelopmentColumn::Age(&[12, 12, 12]),
    ///     values: &[("paid", &[1.0, 2.0, 3.0])],
    ///     origin_grain: Grain::Year,
    ///     development_grain: Grain::Year,
    ///     cumulative: true,
    /// })
    /// .unwrap();
    /// let by_lob = tri.group_by(&["lob"]).unwrap();
    /// assert_eq!(by_lob.key_names(), ["lob"]);
    /// assert_eq!(by_lob.get(0, 0, 0, 0), Some(3.0));
    /// assert_eq!(tri.group_by(&[]).unwrap().get(0, 0, 0, 0), Some(6.0));
    /// ```
    pub fn group_by(&self, keys: &[&str]) -> Result<Self> {
        let mut positions: Vec<usize> = Vec::with_capacity(keys.len());
        for key in keys {
            let k = self.key_position(key)?;
            if positions.contains(&k) {
                return Err(Error::DuplicateKey(key.to_string()));
            }
            positions.push(k);
        }
        let source = self.to_cumulative();
        let mut groups: BTreeMap<Label, Vec<usize>> = BTreeMap::new();
        for (i, label) in self.index.iter().enumerate() {
            let parts = positions.iter().map(|&k| label.parts()[k].clone());
            groups.entry(Label::new(parts)).or_default().push(i);
        }
        let [_, nc, no, nd] = self.shape;
        let block = nc * no * nd;
        let mut values = vec![0.0; groups.len() * block];
        let mut mask = vec![false; groups.len() * block];
        for (g, members) in groups.values().enumerate() {
            for &i in members {
                let from = source.offset(i, 0, 0, 0);
                for at in 0..block {
                    if source.mask[from + at] {
                        values[g * block + at] += source.values[from + at];
                        mask[g * block + at] = true;
                    }
                }
            }
        }
        let out = Self {
            values,
            mask,
            shape: [groups.len(), nc, no, nd],
            keys: keys.iter().map(|k| k.to_string()).collect(),
            index: groups.into_keys().collect(),
            ..source
        };
        Ok(if self.cumulative {
            out
        } else {
            out.to_incremental()
        })
    }

    /// The triangle with the development ages up to `age` months: every
    /// age at or before it is kept, in every segment, measure and origin,
    /// and the later ages are left out, as chainladder-python's
    /// `tri[tri.development <= age]`. A dropped age is not folded into a
    /// tail, so a method fitted on the result has no development past the
    /// last kept age unless it is given a tail.
    ///
    /// `age` need not be one of the triangle's ages: any value at or past
    /// the first age keeps the ages up to it, and one at or past the last
    /// age returns the triangle unchanged. The origins, the measures (a
    /// premium column among them), the grains and the basis (cumulative or
    /// incremental) are kept; the valuation becomes the latest valuation of
    /// a kept observed cell. A measure observed only at a dropped age (a
    /// premium recorded once at each origin's latest age, say) loses those
    /// cells, and an origin observed only at dropped ages keeps an empty
    /// row: the fits trim it when it is the first or the last origin of a
    /// segment and refuse it between observed origins.
    ///
    /// On a cumulative triangle where every origin keeps an observed cell,
    /// the result is what [`Triangle::from_long`] builds from the rows of
    /// [`Triangle::to_long`] at the kept ages; an origin left without cells
    /// (the oldest origins of a trapezoid, observed only at later ages) is
    /// not in those rows, so the rebuild has fewer origins, while the fits
    /// give the same results on both. On an incremental one it is not: `from_long` runs an incremental table's
    /// ages to the oldest origin's age at the valuation and fills the
    /// missing rows with zero increments, so the rebuild brings the dropped
    /// ages back. This method cuts the development axis itself.
    ///
    /// An `age` before the first age, which keeps nothing, is
    /// [`Error::AgeBeforeFirst`], and a cut that leaves no observed cell is
    /// [`Error::Empty`].
    ///
    /// ```
    /// use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, Triangle};
    ///
    /// let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
    /// let tri = Triangle::from_long(&Long {
    ///     keys: &[],
    ///     origin: &origin,
    ///     development: DevelopmentColumn::Age(&[12, 24, 36, 12, 24, 12]),
    ///     values: &[("paid", &[100.0, 150.0, 145.0, 110.0, 170.0, 120.0])],
    ///     origin_grain: Grain::Year,
    ///     development_grain: Grain::Year,
    ///     cumulative: true,
    /// })
    /// .unwrap();
    /// let cut = tri.max_age(24).unwrap();
    /// assert_eq!(cut.development(), &[12, 24]);
    /// assert_eq!(cut.get(0, 0, 0, 1), Some(150.0));
    /// assert_eq!(tri.max_age(30).unwrap(), cut);
    /// assert_eq!(tri.max_age(36).unwrap(), tri);
    /// assert!(tri.max_age(6).is_err());
    /// ```
    pub fn max_age(&self, age: Lag) -> Result<Self> {
        let nd = self.shape[3];
        let kept = self.development.iter().take_while(|&&a| a <= age).count();
        if kept == nd {
            return Ok(self.clone());
        }
        if kept == 0 {
            return Err(Error::AgeBeforeFirst {
                age,
                first: self.development[0],
            });
        }
        let rows = self.values.len() / nd;
        let mut values = Vec::with_capacity(rows * kept);
        let mut mask = Vec::with_capacity(rows * kept);
        for (row_values, row_mask) in self.values.chunks_exact(nd).zip(self.mask.chunks_exact(nd)) {
            values.extend_from_slice(&row_values[..kept]);
            mask.extend_from_slice(&row_mask[..kept]);
        }
        let mut out = Self {
            values,
            mask,
            shape: [self.shape[0], self.shape[1], self.shape[2], kept],
            development: self.development[..kept].to_vec(),
            ..self.clone()
        };
        let no = self.shape[2];
        out.valuation = out
            .mask
            .chunks_exact(kept)
            .enumerate()
            .flat_map(|(row, seen)| {
                let o = row % no;
                seen.iter()
                    .enumerate()
                    .filter(|&(_, &s)| s)
                    .map(move |(d, _)| (o, d))
            })
            .map(|(o, d)| out.valuation_of(o, d))
            .max()
            .ok_or(Error::Empty)?;
        Ok(out)
    }

    /// Keep observations through `valuation` across every segment and
    /// measure. Drop origins and ages with no retained observation. The
    /// result is valued at the latest retained month, which can precede
    /// the cutoff. Returns [`Error::Empty`] before the first observation.
    ///
    /// Incremental inputs stay incremental, including observed zeroes.
    /// The cut neither fills gaps nor converts the amounts to cumulative.
    pub fn as_at(&self, valuation: Month) -> Result<Self> {
        let [ni, nc, no, nd] = self.shape;
        let mut origins = vec![false; no];
        let mut ages = vec![false; nd];
        let mut latest = None;
        for (pos, &seen) in self.mask.iter().enumerate() {
            if seen {
                let o = pos / nd % no;
                let d = pos % nd;
                let month = self.valuation_of(o, d);
                if month <= valuation {
                    origins[o] = true;
                    ages[d] = true;
                    latest = latest.max(Some(month));
                }
            }
        }
        let latest = latest.ok_or(Error::Empty)?;
        let kept = |flags: Vec<bool>| {
            flags
                .into_iter()
                .enumerate()
                .filter_map(|(i, keep)| keep.then_some(i))
                .collect::<Vec<_>>()
        };
        let rows = kept(origins);
        let cols = kept(ages);
        let shape = [ni, nc, rows.len(), cols.len()];
        let size = shape.iter().product();
        let mut values = Vec::with_capacity(size);
        let mut mask = Vec::with_capacity(size);
        for i in 0..ni {
            for c in 0..nc {
                for &o in &rows {
                    for &d in &cols {
                        let pos = self.offset(i, c, o, d);
                        let seen = self.mask[pos] && self.valuation_of(o, d) <= valuation;
                        mask.push(seen);
                        // Discard future amounts from the backing array too.
                        values.push(if seen { self.values[pos] } else { 0.0 });
                    }
                }
            }
        }
        Ok(Self {
            values,
            mask,
            shape,
            keys: self.keys.clone(),
            index: self.index.clone(),
            columns: self.columns.clone(),
            origins: rows.iter().map(|&o| self.origins[o]).collect(),
            origin_grain: self.origin_grain,
            development: cols.iter().map(|&d| self.development[d]).collect(),
            development_grain: self.development_grain,
            valuation: latest,
            cumulative: self.cumulative,
        })
    }

    /// Position of the key column named `name`.
    fn key_position(&self, name: &str) -> Result<usize> {
        self.keys
            .iter()
            .position(|k| k == name)
            .ok_or_else(|| Error::UnknownKey(name.to_string()))
    }

    /// The given index positions and columns, in that order.
    fn take(&self, index_pos: &[usize], column_pos: &[usize]) -> Self {
        let [_, _, no, nd] = self.shape;
        let block = no * nd;
        let mut values = Vec::with_capacity(index_pos.len() * column_pos.len() * block);
        let mut mask = Vec::with_capacity(values.capacity());
        for &i in index_pos {
            for &c in column_pos {
                let at = self.offset(i, c, 0, 0);
                values.extend_from_slice(&self.values[at..at + block]);
                mask.extend_from_slice(&self.mask[at..at + block]);
            }
        }
        Self {
            values,
            mask,
            shape: [index_pos.len(), column_pos.len(), no, nd],
            index: index_pos.iter().map(|&i| self.index[i].clone()).collect(),
            columns: column_pos
                .iter()
                .map(|&c| self.columns[c].clone())
                .collect(),
            ..self.clone()
        }
    }

    /// A calendar view: the development axis as valuation months.
    pub fn dev_to_val(&self) -> CalendarView<'_> {
        let mut valuations: Vec<Month> = (0..self.shape[2])
            .flat_map(|o| (0..self.shape[3]).map(move |d| (o, d)))
            .map(|(o, d)| self.valuation_of(o, d))
            .filter(|&v| v <= self.valuation)
            .collect();
        valuations.sort();
        valuations.dedup();
        CalendarView {
            triangle: self,
            valuations,
        }
    }

    /// The cumulative value at `valuation` of a coarsened cell whose
    /// sub-origins are `subs`, or NaN if it is not observed. A sub-origin
    /// counts once it has an observed cell at or before the valuation (one
    /// with no cell yet, or none at all, has reported nothing). Each one
    /// that counts must be observed at the valuation itself, at its latest
    /// cell within one source development period of it, or the coarsened
    /// cell is unknown: a sum that left it out would treat its missing value
    /// as nil.
    fn coarsened_cell(
        &self,
        cum: &Self,
        i: usize,
        c: usize,
        subs: &[usize],
        valuation: Month,
        source_step: i64,
    ) -> f64 {
        let window_start = valuation.add_months(-source_step);
        let mut sum = 0.0;
        let mut any = false;
        for &o in subs {
            // The sub-origin's latest grid cell at or before the valuation.
            let Some(d) = (0..self.shape[3])
                .rev()
                .find(|&d| self.valuation_of(o, d) <= valuation)
            else {
                continue;
            };
            if (0..=d).all(|k| cum.get(i, c, o, k).is_none()) {
                continue;
            }
            match cum.get(i, c, o, d) {
                Some(x) if self.valuation_of(o, d) > window_start => {
                    sum += x;
                    any = true;
                }
                _ => return f64::NAN,
            }
        }
        if any { sum } else { f64::NAN }
    }

    /// Coarsens the origin and development periods, as chainladder-python's
    /// `grain()`. Both new grains must be multiples of the current ones, and
    /// the development grain must divide the origin grain.
    ///
    /// The cumulative value of a new origin at a valuation is the sum of its
    /// sub-origins' cumulative values then. A sub-origin with no rows, a
    /// later start or no observed cell yet contributes nothing rather than
    /// masking the cell. Every other sub-origin must be observed at the
    /// valuation itself, or the cell is not observed: a missing diagonal, an
    /// unobserved coarsened period or one sub-origin's missing cell stays
    /// missing rather than counting as nil or repeating an earlier value.
    /// An incremental triangle is coarsened through its cumulative values,
    /// so it agrees with its cumulative twin and a masked cell is missing in
    /// the same way; `from_long` has already filled an incremental table's
    /// missing rows up to the valuation with zero increments, so such a row
    /// counts as nil. Valuations are
    /// kept every development period back from the triangle's valuation, so
    /// a partial latest period keeps its exact latest diagonal and ages are
    /// measured from the new origin start.
    pub fn grain(&self, origin_grain: Grain, development_grain: Grain) -> Result<Self> {
        if !origin_grain.is_multiple_of(self.origin_grain) {
            return Err(Error::InvalidGrain(
                "origin grain must be a multiple of the current origin grain",
            ));
        }
        if !development_grain.is_multiple_of(self.development_grain) {
            return Err(Error::InvalidGrain(
                "development grain must be a multiple of the current development grain",
            ));
        }
        if (origin_grain, development_grain) == (self.origin_grain, self.development_grain) {
            return Ok(self.clone());
        }
        let cum = self.to_cumulative();
        let [ni, nc, no, nd] = self.shape;
        let dev_step = development_grain.months() as i64;
        let source_step = self.development_grain.months() as i64;

        // (index, new origin start) -> the sub-origins with an observed cell.
        let mut groups: BTreeMap<(usize, Month), Vec<usize>> = BTreeMap::new();
        for i in 0..ni {
            for (o, &orig) in self.origins.iter().enumerate().take(no) {
                if (0..nc).any(|c| (0..nd).any(|d| cum.get(i, c, o, d).is_some())) {
                    groups
                        .entry((i, orig.floor(origin_grain)))
                        .or_default()
                        .push(o);
                }
            }
        }

        let mut index: Vec<usize> = Vec::new();
        let mut origin = Vec::new();
        let mut ages = Vec::new();
        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); nc];
        for ((i, new_origin), subs) in groups {
            let mut valuation = self.valuation;
            while valuation >= new_origin {
                index.push(i);
                origin.push(new_origin);
                ages.push((valuation.months_since(new_origin) + 1) as Lag);
                for (c, column) in columns.iter_mut().enumerate() {
                    column.push(self.coarsened_cell(&cum, i, c, &subs, valuation, source_step));
                }
                valuation = valuation.add_months(-dev_step);
            }
        }
        let values: Vec<(&str, &[f64])> = self
            .columns
            .iter()
            .zip(&columns)
            .map(|(name, v)| (name.as_str(), v.as_slice()))
            .collect();
        let key_values: Vec<Vec<&str>> = (0..self.keys.len())
            .map(|k| {
                index
                    .iter()
                    .map(|&i| self.index[i].parts()[k].as_str())
                    .collect()
            })
            .collect();
        let keys: Vec<(&str, &[&str])> = self
            .keys
            .iter()
            .zip(&key_values)
            .map(|(name, v)| (name.as_str(), v.as_slice()))
            .collect();
        let out = Self::from_long(&Long {
            keys: &keys,
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &values,
            origin_grain,
            development_grain,
            cumulative: true,
        })?;
        Ok(if self.cumulative {
            out
        } else {
            out.to_incremental()
        })
    }

    /// The (origin × development) cells of `column` in the only index
    /// position, as cumulative values. Reserving methods fit on this.
    pub(crate) fn segment(&self, column: &str) -> Result<Segment> {
        if self.shape[0] != 1 {
            return Err(Error::MultipleSegments(self.shape[0]));
        }
        Ok(self.segments(column)?.pop().expect("one index position"))
    }

    /// The cells of `column` in every index position, in index order, as
    /// cumulative values. Each segment is trimmed to the origins and ages
    /// it observes (from its first to its last), so a line that starts
    /// later or has fewer ages than the triangle fits on its own range.
    pub(crate) fn segments(&self, column: &str) -> Result<Vec<Segment>> {
        let c = self.column_position(column)?;
        let cum = self.to_cumulative();
        let [ni, _, no, nd] = self.shape;
        let origins = self.origins();
        (0..ni)
            .map(|i| {
                let seen = |o: usize, d: usize| cum.get(i, c, o, d).is_some();
                let rows: Vec<usize> = (0..no).filter(|&o| (0..nd).any(|d| seen(o, d))).collect();
                let cols: Vec<usize> = (0..nd).filter(|&d| (0..no).any(|o| seen(o, d))).collect();
                let (Some(&o0), Some(&o1), Some(&d0), Some(&d1)) =
                    (rows.first(), rows.last(), cols.first(), cols.last())
                else {
                    return Err(Error::EmptyOrigin(format!(
                        "every origin of {} in {}",
                        column, self.index[i]
                    )));
                };
                Ok(Segment {
                    cells: (o0..=o1)
                        .flat_map(|o| (d0..=d1).map(move |d| (o, d)))
                        .map(|(o, d)| cum.get(i, c, o, d))
                        .collect(),
                    n_origins: o1 - o0 + 1,
                    n_dev: d1 - d0 + 1,
                    origins: origins[o0..=o1].to_vec(),
                    ages: self.development[d0..=d1].to_vec(),
                    origin_offset: o0,
                    dev_offset: d0,
                    alone: ni == 1,
                })
            })
            .collect()
    }
}

/// The latest diagonal: per (index, column, origin), the age and value of
/// the latest observation.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagonal {
    cells: Vec<Option<(Lag, f64)>>,
    shape: [usize; 3],
}

impl Diagonal {
    /// Axis lengths: `[index, column, origin]`.
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Age and value of the latest observation, if the row has any.
    pub fn get(&self, index: usize, column: usize, origin: usize) -> Option<(Lag, f64)> {
        let [ni, nc, no] = self.shape;
        if index >= ni || column >= nc || origin >= no {
            return None;
        }
        self.cells[(index * nc + column) * no + origin]
    }

    /// Latest values of one (index, column), by origin; 0 where a row has
    /// no observation.
    pub fn values(&self, index: usize, column: usize) -> Vec<f64> {
        (0..self.shape[2])
            .map(|o| self.get(index, column, o).map_or(0.0, |(_, v)| v))
            .collect()
    }
}

/// A triangle seen by valuation month instead of age.
#[derive(Debug, Clone)]
pub struct CalendarView<'a> {
    triangle: &'a Triangle,
    valuations: Vec<Month>,
}

impl<'a> CalendarView<'a> {
    /// The distinct valuation months up to the triangle's valuation, oldest
    /// first.
    pub fn valuations(&self) -> &[Month] {
        &self.valuations
    }

    /// Value of `(index, column, origin)` at the valuation in position `val`.
    pub fn get(&self, index: usize, column: usize, origin: usize, val: usize) -> Option<f64> {
        let t = self.triangle;
        let valuation = *self.valuations.get(val)?;
        let start = *t.origins.get(origin)?;
        let age = valuation.months_since(start) + 1;
        let d = t.development.iter().position(|&a| a as i64 == age)?;
        t.get(index, column, origin, d)
    }

    /// Back to the development view.
    pub fn val_to_dev(self) -> &'a Triangle {
        self.triangle
    }
}

/// Cumulative cells of one (index, column), row-major over origin × age.
#[derive(Debug, Clone)]
pub(crate) struct Segment {
    cells: Vec<Option<f64>>,
    pub(crate) n_origins: usize,
    pub(crate) n_dev: usize,
    pub(crate) origins: Vec<Period>,
    /// Ages of the segment's development positions.
    pub(crate) ages: Vec<Lag>,
    /// Triangle origin position of the segment's first origin.
    pub(crate) origin_offset: usize,
    /// Triangle development position of the segment's first age.
    pub(crate) dev_offset: usize,
    /// Whether the segment is its triangle's only one, so that a cut of
    /// the triangle's ages (`Triangle::max_age`) changes no other segment.
    /// Read by the Bayesian models' error messages.
    #[cfg_attr(not(feature = "bayes"), allow(dead_code))]
    pub(crate) alone: bool,
}

impl Segment {
    /// A segment of `origins` × `ages` with `cells` laid out row by row,
    /// not cut from a triangle: a latest diagonal on the grid of its
    /// pattern, whose ages a triangle would trim to the observed ones
    /// (`reserving-v02.md`, decision 16).
    pub(crate) fn from_cells(
        origins: Vec<Period>,
        ages: Vec<Lag>,
        cells: Vec<Option<f64>>,
    ) -> Self {
        debug_assert_eq!(cells.len(), origins.len() * ages.len());
        Self {
            cells,
            n_origins: origins.len(),
            n_dev: ages.len(),
            origins,
            ages,
            origin_offset: 0,
            dev_offset: 0,
            alone: true,
        }
    }

    pub(crate) fn get(&self, origin: usize, dev: usize) -> Option<f64> {
        self.cells[origin * self.n_dev + dev]
    }

    /// Why the segment is not on a square calendar grid, if it is not: its
    /// first age must be one origin period, and every consecutive age and
    /// origin one origin period apart, so that origin plus age is a calendar
    /// period (the separation method and the APC model index diagonals so).
    pub(crate) fn square_grid_error(&self) -> Option<String> {
        let step = self.origins.first()?.grain().months();
        if self.ages.first().is_some_and(|&a| a != step) {
            return Some(format!(
                "the first age must be one development period ({step} months), not {}",
                self.ages[0]
            ));
        }
        if let Some(w) = self.ages.windows(2).find(|w| w[1] - w[0] != step) {
            return Some(format!(
                "the development grain must be the origin grain ({step} months), but ages {} and {} are {} months apart",
                w[0],
                w[1],
                w[1] - w[0]
            ));
        }
        let gap = |w: &[Period]| w[1].start().months_since(w[0].start());
        if let Some(w) = self.origins.windows(2).find(|w| gap(w) != step as i64) {
            return Some(format!(
                "consecutive origins must be one origin period ({step} months) apart, but {} and {} are {} months apart",
                w[0].start(),
                w[1].start(),
                gap(w)
            ));
        }
        None
    }

    /// Latest observed development position and value of `origin`.
    pub(crate) fn latest(&self, origin: usize) -> Result<(usize, f64)> {
        (0..self.n_dev)
            .rev()
            .find_map(|d| Some((d, self.get(origin, d)?)))
            .ok_or_else(|| Error::EmptyOrigin(self.origins[origin].to_string()))
    }

    /// A copy with each `(origin, dev, value)` of `cells` observed at that
    /// position.
    pub(crate) fn with_values(&self, cells: impl IntoIterator<Item = (usize, usize, f64)>) -> Self {
        let mut out = self.clone();
        for (origin, dev, value) in cells {
            out.cells[origin * self.n_dev + dev] = Some(value);
        }
        out
    }

    /// `(from, to)` values of every origin observed at both `dev` and
    /// `dev + 1`.
    #[cfg(test)]
    pub(crate) fn link_pairs(&self, dev: usize) -> Vec<(f64, f64)> {
        (0..self.n_origins)
            .filter_map(|o| Some((self.get(o, dev)?, self.get(o, dev + 1)?)))
            .collect()
    }

    /// `(origin, from, to)` of every origin observed at both `dev` and
    /// `dev + 1`, in origin order.
    pub(crate) fn link_pairs_indexed(&self, dev: usize) -> Vec<(usize, f64, f64)> {
        (0..self.n_origins)
            .filter_map(|o| Some((o, self.get(o, dev)?, self.get(o, dev + 1)?)))
            .collect()
    }

    /// Whether every origin is observed at one age at most, on a grid of
    /// several ages: the segment holds a latest diagonal only, with no link
    /// ratio (`reserving-v02.md`, decision 15). A row with holes is not
    /// one, though it may have no link ratio either.
    pub(crate) fn is_latest_diagonal_only(&self) -> bool {
        self.n_dev > 1
            && (0..self.n_origins).all(|o| {
                (0..self.n_dev)
                    .filter(|&d| self.get(o, d).is_some())
                    .count()
                    <= 1
            })
    }

    /// Valuation month of the cell at `origin`, `dev`.
    pub(crate) fn valuation_of(&self, origin: usize, dev: usize) -> Month {
        self.origins[origin]
            .start()
            .add_months(self.ages[dev] as i64 - 1)
    }

    /// The latest valuation month of any observed cell.
    pub(crate) fn latest_valuation(&self) -> Option<Month> {
        (0..self.n_origins)
            .filter_map(|o| {
                let d = (0..self.n_dev).rev().find(|&d| self.get(o, d).is_some())?;
                Some(self.valuation_of(o, d))
            })
            .max()
    }
}

/// The most cells one segment and column's grid (origins by ages) may
/// span whatever the row count: 2^24, about 150 MB of values and mask.
pub(crate) const MAX_DENSE_CELLS: usize = 1 << 24;

/// The product of `shape` (segments, columns, origins, ages), or `Err` with
/// the span of one segment and column's grid, origins by ages, when that
/// span exceeds both [`MAX_DENSE_CELLS`] and 1,000 cells for each of the
/// `rows` read (#832). The span is set by the earliest and latest origin
/// and age, whatever the number of segments, so many sparse segments over
/// the same periods pass; an origin or valuation far from the others (a
/// mistyped year) does not.
fn checked_size(shape: &[usize; 4], rows: usize) -> std::result::Result<usize, Refused> {
    let span = shape[2].saturating_mul(shape[3]);
    if span > MAX_DENSE_CELLS && span / 1000 > rows {
        return Err(Refused::Span(span));
    }
    let total = shape.iter().fold(1usize, |a, &b| a.saturating_mul(b));
    if total > MAX_TOTAL_CELLS && total / 1000 > rows {
        return Err(Refused::Total(total));
    }
    Ok(total)
}

/// The most cells all segments, columns and grids together may hold
/// whatever the row count: 2^28, about 2.4 GB of values and mask (#951).
/// Above it the total must still be within 1,000 cells for each row.
const MAX_TOTAL_CELLS: usize = 1 << 28;

/// Which bound [`checked_size`] refused, with the cells it counted.
#[derive(Debug, PartialEq)]
enum Refused {
    /// One segment and column's grid, origins by ages.
    Span(usize),
    /// Segments by columns by the grid.
    Total(usize),
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_mistyped_origin_is_refused_before_the_grid_is_allocated() {
        // #832: one monthly origin typed 9020-01 among the 2020s asked for
        // about 84,000 x 84,000 cells.
        let mut origin: Vec<Month> = (1..=12).map(|k| m(2020, k)).collect();
        origin.push(m(9020, 1));
        let values = vec![1.0; 13];
        // Incremental, so the grid runs to the oldest origin's age at the
        // valuation: 84,001 origins by 84,001 ages.
        let built = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Valuation(&origin),
            values: &[("paid", &values)],
            origin_grain: Grain::Month,
            development_grain: Grain::Month,
            cumulative: false,
        });
        let Err(err) = built else {
            panic!("a 9020 origin built a triangle")
        };
        assert!(matches!(err, Error::TooLarge(_)), "{err}");
        assert!(err.to_string().contains("9020"), "{err}");
        // Many sparse segments over the same periods pass: the limit is on
        // one segment's grid. 100 segments of two rows each over 40 years of
        // monthly origins and ages are 23 million cells in all (more than
        // 2^24 and 1,000 a row), each segment's grid 230,400.
        assert_eq!(checked_size(&[100, 1, 480, 480], 200), Ok(23_040_000));
        assert_eq!(
            checked_size(&[1, 1, 84_001, 84_001], 13),
            Err(Refused::Span(84_001 * 84_001))
        );
        // #951: the product of all four axes is bounded too. 200,000 rows
        // with a claim id key and 480 by 480 grids are 4.6e10 cells.
        assert_eq!(
            checked_size(&[200_000, 1, 480, 480], 200_000),
            Err(Refused::Total(200_000 * 480 * 480))
        );
        // A big table dense enough to hold its cells passes.
        assert_eq!(
            checked_size(&[1_000, 1, 600, 600], 400_000),
            Ok(360_000_000)
        );
        // Twelve years of months with gaps between origins still build.
        let origin: Vec<Month> = [2010, 2015, 2021].map(|y| m(y, 1)).to_vec();
        let t = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&[1, 1, 1]),
            values: &[("paid", &[1.0, 2.0, 3.0])],
            origin_grain: Grain::Month,
            development_grain: Grain::Month,
            cumulative: false,
        })
        .unwrap();
        assert_eq!(t.origins().len(), 133);
    }

    #[test]
    fn many_segments_over_a_wide_grid_are_refused_before_the_grid_is_allocated() {
        // #951: a nearly unique key (a claim id) makes a segment of each
        // row, and every segment gets the whole grid. 1,000 segments of 600
        // monthly origins by 600 monthly ages are 3.6e8 cells (3 GB) for
        // 1,001 rows; the grid of one segment, 360,000 cells, is small.
        let keys: Vec<String> = (0..1001).map(|k| format!("claim{k}")).collect();
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let mut origin = vec![m(2000, 1); 1001];
        origin[1000] = m(2049, 12);
        let mut age = vec![1; 1001];
        age[0] = 600;
        let built = Triangle::from_long(&Long {
            keys: &[("claim", &key_refs)],
            origin: &origin,
            development: DevelopmentColumn::Age(&age),
            values: &[("paid", &vec![1.0; 1001])],
            origin_grain: Grain::Month,
            development_grain: Grain::Month,
            cumulative: true,
        });
        let Err(err) = built else {
            panic!("1,001 segments of a 600 by 600 grid built a triangle")
        };
        assert!(matches!(err, Error::TooLarge(_)), "{err}");
        assert!(err.to_string().contains("1001 segments"), "{err}");
    }

    /// RAA cumulative triangle (Mack 1993), origins 1981-1990.
    pub(crate) const RAA: [&[f64]; 10] = [
        &[
            5012.0, 8269.0, 10907.0, 11805.0, 13539.0, 16181.0, 18009.0, 18608.0, 18662.0, 18834.0,
        ],
        &[
            106.0, 4285.0, 5396.0, 10666.0, 13782.0, 15599.0, 15496.0, 16169.0, 16704.0,
        ],
        &[
            3410.0, 8992.0, 13873.0, 16141.0, 18735.0, 22214.0, 22863.0, 23466.0,
        ],
        &[5655.0, 11555.0, 15766.0, 21266.0, 23425.0, 26083.0, 27067.0],
        &[1092.0, 9565.0, 15836.0, 22169.0, 25955.0, 26180.0],
        &[1513.0, 6445.0, 11702.0, 12935.0, 15852.0],
        &[557.0, 4020.0, 10946.0, 12314.0],
        &[1351.0, 6947.0, 13112.0],
        &[3133.0, 5395.0],
        &[2063.0],
    ];

    /// An annual triangle from rows of cumulative values, origin years
    /// starting at `first_year`.
    pub(crate) fn annual(first_year: i32, rows: &[&[f64]]) -> Triangle {
        let mut origin = Vec::new();
        let mut ages = Vec::new();
        let mut values = Vec::new();
        for (k, row) in rows.iter().enumerate() {
            for (d, &v) in row.iter().enumerate() {
                origin.push(Month::january(first_year + k as i32));
                ages.push(12 * (d as Lag + 1));
                values.push(v);
            }
        }
        Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("values", &values)],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap()
    }

    pub(crate) fn raa() -> Triangle {
        annual(1981, &RAA)
    }

    /// GenIns cumulative paid (Taylor and Ashe 1983; R ChainLadder's
    /// `GenIns`), origins 2001-2010.
    pub(crate) const GENINS: [&[f64]; 10] = [
        &[
            357848.0, 1124788.0, 1735330.0, 2218270.0, 2745596.0, 3319994.0, 3466336.0, 3606286.0,
            3833515.0, 3901463.0,
        ],
        &[
            352118.0, 1236139.0, 2170033.0, 3353322.0, 3799067.0, 4120063.0, 4647867.0, 4914039.0,
            5339085.0,
        ],
        &[
            290507.0, 1292306.0, 2218525.0, 3235179.0, 3985995.0, 4132918.0, 4628910.0, 4909315.0,
        ],
        &[
            310608.0, 1418858.0, 2195047.0, 3757447.0, 4029929.0, 4381982.0, 4588268.0,
        ],
        &[
            443160.0, 1136350.0, 2128333.0, 2897821.0, 3402672.0, 3873311.0,
        ],
        &[396132.0, 1333217.0, 2180715.0, 2985752.0, 3691712.0],
        &[440832.0, 1288463.0, 2419861.0, 3483130.0],
        &[359480.0, 1421128.0, 2864498.0],
        &[376686.0, 1363294.0],
        &[344014.0],
    ];

    pub(crate) fn genins() -> Triangle {
        annual(2001, &GENINS)
    }

    fn m(year: i32, month: u8) -> Month {
        Month::new(year, month).unwrap()
    }

    #[test]
    fn stacking_incremental_programs_keeps_each_ones_own_missing_cells() {
        // #942: B is valued a year before A; its 24-month cell was never
        // observed and must not become an observed zero.
        let one = |origin: &[Month], age: &[Lag], v: &[f64]| {
            Triangle::from_long(&Long {
                keys: &[],
                origin,
                development: DevelopmentColumn::Age(age),
                values: &[("paid", v)],
                origin_grain: Grain::Year,
                development_grain: Grain::Year,
                cumulative: false,
            })
            .unwrap()
        };
        let a = one(
            &[m(2020, 1), m(2020, 1), m(2021, 1)],
            &[12, 24, 12],
            &[100.0, 40.0, 90.0],
        );
        let b = one(&[m(2020, 1)], &[12], &[80.0]);
        assert_eq!((a.valuation(), b.valuation()), (m(2021, 12), m(2020, 12)));
        let st = Triangle::stack(&[("A", &a), ("B", &b)], "program", &["paid"]).unwrap();
        assert_eq!(st.shape(), [2, 1, 2, 2]);
        assert!(!st.is_cumulative());
        assert_eq!(st.get(1, 0, 0, 0), Some(80.0));
        assert_eq!(st.get(1, 0, 0, 1), None);
        assert_eq!(st.get(1, 0, 1, 0), None);
        // The programs' own cells are untouched.
        assert_eq!(st.get(0, 0, 0, 1), Some(40.0));
        assert_eq!(st.get(0, 0, 1, 0), Some(90.0));
        let back = st.segments("paid").unwrap();
        for (seg, tri) in back.iter().zip([&a, &b]) {
            let own = tri.segment("paid").unwrap();
            assert_eq!(seg.cells, own.cells);
            assert_eq!((seg.n_origins, seg.n_dev), (own.n_origins, own.n_dev));
            assert_eq!(seg.origins, own.origins);
            assert_eq!(seg.ages, own.ages);
        }
    }

    #[test]
    fn raa_shape_and_axes() {
        let t = raa();
        assert_eq!(t.shape(), [1, 1, 10, 10]);
        assert_eq!(t.development(), [12, 24, 36, 48, 60, 72, 84, 96, 108, 120]);
        assert_eq!(t.origins()[0], Period::year(1981));
        assert_eq!(t.origins()[9].to_string(), "1990");
        assert_eq!(t.valuation(), m(1990, 12));
        assert_eq!(t.index(), [Label::default()]);
        assert!(t.key_names().is_empty());
        assert_eq!(t.index()[0].to_string(), "Total");
        assert!(t.is_cumulative());
    }

    #[test]
    fn latest_diagonal_of_raa() {
        let diag = raa().latest_diagonal();
        let latest = diag.values(0, 0);
        assert_eq!(latest.iter().sum::<f64>(), 160_987.0);
        assert_eq!(diag.get(0, 0, 0), Some((120, 18834.0)));
        assert_eq!(diag.get(0, 0, 9), Some((12, 2063.0)));
        assert_eq!(diag.get(0, 0, 10), None);
    }

    #[test]
    fn incremental_round_trips_with_holes() {
        let origin = [2020, 2020, 2020, 2021].map(Month::january);
        let t = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&[12, 36, 48, 12]),
            values: &[("paid", &[10.0, 25.0, 25.0, 7.0])],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        assert_eq!(t.get(0, 0, 0, 1), None);
        let inc = t.to_incremental();
        assert!(!inc.is_cumulative());
        assert_eq!(inc.get(0, 0, 0, 2), Some(15.0));
        assert_eq!(inc.get(0, 0, 0, 3), Some(0.0));
        assert_eq!(inc.get(0, 0, 0, 1), None);
        assert_eq!(inc.to_cumulative(), t);
        let raa = raa();
        assert_eq!(raa.to_incremental().to_cumulative(), raa);
    }

    #[test]
    fn link_ratios_mask_missing_and_zero() {
        let t = annual(2020, &[&[0.0, 5.0, 10.0], &[4.0, 6.0]]);
        let lr = t.link_ratios();
        assert_eq!(lr.shape(), [1, 1, 2, 2]);
        assert_eq!(lr.development(), [12, 24]);
        assert_eq!(lr.get(0, 0, 0, 0), None);
        assert_eq!(lr.get(0, 0, 0, 1), Some(2.0));
        assert_eq!(lr.get(0, 0, 1, 0), Some(1.5));
        assert_eq!(lr.get(0, 0, 1, 1), None);
    }

    #[test]
    fn from_long_by_valuation_with_segments_and_duplicates() {
        let origin = [m(2020, 5), m(2020, 2), m(2020, 3), m(2020, 1)];
        let valuation = [m(2020, 6), m(2020, 3), m(2020, 3), m(2020, 6)];
        let t = Triangle::from_long(&Long {
            keys: &[
                ("lob", &["B", "A", "A", "A"]),
                ("state", &["x", "y", "y", "y"]),
            ],
            origin: &origin,
            development: DevelopmentColumn::Valuation(&valuation),
            values: &[("paid", &[1.0, 2.0, 3.0, f64::NAN]), ("count", &[1.0; 4])],
            origin_grain: Grain::Quarter,
            development_grain: Grain::Quarter,
            cumulative: true,
        })
        .unwrap();
        assert_eq!(t.shape(), [2, 2, 2, 2]);
        assert_eq!(t.index()[0], Label::new(["A", "y"]));
        assert_eq!(t.development(), [3, 6]);
        assert_eq!(t.origins()[1].to_string(), "2020Q2");
        // Two rows at 2020Q1, age 3 are summed.
        assert_eq!(t.get(0, 0, 0, 0), Some(5.0));
        // NaN paid is missing, but the row's count is observed.
        assert_eq!(t.get(0, 0, 0, 1), None);
        assert_eq!(t.get(0, 1, 0, 1), Some(1.0));
        assert_eq!(t.get(1, 0, 1, 0), Some(1.0));
        assert_eq!(t.valuation(), m(2020, 6));
    }

    /// Rebuilds a triangle from its own long table.
    fn from_long_table(long: &LongTable, grain: Grain) -> Result<Triangle> {
        let key_values: Vec<Vec<&str>> = long
            .keys
            .iter()
            .map(|(_, v)| v.iter().map(String::as_str).collect())
            .collect();
        let keys: Vec<(&str, &[&str])> = long
            .keys
            .iter()
            .zip(&key_values)
            .map(|((n, _), v)| (n.as_str(), v.as_slice()))
            .collect();
        let values: Vec<(&str, &[f64])> = long
            .values
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        Triangle::from_long(&Long {
            keys: &keys,
            origin: &long.origin,
            development: DevelopmentColumn::Age(&long.development),
            values: &values,
            origin_grain: grain,
            development_grain: grain,
            cumulative: true,
        })
    }

    #[test]
    fn to_long_round_trips() {
        let t = raa();
        let long = t.to_long();
        assert_eq!(long.origin.len(), 55);
        assert!(long.keys.is_empty());
        assert_eq!(from_long_table(&long, Grain::Year).unwrap(), t);
    }

    /// Two lines by two states, two measures: paid and incurred.
    fn multi_key() -> Triangle {
        let origin = [2020, 2020, 2021, 2020, 2020, 2021].map(Month::january);
        Triangle::from_long(&Long {
            keys: &[
                ("lob", &["Home", "Home", "Home", "Auto", "Auto", "Auto"]),
                ("state", &["NY", "NY", "NY", "CA", "CA", "TX"]),
            ],
            origin: &origin,
            development: DevelopmentColumn::Age(&[12, 24, 12, 12, 24, 12]),
            values: &[
                ("paid", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                ("incurred", &[2.0, 3.0, 4.0, 5.0, 6.0, f64::NAN]),
            ],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap()
    }

    #[test]
    fn named_keys_round_trip() {
        let t = multi_key();
        assert_eq!(t.key_names(), ["lob", "state"]);
        assert_eq!(
            t.index(),
            [
                Label::new(["Auto", "CA"]),
                Label::new(["Auto", "TX"]),
                Label::new(["Home", "NY"])
            ]
        );
        assert_eq!(t.shape(), [3, 2, 2, 2]);
        assert_eq!(t.get(1, 0, 1, 0), Some(6.0));
        assert_eq!(t.get(1, 1, 1, 0), None);
        let long = t.to_long();
        assert_eq!(long.keys[0].0, "lob");
        assert_eq!(long.keys[1].0, "state");
        assert_eq!(
            long.keys[0].1,
            ["Auto", "Auto", "Auto", "Home", "Home", "Home"]
        );
        assert_eq!(long.keys[1].1, ["CA", "CA", "TX", "NY", "NY", "NY"]);
        assert_eq!(long.values[0].1, [4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
        assert_eq!(from_long_table(&long, Grain::Year).unwrap(), t);
        // Keys survive selection and a grain change.
        let s = t
            .select(&[("lob", &["Home"]), ("state", &["NY"])])
            .unwrap()
            .select_columns(&["incurred"])
            .unwrap();
        assert_eq!(s.key_names(), ["lob", "state"]);
        assert_eq!(s.to_long().keys[1].1, ["NY"; 3]);
        let g = t.grain(Grain::Year, Grain::Year).unwrap();
        assert_eq!(g, t);
    }

    #[test]
    fn rejects_bad_keys() {
        let origin = [Month::january(2020); 2];
        let build = |keys: &[(&str, &[&str])]| {
            Triangle::from_long(&Long {
                keys,
                origin: &origin,
                development: DevelopmentColumn::Age(&[12, 24]),
                values: &[("paid", &[1.0, 2.0])],
                origin_grain: Grain::Year,
                development_grain: Grain::Year,
                cumulative: true,
            })
        };
        assert_eq!(
            build(&[("lob", &["A", "A"]), ("lob", &["B", "B"])]),
            Err(Error::DuplicateKey("lob".into()))
        );
        assert_eq!(
            build(&[("paid", &["A", "A"])]),
            Err(Error::KeyClash("paid".into()))
        );
        assert_eq!(
            build(&[("lob", &["A"])]),
            Err(Error::LengthMismatch {
                column: "lob".into(),
                expected: 2,
                found: 1
            })
        );
        assert_eq!(build(&[("lob", &["A", "A"])]).unwrap().shape()[0], 1);
    }

    #[test]
    fn rejects_bad_long_tables() {
        let origin = [Month::january(2020); 2];
        let base = |dev: &[Lag], paid: &[f64]| {
            Triangle::from_long(&Long {
                keys: &[],
                origin: &origin,
                development: DevelopmentColumn::Age(dev),
                values: &[("paid", paid)],
                origin_grain: Grain::Year,
                development_grain: Grain::Year,
                cumulative: true,
            })
        };
        assert!(matches!(
            base(&[12], &[1.0, 2.0]),
            Err(Error::LengthMismatch { .. })
        ));
        assert_eq!(
            base(&[12, 0], &[1.0, 2.0]),
            Err(Error::NonPositiveAge { row: 1 })
        );
        assert_eq!(
            base(&[12, 18], &[1.0, 2.0]),
            Err(Error::OffGrid { row: 1, age: 18 })
        );
        assert!(matches!(
            base(&[12, 24], &[1.0, f64::INFINITY]),
            Err(Error::NonFinite { row: 1, .. })
        ));
        assert_eq!(base(&[12, 24], &[f64::NAN; 2]), Err(Error::Empty));
    }

    #[test]
    fn select_keeps_segments_and_columns() {
        let origin = [Month::january(2020); 2];
        let t = Triangle::from_long(&Long {
            keys: &[("lob", &["A", "B"])],
            origin: &origin,
            development: DevelopmentColumn::Age(&[12, 12]),
            values: &[("paid", &[1.0, 2.0]), ("incurred", &[3.0, 4.0])],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let s = t
            .select(&[("lob", &["B"])])
            .unwrap()
            .select_columns(&["incurred", "paid"])
            .unwrap();
        assert_eq!(s.shape(), [1, 2, 1, 1]);
        assert_eq!(s.columns(), ["incurred", "paid"]);
        assert_eq!(s.get(0, 0, 0, 0), Some(4.0));
        assert_eq!(s.get(0, 1, 0, 0), Some(2.0));
        assert_eq!(t.select(&[]).unwrap(), t);
        assert_eq!(
            t.select_columns(&["reported"]),
            Err(Error::UnknownColumn("reported".into()))
        );
    }

    #[test]
    fn select_combines_conditions() {
        let t = multi_key();
        let auto = t.select(&[("lob", &["Auto"])]).unwrap();
        assert_eq!(
            auto.index(),
            [Label::new(["Auto", "CA"]), Label::new(["Auto", "TX"])]
        );
        // Segments keep their order whatever the order of the values.
        let both = t.select(&[("state", &["NY", "CA"])]).unwrap();
        assert_eq!(
            both.index(),
            [Label::new(["Auto", "CA"]), Label::new(["Home", "NY"])]
        );
        let one = t
            .select(&[("lob", &["Auto", "Home"]), ("state", &["TX"])])
            .unwrap();
        assert_eq!(one.index(), [Label::new(["Auto", "TX"])]);
        assert_eq!(one.key_names(), ["lob", "state"]);
        assert_eq!(one.get(0, 0, 1, 0), Some(6.0));
    }

    #[test]
    fn select_rejects_bad_conditions() {
        let t = multi_key();
        assert_eq!(
            t.select(&[("line", &["Auto"])]),
            Err(Error::UnknownKey("line".into()))
        );
        assert_eq!(
            t.select(&[("lob", &["Boat"])]),
            Err(Error::UnknownKeyValue {
                key: "lob".into(),
                value: "Boat".into()
            })
        );
        assert_eq!(
            t.select(&[("lob", &["Auto", "Auto"])]),
            Err(Error::DuplicateKeyValue {
                key: "lob".into(),
                value: "Auto".into()
            })
        );
        assert_eq!(
            t.select(&[("lob", &["Auto"]), ("lob", &["Home"])]),
            Err(Error::DuplicateKey("lob".into()))
        );
        assert_eq!(t.select(&[("lob", &[])]), Err(Error::EmptySelection));
        // Both values exist, but not together.
        assert_eq!(
            t.select(&[("lob", &["Home"]), ("state", &["CA"])]),
            Err(Error::NoSegments)
        );
        assert_eq!(t.select_columns(&[]), Err(Error::EmptySelection));
    }

    #[test]
    fn group_by_sums_other_keys() {
        let t = multi_key();
        let lob = t.group_by(&["lob"]).unwrap();
        assert_eq!(lob.key_names(), ["lob"]);
        assert_eq!(lob.index(), [Label::from("Auto"), Label::from("Home")]);
        assert_eq!(lob.columns(), t.columns());
        // Auto paid: CA 2020 [4, 5], TX 2021 [6].
        assert_eq!(lob.get(0, 0, 0, 0), Some(4.0));
        assert_eq!(lob.get(0, 0, 0, 1), Some(5.0));
        assert_eq!(lob.get(0, 0, 1, 0), Some(6.0));
        // TX incurred is missing, so Auto 2021 incurred is unobserved.
        assert_eq!(lob.get(0, 1, 1, 0), None);
        // Keys follow the order given.
        let swapped = t.group_by(&["state", "lob"]).unwrap();
        assert_eq!(swapped.key_names(), ["state", "lob"]);
        assert_eq!(swapped.index()[0], Label::new(["CA", "Auto"]));
        // No keys: one total segment, equal to grouping the groups.
        let total = t.group_by(&[]).unwrap();
        assert_eq!(total.index(), [Label::default()]);
        assert!(total.key_names().is_empty());
        assert_eq!(total.get(0, 0, 0, 0), Some(5.0));
        assert_eq!(total.get(0, 0, 1, 0), Some(9.0));
        assert_eq!(lob.group_by(&[]).unwrap(), total);
        // Grouping by every key changes nothing.
        assert_eq!(t.group_by(&["lob", "state"]).unwrap(), t);
    }

    #[test]
    fn group_by_incremental_sums_cumulative_values() {
        let t = multi_key();
        let inc = t.to_incremental().group_by(&["lob"]).unwrap();
        assert!(!inc.is_cumulative());
        assert_eq!(inc, t.group_by(&["lob"]).unwrap().to_incremental());

        // Members observed to different ages in one origin: A to 24 months,
        // B to 12. The group's cumulative values are 1 + 10 = 11 at 12 and
        // 3 at 24 (only A is observed), so its increment at 24 is 3 - 11,
        // not A's own increment 3 - 1.
        let t = Triangle::from_long(&Long {
            keys: &[("seg", &["A", "A", "B"])],
            origin: &[Month::january(2020); 3],
            development: DevelopmentColumn::Age(&[12, 24, 12]),
            values: &[("paid", &[1.0, 3.0, 10.0])],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let summed = t.to_incremental().group_by(&[]).unwrap();
        assert_eq!(summed.get(0, 0, 0, 0), Some(11.0));
        assert_eq!(summed.get(0, 0, 0, 1), Some(-8.0));
        assert_eq!(summed, t.group_by(&[]).unwrap().to_incremental());
    }

    #[test]
    fn group_by_rejects_bad_keys() {
        let t = multi_key();
        assert_eq!(t.group_by(&["line"]), Err(Error::UnknownKey("line".into())));
        assert_eq!(
            t.group_by(&["lob", "lob"]),
            Err(Error::DuplicateKey("lob".into()))
        );
    }

    #[test]
    fn calendar_view() {
        let t = annual(2020, &[&[1.0, 2.0], &[3.0]]);
        let cal = t.dev_to_val();
        assert_eq!(cal.valuations(), [m(2020, 12), m(2021, 12)]);
        assert_eq!(cal.get(0, 0, 0, 1), Some(2.0));
        assert_eq!(cal.get(0, 0, 1, 1), Some(3.0));
        assert_eq!(cal.get(0, 0, 1, 0), None);
        assert_eq!(cal.val_to_dev(), &t);
    }

    /// Quarterly origins and ages, valued at 2021Q2: two full years of
    /// quarters where each quarter's cumulative is 1 per elapsed quarter.
    fn quarterly() -> Triangle {
        let mut origin = Vec::new();
        let mut ages = Vec::new();
        let mut values = Vec::new();
        let valuation = m(2021, 6);
        for q in 0..6 {
            let start = m(2020, 1).add_months(3 * q);
            let mut age = 3;
            while start.add_months(age - 1) <= valuation {
                origin.push(start);
                ages.push(age as Lag);
                values.push((age / 3) as f64);
                age += 3;
            }
        }
        Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("paid", &values)],
            origin_grain: Grain::Quarter,
            development_grain: Grain::Quarter,
            cumulative: true,
        })
        .unwrap()
    }

    #[test]
    fn grain_to_annual_keeps_partial_latest_diagonal() {
        let q = quarterly();
        assert_eq!(q.shape(), [1, 1, 6, 6]);
        let y = q.grain(Grain::Year, Grain::Year).unwrap();
        // chainladder-python 0.10.1: grain("OYDY") on the same data gives
        // ages 6 and 18 with rows [3, 18] and [3, NaN].
        // Valued at June: ages are 6 and 18 months from each year's start.
        assert_eq!(y.development(), [6, 18]);
        assert_eq!(y.valuation(), m(2021, 6));
        // 2020 at June 2020: Q1 has 2 quarters, Q2 has 1.
        assert_eq!(y.get(0, 0, 0, 0), Some(3.0));
        // 2020 at June 2021: 6 + 5 + 4 + 3 quarters elapsed.
        assert_eq!(y.get(0, 0, 0, 1), Some(18.0));
        assert_eq!(y.get(0, 0, 1, 0), Some(3.0));
        assert_eq!(y.get(0, 0, 1, 1), None);
    }

    #[test]
    fn grain_to_annual_origin_quarterly_development() {
        let y = quarterly().grain(Grain::Year, Grain::Quarter).unwrap();
        // chainladder-python 0.10.1: grain("OYDQ") on the same data.
        assert_eq!(y.development(), [3, 6, 9, 12, 15, 18]);
        let row = |o| (0..6).map(|d| y.get(0, 0, o, d)).collect::<Vec<_>>();
        assert_eq!(row(0), [1.0, 3.0, 6.0, 10.0, 14.0, 18.0].map(Some).to_vec());
        assert_eq!(
            row(1),
            [Some(1.0), Some(3.0), None, None, None, None].to_vec()
        );
        let inc = quarterly().to_incremental();
        assert_eq!(
            inc.grain(Grain::Year, Grain::Quarter).unwrap(),
            y.to_incremental()
        );
    }

    #[test]
    fn grain_rejects_refinement() {
        assert!(matches!(
            raa().grain(Grain::Quarter, Grain::Quarter),
            Err(Error::InvalidGrain(_))
        ));
        let t = quarterly();
        assert!(matches!(
            t.grain(Grain::Quarter, Grain::Year),
            Err(Error::InvalidGrain(_))
        ));
    }

    #[test]
    fn segment_requires_single_index() {
        let t = raa();
        let s = t.segment("values").unwrap();
        assert_eq!(s.latest(9).unwrap(), (0, 2063.0));
        assert_eq!(s.link_pairs(8), vec![(18662.0, 18834.0)]);
        assert_eq!(
            t.segment("paid").unwrap_err(),
            Error::UnknownColumn("paid".into())
        );
    }

    /// Quarterly origins and ages valued at 2020-12, cumulative 1 per elapsed
    /// quarter, for the given (segment, 2020 quarters present).
    fn sparse_quarterly(segments: &[(&str, &[i64])]) -> Triangle {
        let (mut index, mut origin, mut ages, mut values) = (vec![], vec![], vec![], vec![]);
        for (label, quarters) in segments {
            for &q in *quarters {
                let start = m(2020, 1).add_months(3 * q);
                for k in 1..=(4 - q) {
                    index.push(*label);
                    origin.push(start);
                    ages.push(3 * k as Lag);
                    values.push(k as f64);
                }
            }
        }
        Triangle::from_long(&Long {
            keys: &[("segment", &index)],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("paid", &values)],
            origin_grain: Grain::Quarter,
            development_grain: Grain::Quarter,
            cumulative: true,
        })
        .unwrap()
    }

    #[test]
    fn grain_with_an_empty_sub_origin() {
        // chainladder-python 0.10.1 grain("OYDY") gives 7: Q2 has no rows.
        let y = sparse_quarterly(&[("A", &[0, 2, 3])])
            .grain(Grain::Year, Grain::Year)
            .unwrap();
        assert_eq!(y.get(0, 0, 0, 0), Some(7.0));
    }

    #[test]
    fn grain_with_a_segment_that_starts_later() {
        // chainladder-python 0.10.1: B gives 3 for OYDY, [nan, nan, 1, 3]
        // for OYDQ.
        let t = sparse_quarterly(&[("A", &[0, 1, 2, 3]), ("B", &[2, 3])]);
        let yy = t.grain(Grain::Year, Grain::Year).unwrap();
        assert_eq!(yy.get(0, 0, 0, 0), Some(10.0));
        assert_eq!(yy.get(1, 0, 0, 0), Some(3.0));
        let yq = t.grain(Grain::Year, Grain::Quarter).unwrap();
        let b: Vec<_> = (0..4).map(|d| yq.get(1, 0, 0, d)).collect();
        assert_eq!(b, [None, None, Some(1.0), Some(3.0)]);
    }

    #[test]
    fn missing_incremental_rows_are_zero_increments() {
        let origin = [2018, 2018, 2018, 2019, 2019, 2020, 2020, 2021].map(Month::january);
        let t = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&[12, 24, 36, 12, 24, 12, 24, 12]),
            values: &[(
                "paid",
                &[100.0, 50.0, 25.0, 100.0, 60.0, 100.0, 40.0, 100.0],
            )],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: false,
        })
        .unwrap();
        // The grid reaches 2018's age at the 2021 valuation.
        assert_eq!(t.development(), [12, 24, 36, 48]);
        let cum = t.to_cumulative();
        assert_eq!(cum.get(0, 0, 0, 3), Some(175.0));
        assert_eq!(cum.get(0, 0, 1, 2), Some(160.0));
        assert_eq!(cum.get(0, 0, 1, 3), None);
        // chainladder-python 0.10.1 Chainladder().fit(...).ultimate_.
        let cl = crate::ChainLadder::default().fit(&t, "paid").unwrap();
        for (got, want) in cl.ultimate.iter().zip([175.0, 160.0, 151.29, 162.10]) {
            assert!((got - want).abs() < 0.01, "{:?}", cl.ultimate);
        }
    }

    #[test]
    fn select_columns_rejects_duplicates() {
        let t = sparse_quarterly(&[("A", &[0]), ("B", &[0])]);
        assert_eq!(
            t.select_columns(&["paid", "paid"]),
            Err(Error::DuplicateColumn("paid".into()))
        );
    }

    /// Two segments and two measures, origins 2020 to 2022 at ages 12 to 36.
    fn two_segments() -> Triangle {
        let mut keys = Vec::new();
        let (mut origin, mut ages, mut paid, mut incurred) = (vec![], vec![], vec![], vec![]);
        for (lob, scale) in [("Auto", 1.0), ("Home", 10.0)] {
            for (k, row) in [&[100.0, 150.0, 160.0][..], &[110.0, 170.0], &[120.0]]
                .iter()
                .enumerate()
            {
                for (d, &v) in row.iter().enumerate() {
                    keys.push(lob);
                    origin.push(Month::january(2020 + k as i32));
                    ages.push(12 * (d as Lag + 1));
                    paid.push(scale * v);
                    incurred.push(scale * (v + 20.0));
                }
            }
        }
        Triangle::from_long(&Long {
            keys: &[("lob", &keys)],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("paid", &paid), ("incurred", &incurred)],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap()
    }

    #[test]
    fn max_age_keeps_the_ages_up_to_it() {
        let tri = raa();
        let cut = tri.max_age(60).unwrap();
        assert_eq!(cut.shape(), [1, 1, 10, 5]);
        assert_eq!(cut.development(), &[12, 24, 36, 48, 60]);
        assert_eq!(cut.origins(), tri.origins());
        for o in 0..10 {
            for d in 0..5 {
                assert_eq!(cut.get(0, 0, o, d), tri.get(0, 0, o, d), "{o}, {d}");
            }
        }
        assert_eq!(cut.get(0, 0, 0, 5), None);
        // The youngest origins are still at the valuation.
        assert_eq!(cut.valuation(), tri.valuation());
        assert_eq!(cut.origin_grain(), Grain::Year);
        assert_eq!(cut.development_grain(), Grain::Year);
        assert!(cut.is_cumulative());
        // An age between two of the triangle's keeps the ones before it.
        assert_eq!(tri.max_age(71).unwrap(), cut);
        assert_eq!(tri.max_age(120).unwrap(), tri);
        assert_eq!(tri.max_age(1000).unwrap(), tri);
        assert_eq!(tri.max_age(12).unwrap().development(), &[12]);
    }

    #[test]
    fn max_age_cuts_every_segment_and_measure() {
        let tri = two_segments();
        let cut = tri.max_age(24).unwrap();
        assert_eq!(cut.shape(), [2, 2, 3, 2]);
        assert_eq!(cut.index(), tri.index());
        assert_eq!(cut.columns(), tri.columns());
        for i in 0..2 {
            for c in 0..2 {
                for o in 0..3 {
                    for d in 0..2 {
                        assert_eq!(cut.get(i, c, o, d), tri.get(i, c, o, d));
                    }
                }
            }
        }
        assert_eq!(cut.get(1, 1, 1, 1), Some(1900.0));
        assert_eq!(
            cut.select(&[("lob", &["Home"])]).unwrap(),
            tri.select(&[("lob", &["Home"])])
                .unwrap()
                .max_age(24)
                .unwrap()
        );
    }

    #[test]
    fn max_age_equals_the_rebuild_from_the_kept_rows() {
        for (tri, age) in [(raa(), 48), (genins(), 96), (two_segments(), 24)] {
            let long = tri.to_long();
            let keep: Vec<usize> = (0..long.development.len())
                .filter(|&i| long.development[i] <= age)
                .collect();
            let keys: Vec<(String, Vec<&str>)> = long
                .keys
                .iter()
                .map(|(n, v)| (n.clone(), keep.iter().map(|&i| v[i].as_str()).collect()))
                .collect();
            let keys: Vec<(&str, &[&str])> = keys
                .iter()
                .map(|(n, v)| (n.as_str(), v.as_slice()))
                .collect();
            let origin: Vec<Month> = keep.iter().map(|&i| long.origin[i]).collect();
            let development: Vec<Lag> = keep.iter().map(|&i| long.development[i]).collect();
            let values: Vec<(&str, Vec<f64>)> = long
                .values
                .iter()
                .map(|(n, v)| (n.as_str(), keep.iter().map(|&i| v[i]).collect()))
                .collect();
            let values: Vec<(&str, &[f64])> =
                values.iter().map(|(n, v)| (*n, v.as_slice())).collect();
            let rebuilt = Triangle::from_long(&Long {
                keys: &keys,
                origin: &origin,
                development: DevelopmentColumn::Age(&development),
                values: &values,
                origin_grain: tri.origin_grain(),
                development_grain: tri.development_grain(),
                cumulative: true,
            })
            .unwrap();
            assert_eq!(tri.max_age(age).unwrap(), rebuilt, "{age}");
        }
    }

    /// A trapezoid whose oldest origin is observed only past the cut keeps
    /// it as an empty row, which the rebuild from the long table does not
    /// (`to_long` writes observed rows only, so the rebuilt origins start
    /// later); the fits trim a leading empty origin, so both give the same
    /// chain ladder.
    #[test]
    fn max_age_keeps_an_origin_left_without_cells() {
        // Only calendar years 2020 and 2021 observed.
        let origin = [2018, 2018, 2019, 2019, 2020, 2020, 2021].map(Month::january);
        let tri = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&[36, 48, 24, 36, 12, 24, 12]),
            values: &[("paid", &[150.0, 160.0, 140.0, 150.0, 100.0, 145.0, 110.0])],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let cut = tri.max_age(24).unwrap();
        assert_eq!(cut.origins(), tri.origins());
        assert!((0..2).all(|d| cut.get(0, 0, 0, d).is_none()));
        let rebuilt = Triangle::from_long(&Long {
            keys: &[],
            origin: &[2019, 2020, 2020, 2021].map(Month::january),
            development: DevelopmentColumn::Age(&[24, 12, 24, 12]),
            values: &[("paid", &[140.0, 100.0, 145.0, 110.0])],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        assert_eq!(rebuilt.origins(), &tri.origins()[1..]);
        assert_ne!(cut, rebuilt);
        let fit = |t: &Triangle| crate::ChainLadder::default().fit(t, "paid").unwrap();
        let (a, b) = (fit(&cut), fit(&rebuilt));
        assert_eq!(a.origins, b.origins);
        assert_eq!(a.ultimate, b.ultimate);
    }

    #[test]
    fn max_age_keeps_an_incremental_triangle_incremental() {
        let tri = raa();
        let inc = tri.to_incremental().max_age(36).unwrap();
        assert!(!inc.is_cumulative());
        assert_eq!(inc, tri.max_age(36).unwrap().to_incremental());
        assert_eq!(inc.development(), &[12, 24, 36]);
    }

    #[test]
    fn max_age_moves_the_valuation_back_when_the_latest_cells_go() {
        // One origin: its latest cell is the valuation, and it goes.
        let tri = annual(2020, &[&[100.0, 150.0, 160.0]]);
        assert_eq!(tri.valuation(), Month::new(2022, 12).unwrap());
        let cut = tri.max_age(24).unwrap();
        assert_eq!(cut.valuation(), Month::new(2021, 12).unwrap());
        assert_eq!(cut.latest_diagonal().values(0, 0), vec![150.0]);
    }

    #[test]
    fn max_age_before_the_first_age_is_an_error() {
        let tri = raa();
        assert_eq!(
            tri.max_age(11),
            Err(Error::AgeBeforeFirst { age: 11, first: 12 })
        );
        assert_eq!(
            tri.max_age(0).unwrap_err().to_string(),
            "age 0 months is before the triangle's first age, 12 months, so no age is kept"
        );
        // A cut that leaves no observed cell.
        let late = Triangle::from_long(&Long {
            keys: &[],
            origin: &[Month::january(2020); 2],
            development: DevelopmentColumn::Age(&[12, 24]),
            values: &[("paid", &[f64::NAN, 5.0])],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        assert_eq!(late.development(), &[12, 24]);
        assert_eq!(late.max_age(12), Err(Error::Empty));
    }
}
