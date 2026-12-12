//! Parity harness: checks Rust results against reference implementations on
//! standard datasets, as the release gate in `docs/architecture.md` requires.
//!
//! - `reference/*.csv`: expected values, one case per row, each with its own
//!   `abs_tol` and `rel_tol` (a case passes if it meets either) and the
//!   `source` that produced it. Generator scripts live in `scripts/`.
//! - `data/*.csv`: reference datasets in long format.
//!
//! Parity suites are the integration tests in `tests/`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use prospicio_reserving::{DevelopmentColumn, Grain, Lag, Long, Month, Triangle};

// The optional dependencies are read by the test binaries only (a
// dev-dependency cannot be optional, #967); naming them here keeps cargo's
// unused-dependency lint quiet.
#[cfg(feature = "bayes")]
use prospicio_bayes as _;
#[cfg(feature = "nn")]
use prospicio_nn as _;

/// One row of a reference file: column name to raw value.
#[derive(Debug, Clone)]
pub struct Case {
    fields: BTreeMap<String, String>,
}

impl Case {
    /// Raw value of `column`; panics if the file has no such column.
    pub fn get(&self, column: &str) -> &str {
        self.fields
            .get(column)
            .unwrap_or_else(|| panic!("reference file has no column {column:?}"))
    }

    /// `column` parsed as a number, or `None` if it is empty.
    pub fn number(&self, column: &str) -> Option<f64> {
        let raw = self.get(column);
        (!raw.is_empty()).then(|| {
            raw.parse()
                .unwrap_or_else(|_| panic!("{column} = {raw:?} is not a number"))
        })
    }

    /// A parameter from a `name=value;name=value` column.
    pub fn param(&self, column: &str, name: &str) -> f64 {
        self.get(column)
            .split(';')
            .find_map(|pair| pair.strip_prefix(name)?.strip_prefix('='))
            .unwrap_or_else(|| panic!("{column} has no parameter {name}"))
            .parse()
            .unwrap_or_else(|_| panic!("parameter {name} is not a number"))
    }

    fn expected(&self) -> f64 {
        self.number("expected").expect("expected is required")
    }

    fn passes(&self, got: f64) -> bool {
        let want = self.expected();
        // References can legitimately include infinite support endpoints.
        // A relative tolerance scaled by infinity would match any finite answer.
        if !want.is_finite() || !got.is_finite() {
            return got == want;
        }
        let err = (got - want).abs();
        let abs_tol = self.number("abs_tol").unwrap_or(0.0);
        let rel_tol = self.number("rel_tol").unwrap_or(0.0);
        err <= abs_tol || err <= rel_tol * want.abs()
    }

    fn describe(&self) -> String {
        let mut out = String::new();
        for (k, v) in &self.fields {
            if !v.is_empty() && k != "source" {
                let _ = write!(out, "{k}={v} ");
            }
        }
        out
    }
}

/// Reads `validation/<relative>` as comma-separated rows, skipping `#` lines.
fn read_rows(relative: &str) -> Vec<BTreeMap<String, String>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let mut lines = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    let header: Vec<&str> = lines
        .next()
        .expect("file has no header")
        .split(',')
        .collect();
    lines
        .map(|line| {
            let values: Vec<&str> = line.splitn(header.len(), ',').collect();
            assert_eq!(values.len(), header.len(), "bad row in {relative}: {line}");
            header
                .iter()
                .zip(values)
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        })
        .collect()
}

/// Loads a reference file from `validation/reference/`.
pub fn reference(name: &str) -> Vec<Case> {
    read_rows(&format!("reference/{name}"))
        .into_iter()
        .map(|fields| Case { fields })
        .collect()
}

/// Evaluates every case and panics with a list of all failures.
///
/// `eval` returns the Rust result for a case, or `None` if the case is not
/// covered yet; uncovered cases are reported as failures so that nothing in
/// a reference file is silently skipped.
pub fn check(cases: &[Case], mut eval: impl FnMut(&Case) -> Option<f64>) {
    assert!(!cases.is_empty(), "no parity cases supplied");
    let mut failures = Vec::new();
    for case in cases {
        match eval(case) {
            Some(got) if case.passes(got) => {}
            Some(got) => failures.push(format!(
                "{}: got {got:e}, want {:e} ({})",
                case.describe(),
                case.expected(),
                case.get("source")
            )),
            None => failures.push(format!("{}: not evaluated", case.describe())),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} parity cases failed:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// The SHA-256 of `bytes` as lowercase hex (FIPS 180-4), to check that a
/// runtime extract (data that may not be committed) is the one a test's
/// numbers were recorded on, without a new dependency. The same digest as
/// `sha256sum`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = bytes.to_vec();
    let bits = (bytes.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().fold(String::with_capacity(64), |mut s, x| {
        let _ = write!(s, "{x:08x}");
        s
    })
}

/// Whether the full slow Bayesian validation runs: `RISK_RS_FULL_BAYES` set
/// to anything but the empty string, as CI's weekly and manual
/// (`workflow_dispatch`) runs set it. Without it, a pull request runs a
/// smoke version of the slowest one-year checks (Meyers' and the
/// compartmental models' one-year views: Meyers' CRC, and compartmental model
/// 1 without its refit comparison; the user's
/// decision of 2026-10-16). Every arm compiles either way, so clippy lints
/// it; only what runs depends on the variable.
pub fn full_bayes() -> bool {
    std::env::var_os("RISK_RS_FULL_BAYES").is_some_and(|v| !v.is_empty())
}

/// Loads a cumulative annual triangle from `validation/data/<name>.csv`
/// (columns `origin,development,value`: origin year, age in months, value)
/// with one column, `values`.
pub fn triangle(name: &str) -> Triangle {
    load_triangle(name, &[("value", "values")])
}

/// Loads a cumulative annual triangle from `validation/data/<name>.csv`
/// (columns `origin,development` and the named value columns), with one
/// measure column of the same name per entry of `columns`, in that order:
/// `triangle_columns("clrd_wkcomp", &["paid", "premium"])`.
pub fn triangle_columns(name: &str, columns: &[&str]) -> Triangle {
    let pairs: Vec<(&str, &str)> = columns.iter().map(|&c| (c, c)).collect();
    load_triangle(name, &pairs)
}

/// The three programs of the hierarchical Bornhuetter-Ferguson's reference
/// case (`docs/design/reserving-bayes.md`, decision 30, validation item 4), a
/// triangle with a segment per program under the key `program`, columns
/// `paid` and `premium`: EVW's triangle with its prior ultimates as premium
/// cut to its first six ages (all ten origins), GenIns with premium, and RAA
/// with a premium of 40,000 in 1981 rising by 2,000 a year.
pub fn stan_triangle() -> Triangle {
    stan_triangle_of(&["evw", "genins", "raa"])
}

/// [`stan_triangle`] with only the programs named in `keep` (`evw`, `genins`,
/// `raa`, and `genins2` and `raa2`, second copies of GenIns and RAA), in the
/// reference case's order.
pub fn stan_triangle_of(keep: &[&str]) -> Triangle {
    stan_triangle_cut(keep, usize::MAX)
}

/// [`stan_triangle_of`] with every program cut to at most its first `ages`
/// ages.
pub fn stan_triangle_cut(keep: &[&str], ages_kept: usize) -> Triangle {
    let spec: Vec<(&str, usize)> = keep.iter().map(|&k| (k, ages_kept)).collect();
    stan_triangle_ages(&spec)
}

/// [`stan_triangle_cut`] with a cut of its own for each program: the pairs
/// `(program, ages)` name the programs kept (as in [`stan_triangle_of`], and
/// `raa2`, a second copy of RAA) and cut each to at most its first `ages`
/// ages (EVW has 6 whatever the cut).
pub fn stan_triangle_ages(spec: &[(&str, usize)]) -> Triangle {
    let evw = triangle_columns("evw2012", &["paid", "prior"]);
    let genins = triangle_columns("genins_premium", &["paid", "premium"]);
    let raa = triangle("raa");
    let (mut key, mut origin, mut age, mut paid, mut premium) =
        (vec![], vec![], vec![], vec![], vec![]);
    // (label, triangle, first origin year, ages kept, premium of origin w)
    type Premium<'a> = Box<dyn Fn(usize) -> f64 + 'a>;
    let programs: Vec<(&str, &Triangle, i32, usize, Premium)> = vec![
        (
            "evw",
            &evw,
            2001,
            6,
            Box::new(|w| evw.get(0, 1, w, 0).expect("prior")),
        ),
        (
            "genins",
            &genins,
            2001,
            10,
            Box::new(|w| genins.get(0, 1, w, 0).expect("premium")),
        ),
        (
            "raa",
            &raa,
            1981,
            10,
            Box::new(|w| 40_000.0 + 2_000.0 * w as f64),
        ),
        // A second copy of RAA, for diagnostics of the number of programs.
        (
            "raa2",
            &raa,
            1981,
            10,
            Box::new(|w| 40_000.0 + 2_000.0 * w as f64),
        ),
        // A second copy of GenIns, for diagnostics of the number of programs.
        (
            "genins2",
            &genins,
            2001,
            10,
            Box::new(|w| genins.get(0, 1, w, 0).expect("premium")),
        ),
    ];
    for (label, tri, first, ages, prem) in programs.iter() {
        let Some(&(_, ages_kept)) = spec.iter().find(|(name, _)| name == label) else {
            continue;
        };
        let [_, _, n_origins, _] = tri.shape();
        for w in 0..n_origins {
            for d in 0..(*ages).min(ages_kept) {
                if let Some(v) = tri.get(0, 0, w, d) {
                    key.push(*label);
                    origin.push(Month::january(first + w as i32));
                    age.push(tri.development()[d]);
                    paid.push(v);
                    premium.push(prem(w));
                }
            }
        }
    }
    Triangle::from_long(&Long {
        keys: &[("program", &key)],
        origin: &origin,
        development: DevelopmentColumn::Age(&age),
        values: &[("paid", &paid), ("premium", &premium)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .expect("a triangle")
}

/// The triangle of `data/<name>.csv` with each `(file column, measure)`
/// of `columns` as a measure column.
fn load_triangle(name: &str, columns: &[(&str, &str)]) -> Triangle {
    let rows = read_rows(&format!("data/{name}.csv"));
    let parse = |row: &BTreeMap<String, String>, k: &str| -> f64 {
        row[k]
            .parse()
            .unwrap_or_else(|_| panic!("{name}: {k} = {:?} is not a number", row[k]))
    };
    let origin: Vec<Month> = rows
        .iter()
        .map(|r| Month::january(parse(r, "origin") as i32))
        .collect();
    let ages: Vec<Lag> = rows
        .iter()
        .map(|r| parse(r, "development") as Lag)
        .collect();
    let values: Vec<(&str, Vec<f64>)> = columns
        .iter()
        .map(|&(file, measure)| (measure, rows.iter().map(|r| parse(r, file)).collect()))
        .collect();
    let values: Vec<(&str, &[f64])> = values.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&ages),
        values: &values,
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[cfg(test)]
mod nonfinite;

#[cfg(test)]
mod tests {
    use super::*;

    fn case(expected: &str, abs_tol: &str, rel_tol: &str) -> Case {
        let fields = [
            ("expected", expected),
            ("abs_tol", abs_tol),
            ("rel_tol", rel_tol),
            ("source", "test"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        Case { fields }
    }

    #[test]
    fn passes_within_either_tolerance() {
        check(&[case("100", "0.5", "0")], |_| Some(100.4));
        check(&[case("100", "0", "1e-3")], |_| Some(100.09));
    }

    #[test]
    #[should_panic(expected = "1 of 1 parity cases failed")]
    fn fails_outside_tolerance() {
        check(&[case("100", "0.5", "1e-3")], |_| Some(100.6));
    }

    #[test]
    #[should_panic(expected = "not evaluated")]
    fn uncovered_case_fails() {
        check(&[case("1", "0", "0")], |_| None);
    }
}
