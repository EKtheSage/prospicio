//! Saving and loading copulas: [`AnyCopula::to_json`] and
//! [`AnyCopula::from_json`], a versioned JSON document for the Gaussian,
//! Student t, Archimedean and nested Archimedean copulas (#1317), in the
//! style of the severity document of [`serial`](crate::serial).
//!
//! A reader of a document does not know its family in advance, so the
//! document is read into [`AnyCopula`], an enum over the four types. Each
//! type also writes the same document with its own `to_json`.
//!
//! ```json
//! {"format": "risk_rs.copula", "format_version": 1,
//!  "family": "archimedean", "generator": "clayton", "theta": 2.0, "dim": 3}
//! ```
//!
//! The families and their keys:
//!
//! - `gaussian`: `dim` and `factor`, the lower-triangular Cholesky factor
//!   row-major (`dim * dim` numbers).
//! - `student_t`: the same and `nu`.
//! - `archimedean`: `generator` (`clayton`, `gumbel`, `frank` or `joe`, as
//!   [`Archimedean::name`]), `theta` and `dim`.
//! - `nested_archimedean`: `generator` (`clayton` or `gumbel`) and `root`,
//!   a node `{"theta", "leaves", "children"}` whose `children` are nodes
//!   in the same form.
//!
//! The elliptical copulas save the factor and not the correlation matrix:
//! only the factor is stored, and `L Lᵀ` followed by a new factorisation
//! need not give the same factor back, so only the factor reloads bit for
//! bit ([`GaussianCopula::from_factor`]). A document written by hand or by
//! another program from a correlation matrix has `correlation` (row-major,
//! `dim * dim`) in place of `factor`; it is read through
//! [`GaussianCopula::new`] or [`StudentTCopula::new`] with their validation.
//! A document with both keys, or neither, is an error.
//!
//! Numbers round-trip bit for bit; every object is rebuilt through its
//! validated constructor, so an invalid document fails with that
//! constructor's error. A key the family does not use is ignored. Vine
//! copulas have no document yet (#1318).

use prospicio_core::{Error, Result, StreamRng};
use serde_json::{Map, Value, json};

use crate::copula::{
    Archimedean, ArchimedeanCopula, Copula, GaussianCopula, NestedArchimedeanCopula, NestedNode,
    StudentTCopula,
};
use crate::serial::json::{self, float, num, object, to_f64};

/// Value of the `format` field.
const FORMAT: &str = "risk_rs.copula";
/// The format version this build writes and the newest it reads.
const FORMAT_VERSION: u64 = 1;

/// One of the four copulas with a saved document. It is a [`Copula`] that
/// dispatches to the wrapped type.
///
/// ```
/// use prospicio_prob::copula_serial::AnyCopula;
/// use prospicio_prob::copula::{Archimedean, ArchimedeanCopula};
///
/// let c = ArchimedeanCopula::new(Archimedean::Clayton, 2.0, 3).unwrap();
/// let text = AnyCopula::from(c.clone()).to_json();
/// assert_eq!(AnyCopula::from_json(&text).unwrap(), AnyCopula::Archimedean(c));
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AnyCopula {
    Gaussian(GaussianCopula),
    StudentT(StudentTCopula),
    Archimedean(ArchimedeanCopula),
    NestedArchimedean(NestedArchimedeanCopula),
}

impl From<GaussianCopula> for AnyCopula {
    fn from(c: GaussianCopula) -> Self {
        Self::Gaussian(c)
    }
}

impl From<StudentTCopula> for AnyCopula {
    fn from(c: StudentTCopula) -> Self {
        Self::StudentT(c)
    }
}

impl From<ArchimedeanCopula> for AnyCopula {
    fn from(c: ArchimedeanCopula) -> Self {
        Self::Archimedean(c)
    }
}

impl From<NestedArchimedeanCopula> for AnyCopula {
    fn from(c: NestedArchimedeanCopula) -> Self {
        Self::NestedArchimedean(c)
    }
}

impl Copula for AnyCopula {
    fn dim(&self) -> usize {
        match self {
            Self::Gaussian(c) => c.dim(),
            Self::StudentT(c) => c.dim(),
            Self::Archimedean(c) => c.dim(),
            Self::NestedArchimedean(c) => c.dim(),
        }
    }

    fn sample(&self, rng: &mut StreamRng, u: &mut [f64]) {
        match self {
            Self::Gaussian(c) => c.sample(rng, u),
            Self::StudentT(c) => c.sample(rng, u),
            Self::Archimedean(c) => c.sample(rng, u),
            Self::NestedArchimedean(c) => c.sample(rng, u),
        }
    }

    fn cdf(&self, u: &[f64]) -> Result<f64> {
        match self {
            Self::Gaussian(c) => c.cdf(u),
            Self::StudentT(c) => c.cdf(u),
            Self::Archimedean(c) => c.cdf(u),
            Self::NestedArchimedean(c) => c.cdf(u),
        }
    }
}

impl AnyCopula {
    /// The copula as a JSON document; [`from_json`](Self::from_json) reads
    /// it back to an equal copula that draws the same numbers.
    pub fn to_json(&self) -> String {
        let mut doc = Map::new();
        doc.insert("format".into(), json!(FORMAT));
        doc.insert("format_version".into(), json!(FORMAT_VERSION));
        for (k, v) in body(self) {
            doc.insert(k, v);
        }
        serde_json::to_string(&Value::Object(doc)).expect("a JSON value serializes")
    }

    /// Reads a document written by [`to_json`](Self::to_json). Fails on
    /// malformed JSON, another format, a missing, zero or newer format
    /// version, an unknown family or generator, both or neither of
    /// `factor` and `correlation`, or parameters the copula's constructor
    /// refuses.
    ///
    /// ```
    /// use prospicio_prob::copula_serial::AnyCopula;
    /// use prospicio_prob::copula::GaussianCopula;
    ///
    /// let text = r#"{"format": "risk_rs.copula", "format_version": 1,
    ///     "family": "gaussian", "dim": 2, "correlation": [1.0, 0.5, 0.5, 1.0]}"#;
    /// let c = AnyCopula::from_json(text).unwrap();
    /// assert_eq!(c, GaussianCopula::new(&[1.0, 0.5, 0.5, 1.0], 2).unwrap().into());
    /// ```
    pub fn from_json(text: &str) -> Result<Self> {
        let doc: Value = serde_json::from_str(text)
            .map_err(|e| Error::Data(format!("not a JSON document: {e}")))?;
        let top = object(&doc, "document")?;
        match top.get("format").and_then(Value::as_str) {
            Some(FORMAT) => {}
            other => {
                return Err(Error::Data(format!(
                    "not a copula document: format {other:?}, expected {FORMAT:?}"
                )));
            }
        }
        json::format_version(top, FORMAT_VERSION)?;
        from_body(top)
    }
}

macro_rules! own_to_json {
    ($($t:ty),*) => {$(
        impl $t {
            /// The copula as a JSON document, as
            /// [`AnyCopula::to_json`] writes it; read it back with
            /// [`AnyCopula::from_json`].
            pub fn to_json(&self) -> String {
                AnyCopula::from(self.clone()).to_json()
            }
        }
    )*};
}

own_to_json!(
    GaussianCopula,
    StudentTCopula,
    ArchimedeanCopula,
    NestedArchimedeanCopula
);

fn numbers(xs: &[f64]) -> Value {
    Value::Array(xs.iter().map(|&x| num(x)).collect())
}

/// The family and parameters, without the format fields.
fn body(c: &AnyCopula) -> Map<String, Value> {
    let mut m = Map::new();
    let mut put = |k: &str, v: Value| {
        m.insert(k.into(), v);
    };
    match c {
        AnyCopula::Gaussian(x) => {
            put("family", json!("gaussian"));
            put("dim", json!(x.dim()));
            put("factor", numbers(x.factor()));
        }
        AnyCopula::StudentT(x) => {
            put("family", json!("student_t"));
            put("dim", json!(x.dim()));
            put("factor", numbers(x.factor()));
            put("nu", num(x.nu()));
        }
        AnyCopula::Archimedean(x) => {
            put("family", json!("archimedean"));
            put("generator", json!(x.family().name()));
            put("theta", num(x.theta()));
            put("dim", json!(x.dim()));
        }
        AnyCopula::NestedArchimedean(x) => {
            put("family", json!("nested_archimedean"));
            put("generator", json!(x.family().name()));
            put("root", node_body(x.root()));
        }
    }
    m
}

fn node_body(n: &NestedNode) -> Value {
    json!({
        "theta": num(n.theta),
        "leaves": n.leaves,
        "children": n.children.iter().map(node_body).collect::<Vec<_>>(),
    })
}

fn node_from(v: &Value) -> Result<NestedNode> {
    let m = object(v, "node")?;
    let leaves = match m.get("leaves") {
        None => Vec::new(),
        Some(l) => l
            .as_array()
            .ok_or_else(|| Error::Data("leaves must be a list of integers".into()))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .and_then(|i| usize::try_from(i).ok())
                    .ok_or_else(|| Error::Data("a leaf must be a non-negative integer".into()))
            })
            .collect::<Result<Vec<_>>>()?,
    };
    let children = match m.get("children") {
        None => Vec::new(),
        Some(c) => c
            .as_array()
            .ok_or_else(|| Error::Data("children must be a list of nodes".into()))?
            .iter()
            .map(node_from)
            .collect::<Result<Vec<_>>>()?,
    };
    Ok(NestedNode::new(float(m, "theta")?, leaves, children))
}

fn dim_of(m: &Map<String, Value>) -> Result<usize> {
    m.get("dim")
        .ok_or_else(|| Error::Data("dim is missing".into()))?
        .as_u64()
        .and_then(|d| usize::try_from(d).ok())
        .ok_or_else(|| Error::Data("dim must be a non-negative integer".into()))
}

/// A list of numbers under `key`, which must hold exactly `dim * dim`.
fn matrix(m: &Map<String, Value>, key: &str, dim: usize) -> Result<Vec<f64>> {
    let list = m
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Data(format!("{key} must be a list of numbers")))?;
    if dim.checked_mul(dim) != Some(list.len()) {
        return Err(Error::Data(format!(
            "{key} holds {} numbers, expected dim * dim with dim {dim}",
            list.len()
        )));
    }
    list.iter().map(|v| to_f64(v, key)).collect()
}

/// What an elliptical copula's document holds.
enum Matrix {
    /// The saved Cholesky factor.
    Factor(Vec<f64>),
    /// A correlation matrix, for a document written by hand.
    Correlation(Vec<f64>),
}

/// The copula's `dim` and its factor or correlation matrix: exactly one of
/// the two keys.
fn elliptical(m: &Map<String, Value>) -> Result<(usize, Matrix)> {
    let dim = dim_of(m)?;
    match (m.contains_key("factor"), m.contains_key("correlation")) {
        (true, false) => Ok((dim, Matrix::Factor(matrix(m, "factor", dim)?))),
        (false, true) => Ok((dim, Matrix::Correlation(matrix(m, "correlation", dim)?))),
        (true, true) => Err(Error::Data(
            "give either factor or correlation, not both".into(),
        )),
        (false, false) => Err(Error::Data("factor or correlation is missing".into())),
    }
}

fn generator(m: &Map<String, Value>) -> Result<Archimedean> {
    let name = m
        .get("generator")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Data("generator is missing".into()))?;
    Archimedean::from_name(name).ok_or_else(|| Error::Data(format!("unknown generator {name:?}")))
}

fn from_body(m: &Map<String, Value>) -> Result<AnyCopula> {
    let family = m
        .get("family")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Data("family is missing".into()))?;
    Ok(match family {
        "gaussian" => AnyCopula::Gaussian(match elliptical(m)? {
            (dim, Matrix::Factor(l)) => GaussianCopula::from_factor(&l, dim)?,
            (dim, Matrix::Correlation(r)) => GaussianCopula::new(&r, dim)?,
        }),
        "student_t" => {
            let nu = float(m, "nu")?;
            AnyCopula::StudentT(match elliptical(m)? {
                (dim, Matrix::Factor(l)) => StudentTCopula::from_factor(&l, dim, nu)?,
                (dim, Matrix::Correlation(r)) => StudentTCopula::new(&r, dim, nu)?,
            })
        }
        "archimedean" => AnyCopula::Archimedean(ArchimedeanCopula::new(
            generator(m)?,
            float(m, "theta")?,
            dim_of(m)?,
        )?),
        "nested_archimedean" => {
            let root = m
                .get("root")
                .ok_or_else(|| Error::Data("root is missing".into()))?;
            AnyCopula::NestedArchimedean(NestedArchimedeanCopula::new(
                generator(m)?,
                node_from(root)?,
            )?)
        }
        other => {
            return Err(Error::Data(format!("unknown family {other:?}")));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn draws(c: &dyn Copula) -> Vec<Vec<u64>> {
        (0..20)
            .map(|i| {
                let mut u = vec![0.0; c.dim()];
                c.sample(&mut StreamRng::new(7, i), &mut u);
                bits(&u)
            })
            .collect()
    }

    fn corr(d: usize) -> Vec<f64> {
        // An irrational-looking positive definite matrix.
        let mut r = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                r[i * d + j] = if i == j {
                    1.0
                } else {
                    0.7 / (1.0 + ((i as f64 - j as f64).abs()).sqrt())
                };
            }
        }
        r
    }

    fn tree() -> NestedArchimedeanCopula {
        NestedArchimedeanCopula::new(
            Archimedean::Gumbel,
            NestedNode::new(
                1.5,
                vec![0],
                vec![
                    NestedNode::new(2.5, vec![1], vec![NestedNode::new(4.0, vec![2, 3], vec![])]),
                    NestedNode::new(3.0, vec![4, 5], vec![]),
                ],
            ),
        )
        .unwrap()
    }

    fn every() -> Vec<AnyCopula> {
        let mut v: Vec<AnyCopula> = vec![
            GaussianCopula::new(&corr(5), 5).unwrap().into(),
            StudentTCopula::new(&corr(4), 4, 4.5).unwrap().into(),
            tree().into(),
            NestedArchimedeanCopula::new(
                Archimedean::Clayton,
                NestedNode::new(
                    0.7,
                    vec![],
                    vec![
                        NestedNode::new(1.9, vec![0, 1], vec![]),
                        NestedNode::new(2.2, vec![2, 3], vec![]),
                    ],
                ),
            )
            .unwrap()
            .into(),
        ];
        for (family, theta) in [
            (Archimedean::Clayton, 2.3),
            (Archimedean::Gumbel, 1.7),
            (Archimedean::Frank, 4.1),
            (Archimedean::Joe, 2.9),
        ] {
            v.push(ArchimedeanCopula::new(family, theta, 3).unwrap().into());
        }
        v
    }

    #[test]
    fn every_copula_round_trips_exactly() {
        for c in every() {
            let text = c.to_json();
            let back = AnyCopula::from_json(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(back, c, "{text}");
            assert_eq!(back.to_json(), text);
            assert_eq!(draws(&back), draws(&c), "{text}");
            match (&back, &c) {
                (AnyCopula::Gaussian(a), AnyCopula::Gaussian(b)) => {
                    assert_eq!(bits(a.factor()), bits(b.factor()));
                }
                (AnyCopula::StudentT(a), AnyCopula::StudentT(b)) => {
                    assert_eq!(bits(a.factor()), bits(b.factor()));
                    assert_eq!(a.nu().to_bits(), b.nu().to_bits());
                }
                _ => {}
            }
        }
    }

    #[test]
    fn each_type_writes_the_document_of_its_wrapper() {
        let g = GaussianCopula::new(&corr(3), 3).unwrap();
        assert_eq!(g.to_json(), AnyCopula::from(g.clone()).to_json());
        let t = StudentTCopula::new(&corr(3), 3, 5.0).unwrap();
        assert_eq!(t.to_json(), AnyCopula::from(t).to_json());
        let a = ArchimedeanCopula::new(Archimedean::Joe, 2.0, 2).unwrap();
        assert_eq!(a.to_json(), AnyCopula::from(a).to_json());
        let n = tree();
        assert_eq!(n.to_json(), AnyCopula::from(n).to_json());
    }

    #[test]
    fn a_factor_that_does_not_survive_its_correlation_reloads_exactly() {
        // Look for a matrix whose factor, multiplied out and factorised
        // again, differs in some bit: the document keeps the factor.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut found = 0;
        let mut tried = 0;
        for d in [4usize, 5, 6] {
            for _ in 0..200 {
                // A random correlation matrix: normalised rows of a
                // random lower-triangular-free product.
                let a: Vec<f64> = (0..d * d).map(|_| next() - 0.5).collect();
                let mut r = vec![0.0; d * d];
                for i in 0..d {
                    for j in 0..d {
                        r[i * d + j] = (0..d).map(|k| a[i * d + k] * a[j * d + k]).sum();
                    }
                }
                let s: Vec<f64> = (0..d).map(|i| r[i * d + i].sqrt()).collect();
                for i in 0..d {
                    for j in 0..d {
                        r[i * d + j] = if i == j {
                            1.0
                        } else {
                            r[i * d + j] / (s[i] * s[j])
                        };
                    }
                }
                // Make it exactly symmetric.
                for i in 0..d {
                    for j in 0..i {
                        r[j * d + i] = r[i * d + j];
                    }
                }
                let Ok(g) = GaussianCopula::new(&r, d) else {
                    continue;
                };
                tried += 1;
                let again = GaussianCopula::new(&g.correlation(), d);
                let survives = again
                    .as_ref()
                    .is_ok_and(|a| bits(a.factor()) == bits(g.factor()));
                if !survives {
                    found += 1;
                }
                let back = AnyCopula::from_json(&g.to_json()).unwrap();
                let AnyCopula::Gaussian(back) = back else {
                    panic!("not Gaussian");
                };
                assert_eq!(bits(back.factor()), bits(g.factor()));
                assert_eq!(draws(&back), draws(&g));
            }
        }
        // Measured: 288 of 600 factors differ in some bit after `L Lᵀ` and a
        // new factorisation, so saving the correlation matrix would not reload.
        assert!(found > 0, "all {tried} factors survived");
    }

    fn doc(extra: &str) -> String {
        format!(r#"{{"format": "risk_rs.copula", "format_version": 1, {extra}}}"#)
    }

    #[test]
    fn a_correlation_document_is_read_through_the_constructor() {
        let r = corr(3);
        let text = doc(&format!(
            r#""family": "gaussian", "dim": 3, "correlation": {}"#,
            serde_json::to_string(&r).unwrap()
        ));
        assert_eq!(
            AnyCopula::from_json(&text).unwrap(),
            GaussianCopula::new(&r, 3).unwrap().into()
        );
        let text = doc(&format!(
            r#""family": "student_t", "dim": 3, "nu": 6, "correlation": {}"#,
            serde_json::to_string(&r).unwrap()
        ));
        assert_eq!(
            AnyCopula::from_json(&text).unwrap(),
            StudentTCopula::new(&r, 3, 6.0).unwrap().into()
        );
        // A correlation matrix the constructor refuses.
        let bad = doc(r#""family": "gaussian", "dim": 2, "correlation": [1, 2, 2, 1]"#);
        assert!(AnyCopula::from_json(&bad).is_err());
        // Both keys, and neither.
        let both = doc(r#""family": "gaussian", "dim": 1, "correlation": [1.0], "factor": [1.0]"#);
        assert!(AnyCopula::from_json(&both).is_err());
        let neither = doc(r#""family": "gaussian", "dim": 1"#);
        assert!(AnyCopula::from_json(&neither).is_err());
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        let bad = |text: &str| {
            assert!(AnyCopula::from_json(text).is_err(), "{text}");
        };
        bad("not json");
        bad("[1, 2]");
        bad(
            r#"{"format": "risk_rs.count_distribution", "format_version": 1, "family": "archimedean", "generator": "clayton", "theta": 2, "dim": 2}"#,
        );
        let arch = r#""family": "archimedean", "generator": "clayton", "theta": 2, "dim": 2"#;
        assert!(AnyCopula::from_json(&doc(arch)).is_ok());
        bad(&format!(
            r#"{{"format": "risk_rs.copula", "format_version": 0, {arch}}}"#
        ));
        bad(&format!(
            r#"{{"format": "risk_rs.copula", "format_version": 2, {arch}}}"#
        ));
        bad(&format!(r#"{{"format": "risk_rs.copula", {arch}}}"#));
        bad(&doc(r#""family": "vine", "dim": 2"#));
        bad(&doc(
            r#""family": "archimedean", "generator": "ali_mikhail_haq", "theta": 2, "dim": 2"#,
        ));
        bad(&doc(r#""family": "archimedean", "theta": 2, "dim": 2"#));
        // A factor of the wrong length, and one with a row of the wrong norm.
        bad(&doc(
            r#""family": "gaussian", "dim": 2, "factor": [1.0, 0.0, 0.5]"#,
        ));
        bad(&doc(
            r#""family": "gaussian", "dim": 2, "factor": [1.0, 0.0, 0.5, 0.5]"#,
        ));
        bad(&doc(
            r#""family": "gaussian", "dim": 4611686018427387904, "factor": [1.0]"#,
        ));
        bad(&doc(
            r#""family": "student_t", "dim": 1, "factor": [1.0], "nu": 0"#,
        ));
        // theta outside the family's range.
        bad(&doc(
            r#""family": "archimedean", "generator": "gumbel", "theta": 0.5, "dim": 2"#,
        ));
        bad(&doc(
            r#""family": "archimedean", "generator": "clayton", "theta": -1, "dim": 2"#,
        ));
        bad(&doc(
            r#""family": "archimedean", "generator": "clayton", "theta": 2, "dim": 0"#,
        ));
        // A tree the constructor refuses: a child below its parent's theta,
        // a leaf missing, a family without nesting.
        let node = |extra: &str| {
            doc(&format!(
                r#""family": "nested_archimedean", "generator": "gumbel", "root": {extra}"#
            ))
        };
        assert!(
            AnyCopula::from_json(&node(
                r#"{"theta": 2, "leaves": [0], "children": [{"theta": 3, "leaves": [1, 2], "children": []}]}"#
            ))
            .is_ok()
        );
        bad(&node(
            r#"{"theta": 3, "leaves": [0], "children": [{"theta": 2, "leaves": [1, 2], "children": []}]}"#,
        ));
        bad(&node(
            r#"{"theta": 2, "leaves": [0], "children": [{"theta": 3, "leaves": [1, 3], "children": []}]}"#,
        ));
        bad(&node(r#"{"theta": 2, "leaves": [0], "children": []}"#));
        bad(&node(r#"{"theta": 2, "leaves": [0, 1.5]}"#));
        bad(&node(r#"3"#));
        bad(&doc(
            r#""family": "nested_archimedean", "generator": "frank", "root": {"theta": 2, "leaves": [0, 1]}"#,
        ));
        bad(&doc(
            r#""family": "nested_archimedean", "generator": "gumbel""#,
        ));
    }

    #[test]
    fn the_enum_agrees_with_the_wrapped_type() {
        for c in every() {
            let (dim, direct): (usize, Vec<Vec<u64>>) = match &c {
                AnyCopula::Gaussian(x) => (x.dim(), draws(x)),
                AnyCopula::StudentT(x) => (x.dim(), draws(x)),
                AnyCopula::Archimedean(x) => (x.dim(), draws(x)),
                AnyCopula::NestedArchimedean(x) => (x.dim(), draws(x)),
            };
            assert_eq!(c.dim(), dim);
            assert_eq!(draws(&c), direct);
            let half = vec![0.5; dim];
            let want = match &c {
                AnyCopula::Gaussian(x) => x.cdf(&half),
                AnyCopula::StudentT(x) => x.cdf(&half),
                AnyCopula::Archimedean(x) => x.cdf(&half),
                AnyCopula::NestedArchimedean(x) => x.cdf(&half),
            };
            assert_eq!(
                c.cdf(&half).ok().map(f64::to_bits),
                want.ok().map(f64::to_bits)
            );
        }
    }
}
