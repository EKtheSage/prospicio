//! Saving and loading copulas: [`AnyCopula::to_json`] and
//! [`AnyCopula::from_json`], a versioned JSON document for the Gaussian,
//! Student t, Archimedean and nested Archimedean copulas (#1317) and the
//! C-, D- and R-vine copulas (#1318), in the style of the severity document
//! of [`serial`](crate::serial).
//!
//! A reader of a document does not know its family in advance, so the
//! document is read into [`AnyCopula`], an enum over the six types. Each
//! type also writes the same document with its own `to_json`.
//!
//! A nested tree is saved up to 63 levels deep, counting the nodes on the
//! path from the root to the deepest node, the root included: the JSON
//! reader stops at 127 levels of nesting and each level of the tree takes
//! two. `to_json` refuses a deeper tree rather than write a document that
//! `from_json` cannot read, which is why it returns a `Result` for
//! [`AnyCopula`] and [`NestedArchimedeanCopula`] and a plain `String` for
//! the five types without a tree (a vine is at most four levels deep).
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
//!   in the same form, to at most 63 levels.
//! - `vine`, a C- or D-vine ([`VineCopula`]): `kind` (`canonical` or
//!   `drawable`, as [`VineKind`]), `order` (the dimensions in vine order,
//!   0-based, as [`VineCopula::new`] takes them), `trunc_level` and
//!   `pairs`.
//! - `r_vine`, an R-vine ([`RVineCopula`]): `matrix`, the R-vine matrix as
//!   [`RVineCopula::matrix`] gives it and [`RVineCopula::new`] takes it (a
//!   list of `d` rows of `d` integers, vinecopulib's convention, 1-based,
//!   0 in the rows of the trees not kept), `trunc_level` and `pairs`.
//!   The reader does not read the rows of the trees not kept or the
//!   entries below the antidiagonal, so a full matrix pasted from
//!   pyvinecopulib with a lower `trunc_level` is accepted; they are written
//!   back as 0.
//!
//! A vine's `pairs` is a list per tree of its pair copulas, each an object
//! `{"family", "parameter", "rotation"}` with `family` as
//! [`PairFamily::name`] and `"nu"` added for `student`; independence
//! writes parameter 0 and rotation 0. `trunc_level` is the number of trees
//! kept, the length of `pairs`: the reader refuses a document where the
//! two differ. A vine has no `dim` key: its order or matrix gives it. A
//! C- or D-vine reloads as a [`VineCopula`], never as an R-vine.
//!
//! A new family is a new `family` string at the same format version, not a
//! new version: a reader that does not know it refuses it by name.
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
//! constructor's error. A key the family does not use is ignored, with one
//! exception: in a `gaussian` or `student_t` document, `factor` and
//! `correlation` count as given when the key is present, whatever its
//! value, so `"correlation": null` beside a `factor` is refused as both.
//! Integers (`dim`, a leaf, an order entry, a matrix entry, `trunc_level`)
//! are non-negative whole numbers and a rotation fits 16 bits; anything
//! else is an error that names the key. A Student t pair needs `nu`, and
//! its rotation must be 0.

use prospicio_core::{Error, Result, StreamRng};
use serde_json::{Map, Value, json};

use crate::copula::{
    Archimedean, ArchimedeanCopula, Copula, GaussianCopula, NestedArchimedeanCopula, NestedNode,
    StudentTCopula,
};
use crate::rvine::RVineCopula;
use crate::serial::json::{self, float, num, object, to_f64};
use crate::vine::{PairCopula, PairFamily, VineCopula, VineKind};

/// Value of the `format` field.
const FORMAT: &str = "risk_rs.copula";
/// The format version this build writes and the newest it reads.
const FORMAT_VERSION: u64 = 1;
/// The deepest nested tree a document holds, in nodes on the path from the
/// root to the deepest node. `serde_json` reads 127 levels of nesting: the
/// document is level 1, the object of the node at tree level `k` is level
/// `2k` and its `leaves` and `children` lists are level `2k + 1`, so
/// `2k + 1 <= 127`.
const MAX_TREE_LEVELS: usize = 63;

/// One of the six copulas with a saved document. It is a [`Copula`] that
/// dispatches to the wrapped type.
///
/// ```
/// use prospicio_prob::copula_serial::AnyCopula;
/// use prospicio_prob::copula::{Archimedean, ArchimedeanCopula};
///
/// let c = ArchimedeanCopula::new(Archimedean::Clayton, 2.0, 3).unwrap();
/// let text = AnyCopula::from(c.clone()).to_json().unwrap();
/// assert_eq!(AnyCopula::from_json(&text).unwrap(), AnyCopula::Archimedean(c));
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AnyCopula {
    Gaussian(GaussianCopula),
    StudentT(StudentTCopula),
    Archimedean(ArchimedeanCopula),
    NestedArchimedean(NestedArchimedeanCopula),
    /// A C- or D-vine, family `vine`.
    Vine(VineCopula),
    /// An R-vine, family `r_vine`.
    RVine(RVineCopula),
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

impl From<VineCopula> for AnyCopula {
    fn from(c: VineCopula) -> Self {
        Self::Vine(c)
    }
}

impl From<RVineCopula> for AnyCopula {
    fn from(c: RVineCopula) -> Self {
        Self::RVine(c)
    }
}

impl Copula for AnyCopula {
    fn dim(&self) -> usize {
        match self {
            Self::Gaussian(c) => c.dim(),
            Self::StudentT(c) => c.dim(),
            Self::Archimedean(c) => c.dim(),
            Self::NestedArchimedean(c) => c.dim(),
            Self::Vine(c) => c.dim(),
            Self::RVine(c) => c.dim(),
        }
    }

    fn sample(&self, rng: &mut StreamRng, u: &mut [f64]) {
        match self {
            Self::Gaussian(c) => c.sample(rng, u),
            Self::StudentT(c) => c.sample(rng, u),
            Self::Archimedean(c) => c.sample(rng, u),
            Self::NestedArchimedean(c) => c.sample(rng, u),
            Self::Vine(c) => c.sample(rng, u),
            Self::RVine(c) => c.sample(rng, u),
        }
    }

    fn cdf(&self, u: &[f64]) -> Result<f64> {
        match self {
            Self::Gaussian(c) => c.cdf(u),
            Self::StudentT(c) => c.cdf(u),
            Self::Archimedean(c) => c.cdf(u),
            Self::NestedArchimedean(c) => c.cdf(u),
            Self::Vine(c) => c.cdf(u),
            Self::RVine(c) => c.cdf(u),
        }
    }

    fn document(&self) -> Option<String> {
        self.to_json().ok()
    }
}

impl AnyCopula {
    /// The copula as a JSON document; [`from_json`](Self::from_json) reads
    /// it back to an equal copula that draws the same numbers. Fails only
    /// for a nested Archimedean copula whose tree is more than 63 levels
    /// deep (the nodes on the path from the root to the deepest node),
    /// which `from_json` could not read back.
    pub fn to_json(&self) -> Result<String> {
        if let Self::NestedArchimedean(c) = self {
            let levels = tree_levels(c.root());
            if levels > MAX_TREE_LEVELS {
                return Err(Error::Data(format!(
                    "a nested copula {levels} levels deep has no document: \
                     at most {MAX_TREE_LEVELS} levels are saved"
                )));
            }
        }
        Ok(document(self))
    }

    /// Reads a document written by [`to_json`](Self::to_json). Fails on
    /// malformed JSON, another format, a missing, zero or newer format
    /// version, an unknown family, generator, vine kind or pair family,
    /// both or neither of `factor` and `correlation`, a nested tree more
    /// than 63 levels deep, a vine whose `trunc_level` is not the number of
    /// its trees, or parameters the copula's constructor refuses.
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
                document(&AnyCopula::from(self.clone()))
            }
        }
    )*};
}

own_to_json!(
    GaussianCopula,
    StudentTCopula,
    ArchimedeanCopula,
    VineCopula,
    RVineCopula
);

impl NestedArchimedeanCopula {
    /// The copula as a JSON document, as [`AnyCopula::to_json`] writes it;
    /// read it back with [`AnyCopula::from_json`]. Fails for a tree more
    /// than 63 levels deep (the nodes on the path from the root to the
    /// deepest node), which `from_json` could not read back.
    pub fn to_json(&self) -> Result<String> {
        AnyCopula::from(self.clone()).to_json()
    }
}

/// The document of a copula whose tree, if it has one, is at most
/// [`MAX_TREE_LEVELS`] deep.
fn document(c: &AnyCopula) -> String {
    let mut doc = Map::new();
    doc.insert("format".into(), json!(FORMAT));
    doc.insert("format_version".into(), json!(FORMAT_VERSION));
    for (k, v) in body(c) {
        doc.insert(k, v);
    }
    serde_json::to_string(&Value::Object(doc)).expect("a JSON value serializes")
}

/// The nodes on the path from `n` to the deepest node below it, `n` counted.
fn tree_levels(n: &NestedNode) -> usize {
    1 + n.children.iter().map(tree_levels).max().unwrap_or(0)
}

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
        AnyCopula::Vine(x) => {
            put("family", json!("vine"));
            put("kind", json!(kind_name(x.kind())));
            put("order", json!(x.order()));
            put("trunc_level", json!(x.pairs().len()));
            put("pairs", pairs_body(x.pairs()));
        }
        AnyCopula::RVine(x) => {
            put("family", json!("r_vine"));
            put("matrix", json!(x.matrix()));
            put("trunc_level", json!(x.trunc_level()));
            put("pairs", pairs_body(x.pairs()));
        }
    }
    m
}

fn kind_name(k: VineKind) -> &'static str {
    match k {
        VineKind::Canonical => "canonical",
        VineKind::Drawable => "drawable",
    }
}

fn pairs_body(pairs: &[Vec<PairCopula>]) -> Value {
    Value::Array(
        pairs
            .iter()
            .map(|tree| Value::Array(tree.iter().map(pair_body).collect()))
            .collect(),
    )
}

fn pair_body(p: &PairCopula) -> Value {
    let mut m = Map::new();
    m.insert("family".into(), json!(p.family().name()));
    m.insert("parameter".into(), num(p.parameter()));
    m.insert("rotation".into(), json!(p.rotation()));
    if let Some(nu) = p.nu() {
        m.insert("nu".into(), num(nu));
    }
    Value::Object(m)
}

/// `v` as a non-negative integer that fits `usize`; `key` names it in the
/// error.
fn index(v: &Value, key: &str) -> Result<usize> {
    v.as_u64()
        .and_then(|i| usize::try_from(i).ok())
        .ok_or_else(|| Error::Data(format!("{key} must be a non-negative integer")))
}

/// The list under `key`, which must be present.
fn list<'a>(m: &'a Map<String, Value>, key: &str) -> Result<&'a [Value]> {
    m.get(key)
        .ok_or_else(|| Error::Data(format!("{key} is missing")))?
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| Error::Data(format!("{key} must be a list")))
}

/// A list of non-negative integers under `key`.
fn indices(m: &Map<String, Value>, key: &str) -> Result<Vec<usize>> {
    list(m, key)?.iter().map(|v| index(v, key)).collect()
}

fn pair_from(v: &Value) -> Result<PairCopula> {
    let m = object(v, "pair copula")?;
    let name = m
        .get("family")
        .ok_or_else(|| Error::Data("a pair copula's family is missing".into()))?
        .as_str()
        .ok_or_else(|| Error::Data("a pair copula's family must be a name".into()))?;
    let family = PairFamily::from_name(name)
        .ok_or_else(|| Error::Data(format!("unknown pair family {name:?}")))?;
    let parameter = float(m, "parameter")?;
    let rotation = m
        .get("rotation")
        .ok_or_else(|| Error::Data("rotation is missing".into()))?
        .as_u64()
        .and_then(|r| u16::try_from(r).ok())
        .ok_or_else(|| Error::Data("rotation must be a non-negative integer".into()))?;
    if family == PairFamily::Student {
        if rotation != 0 {
            return Err(Error::Data(format!(
                "rotation {rotation} for a student pair, which has no rotation"
            )));
        }
        PairCopula::student(parameter, float(m, "nu")?)
    } else {
        PairCopula::new(family, parameter, rotation)
    }
}

/// The vine's pair copulas, checked against `trunc_level`.
fn vine_pairs(m: &Map<String, Value>) -> Result<Vec<Vec<PairCopula>>> {
    let trunc = index(
        m.get("trunc_level")
            .ok_or_else(|| Error::Data("trunc_level is missing".into()))?,
        "trunc_level",
    )?;
    let pairs = list(m, "pairs")?
        .iter()
        .map(|tree| {
            tree.as_array()
                .ok_or_else(|| Error::Data("each tree of pairs must be a list".into()))?
                .iter()
                .map(pair_from)
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    if pairs.len() != trunc {
        return Err(Error::Data(format!(
            "trunc_level {trunc} but pairs holds {} trees",
            pairs.len()
        )));
    }
    Ok(pairs)
}

fn vine_from(m: &Map<String, Value>) -> Result<VineCopula> {
    let kind = match m.get("kind").and_then(Value::as_str) {
        Some("canonical") => VineKind::Canonical,
        Some("drawable") => VineKind::Drawable,
        Some(other) => {
            return Err(Error::Data(format!(
                "unknown kind {other:?}: canonical or drawable"
            )));
        }
        None => return Err(Error::Data("kind is missing".into())),
    };
    VineCopula::new(kind, indices(m, "order")?, vine_pairs(m)?)
}

fn r_vine_from(m: &Map<String, Value>) -> Result<RVineCopula> {
    let matrix = list(m, "matrix")?
        .iter()
        .map(|row| {
            row.as_array()
                .ok_or_else(|| Error::Data("each row of matrix must be a list".into()))?
                .iter()
                .map(|v| index(v, "matrix"))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    RVineCopula::new(matrix, vine_pairs(m)?)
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
        "vine" => AnyCopula::Vine(vine_from(m)?),
        "r_vine" => AnyCopula::RVine(r_vine_from(m)?),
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
        v.extend(vines());
        v
    }

    fn pair(f: PairFamily, p: f64, r: u16) -> PairCopula {
        PairCopula::new(f, p, r).unwrap()
    }

    /// Every pair family with every rotation it takes.
    fn every_pair() -> Vec<PairCopula> {
        let mut v = vec![
            PairCopula::independence(),
            pair(PairFamily::Gaussian, -0.35, 0),
            pair(PairFamily::Frank, -4.1, 0),
            pair(PairFamily::Frank, 2.7, 0),
            PairCopula::student(0.45, 3.5).unwrap(),
        ];
        for (f, p) in [
            (PairFamily::Clayton, 1.3),
            (PairFamily::Gumbel, 1.8),
            (PairFamily::Joe, 2.2),
        ] {
            for r in [0, 90, 180, 270] {
                v.push(pair(f, p, r));
            }
        }
        v
    }

    /// The 5-dimensional R-vine of the frozen file: tree 0 is 1-2, 2-3,
    /// 2-4, 4-5 (neither a star nor a path), tree 1 is 1-3 | 2, 3-4 | 2,
    /// 2-5 | 4, then 1-4 | 2 3 and 3-5 | 2 4, and 1-5 | 2 3 4.
    fn r_vine_matrix() -> Vec<Vec<usize>> {
        vec![
            vec![2, 2, 4, 5, 5],
            vec![3, 4, 5, 4, 0],
            vec![4, 5, 2, 0, 0],
            vec![5, 3, 0, 0, 0],
            vec![1, 0, 0, 0, 0],
        ]
    }

    fn r_vine(trees: usize) -> RVineCopula {
        let t = PairCopula::student(0.3, 6.0).unwrap();
        let all = [
            vec![
                pair(PairFamily::Gumbel, 1.6, 0),
                t,
                pair(PairFamily::Clayton, 0.8, 270),
                pair(PairFamily::Gaussian, 0.4, 0),
            ],
            vec![
                pair(PairFamily::Frank, 1.9, 0),
                pair(PairFamily::Joe, 1.4, 180),
                PairCopula::independence(),
            ],
            vec![
                pair(PairFamily::Gaussian, -0.2, 0),
                pair(PairFamily::Clayton, 0.5, 90),
            ],
            vec![pair(PairFamily::Frank, -1.1, 0)],
        ];
        RVineCopula::new(r_vine_matrix(), all[..trees].to_vec()).unwrap()
    }

    fn c_or_d_vine(kind: VineKind, trees: usize) -> VineCopula {
        let all = [
            vec![
                PairCopula::student(0.5, 4.0).unwrap(),
                pair(PairFamily::Clayton, 1.2, 180),
                pair(PairFamily::Frank, 3.0, 0),
            ],
            vec![
                pair(PairFamily::Gumbel, 1.5, 90),
                PairCopula::independence(),
            ],
            vec![pair(PairFamily::Gaussian, 0.25, 0)],
        ];
        VineCopula::new(kind, vec![2, 0, 3, 1], all[..trees].to_vec()).unwrap()
    }

    /// Full and truncated C-, D- and R-vines.
    fn vines() -> Vec<AnyCopula> {
        let mut v: Vec<AnyCopula> = Vec::new();
        for kind in [VineKind::Canonical, VineKind::Drawable] {
            for trees in [3, 1] {
                v.push(c_or_d_vine(kind, trees).into());
            }
        }
        for trees in [4, 2] {
            v.push(r_vine(trees).into());
        }
        v
    }

    #[test]
    fn every_pair_family_and_rotation_round_trips() {
        for p in every_pair() {
            for kind in [VineKind::Canonical, VineKind::Drawable] {
                let v = VineCopula::new(kind, vec![1, 0], vec![vec![p]]).unwrap();
                let text = v.to_json();
                let back = AnyCopula::from_json(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
                assert_eq!(back, v.clone().into(), "{text}");
                assert_eq!(back.to_json().unwrap(), text);
                assert_eq!(draws(&back), draws(&v), "{text}");
            }
            let r = RVineCopula::new(vec![vec![2, 2], vec![1, 0]], vec![vec![p]]).unwrap();
            let back = AnyCopula::from_json(&r.to_json()).unwrap();
            assert_eq!(back, r.clone().into());
            assert_eq!(draws(&back), draws(&r));
        }
    }

    #[test]
    fn a_vine_document_has_its_keys() {
        let v = c_or_d_vine(VineKind::Drawable, 2);
        let doc: Value = serde_json::from_str(&v.to_json()).unwrap();
        assert_eq!(doc["family"], "vine");
        assert_eq!(doc["kind"], "drawable");
        assert_eq!(doc["order"], json!([2, 0, 3, 1]));
        assert_eq!(doc["trunc_level"], 2);
        assert!(doc.get("dim").is_none());
        assert_eq!(
            doc["pairs"][0][0],
            json!({"family": "student", "parameter": 0.5, "rotation": 0, "nu": 4.0})
        );
        assert_eq!(
            doc["pairs"][1][1],
            json!({"family": "independence", "parameter": 0.0, "rotation": 0})
        );
        let doc: Value = serde_json::from_str(&r_vine(2).to_json()).unwrap();
        assert_eq!(doc["family"], "r_vine");
        assert_eq!(doc["trunc_level"], 2);
        // The rows of the trees not kept are 0 but for the antidiagonal.
        assert_eq!(
            doc["matrix"],
            json!([
                [2, 2, 4, 5, 5],
                [3, 4, 5, 4, 0],
                [0, 0, 2, 0, 0],
                [0, 3, 0, 0, 0],
                [1, 0, 0, 0, 0]
            ])
        );
    }

    #[test]
    fn an_r_vine_is_rebuilt_from_its_own_matrix() {
        // The reader relies on it: `new(matrix(), pairs())` is the vine.
        for trees in [4, 2, 0] {
            let v = r_vine(trees);
            assert_eq!(RVineCopula::new(v.matrix(), v.pairs().to_vec()).unwrap(), v);
        }
        // Tree 0 has a node of degree 3, so it is neither a C- nor a D-vine.
        let v = r_vine(2);
        let mut degree = [0; 5];
        for j in 0..4 {
            let (a, b, _) = v.edge(0, j);
            degree[a] += 1;
            degree[b] += 1;
        }
        assert_eq!(degree.iter().max(), Some(&3));
        assert!(degree.iter().filter(|&&k| k == 1).count() > 1);
    }

    #[test]
    fn an_r_vine_reader_ignores_the_entries_it_does_not_read() {
        // A full matrix with entries in the rows of the trees not kept and
        // below the antidiagonal: the same vine, written back with zeros.
        let original = r_vine(2).to_json();
        let text = r_vine_doc(|m| {
            m["matrix"][2] = json!([99, 7, 2, 0, 0]);
            m["matrix"][4][3] = json!(42);
        });
        let read = AnyCopula::from_json(&text).unwrap();
        assert_eq!(read, AnyCopula::RVine(r_vine(2)));
        assert_eq!(read.to_json().unwrap(), original);
    }

    /// The R-vine document of `r_vine(2)` with `pairs`, `matrix` or
    /// `trunc_level` replaced.
    fn r_vine_doc(change: impl FnOnce(&mut Map<String, Value>)) -> String {
        let mut doc: Value = serde_json::from_str(&r_vine(2).to_json()).unwrap();
        change(doc.as_object_mut().unwrap());
        doc.to_string()
    }

    fn vine_doc(change: impl FnOnce(&mut Map<String, Value>)) -> String {
        let mut doc: Value =
            serde_json::from_str(&c_or_d_vine(VineKind::Canonical, 2).to_json()).unwrap();
        change(doc.as_object_mut().unwrap());
        doc.to_string()
    }

    #[test]
    fn a_bad_vine_document_is_refused_by_name() {
        let refused = |text: String, part: &str| {
            let e = AnyCopula::from_json(&text).unwrap_err().to_string();
            assert!(e.contains(part), "{text}: {e} does not name {part}");
        };
        assert!(AnyCopula::from_json(&vine_doc(|_| {})).is_ok());
        assert!(AnyCopula::from_json(&r_vine_doc(|_| {})).is_ok());
        // A trunc_level that is not the number of trees, or none.
        refused(
            vine_doc(|m| _ = m.insert("trunc_level".into(), json!(3))),
            "trunc_level",
        );
        refused(
            r_vine_doc(|m| _ = m.insert("trunc_level".into(), json!(1))),
            "trunc_level",
        );
        refused(vine_doc(|m| _ = m.remove("trunc_level")), "trunc_level");
        // A Student t pair without nu, or rotated.
        refused(
            vine_doc(|m| _ = m["pairs"][0][0].as_object_mut().unwrap().remove("nu")),
            "nu",
        );
        refused(
            vine_doc(|m| m["pairs"][0][0]["rotation"] = json!(180)),
            "rotation",
        );
        // A rotation of 90 on a Gaussian pair; a rotation that is not an
        // integer or does not fit.
        let gaussian = json!({"family": "gaussian", "parameter": 0.4, "rotation": 90});
        refused(r_vine_doc(|m| m["pairs"][0][3] = gaussian), "rotation");
        for bad in [json!(-90), json!(90.5), json!(65626), json!("90")] {
            refused(vine_doc(|m| m["pairs"][0][1]["rotation"] = bad), "rotation");
        }
        // A parameter or a pair family that is missing or unknown.
        refused(
            vine_doc(|m| {
                _ = m["pairs"][0][2]
                    .as_object_mut()
                    .unwrap()
                    .remove("parameter")
            }),
            "parameter",
        );
        refused(
            vine_doc(|m| m["pairs"][0][2]["family"] = json!("plackett")),
            "plackett",
        );
        refused(
            vine_doc(|m| m["pairs"][0][2]["parameter"] = json!(0)),
            "parameter",
        );
        // An order that is not a permutation; a negative or fractional
        // entry.
        refused(vine_doc(|m| m["order"] = json!([0, 1, 1, 3])), "order");
        refused(vine_doc(|m| m["order"] = json!([2, 0, 3])), "order");
        refused(vine_doc(|m| m["order"] = json!([2, 0, 3, -1])), "order");
        refused(vine_doc(|m| m["order"] = json!([2, 0, 3, 1.5])), "order");
        // An unknown or missing kind, the C- and D-vine spelled as Python
        // spells them.
        for bad in [json!("c"), json!("regular"), json!(1)] {
            refused(vine_doc(|m| m["kind"] = bad), "kind");
        }
        refused(vine_doc(|m| _ = m.remove("kind")), "kind");
        // A matrix that breaks the proximity condition (the full vine's,
        // with 1-4 | 2 3 swapped for 1-5 | 2 3 in tree 2), and one with a
        // negative or fractional entry.
        let mut full: Value = serde_json::from_str(&r_vine(4).to_json()).unwrap();
        full["matrix"] = json!([
            [2, 2, 4, 5, 5],
            [3, 4, 5, 4, 0],
            [5, 5, 2, 0, 0],
            [4, 3, 0, 0, 0],
            [1, 0, 0, 0, 0]
        ]);
        refused(full.to_string(), "proximity");
        refused(r_vine_doc(|m| m["matrix"][0][0] = json!(-2)), "matrix");
        refused(r_vine_doc(|m| m["matrix"][0][0] = json!(2.5)), "matrix");
        refused(
            r_vine_doc(|m| m["matrix"] = json!([[2, 2], [1, 0]])),
            "tree",
        );
        refused(r_vine_doc(|m| _ = m.remove("matrix")), "matrix");
        refused(r_vine_doc(|m| m["pairs"] = json!({})), "pairs");
        refused(r_vine_doc(|m| m["pairs"][1] = json!(3)), "tree");
        refused(r_vine_doc(|m| m["pairs"][1][0] = json!(3)), "pair copula");
    }

    #[test]
    fn every_copula_round_trips_exactly() {
        for c in every() {
            let text = c.to_json().unwrap();
            let back = AnyCopula::from_json(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(back, c, "{text}");
            assert_eq!(back.to_json().unwrap(), text);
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
        assert_eq!(g.to_json(), AnyCopula::from(g.clone()).to_json().unwrap());
        let t = StudentTCopula::new(&corr(3), 3, 5.0).unwrap();
        assert_eq!(t.to_json(), AnyCopula::from(t).to_json().unwrap());
        let a = ArchimedeanCopula::new(Archimedean::Joe, 2.0, 2).unwrap();
        assert_eq!(a.to_json(), AnyCopula::from(a).to_json().unwrap());
        let n = tree();
        assert_eq!(n.to_json().unwrap(), AnyCopula::from(n).to_json().unwrap());
        let v = c_or_d_vine(VineKind::Canonical, 3);
        assert_eq!(v.to_json(), AnyCopula::from(v).to_json().unwrap());
        let r = r_vine(2);
        assert_eq!(r.to_json(), AnyCopula::from(r).to_json().unwrap());
    }

    /// A Gumbel tree `levels` nodes deep: each node holds one leaf and one
    /// child, the deepest two leaves.
    fn chain(levels: usize) -> NestedNode {
        let mut node = NestedNode::new(levels as f64, vec![levels - 1, levels], vec![]);
        for k in (1..levels).rev() {
            node = NestedNode::new(k as f64, vec![k - 1], vec![node]);
        }
        node
    }

    #[test]
    fn the_trait_gives_each_copulas_document() {
        // `Copula::document` (#1344) is `to_json` on the enum and on each
        // type behind a `&dyn Copula`; a tree too deep to save has none.
        for c in every() {
            let text = c.to_json().unwrap();
            assert_eq!(c.document().as_deref(), Some(text.as_str()));
            let inner: &dyn Copula = match &c {
                AnyCopula::Gaussian(x) => x,
                AnyCopula::StudentT(x) => x,
                AnyCopula::Archimedean(x) => x,
                AnyCopula::NestedArchimedean(x) => x,
                AnyCopula::Vine(x) => x,
                AnyCopula::RVine(x) => x,
            };
            assert_eq!(inner.document(), Some(text));
        }
        let levels = MAX_TREE_LEVELS + 1;
        let deep = NestedArchimedeanCopula::new(Archimedean::Gumbel, chain(levels)).unwrap();
        assert_eq!(deep.document(), None);
        assert_eq!(AnyCopula::from(deep).document(), None);
    }

    #[test]
    fn a_tree_is_saved_to_the_depth_the_reader_takes() {
        // The deepest tree the reader takes round trips.
        let c = NestedArchimedeanCopula::new(Archimedean::Gumbel, chain(MAX_TREE_LEVELS)).unwrap();
        let text = c.to_json().unwrap();
        let back = AnyCopula::from_json(&text).unwrap();
        assert_eq!(back, c.clone().into());
        assert_eq!(back.to_json().unwrap(), text);
        assert_eq!(draws(&back), draws(&c));
        // One level more: the constructor builds it, the reader refuses its
        // text, and so the writer refuses to write it.
        for levels in [MAX_TREE_LEVELS + 1, 200] {
            let deep = NestedArchimedeanCopula::new(Archimedean::Gumbel, chain(levels)).unwrap();
            let text = document(&deep.clone().into());
            assert!(AnyCopula::from_json(&text).is_err(), "{levels} levels");
            let e = deep.to_json().unwrap_err().to_string();
            assert!(e.contains(&format!("{levels} levels")), "{e}");
            assert!(AnyCopula::from(deep).to_json().is_err());
        }
        // The depth is the longest path, not the number of nodes: a wide
        // tree of many shallow nodes is saved.
        let wide = NestedArchimedeanCopula::new(
            Archimedean::Clayton,
            NestedNode::new(
                0.5,
                vec![],
                (0..100)
                    .map(|k| NestedNode::new(1.0 + k as f64, vec![2 * k, 2 * k + 1], vec![]))
                    .collect(),
            ),
        )
        .unwrap();
        let text = wide.to_json().unwrap();
        assert_eq!(AnyCopula::from_json(&text).unwrap(), wide.into());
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
    fn unused_keys_are_ignored_except_the_other_matrix() {
        // A key no family uses, at the top level and in a node; and keys of
        // other families.
        let plain = tree();
        let text = doc(
            r#""note": "kept by hand", "family": "nested_archimedean", "generator": "gumbel", "dim": 9, "nu": "x", "factor": null, "root": {"theta": 1.5, "label": "all", "leaves": [0], "children": [{"theta": 2.5, "leaves": [1], "extra": 5, "children": [{"theta": 4.0, "leaves": [2, 3], "children": [], "dim": 2}]}, {"theta": 3.0, "leaves": [4, 5], "children": []}]}"#,
        );
        let back = AnyCopula::from_json(&text).unwrap();
        assert_eq!(back, plain.clone().into());
        assert_eq!(back.to_json().unwrap(), plain.to_json().unwrap());
        let plain = ArchimedeanCopula::new(Archimedean::Clayton, 2.0, 2).unwrap();
        let text = doc(
            r#""family": "archimedean", "generator": "clayton", "theta": 2, "dim": 2, "factor": [1], "correlation": 3, "nu": "x", "root": {}"#,
        );
        let back = AnyCopula::from_json(&text).unwrap();
        assert_eq!(back, plain.clone().into());
        assert_eq!(back.to_json().unwrap(), plain.to_json());
        let plain = GaussianCopula::new(&corr(2), 2).unwrap();
        let factor = serde_json::to_string(plain.factor()).unwrap();
        let text = doc(&format!(
            r#""family": "gaussian", "dim": 2, "factor": {factor}, "nu": 4, "theta": 2, "generator": "joe", "source": [1, 2]"#
        ));
        let back = AnyCopula::from_json(&text).unwrap();
        assert_eq!(back, plain.clone().into());
        assert_eq!(back.to_json().unwrap(), plain.to_json());
        // The exception: for the elliptical families the other matrix key
        // counts as given whatever it holds.
        for (family, extra) in [("gaussian", ""), ("student_t", r#", "nu": 4"#)] {
            let one =
                |keys: &str| doc(&format!(r#""family": "{family}", "dim": 2{extra}, {keys}"#));
            let r = "[1.0, 0.5, 0.5, 1.0]";
            assert!(AnyCopula::from_json(&one(&format!(r#""factor": {factor}"#))).is_ok());
            assert!(AnyCopula::from_json(&one(&format!(r#""correlation": {r}"#))).is_ok());
            for both in [
                format!(r#""factor": {factor}, "correlation": null"#),
                format!(r#""factor": null, "correlation": {r}"#),
                format!(r#""factor": {factor}, "correlation": []"#),
            ] {
                let e = AnyCopula::from_json(&one(&both)).unwrap_err().to_string();
                assert!(e.contains("not both"), "{both}: {e}");
            }
        }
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
        bad(&doc(r#""family": "r_vine_copula", "dim": 2"#));
        // A vine family without its keys.
        bad(&doc(r#""family": "vine", "dim": 2"#));
        bad(&doc(r#""family": "r_vine", "dim": 2"#));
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
                AnyCopula::Vine(x) => (x.dim(), draws(x)),
                AnyCopula::RVine(x) => (x.dim(), draws(x)),
            };
            assert_eq!(c.dim(), dim);
            assert_eq!(draws(&c), direct);
            let half = vec![0.5; dim];
            let want = match &c {
                AnyCopula::Gaussian(x) => x.cdf(&half),
                AnyCopula::StudentT(x) => x.cdf(&half),
                AnyCopula::Archimedean(x) => x.cdf(&half),
                AnyCopula::NestedArchimedean(x) => x.cdf(&half),
                AnyCopula::Vine(x) => x.cdf(&half),
                AnyCopula::RVine(x) => x.cdf(&half),
            };
            assert_eq!(
                c.cdf(&half).ok().map(f64::to_bits),
                want.ok().map(f64::to_bits)
            );
        }
    }
}
