//! Building and repairing a correlation matrix (`docs/design/risk.md`).
//!
//! [`expand_correlation`] builds the matrix between the members of classes
//! from a matrix between the classes and one correlation within each
//! class, and reports whether the result is positive definite.
//! [`nearest_correlation`] repairs a matrix that is not.
//!
//! A correlation matrix set by judgement, entry by entry, or put together
//! from blocks is often not positive definite, and
//! [`GaussianCopula::new`](crate::GaussianCopula::new) and
//! [`StudentTCopula::new`](crate::StudentTCopula::new) refuse it.
//! [`nearest_correlation`] returns the nearest matrix that they accept, and
//! reports how far it moved. Nothing calls it for the caller: the
//! constructors keep refusing, so a repair is always a step the caller
//! takes and can inspect.
//!
//! # The eigenvalues of an expanded matrix
//!
//! Let class `c` have `n_c` members and the correlation `w_c` between two
//! of them, and let `r_cd` be the correlation between a member of class `c`
//! and one of class `d`. The member matrix `M` has the block
//! `(1 − w_c) I + w_c J` on class `c` and the constant block `r_cd J`
//! between classes `c` and `d`, where `J` is a matrix of ones.
//!
//! - A vector that is zero outside class `c` and sums to zero (a contrast
//!   of the class) is sent to zero by every `J`, so `M v = (1 − w_c) v`:
//!   the eigenvalue `1 − w_c`, with multiplicity `n_c − 1`.
//! - The other eigenvectors are orthogonal to every contrast, so they are
//!   constant on each class. With `u_c` the vector that is `1 / √n_c` on
//!   class `c` and zero elsewhere,
//!   `M u_c = (1 + (n_c − 1) w_c) u_c + Σ_d √(n_c n_d) r_cd u_d`, so on
//!   the span of the `u_c` the matrix `M` acts as the reduced matrix `B`
//!   over the classes that have members, with
//!   `B_cc = 1 + (n_c − 1) w_c` and `B_cd = √(n_c n_d) r_cd`.
//!
//! So the eigenvalues of `M` are `1 − w_c`, `n_c − 1` times for each
//! class, and those of `B`. `M` is positive definite exactly when
//! `w_c < 1` for every class with two or more members and `B` is positive
//! definite, which needs `w_c > −1 / (n_c − 1)` on its diagonal.

use prospicio_core::{Error, Result};
use prospicio_math::linalg::{cholesky, symmetric_eigen, symmetric_eigenvalues};

/// The eigenvalue floor of [`nearest_correlation`].
const MIN_EIGENVALUE: f64 = 1e-8;
/// The tolerance of [`nearest_correlation`].
const TOLERANCE: f64 = 1e-10;
/// The most sweeps of [`nearest_correlation`].
const MAX_ITERATIONS: usize = 1000;

/// The result of [`nearest_correlation`]: the repaired matrix and how far
/// it is from the matrix given.
///
/// ```
/// use prospicio_prob::correlation::nearest_correlation;
///
/// // Each pair is plausible alone; the three together are impossible.
/// let a = [1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];
/// let near = nearest_correlation(&a, 3).unwrap();
/// assert!(near.changed() && near.converged());
/// assert!(near.min_eigenvalue_before() < 0.0);
/// assert!(near.min_eigenvalue_after() > 0.0);
/// assert!(near.max_change() <= near.distance());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct NearestCorrelation {
    matrix: Vec<f64>,
    dim: usize,
    distance: f64,
    max_change: f64,
    min_eigenvalue_before: f64,
    min_eigenvalue_after: f64,
    iterations: usize,
    converged: bool,
    changed: bool,
}

impl NearestCorrelation {
    /// The repaired matrix, row-major: symmetric, with a diagonal of
    /// exactly 1 and entries in `[-1, 1]`.
    pub fn matrix(&self) -> &[f64] {
        &self.matrix
    }

    /// The number of rows.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The Frobenius norm of the change, `sqrt(Σ (result − given)²)` over
    /// every entry of the matrix as it was given.
    pub fn distance(&self) -> f64 {
        self.distance
    }

    /// The largest absolute change of an entry from the matrix as it was
    /// given.
    pub fn max_change(&self) -> f64 {
        self.max_change
    }

    /// The smallest eigenvalue of the matrix given, after it was made
    /// symmetric as `(A + Aᵀ) / 2`.
    pub fn min_eigenvalue_before(&self) -> f64 {
        self.min_eigenvalue_before
    }

    /// The smallest eigenvalue of the result, computed from the matrix
    /// returned.
    pub fn min_eigenvalue_after(&self) -> f64 {
        self.min_eigenvalue_after
    }

    /// The sweeps of the two projections that were run; zero when the
    /// matrix given was returned as it was.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the iteration stopped on its tolerance. When it did not, the
    /// result is the last iterate, still symmetric with a unit diagonal and
    /// its eigenvalues at or above the floor.
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// Whether the result differs from the matrix given; `false` when it
    /// was returned as it was, bit for bit.
    pub fn changed(&self) -> bool {
        self.changed
    }
}

/// The nearest correlation matrix to the `dim × dim` matrix `matrix`
/// (row-major) that a copula accepts: [`nearest_correlation_with`] with an
/// eigenvalue floor of `1e-8`, a tolerance of `1e-10` and at most 1000
/// sweeps.
///
/// ```
/// use prospicio_prob::GaussianCopula;
/// use prospicio_prob::correlation::nearest_correlation;
///
/// let a = [1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];
/// assert!(GaussianCopula::new(&a, 3).is_err());
/// let near = nearest_correlation(&a, 3).unwrap();
/// assert!(GaussianCopula::new(near.matrix(), 3).is_ok());
///
/// // A matrix that is valid already comes back as it was.
/// let same = nearest_correlation(near.matrix(), 3).unwrap();
/// assert!(!same.changed() && same.matrix() == near.matrix());
/// ```
pub fn nearest_correlation(matrix: &[f64], dim: usize) -> Result<NearestCorrelation> {
    nearest_correlation_with(matrix, dim, MIN_EIGENVALUE, TOLERANCE, MAX_ITERATIONS)
}

/// The nearest correlation matrix to the `dim × dim` matrix `matrix`
/// (row-major) in the Frobenius norm: the nearest symmetric matrix with a
/// unit diagonal whose eigenvalues are all at least `min_eigenvalue`.
///
/// Higham's alternating projections with Dykstra's correction (Higham
/// 2002, "Computing the nearest correlation matrix: a problem from
/// finance", IMA Journal of Numerical Analysis 22, algorithm 3.3), without
/// weights. One projection sets the diagonal to 1; the other raises every
/// eigenvalue below `min_eigenvalue` to it. With `min_eigenvalue = 0` that
/// is Higham's projection onto the positive semi-definite matrices. Its
/// result is singular whenever the matrix given, made symmetric and with
/// its diagonal set to 1, is not positive semi-definite, so a Cholesky
/// factorisation refuses it or accepts it only by rounding. A small
/// positive floor keeps the set convex, so the iteration still converges to
/// the nearest matrix of the set, and its result is positive definite.
///
/// A sweep is one pass of both projections. The iteration stops when two
/// Frobenius norms are each at most `tolerance` times the norm of the
/// unit-diagonal iterate: its change over the sweep, and its distance from
/// the clipped iterate of the same sweep. Both are in Higham's test, and
/// the second is needed: where the iteration is slow, as with entries far
/// outside `[-1, 1]`, the change over a sweep is small long before the two
/// iterates meet. The iteration also stops after `max_iterations` sweeps,
/// which is reported in [`converged`](NearestCorrelation::converged) and is
/// not an error.
///
/// The matrix need not be symmetric or have a unit diagonal. The iteration
/// starts from `(A + Aᵀ) / 2` with its diagonal set to 1, which has the
/// same nearest matrix (the diagonal given adds the same constant to the
/// squared distance of every matrix with a unit diagonal), and the distance
/// and the largest change reported are from the matrix as it was given.
///
/// The result is the last clipped iterate scaled to a unit diagonal
/// (`x_ij / sqrt(x_ii x_jj)`). Its diagonal is within the tolerance times
/// the norm of 1 when the iteration stops on its tolerance, and the scaling
/// leaves the smallest eigenvalue below the floor by at most that share of
/// the floor, where overwriting the diagonal would leave it below by that
/// share of 1. The rest is closed by mixing in the identity:
/// `(1 − t) C + t I` has a unit diagonal and the eigenvalues
/// `(1 − t) λ + t`, and `t` is the smallest that takes them to the floor.
/// So the eigenvalues of the result are at or above the floor to the
/// rounding of the eigenvalue routine, also when the sweep limit was
/// reached.
///
/// The iteration runs in double precision on the entries as they are given,
/// so the entries of the result are right to about the tolerance, or to
/// about `1e-15` times the largest absolute entry of the matrix given where
/// that is more: to about `1e-6` for entries of `1e9`. The result is at the
/// floor all the same.
///
/// A matrix that passes already (symmetric, a diagonal of exactly 1,
/// entries in `[-1, 1]`, the smallest eigenvalue at or above
/// `min_eigenvalue` to the rounding of the eigenvalue routine) is returned
/// bit for bit with no sweep run, and so is a result of this function given
/// back with the floor it was made with. That test is against the floor,
/// not against the copulas' own: a positive definite matrix whose smallest
/// eigenvalue is `1e-9` is moved under the default floor.
///
/// # Errors
///
/// [`Error::InvalidParameter`] when `dim` is zero, `matrix` does not hold
/// `dim × dim` numbers, an entry is not finite or the squares of the
/// entries overflow, `min_eigenvalue` is not in `[0, 1)` (only the identity
/// has every eigenvalue at 1 or above), `tolerance` is not in `(0, 1)` (it
/// is relative, so at 1 or more it asks for no digit of the result), or
/// `max_iterations` is zero.
///
/// ```
/// use prospicio_prob::correlation::nearest_correlation_with;
///
/// // Higham's example, with his projection (a floor of zero).
/// let a = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0];
/// let near = nearest_correlation_with(&a, 3, 0.0, 1e-10, 1000).unwrap();
/// let x = near.matrix();
/// assert!((x[1] - 0.7607).abs() < 1e-4 && (x[2] - 0.1573).abs() < 1e-4);
/// ```
pub fn nearest_correlation_with(
    matrix: &[f64],
    dim: usize,
    min_eigenvalue: f64,
    tolerance: f64,
    max_iterations: usize,
) -> Result<NearestCorrelation> {
    let n = dim;
    if n == 0 || n.checked_mul(n) != Some(matrix.len()) {
        return Err(invalid(
            "matrix",
            matrix.len() as f64,
            "must be a non-empty dim × dim matrix",
        ));
    }
    if let Some(&bad) = matrix.iter().find(|x| !x.is_finite()) {
        return Err(invalid("matrix", bad, "entries must be finite"));
    }
    let squares: f64 = matrix.iter().map(|x| x * x).sum();
    if !squares.is_finite() {
        return Err(invalid(
            "matrix",
            squares,
            "entries are too large: the sum of their squares must be finite",
        ));
    }
    if !(0.0..1.0).contains(&min_eigenvalue) {
        return Err(invalid(
            "min_eigenvalue",
            min_eigenvalue,
            "must be in [0, 1)",
        ));
    }
    // Both stopping tests are relative to the norm of the iterate, so a
    // tolerance of 1 or more asks for no digit of it.
    if !(tolerance > 0.0 && tolerance < 1.0) {
        return Err(invalid("tolerance", tolerance, "must be in (0, 1)"));
    }
    if max_iterations == 0 {
        return Err(invalid("max_iterations", 0.0, "must be at least 1"));
    }

    // The symmetric part.
    let mut y = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s = 0.5 * matrix[i * n + j] + 0.5 * matrix[j * n + i];
            y[i * n + j] = s;
            y[j * n + i] = s;
        }
    }
    let min_eigenvalue_before = symmetric_eigenvalues(&y, n)[0];
    // The eigenvalues are accurate to a few ulps of the largest, which is
    // at most `n` for a matrix that passes the other tests, so a comparison
    // with the floor is made to that accuracy: a result of this function
    // passes when it is given back, and so does a valid singular matrix
    // under a floor of zero.
    let slack = 64.0 * f64::EPSILON * n as f64;
    if passes_without_eigenvalues(matrix, n) && min_eigenvalue_before >= min_eigenvalue - slack {
        return Ok(NearestCorrelation {
            matrix: matrix.to_vec(),
            dim,
            distance: 0.0,
            max_change: 0.0,
            min_eigenvalue_before,
            min_eigenvalue_after: min_eigenvalue_before,
            iterations: 0,
            converged: true,
            changed: false,
        });
    }
    // The iteration starts from `U`, the symmetric part with a unit
    // diagonal. The diagonal given cannot change the answer: for any `X`
    // with a unit diagonal, `X − A = (X − U) + (U − A)` with the first term
    // zero on the diagonal and the second zero off it, so the squared
    // distances of `X` from `A` and from `U` differ by a constant. Started
    // from a diagonal of `−d`, the iteration takes about `d` sweeps.
    for i in 0..n {
        y[i * n + i] = 1.0;
    }

    // Dykstra's correction `ds` is what the eigenvalue projection added on
    // the sweep before; it is taken off before the next one, which is what
    // makes the limit the nearest point and not just a point of both sets.
    let mut ds = vec![0.0; n * n];
    let mut r = vec![0.0; n * n];
    let mut x = vec![0.0; n * n];
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iterations && !converged {
        iterations += 1;
        for ((r, y), ds) in r.iter_mut().zip(&y).zip(&ds) {
            *r = y - ds;
        }
        // The projection onto the matrices with eigenvalues at or above
        // the floor: `x = r + ds`, with `ds = Σ (floor − λ) v vᵀ` over the
        // eigenvalues below the floor, so an `r` inside the set is kept
        // exactly.
        let (values, vectors) = symmetric_eigen(&r, n);
        ds.fill(0.0);
        for (k, &lambda) in values.iter().enumerate() {
            if lambda >= min_eigenvalue {
                break;
            }
            let lift = min_eigenvalue - lambda;
            for i in 0..n {
                let scaled = lift * vectors[i * n + k];
                for j in 0..=i {
                    ds[i * n + j] += scaled * vectors[j * n + k];
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                ds[j * n + i] = ds[i * n + j];
            }
        }
        for ((x, r), ds) in x.iter_mut().zip(&r).zip(&ds) {
            *x = r + ds;
        }
        // The projection onto the unit diagonal, its change over the sweep
        // and its distance from the clipped iterate, which is all on the
        // diagonal. The change alone does not tell: where the iteration is
        // slow it is small long before the two iterates meet. With both
        // small, the correction has stopped moving too (it moves by their
        // sum).
        let (mut change, mut gap, mut norm) = (0.0, 0.0, 0.0);
        for i in 0..n {
            for j in 0..n {
                let clipped = x[i * n + j];
                let new = if i == j { 1.0 } else { clipped };
                let old = std::mem::replace(&mut y[i * n + j], new);
                change += (new - old) * (new - old);
                gap += (new - clipped) * (new - clipped);
                norm += new * new;
            }
        }
        let limit = tolerance * norm.sqrt();
        converged = limit.is_finite() && change.sqrt() <= limit && gap.sqrt() <= limit;
    }

    // The clipped iterate has its eigenvalues at or above the floor and a
    // diagonal near 1; scaling it to a unit diagonal is a congruence, which
    // keeps it positive definite, with a smallest eigenvalue of at least
    // the floor over the largest diagonal entry. A diagonal entry of zero
    // is possible only under a floor of zero, with a zero row, and is left
    // to the 1 below.
    let scale: Vec<f64> = (0..n)
        .map(|i| {
            let d = x[i * n + i];
            if d > 0.0 { 1.0 / d.sqrt() } else { 1.0 }
        })
        .collect();
    let mut result = vec![0.0; n * n];
    for i in 0..n {
        result[i * n + i] = 1.0;
        for j in 0..i {
            let v = (x[i * n + j] * scale[i] * scale[j]).clamp(-1.0, 1.0);
            result[i * n + j] = v;
            result[j * n + i] = v;
        }
    }
    // The scaled matrix `C` is below the floor by about the floor times
    // the tolerance, by more when the sweep limit was reached, and by the
    // whole floor when the entries given are so large that the iteration
    // rounds it away. `(1 − t) C + t I` keeps the unit diagonal and has the
    // eigenvalues `(1 − t) λ + t`, so the `t` below takes the smallest to
    // the floor; it moves an entry by `t` times its size.
    let mut min_eigenvalue_after = symmetric_eigenvalues(&result, n)[0];
    if min_eigenvalue_after < min_eigenvalue {
        let t = (min_eigenvalue - min_eigenvalue_after) / (1.0 - min_eigenvalue_after);
        for i in 0..n {
            for j in 0..i {
                let v = (1.0 - t) * result[i * n + j];
                result[i * n + j] = v;
                result[j * n + i] = v;
            }
        }
        min_eigenvalue_after = symmetric_eigenvalues(&result, n)[0];
    }
    let (mut squares, mut max_change, mut changed) = (0.0, 0.0_f64, false);
    for (new, old) in result.iter().zip(matrix) {
        let d = new - old;
        squares += d * d;
        max_change = max_change.max(d.abs());
        changed |= new.to_bits() != old.to_bits();
    }
    Ok(NearestCorrelation {
        min_eigenvalue_after,
        matrix: result,
        dim,
        distance: squares.sqrt(),
        max_change,
        min_eigenvalue_before,
        iterations,
        converged,
        changed,
    })
}

/// Whether `a` is symmetric with a diagonal of exactly 1 and entries in
/// `[-1, 1]`: the tests of the copula constructors short of the
/// factorisation.
fn passes_without_eigenvalues(a: &[f64], n: usize) -> bool {
    (0..n).all(|i| {
        a[i * n + i] == 1.0
            && (0..i).all(|j| {
                let v = a[i * n + j];
                v == a[j * n + i] && (-1.0..=1.0).contains(&v)
            })
    })
}

fn invalid(name: &'static str, value: f64, reason: &'static str) -> Error {
    Error::InvalidParameter {
        name,
        value,
        reason,
    }
}

/// The result of [`expand_correlation`]: the matrix between the members,
/// and whether it is positive definite.
///
/// ```
/// use prospicio_prob::correlation::expand_correlation;
///
/// // Two members of class 0 and two of class 1: 0.1 within a class cannot
/// // go with 0.9 between the classes.
/// let classes = [1.0, 0.9, 0.9, 1.0];
/// let expanded = expand_correlation(&classes, 2, &[0, 0, 1, 1], &[0.1, 0.1]).unwrap();
/// assert_eq!(expanded.dim(), 4);
/// assert_eq!(expanded.matrix()[..4], [1.0, 0.1, 0.9, 0.9]);
/// assert!(!expanded.is_positive_definite());
/// assert!(expanded.defect().unwrap().contains("reduced matrix"));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ExpandedCorrelation {
    matrix: Vec<f64>,
    dim: usize,
    defect: Option<String>,
}

impl ExpandedCorrelation {
    /// The matrix between the members, row-major, in the order of
    /// `class_of`: exactly symmetric, with a diagonal of exactly 1 and
    /// entries in `[-1, 1]`.
    pub fn matrix(&self) -> &[f64] {
        &self.matrix
    }

    /// The number of members, which is the number of rows.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Whether the matrix is positive definite, decided from the classes
    /// and not from a factorisation of the matrix: every class with two or
    /// more members has a within-class correlation below 1, and the reduced
    /// matrix over the classes has a Cholesky factor (the module doc
    /// derives the rule). Within rounding of the boundary a factorisation
    /// of the matrix itself can decide the other way.
    pub fn is_positive_definite(&self) -> bool {
        self.defect.is_none()
    }

    /// Why the matrix is not positive definite, in words; `None` when it
    /// is. One of three reasons, the first that applies, each for the first
    /// class it applies to:
    ///
    /// 1. a class with two or more members has a within-class correlation
    ///    of 1, so two of its members are one variable;
    /// 2. a within-class correlation is too low for the size of its class:
    ///    at or below `−1 / (n − 1)` for a class of `n` members;
    /// 3. the correlations between classes are too strong for those within
    ///    them, or for one another: the reduced matrix over the classes is
    ///    not positive definite.
    pub fn defect(&self) -> Option<&str> {
        self.defect.as_deref()
    }
}

/// The correlation matrix between the members of classes, from the
/// `n_classes × n_classes` matrix `classes` between the classes
/// (row-major), the class index of each member in `class_of` and the
/// correlation between two members of one class in `within`, one value per
/// class.
///
/// Entry `(i, j)` of the result is 1 on the diagonal, `within[c]` for two
/// different members of the same class `c`, and `classes[c][d]` for
/// members of the different classes `c` and `d`. A class may have no
/// member, and then its row of `classes` and its value of `within` are
/// tested as the others and not used; the value of `within` for a class
/// with one member is not used either.
///
/// Whether the result is positive definite is reported by
/// [`is_positive_definite`](ExpandedCorrelation::is_positive_definite) and
/// [`defect`](ExpandedCorrelation::defect) and is not an error, so a matrix
/// that is not can be passed to [`nearest_correlation`] on purpose. The
/// eigenvalues of the result are `1 − within[c]`, `n_c − 1` times for each
/// class of `n_c` members, and those of the reduced matrix `B` over the
/// classes that have members, with `B[c][c] = 1 + (n_c − 1) within[c]` and
/// `B[c][d] = sqrt(n_c n_d) classes[c][d]` (the module doc has the
/// derivation). So it is positive definite exactly when `within[c] < 1`
/// for every class with two or more members and `B` is positive definite.
///
/// # Errors
///
/// [`Error::InvalidParameter`] when `n_classes` is zero or `classes` does
/// not hold `n_classes × n_classes` numbers, an entry of it is not finite
/// or not in `[-1, 1]`, its diagonal is not exactly 1 or it is not exactly
/// symmetric; when `within` does not hold one value per class, or one of
/// them is not finite or not in `[-1, 1]`; when `class_of` is empty or
/// holds an index at or above `n_classes`.
///
/// ```
/// use prospicio_prob::GaussianCopula;
/// use prospicio_prob::correlation::expand_correlation;
///
/// // Two classes with a correlation of 0.3. The first has two members,
/// // correlated at 0.5; the second has one.
/// let classes = [1.0, 0.3, 0.3, 1.0];
/// let expanded = expand_correlation(&classes, 2, &[0, 0, 1], &[0.5, 0.5]).unwrap();
/// assert_eq!(
///     expanded.matrix(),
///     [1.0, 0.5, 0.3, 0.5, 1.0, 0.3, 0.3, 0.3, 1.0]
/// );
/// assert!(expanded.is_positive_definite() && expanded.defect().is_none());
/// assert!(GaussianCopula::new(expanded.matrix(), expanded.dim()).is_ok());
/// ```
pub fn expand_correlation(
    classes: &[f64],
    n_classes: usize,
    class_of: &[usize],
    within: &[f64],
) -> Result<ExpandedCorrelation> {
    let k = n_classes;
    if k == 0 || k.checked_mul(k) != Some(classes.len()) {
        return Err(invalid(
            "classes",
            classes.len() as f64,
            "must be a non-empty n_classes × n_classes matrix",
        ));
    }
    // Before the test of symmetry, which a NaN fails too.
    if let Some(&bad) = classes.iter().find(|x| !x.is_finite()) {
        return Err(invalid("classes", bad, "entries must be finite"));
    }
    for c in 0..k {
        if classes[c * k + c] != 1.0 {
            return Err(invalid("classes", classes[c * k + c], "diagonal must be 1"));
        }
        for d in 0..c {
            let (a, b) = (classes[c * k + d], classes[d * k + c]);
            if a != b {
                return Err(invalid("classes", a, "must be symmetric"));
            }
            if !(-1.0..=1.0).contains(&a) {
                return Err(invalid("classes", a, "entries must be in [-1, 1]"));
            }
        }
    }
    if within.len() != k {
        return Err(invalid(
            "within",
            within.len() as f64,
            "must hold one value per class",
        ));
    }
    // A NaN is in no range.
    if let Some(&bad) = within.iter().find(|w| !(-1.0..=1.0).contains(*w)) {
        return Err(invalid(
            "within",
            bad,
            "values must be finite and in [-1, 1]",
        ));
    }
    let n = class_of.len();
    if n == 0 {
        return Err(invalid("class_of", 0.0, "must hold at least one member"));
    }
    if let Some(&bad) = class_of.iter().find(|c| **c >= k) {
        return Err(invalid(
            "class_of",
            bad as f64,
            "class indices must be below n_classes",
        ));
    }
    let Some(entries) = n.checked_mul(n) else {
        return Err(invalid("class_of", n as f64, "holds too many members"));
    };

    // `classes` is exactly symmetric, so the result is too.
    let mut matrix = vec![0.0; entries];
    for (i, &c) in class_of.iter().enumerate() {
        for (j, &d) in class_of.iter().enumerate() {
            matrix[i * n + j] = if i == j {
                1.0
            } else if c == d {
                within[c]
            } else {
                classes[c * k + d]
            };
        }
    }
    let mut sizes = vec![0_usize; k];
    for &c in class_of {
        sizes[c] += 1;
    }
    Ok(ExpandedCorrelation {
        defect: defect(classes, k, &sizes, within),
        matrix,
        dim: n,
    })
}

/// Why the matrix expanded from `classes` and `within`, with `sizes[c]`
/// members in class `c`, is not positive definite; `None` when it is. Its
/// eigenvalues are `1 − within[c]` on the contrasts of each class and
/// those of the reduced matrix on the class means (the module doc).
fn defect(classes: &[f64], k: usize, sizes: &[usize], within: &[f64]) -> Option<String> {
    // The eigenvalue `1 − within[c]`, which a class has only with two
    // members or more. `within` is at most 1, so the test is of equality.
    if let Some(c) = (0..k).find(|&c| sizes[c] >= 2 && within[c] >= 1.0) {
        return Some(format!(
            "the within-class correlation of a class of {} members is 1, \
             so two of its members are one variable",
            sizes[c]
        ));
    }
    // The diagonal of the reduced matrix, `1 + (n_c − 1) within[c]`: the
    // variance of the sum of the class's members over `n_c`. At zero the
    // matrix is singular, which is not positive definite either.
    let diagonal = |c: usize| 1.0 + (sizes[c] - 1) as f64 * within[c];
    if let Some(c) = (0..k).find(|&c| sizes[c] >= 2 && diagonal(c) <= 0.0) {
        return Some(format!(
            "the within-class correlation {} is too low for a class of {} \
             members: it must be above -1 / {}",
            within[c],
            sizes[c],
            sizes[c] - 1
        ));
    }
    // The reduced matrix over the classes that have members, and the same
    // factorisation as the copulas run on the member matrix.
    let occupied: Vec<usize> = (0..k).filter(|&c| sizes[c] > 0).collect();
    let m = occupied.len();
    let mut reduced = vec![0.0; m * m];
    for (a, &c) in occupied.iter().enumerate() {
        reduced[a * m + a] = diagonal(c);
        for (b, &d) in occupied.iter().enumerate().take(a) {
            let v = ((sizes[c] * sizes[d]) as f64).sqrt() * classes[c * k + d];
            reduced[a * m + b] = v;
            reduced[b * m + a] = v;
        }
    }
    if cholesky(&reduced, m).is_none() {
        return Some(
            "the correlations between classes are too strong for those within the classes, \
             or for one another: the reduced matrix over the classes is not positive definite"
                .to_string(),
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use prospicio_core::StreamRng;

    use super::*;
    use crate::GaussianCopula;

    /// Pairwise correlations of 0.9, 0.9 and -0.9: the first two variables
    /// move together, the third moves with the first and against the
    /// second, which no joint distribution allows.
    const INDEFINITE: [f64; 9] = [1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];

    fn frobenius(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    fn is_symmetric_with_unit_diagonal(a: &[f64], n: usize) -> bool {
        passes_without_eigenvalues(a, n)
    }

    /// Higham's example (2002): the tridiagonal matrix of ones has the
    /// nearest correlation matrix with 0.7607 beside the diagonal and
    /// 0.1573 in the corners, to four decimals.
    #[test]
    fn highams_example_is_reproduced() {
        let a = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let near = nearest_correlation_with(&a, 3, 0.0, 1e-10, 1000).unwrap();
        let x = near.matrix();
        assert!(near.converged() && near.changed());
        assert!(is_symmetric_with_unit_diagonal(x, 3));
        for adjacent in [x[1], x[5]] {
            assert!((adjacent - 0.7607).abs() < 1e-4, "{adjacent}");
        }
        assert!((x[2] - 0.1573).abs() < 1e-4, "{}", x[2]);
        // The matrix given has the eigenvalues 1 - sqrt(2), 1 and
        // 1 + sqrt(2); the projection leaves the result singular.
        assert!((near.min_eigenvalue_before() - (1.0 - 2.0_f64.sqrt())).abs() < 1e-14);
        assert!(near.min_eigenvalue_after().abs() < 1e-9);
    }

    #[test]
    fn a_valid_matrix_comes_back_bit_for_bit() {
        let a = [1.0, 0.45, 0.2, 0.45, 1.0, 0.35, 0.2, 0.35, 1.0];
        let near = nearest_correlation(&a, 3).unwrap();
        assert_eq!(near.matrix(), a);
        assert_eq!(near.dim(), 3);
        assert!(!near.changed() && near.converged());
        assert_eq!(near.iterations(), 0);
        assert_eq!(near.distance(), 0.0);
        assert_eq!(near.max_change(), 0.0);
        assert_eq!(near.min_eigenvalue_before(), near.min_eigenvalue_after());
        assert!(near.min_eigenvalue_before() > 0.0);
        // A single variable, and perfect correlation under a floor of zero
        // (singular, but a correlation matrix).
        assert!(!nearest_correlation(&[1.0], 1).unwrap().changed());
        let ones = [1.0; 4];
        let near = nearest_correlation_with(&ones, 2, 0.0, 1e-10, 1000).unwrap();
        assert!(!near.changed() && near.matrix() == ones);
        // Under the default floor it is moved, by about the floor.
        let near = nearest_correlation(&ones, 2).unwrap();
        assert!(near.changed() && near.max_change() < 1e-7);
        assert!(GaussianCopula::new(near.matrix(), 2).is_ok());
    }

    #[test]
    fn the_default_result_is_a_matrix_the_gaussian_copula_accepts() {
        assert!(GaussianCopula::new(&INDEFINITE, 3).is_err());
        let near = nearest_correlation(&INDEFINITE, 3).unwrap();
        let x = near.matrix();
        assert!(near.converged() && near.changed());
        assert!(near.iterations() > 0);
        assert!(is_symmetric_with_unit_diagonal(x, 3));
        assert!(GaussianCopula::new(x, 3).is_ok());
        // The matrix given has the eigenvalues -0.8, 1.9 and 1.9: it is
        // `1.9 I - 2.7 v vᵀ` for the unit vector `v = (1, -1, -1) / √3`.
        assert!((near.min_eigenvalue_before() + 0.8).abs() < 1e-14);
        let floor = 1e-8;
        assert!(near.min_eigenvalue_after() >= floor - 1e-13);
        assert!(near.min_eigenvalue_after() < 2.0 * floor);
        // The result keeps its form under the changes of order and sign
        // that keep the matrix given, so it is `(1 + c) I - 3 c v vᵀ` with
        // the eigenvalues `1 - 2 c` and `1 + c`: the nearest `c` to 0.9 with
        // `1 - 2 c` at the floor is `(1 - floor) / 2`.
        let c = (1.0 - floor) / 2.0;
        for (got, given) in x.iter().zip(&INDEFINITE) {
            let want = if *given == 1.0 {
                1.0
            } else {
                c * given.signum()
            };
            assert!((got - want).abs() < 1e-10, "{got} for {want}");
        }
        assert!((near.distance() - 6.0_f64.sqrt() * (0.9 - c)).abs() < 1e-10);
        assert!(symmetric_eigenvalues(x, 3)[0] == near.min_eigenvalue_after());
        assert!((near.distance() - frobenius(x, &INDEFINITE)).abs() < 1e-15);
        let largest = x
            .iter()
            .zip(&INDEFINITE)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert_eq!(near.max_change(), largest);
        // Given back, the result passes and is not moved again.
        let again = nearest_correlation(x, 3).unwrap();
        assert!(!again.changed() && again.iterations() == 0);
        assert_eq!(again.matrix(), x);
    }

    /// The result under a floor of zero is the projection of the matrix
    /// given onto a convex set (the positive semi-definite matrices with a
    /// unit diagonal), so no other matrix of the set is nearer. Tried on
    /// mixtures of the result with the identity and with correlation
    /// matrices of random unit vectors, which are all in the set.
    #[test]
    fn no_correlation_matrix_nearby_is_nearer() {
        let n = 3;
        let near = nearest_correlation_with(&INDEFINITE, n, 0.0, 1e-12, 10_000).unwrap();
        assert!(near.converged());
        let x = near.matrix();
        let best = frobenius(x, &INDEFINITE);
        let mut rng = StreamRng::new(20_261_209, 0);
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k % (n + 1) == 0 { 1.0 } else { 0.0 })
            .collect();
        let mut others = vec![identity];
        for _ in 0..200 {
            // The Gram matrix of `n` random unit vectors.
            let mut rows = vec![0.0; n * n];
            for row in rows.chunks_mut(n) {
                for v in row.iter_mut() {
                    *v = 2.0 * rng.next_open01() - 1.0;
                }
                let length = row.iter().map(|v| v * v).sum::<f64>().sqrt();
                row.iter_mut().for_each(|v| *v /= length);
            }
            let mut gram = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    gram[i * n + j] = (0..n).map(|k| rows[i * n + k] * rows[j * n + k]).sum();
                }
            }
            others.push(gram);
        }
        for other in &others {
            for weight in [1.0, 0.5, 0.1, 1e-2, 1e-4, 1e-6] {
                let mixed: Vec<f64> = x
                    .iter()
                    .zip(other)
                    .map(|(a, b)| (1.0 - weight) * a + weight * b)
                    .collect();
                let d = frobenius(&mixed, &INDEFINITE);
                assert!(d >= best - 1e-8, "{d} < {best} at weight {weight}");
            }
        }
    }

    #[test]
    fn an_asymmetric_matrix_is_made_symmetric_first() {
        // The symmetric part is a valid matrix, so it is the answer, after
        // one sweep that changes nothing.
        let a = [1.0, 0.5, 0.2, 0.3, 1.0, 0.1, 0.4, 0.3, 1.0];
        let symmetric = [1.0, 0.4, 0.3, 0.4, 1.0, 0.2, 0.3, 0.2, 1.0];
        let near = nearest_correlation(&a, 3).unwrap();
        assert!(near.changed() && near.converged());
        assert_eq!(near.iterations(), 1);
        for (got, want) in near.matrix().iter().zip(&symmetric) {
            assert!((got - want).abs() < 1e-15);
        }
        // The change is measured from the matrix given, not from its
        // symmetric part: six entries move by 0.1.
        assert!((near.distance() - 0.06_f64.sqrt()).abs() < 1e-14);
        assert!((near.max_change() - 0.1).abs() < 1e-15);
        // An asymmetric, indefinite matrix gives the result of its
        // symmetric part.
        let mut skewed = INDEFINITE;
        skewed[1] += 0.05;
        skewed[3] -= 0.05;
        let from_skewed = nearest_correlation(&skewed, 3).unwrap();
        let from_symmetric = nearest_correlation(&INDEFINITE, 3).unwrap();
        for (a, b) in from_skewed.matrix().iter().zip(from_symmetric.matrix()) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(from_skewed.distance() > from_symmetric.distance());
    }

    #[test]
    fn a_diagonal_that_is_not_one_is_set_to_one() {
        // A covariance matrix that is positive definite: the nearest
        // correlation matrix keeps the off-diagonal entries, which already
        // go with a unit diagonal.
        let a = [1.3, 0.4, 0.4, 0.8];
        let near = nearest_correlation(&a, 2).unwrap();
        assert!(near.changed() && near.converged());
        assert_eq!(near.matrix()[0], 1.0);
        assert_eq!(near.matrix()[3], 1.0);
        assert!((near.matrix()[1] - 0.4).abs() < 1e-9);
        assert!((near.max_change() - 0.3).abs() < 1e-9);
        assert!((near.distance() - (0.09_f64 + 0.04).sqrt()).abs() < 1e-9);
        assert!((near.min_eigenvalue_after() - 0.6).abs() < 1e-9);
        // The same with a negative diagonal, of any size. The diagonal
        // given cannot change the answer, so the iteration starts from a
        // unit diagonal: started from the one given, it took about as many
        // sweeps as the diagonal is below zero and returned the identity,
        // not converged, from -1500.
        for d in [-2.0, -10.0, -1500.0, -1e4, 1e6] {
            let near = nearest_correlation(&[d, 0.5, 0.5, d], 2).unwrap();
            assert!(near.converged(), "{d}");
            assert_eq!(near.iterations(), 1, "{d}");
            assert_eq!(near.matrix(), [1.0, 0.5, 0.5, 1.0], "{d}");
            assert_eq!(near.max_change(), (d - 1.0).abs());
            assert!((near.min_eigenvalue_before() - (d - 0.5)).abs() <= 1e-14 * d.abs());
            assert!((near.min_eigenvalue_after() - 0.5).abs() < 1e-14);
        }
        // A valid matrix but for one entry of its diagonal.
        let a = [-3000.0, 0.4, 0.3, 0.4, 1.0, 0.2, 0.3, 0.2, 1.0];
        let near = nearest_correlation(&a, 3).unwrap();
        assert!(near.converged() && near.iterations() == 1);
        assert_eq!(near.matrix(), [1.0, 0.4, 0.3, 0.4, 1.0, 0.2, 0.3, 0.2, 1.0]);
        // An indefinite matrix gives the same result under any diagonal,
        // bit for bit and in as many sweeps.
        let unit = nearest_correlation(&INDEFINITE, 3).unwrap();
        let mut other = INDEFINITE;
        (other[0], other[4], other[8]) = (-7.0, 0.0, 3.5);
        let near = nearest_correlation(&other, 3).unwrap();
        assert_eq!(near.matrix(), unit.matrix());
        assert_eq!(near.iterations(), unit.iterations());
        assert!(near.distance() > unit.distance());
        // Minus the identity, and the zero matrix under a floor of zero:
        // the nearest correlation matrix is the identity.
        let minus = [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0];
        let near = nearest_correlation(&minus, 3).unwrap();
        assert!(near.converged());
        assert_eq!(near.iterations(), 1);
        assert_eq!(near.matrix(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(near.min_eigenvalue_before(), -1.0);
        assert_eq!(near.max_change(), 2.0);
        for start in [[0.0; 4], [-1.0, 0.0, 0.0, -1.0]] {
            let near = nearest_correlation_with(&start, 2, 0.0, 1e-10, 1000).unwrap();
            assert_eq!(near.matrix(), [1.0, 0.0, 0.0, 1.0]);
        }
        // One variable.
        let near = nearest_correlation(&[-3.0], 1).unwrap();
        assert_eq!(near.matrix(), [1.0]);
        assert_eq!(near.distance(), 4.0);
    }

    #[test]
    fn invalid_arguments_are_refused() {
        let name = |r: Result<NearestCorrelation>| match r {
            Err(Error::InvalidParameter { name, .. }) => name,
            other => panic!("expected an invalid parameter, got {other:?}"),
        };
        assert_eq!(name(nearest_correlation(&[], 0)), "matrix");
        assert_eq!(name(nearest_correlation(&[1.0; 6], 2)), "matrix");
        assert_eq!(name(nearest_correlation(&[1.0; 4], usize::MAX)), "matrix");
        assert_eq!(
            name(nearest_correlation(&[1.0, f64::NAN, 0.5, 1.0], 2)),
            "matrix"
        );
        assert_eq!(
            name(nearest_correlation(&[1.0, f64::INFINITY, 0.5, 1.0], 2)),
            "matrix"
        );
        assert_eq!(
            name(nearest_correlation(&[1.0, 1e200, 1e200, 1.0], 2)),
            "matrix"
        );
        let a = [1.0, 0.5, 0.5, 1.0];
        for floor in [-1e-12, 1.0, 1.5, f64::NAN] {
            assert_eq!(
                name(nearest_correlation_with(&a, 2, floor, 1e-10, 1000)),
                "min_eigenvalue"
            );
        }
        for tolerance in [0.0, -1e-10, 1.0, 2.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                name(nearest_correlation_with(&a, 2, 1e-8, tolerance, 1000)),
                "tolerance"
            );
        }
        assert_eq!(
            name(nearest_correlation_with(&a, 2, 1e-8, 1e-10, 0)),
            "max_iterations"
        );
    }

    #[test]
    fn a_sweep_limit_that_is_too_low_is_reported_and_is_not_an_error() {
        let near = nearest_correlation_with(&INDEFINITE, 3, 1e-8, 1e-10, 2).unwrap();
        assert!(!near.converged() && near.changed());
        assert_eq!(near.iterations(), 2);
        assert!(is_symmetric_with_unit_diagonal(near.matrix(), 3));
        assert!(near.min_eigenvalue_after() > 0.0);
    }

    /// Two blocks of five variables, 0.7 within a block and 0.3 across,
    /// with one pair of the first block set to -0.7: the pair's two
    /// variables each have 0.7 with a third, which bounds their own
    /// correlation below by `2 × 0.49 − 1 = −0.02`.
    #[test]
    fn a_block_matrix_with_one_sign_flipped_converges_within_the_defaults() {
        let n = 10;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = if i == j {
                    1.0
                } else if (i < 5) == (j < 5) {
                    0.7
                } else {
                    0.3
                };
            }
        }
        assert!(GaussianCopula::new(&a, n).is_ok());
        a[1] = -0.7;
        a[n] = -0.7;
        assert!(GaussianCopula::new(&a, n).is_err());
        let near = nearest_correlation(&a, n).unwrap();
        assert!(near.min_eigenvalue_before() < -0.1);
        assert!(near.converged(), "{} sweeps", near.iterations());
        assert!(near.iterations() < 1000);
        assert!(near.min_eigenvalue_after() >= 1e-8 - 1e-13);
        assert!(GaussianCopula::new(near.matrix(), n).is_ok());
        assert!((near.distance() - frobenius(near.matrix(), &a)).abs() < 1e-14);
        // The flipped pair moves most, back towards the sign of its block.
        assert!(near.matrix()[1] > -0.7);
        assert!((near.max_change() - (near.matrix()[1] + 0.7)).abs() < 1e-15);
        let again = nearest_correlation(near.matrix(), n).unwrap();
        assert!(!again.changed());
    }

    /// Off-diagonal entries far outside `[-1, 1]`. Dykstra's correction
    /// grows to their size, so the iteration loses what is below about
    /// `2⁻⁵²` times the largest entry, the floor included: the scaled
    /// iterate of the 2 by 2 is the matrix of ones. The result still has
    /// its eigenvalues at the floor, and the copula accepts it.
    #[test]
    fn large_entries_still_give_a_matrix_at_the_floor() {
        let floor = 1e-8;
        for big in [1e6, 1e8, 1e12] {
            // The answer is `1 - floor` beside the diagonal: the nearest
            // entry to `big` that keeps `1 - c` at the floor.
            let a = [1.0, big, big, 1.0];
            let near = nearest_correlation(&a, 2).unwrap();
            assert!(near.converged(), "{big}");
            assert!(
                near.min_eigenvalue_after() >= floor - 1e-14,
                "{big}: {:e}",
                near.min_eigenvalue_after()
            );
            assert!(GaussianCopula::new(near.matrix(), 2).is_ok(), "{big}");
            assert!(
                (near.matrix()[1] - (1.0 - floor)).abs() < 1e-14,
                "{big}: {}",
                near.matrix()[1]
            );
            let again = nearest_correlation(near.matrix(), 2).unwrap();
            assert!(!again.changed(), "{big}");
        }
        // Three variables with ±1e9: the answer is ±(1 - floor) / 2, as for
        // `INDEFINITE`, and the entries are right to about 2⁻⁵² × 1e9.
        let big = 1e9;
        let a = [1.0, big, big, big, 1.0, -big, big, -big, 1.0];
        let near = nearest_correlation(&a, 3).unwrap();
        assert!(near.converged());
        assert!(
            near.min_eigenvalue_after() >= floor - 1e-14,
            "{:e}",
            near.min_eigenvalue_after()
        );
        assert!(GaussianCopula::new(near.matrix(), 3).is_ok());
        let c = (1.0 - floor) / 2.0;
        for (got, given) in near.matrix().iter().zip(&a) {
            let want = if *given == 1.0 {
                1.0
            } else {
                c * given.signum()
            };
            assert!((got - want).abs() < 1e-5, "{got} for {want}");
        }
    }

    /// The scaled iterate ends below its floor by about the floor times
    /// the tolerance, which is far more than rounding under a large floor
    /// or a loose tolerance. The result is at the floor all the same, and
    /// is not moved when it is given back.
    #[test]
    fn the_result_is_at_the_floor_under_any_floor_and_tolerance() {
        let higham = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        for (floor, tolerance) in [
            (1e-3, 1e-10),
            (0.1, 1e-10),
            (0.5, 1e-10),
            (0.9, 1e-10),
            (0.5, 1e-6),
            (1e-8, 1e-4),
            (0.5, 0.1),
        ] {
            let near = nearest_correlation_with(&higham, 3, floor, tolerance, 1000).unwrap();
            assert!(near.converged());
            let after = near.min_eigenvalue_after();
            assert!(
                (after - floor).abs() < 1e-14,
                "{:e} from {floor} at {tolerance}",
                after - floor
            );
            let again = nearest_correlation_with(near.matrix(), 3, floor, tolerance, 1000).unwrap();
            assert!(
                !again.changed() && again.iterations() == 0,
                "{floor} at {tolerance}"
            );
        }
        // A sweep limit that is reached leaves the result at the floor too.
        let near = nearest_correlation_with(&higham, 3, 0.5, 1e-10, 2).unwrap();
        assert!(!near.converged());
        assert!((near.min_eigenvalue_after() - 0.5).abs() < 1e-14);
    }

    /// The conditions of the nearest point: the result `X` is the nearest
    /// matrix to `A` with a unit diagonal and eigenvalues at or above the
    /// floor exactly when `X − A = D + Z` for a diagonal `D` and a positive
    /// semi-definite `Z` with `Z (X − floor I) = 0`. With one eigenvalue at
    /// the floor, of the unit vector `v`, `Z = μ v vᵀ` with `μ ≥ 0`, so the
    /// off-diagonal entries of `X − A` are those of `μ v vᵀ`. A point of
    /// both sets that is not the nearest (the limit without Dykstra's
    /// correction, 7e-3 away on Higham's matrix) fails it.
    #[test]
    fn the_result_meets_the_conditions_of_the_nearest_point() {
        let n = 3;
        let higham = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        for floor in [0.0, 1e-8, 0.3] {
            let near = nearest_correlation_with(&higham, n, floor, 1e-12, 10_000).unwrap();
            assert!(near.converged());
            let x = near.matrix();
            let (values, vectors) = symmetric_eigen(x, n);
            assert!((values[0] - floor).abs() < 1e-9 && values[1] > floor + 0.1);
            let v: Vec<f64> = (0..n).map(|i| vectors[i * n]).collect();
            let pairs =
                || (0..n).flat_map(|i| (0..n).filter(move |j| *j != i).map(move |j| (i, j)));
            // The multiplier by least squares over the off-diagonal entries.
            let (mut above, mut below) = (0.0, 0.0);
            for (i, j) in pairs() {
                above += (x[i * n + j] - higham[i * n + j]) * v[i] * v[j];
                below += v[i] * v[j] * v[i] * v[j];
            }
            let mu = above / below;
            assert!(mu > 0.1, "{mu} under {floor}");
            for (i, j) in pairs() {
                let rest = x[i * n + j] - higham[i * n + j] - mu * v[i] * v[j];
                assert!(rest.abs() < 1e-9, "{rest:e} at ({i}, {j}) under {floor}");
            }
        }
    }

    /// The test of a matrix that passes already allows the rounding of the
    /// eigenvalue routine, 64 ulps of 1 times the dimension, and no more.
    #[test]
    fn the_floor_is_tested_to_the_rounding_of_the_eigenvalues() {
        // The eigenvalues are `1 - c` and `1 + c`: 4e-15 under the floor is
        // within the allowance of 2.8e-14 for two variables, 1e-12 is not.
        let floor = 0.5;
        let within = [1.0, 0.5 + 4e-15, 0.5 + 4e-15, 1.0];
        let near = nearest_correlation_with(&within, 2, floor, 1e-10, 1000).unwrap();
        assert!(near.min_eigenvalue_before() < floor);
        assert!(!near.changed() && near.iterations() == 0);
        assert_eq!(near.matrix(), within);
        let beyond = [1.0, 0.5 + 1e-12, 0.5 + 1e-12, 1.0];
        let near = nearest_correlation_with(&beyond, 2, floor, 1e-10, 1000).unwrap();
        assert!(near.changed() && near.iterations() > 0);
        assert!((near.max_change() - 1e-12).abs() < 1e-14);
        assert!((near.min_eigenvalue_after() - floor).abs() < 1e-14);
        // Perfect correlation of three variables under a floor of zero: the
        // eigenvalues are 0, 0 and 3, and the two zeros are computed to
        // rounding on either side.
        let ones = [1.0; 9];
        let near = nearest_correlation_with(&ones, 3, 0.0, 1e-10, 1000).unwrap();
        assert!(!near.changed() && near.matrix() == ones);
    }

    /// The second stopping test, the distance between the two iterates.
    /// With entries far outside `[-1, 1]` the iteration converges slowly,
    /// and the unit-diagonal iterate moves by less than a loose tolerance
    /// over a sweep long before it meets the clipped one: on this matrix
    /// its change alone stops the iteration after 51 sweeps, 2.5e-5 from
    /// the answer, where both tests stop it after 205, 1.4e-7 away.
    #[test]
    fn a_slow_iteration_is_not_stopped_by_a_small_change_alone() {
        let a = [
            1.0, 0.0, 20.0, -20.0, 0.0, 1.0, -22.0, -18.0, 20.0, -22.0, 1.0, 0.0, -20.0, -18.0,
            0.0, 1.0,
        ];
        let exact = nearest_correlation_with(&a, 4, 1e-8, 1e-13, 100_000).unwrap();
        assert!(exact.converged());
        let near = nearest_correlation_with(&a, 4, 1e-8, 1e-6, 1000).unwrap();
        assert!(near.converged());
        for (got, want) in near.matrix().iter().zip(exact.matrix()) {
            assert!((got - want).abs() < 1e-6, "{got} for {want}");
        }
    }
}

#[cfg(test)]
mod expand_tests {
    use super::*;
    use crate::GaussianCopula;

    /// Whole tenths, so that a grid value is the nearest double to its
    /// decimal and not a sum of steps.
    fn tenths(values: &[i32]) -> Vec<f64> {
        values.iter().map(|&v| f64::from(v) / 10.0).collect()
    }

    /// Two classes with 0.3 between them, the members in classes 0, 0 and
    /// 1, and 0.5 within a class: the matrix by hand.
    #[test]
    fn two_classes_and_three_members_by_hand() {
        let classes = [1.0, 0.3, 0.3, 1.0];
        let expanded = expand_correlation(&classes, 2, &[0, 0, 1], &[0.5, 0.5]).unwrap();
        assert_eq!(expanded.dim(), 3);
        assert_eq!(
            expanded.matrix(),
            [1.0, 0.5, 0.3, 0.5, 1.0, 0.3, 0.3, 0.3, 1.0]
        );
        assert!(expanded.is_positive_definite());
        assert_eq!(expanded.defect(), None);
        assert!(GaussianCopula::new(expanded.matrix(), 3).is_ok());
        // The members in another order, and a value of `within` for the
        // class with one member, which is not used.
        let mixed = expand_correlation(&classes, 2, &[0, 1, 0], &[0.5, -1.0]).unwrap();
        assert_eq!(
            mixed.matrix(),
            [1.0, 0.3, 0.5, 0.3, 1.0, 0.3, 0.5, 0.3, 1.0]
        );
        assert!(mixed.is_positive_definite());
        // One class and one value: every pair has it.
        let one = expand_correlation(&[1.0], 1, &[0, 0, 0], &[0.2]).unwrap();
        assert_eq!(one.matrix(), [1.0, 0.2, 0.2, 0.2, 1.0, 0.2, 0.2, 0.2, 1.0]);
        assert!(one.is_positive_definite());
    }

    #[test]
    fn one_member_per_class_returns_the_class_matrix_bit_for_bit() {
        let classes = [1.0, 0.45, -0.2, 0.45, 1.0, 0.35, -0.2, 0.35, 1.0];
        // No value of `within` is used, a 1 included.
        for within in [[0.0; 3], [1.0; 3], [-1.0, 0.3, 1.0]] {
            let expanded = expand_correlation(&classes, 3, &[0, 1, 2], &within).unwrap();
            assert_eq!(expanded.dim(), 3);
            for (got, want) in expanded.matrix().iter().zip(&classes) {
                assert_eq!(got.to_bits(), want.to_bits());
            }
            assert!(expanded.is_positive_definite());
            assert_eq!(expanded.defect(), None);
        }
        // In another order it is the class matrix with its rows and
        // columns in that order.
        let order = [2, 0, 1];
        let expanded = expand_correlation(&classes, 3, &order, &[0.0; 3]).unwrap();
        for (i, &c) in order.iter().enumerate() {
            for (j, &d) in order.iter().enumerate() {
                assert_eq!(expanded.matrix()[i * 3 + j], classes[c * 3 + d]);
            }
        }
        // A class matrix that is not positive definite comes back too, and
        // is reported.
        let indefinite = [1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];
        let expanded = expand_correlation(&indefinite, 3, &[0, 1, 2], &[0.0; 3]).unwrap();
        assert_eq!(expanded.matrix(), indefinite);
        assert!(!expanded.is_positive_definite());
        assert!(expanded.defect().unwrap().contains("reduced matrix"));
    }

    /// A class with no member: its row of the class matrix and its value
    /// of `within` are not used, and it is left out of the reduced matrix.
    /// The class matrix here is not positive definite (0.99, -0.99 and
    /// 0.3), and the member matrix is.
    #[test]
    fn a_class_with_no_member_is_left_out() {
        let classes = [1.0, 0.99, 0.3, 0.99, 1.0, -0.99, 0.3, -0.99, 1.0];
        assert!(cholesky(&classes, 3).is_none());
        let expanded = expand_correlation(&classes, 3, &[0, 0, 2], &[0.5, 1.0, 0.2]).unwrap();
        assert_eq!(
            expanded.matrix(),
            [1.0, 0.5, 0.3, 0.5, 1.0, 0.3, 0.3, 0.3, 1.0]
        );
        assert!(expanded.is_positive_definite());
        assert!(GaussianCopula::new(expanded.matrix(), 3).is_ok());
    }

    /// The rule of the module doc against the member matrix itself, for
    /// classes of 1, 2 and 4 members: the eigenvalues of the member matrix
    /// are `1 − w_c`, `n_c − 1` times for each class, and those of the
    /// reduced matrix, built here from its formula; and
    /// `is_positive_definite()` agrees with a Cholesky factorisation of
    /// the member matrix wherever its smallest eigenvalue is not within
    /// `1e-9` of zero.
    #[test]
    fn the_rule_agrees_with_the_member_matrix_over_a_grid() {
        let sizes = [1.0_f64, 2.0, 4.0];
        let class_of = [0, 1, 1, 2, 2, 2, 2];
        let n = class_of.len();
        // -0.4 is below -1 / 3, the bound of the class of four.
        let within_values = tenths(&[-4, -2, 0, 3, 6, 9, 10]);
        let between_values = tenths(&[-9, -5, 0, 4, 9]);
        let mut betweens = Vec::new();
        for &r01 in &between_values {
            for &r02 in &between_values {
                for &r12 in &between_values {
                    betweens.push([r01, r02, r12]);
                }
            }
        }
        let (mut definite, mut indefinite, mut at_the_boundary) = (0, 0, 0);
        let (mut boundary_ones, mut closest) = (0, f64::INFINITY);
        let mut reasons = [0; 3];
        for &w1 in &within_values {
            for &w2 in &within_values {
                for &[r01, r02, r12] in &betweens {
                    let classes = [1.0, r01, r02, r01, 1.0, r12, r02, r12, 1.0];
                    let within = [1.0, w1, w2];
                    let expanded = expand_correlation(&classes, 3, &class_of, &within).unwrap();
                    let case = format!("within {w1}, {w2}, between {r01}, {r02}, {r12}");
                    // The value for the class of one member is not used.
                    let other = expand_correlation(&classes, 3, &class_of, &[-1.0, w1, w2]);
                    assert_eq!(expanded, other.unwrap(), "{case}");
                    assert_eq!(
                        expanded.defect().is_none(),
                        expanded.is_positive_definite(),
                        "{case}"
                    );
                    let member = expanded.matrix();

                    // The eigenvalues.
                    let mut reduced = [0.0; 9];
                    for c in 0..3 {
                        for d in 0..3 {
                            reduced[c * 3 + d] = if c == d {
                                1.0 + (sizes[c] - 1.0) * within[c]
                            } else {
                                (sizes[c] * sizes[d]).sqrt() * classes[c * 3 + d]
                            };
                        }
                    }
                    let mut want = vec![1.0 - w1, 1.0 - w2, 1.0 - w2, 1.0 - w2];
                    want.extend(symmetric_eigenvalues(&reduced, 3));
                    want.sort_by(f64::total_cmp);
                    let got = symmetric_eigenvalues(member, n);
                    for (got, want) in got.iter().zip(&want) {
                        assert!((got - want).abs() < 1e-12, "{got} for {want}: {case}");
                    }

                    if let Some(reason) = expanded.defect() {
                        let kind = ["is 1", "too low", "reduced matrix"]
                            .iter()
                            .position(|text| reason.contains(text));
                        reasons[kind.unwrap_or_else(|| panic!("{reason}"))] += 1;
                    }
                    // A within-class correlation of 1 is never accepted,
                    // also where rounding lets a factorisation through.
                    if w1 == 1.0 || w2 == 1.0 {
                        assert!(!expanded.is_positive_definite(), "{case}");
                    }
                    if got[0].abs() < 1e-9 {
                        at_the_boundary += 1;
                        boundary_ones += usize::from(w1 == 1.0 || w2 == 1.0);
                        continue;
                    }
                    closest = closest.min(got[0].abs());
                    let factored = cholesky(member, n).is_some();
                    assert_eq!(factored, got[0] > 0.0, "{case}");
                    assert_eq!(expanded.is_positive_definite(), factored, "{case}");
                    if factored {
                        definite += 1;
                    } else {
                        indefinite += 1;
                    }
                }
            }
        }
        // Both answers occur among the 6125 cases. Those at the boundary
        // are singular in exact arithmetic (384 with a within-class
        // correlation of 1 and nothing else wrong, 9 with a singular
        // reduced matrix), and the others are far from it (the nearest
        // has a smallest eigenvalue of 0.0026 in absolute value), so the
        // counts do not depend on rounding.
        assert_eq!((definite, indefinite, at_the_boundary), (461, 5271, 393));
        assert_eq!(boundary_ones, 384);
        assert!((closest - 0.0026).abs() < 5e-5, "{closest}");
        // Each reason occurs: 13 of the 49 pairs of within-class values
        // hold a 1, and 6 of the others hold -0.4 for the class of four,
        // each with 125 class matrices. The reduced matrix is the reason
        // in 3280 cases away from the boundary, and in those of the 9
        // singular ones that its factorisation refuses.
        assert_eq!(reasons[..2], [13 * 125, 6 * 125]);
        assert!((3280..=3289).contains(&reasons[2]), "{reasons:?}");
    }

    #[test]
    fn each_reason_is_given_by_a_case_built_for_it() {
        let classes = [1.0, 0.3, 0.3, 1.0];
        // 1. Two members of class 0 with a correlation of 1.
        let expanded = expand_correlation(&classes, 2, &[0, 0, 1], &[1.0, 0.5]).unwrap();
        assert!(!expanded.is_positive_definite());
        assert_eq!(
            expanded.defect(),
            Some(
                "the within-class correlation of a class of 2 members is 1, \
                 so two of its members are one variable"
            )
        );
        // 2. Three members cannot each have -0.6 with the other two: the
        // bound is -1 / 2, and the matrix is singular at it.
        for within in [-0.6, -0.5] {
            let expanded = expand_correlation(&[1.0], 1, &[0, 0, 0], &[within]).unwrap();
            assert!(!expanded.is_positive_definite());
            assert_eq!(
                expanded.defect().unwrap(),
                format!(
                    "the within-class correlation {within} is too low for a class of 3 \
                     members: it must be above -1 / 2"
                )
            );
            assert!(cholesky(expanded.matrix(), 3).is_none());
        }
        assert!(
            expand_correlation(&[1.0], 1, &[0, 0, 0], &[-0.49])
                .unwrap()
                .is_positive_definite()
        );
        // Two members can have any correlation above -1.
        let pair = expand_correlation(&[1.0], 1, &[0, 0], &[-1.0]).unwrap();
        assert!(pair.defect().unwrap().contains("must be above -1 / 1"));
        assert!(
            expand_correlation(&[1.0], 1, &[0, 0], &[-0.99])
                .unwrap()
                .is_positive_definite()
        );
        // 3. Two classes of two members, 0.1 within and 0.9 between: the
        // reduced matrix is [[1.1, 1.8], [1.8, 1.1]].
        let strong = [1.0, 0.9, 0.9, 1.0];
        let expanded = expand_correlation(&strong, 2, &[0, 0, 1, 1], &[0.1, 0.1]).unwrap();
        assert!(!expanded.is_positive_definite());
        assert_eq!(
            expanded.defect(),
            Some(
                "the correlations between classes are too strong for those within the \
                 classes, or for one another: the reduced matrix over the classes is not \
                 positive definite"
            )
        );
        assert!(cholesky(expanded.matrix(), 4).is_none());
        // With 0.9 within, 0.9 between is allowed.
        let expanded = expand_correlation(&strong, 2, &[0, 0, 1, 1], &[0.9, 0.9]).unwrap();
        assert!(expanded.is_positive_definite());
        assert!(GaussianCopula::new(expanded.matrix(), 4).is_ok());
        // The first reason that applies is given: a correlation of 1
        // before one that is too low, and that before the reduced matrix.
        let all = expand_correlation(&strong, 2, &[0, 0, 0, 1, 1], &[-0.6, 1.0]).unwrap();
        assert!(all.defect().unwrap().contains("is 1"));
        let two = expand_correlation(&strong, 2, &[0, 0, 0, 1, 1], &[-0.6, 0.1]).unwrap();
        assert!(two.defect().unwrap().contains("too low"));
        // And each reason is given for the first class it applies to, with
        // that class's size and value: both classes have a correlation of
        // 1, then both have one too low (-0.4 is below -1 / 3).
        let ones = expand_correlation(&strong, 2, &[0, 0, 1, 1, 1], &[1.0, 1.0]).unwrap();
        assert!(ones.defect().unwrap().contains("a class of 2 members is 1"));
        let lows = expand_correlation(&strong, 2, &[0, 0, 0, 1, 1, 1, 1], &[-0.6, -0.4]).unwrap();
        let reason = lows.defect().unwrap();
        assert!(reason.contains("-0.6 is too low for a class of 3 members"));
    }

    #[test]
    fn a_matrix_that_is_not_positive_definite_can_be_repaired() {
        let classes = [1.0, 0.9, 0.9, 1.0];
        let expanded = expand_correlation(&classes, 2, &[0, 0, 1, 1], &[0.1, 0.1]).unwrap();
        assert!(!expanded.is_positive_definite());
        assert!(GaussianCopula::new(expanded.matrix(), 4).is_err());
        let near = nearest_correlation(expanded.matrix(), 4).unwrap();
        assert!(near.converged() && near.changed());
        assert!(GaussianCopula::new(near.matrix(), 4).is_ok());
        // The reduced matrix has the eigenvalues 1.1 - 1.8 and 1.1 + 1.8.
        assert!((near.min_eigenvalue_before() + 0.7).abs() < 1e-14);
    }

    #[test]
    fn invalid_arguments_are_refused() {
        let reason = |r: Result<ExpandedCorrelation>| match r {
            Err(Error::InvalidParameter { name, reason, .. }) => (name, reason),
            other => panic!("expected an invalid parameter, got {other:?}"),
        };
        let good = [1.0, 0.3, 0.3, 1.0];
        let members = [0, 0, 1];
        let within = [0.5, 0.5];
        assert!(expand_correlation(&good, 2, &members, &within).is_ok());

        // The class matrix.
        let size = (
            "classes",
            "must be a non-empty n_classes × n_classes matrix",
        );
        assert_eq!(reason(expand_correlation(&[], 0, &[0], &[])), size);
        assert_eq!(
            reason(expand_correlation(&[1.0; 6], 2, &members, &within)),
            size
        );
        assert_eq!(
            reason(expand_correlation(&good, usize::MAX, &members, &within)),
            size
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                reason(expand_correlation(
                    &[1.0, bad, 0.3, 1.0],
                    2,
                    &members,
                    &within
                )),
                ("classes", "entries must be finite")
            );
        }
        assert_eq!(
            reason(expand_correlation(
                &[0.9, 0.3, 0.3, 1.0],
                2,
                &members,
                &within
            )),
            ("classes", "diagonal must be 1")
        );
        assert_eq!(
            reason(expand_correlation(
                &[1.0, 0.3, f64::from_bits(0.3_f64.to_bits() + 1), 1.0],
                2,
                &members,
                &within
            )),
            ("classes", "must be symmetric")
        );
        for bad in [1.5, -1.0 - 1e-15] {
            assert_eq!(
                reason(expand_correlation(
                    &[1.0, bad, bad, 1.0],
                    2,
                    &members,
                    &within
                )),
                ("classes", "entries must be in [-1, 1]")
            );
        }

        // The within-class correlations: one per class, also for a class
        // with one member or none, whose value is not used.
        for bad in [&[0.5][..], &[0.5; 3], &[]] {
            assert_eq!(
                reason(expand_correlation(&good, 2, &members, bad)),
                ("within", "must hold one value per class")
            );
        }
        for bad in [f64::NAN, f64::INFINITY, 1.0 + 1e-15, -1.5] {
            for within in [[bad, 0.5], [0.5, bad]] {
                assert_eq!(
                    reason(expand_correlation(&good, 2, &members, &within)),
                    ("within", "values must be finite and in [-1, 1]")
                );
            }
            assert_eq!(
                reason(expand_correlation(&good, 2, &[0, 0], &[0.5, bad])),
                ("within", "values must be finite and in [-1, 1]")
            );
        }

        // The members.
        assert_eq!(
            reason(expand_correlation(&good, 2, &[], &within)),
            ("class_of", "must hold at least one member")
        );
        for bad in [2, usize::MAX] {
            assert_eq!(
                reason(expand_correlation(&good, 2, &[0, bad], &within)),
                ("class_of", "class indices must be below n_classes")
            );
        }
    }
}
