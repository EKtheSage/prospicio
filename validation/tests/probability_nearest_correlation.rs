//! `nearest_correlation`: Higham's published example and a matrix with a
//! closed form, with no reference file.

use prospicio_math::linalg::symmetric_eigenvalues;
use prospicio_prob::GaussianCopula;
use prospicio_prob::correlation::{nearest_correlation, nearest_correlation_with};

fn frobenius(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// Higham (2002), "Computing the nearest correlation matrix: a problem from
/// finance", IMA Journal of Numerical Analysis 22: the tridiagonal matrix
/// of ones has the nearest correlation matrix
///
/// ```text
/// 1       0.7607  0.1573
/// 0.7607  1       0.7607
/// 0.1573  0.7607  1
/// ```
///
/// to four decimals, under his projection onto the positive semi-definite
/// matrices (an eigenvalue floor of zero).
#[test]
fn highams_example() {
    let a = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let near = nearest_correlation_with(&a, 3, 0.0, 1e-10, 1000).unwrap();
    let want = [
        1.0, 0.7607, 0.1573, 0.7607, 1.0, 0.7607, 0.1573, 0.7607, 1.0,
    ];
    assert!(near.converged());
    for (got, want) in near.matrix().iter().zip(&want) {
        assert!((got - want).abs() < 1e-4, "{got} for {want}");
    }
    // The default floor of 1e-8 moves no entry by more than about the
    // floor from that.
    let lifted = nearest_correlation(&a, 3).unwrap();
    for (got, want) in lifted.matrix().iter().zip(near.matrix()) {
        assert!((got - want).abs() < 1e-7, "{got} for {want}");
    }
    assert!(GaussianCopula::new(lifted.matrix(), 3).is_ok());
}

/// Pairwise correlations of 0.9, 0.9 and -0.9 are `1.9 I - 2.7 v vᵀ` for
/// the unit vector `v = (1, -1, -1) / √3`, with the eigenvalues -0.8, 1.9
/// and 1.9. The nearest correlation matrix is unique, so it keeps its form
/// under the changes of order and sign that keep the matrix given: it is
/// `(1 + c) I - 3 c v vᵀ`, with the off-diagonal entries `±c` and the
/// eigenvalues `1 - 2 c` and `1 + c`. The nearest `c` to 0.9 with
/// `1 - 2 c` at the floor is `c = (1 - floor) / 2`, at a distance of
/// `√6 (0.9 - c)` since six entries move by `0.9 - c`.
#[test]
fn an_indefinite_matrix_is_repaired_to_one_the_gaussian_copula_accepts() {
    let a = [1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];
    assert!(GaussianCopula::new(&a, 3).is_err());
    let floor = 1e-8;
    let near = nearest_correlation(&a, 3).unwrap();
    let x = near.matrix();
    assert!(near.converged() && near.changed());
    assert!(GaussianCopula::new(x, 3).is_ok());
    for i in 0..3 {
        assert_eq!(x[i * 3 + i], 1.0);
        for j in 0..i {
            assert_eq!(x[i * 3 + j], x[j * 3 + i]);
        }
    }
    let c = (1.0 - floor) / 2.0;
    for (got, given) in x.iter().zip(&a) {
        let want = if *given == 1.0 {
            1.0
        } else {
            c * given.signum()
        };
        assert!((got - want).abs() < 1e-10, "{got} for {want}");
    }
    assert!((near.min_eigenvalue_before() + 0.8).abs() < 1e-14);
    assert!(near.min_eigenvalue_after() >= floor - 1e-13);
    assert!((near.min_eigenvalue_after() - floor).abs() < 1e-10);
    assert_eq!(near.min_eigenvalue_after(), symmetric_eigenvalues(x, 3)[0]);
    assert!((near.distance() - frobenius(x, &a)).abs() < 1e-15);
    assert!((near.distance() - 6.0_f64.sqrt() * (0.9 - c)).abs() < 1e-10);
    assert!((near.max_change() - (0.9 - c)).abs() < 1e-10);
    // With a floor of zero the result is the singular matrix of ±0.5. The
    // copula refuses it or accepts it by rounding, so neither is asserted.
    let singular = nearest_correlation_with(&a, 3, 0.0, 1e-10, 1000).unwrap();
    for (got, given) in singular.matrix().iter().zip(&a) {
        let want = if *given == 1.0 {
            1.0
        } else {
            0.5 * given.signum()
        };
        assert!((got - want).abs() < 1e-10, "{got} for {want}");
    }
    assert!(singular.min_eigenvalue_after().abs() < 1e-12);
}
