//! `expand_correlation`: a matrix by hand and its repair, with no reference
//! file.

use prospicio_math::linalg::symmetric_eigenvalues;
use prospicio_prob::GaussianCopula;
use prospicio_prob::correlation::{expand_correlation, nearest_correlation};

/// Two classes with a correlation of 0.3, the members in classes 0, 0 and
/// 1, and 0.5 between two members of one class: the first two members have
/// 0.5, and each has 0.3 with the third.
///
/// ```text
/// 1    0.5  0.3
/// 0.5  1    0.3
/// 0.3  0.3  1
/// ```
///
/// Its eigenvalues are `1 - 0.5` on the contrast of the first class and
/// those of the reduced matrix `[[1.5, 0.3 √2], [0.3 √2, 1]]`, which are
/// `1.25 ± sqrt(0.0625 + 0.18)`.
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
    let root = (0.0625_f64 + 0.18).sqrt();
    let want = [0.5, 1.25 - root, 1.25 + root];
    for (got, want) in symmetric_eigenvalues(expanded.matrix(), 3).iter().zip(&want) {
        assert!((got - want).abs() < 1e-14, "{got} for {want}");
    }
}

/// Two classes of two members with 0.1 within a class and 0.9 between the
/// classes. The reduced matrix is `[[1.1, 1.8], [1.8, 1.1]]`, with the
/// eigenvalues -0.7 and 2.9, so the member matrix is not positive definite:
/// that is reported and is not an error, and `nearest_correlation` repairs
/// it to a matrix the copula accepts.
#[test]
fn a_matrix_that_is_not_positive_definite_is_reported_and_can_be_repaired() {
    let classes = [1.0, 0.9, 0.9, 1.0];
    let expanded = expand_correlation(&classes, 2, &[0, 0, 1, 1], &[0.1, 0.1]).unwrap();
    let member = expanded.matrix();
    #[rustfmt::skip]
    let want = [
        1.0, 0.1, 0.9, 0.9,
        0.1, 1.0, 0.9, 0.9,
        0.9, 0.9, 1.0, 0.1,
        0.9, 0.9, 0.1, 1.0,
    ];
    assert_eq!(member, want);
    assert!(!expanded.is_positive_definite());
    assert!(expanded.defect().unwrap().contains("reduced matrix"));
    assert!(GaussianCopula::new(member, 4).is_err());
    // The eigenvalues: -0.7 and 2.9 of the reduced matrix, and 1 - 0.1 on
    // the contrast of each class.
    let want = [-0.7, 0.9, 0.9, 2.9];
    for (got, want) in symmetric_eigenvalues(member, 4).iter().zip(&want) {
        assert!((got - want).abs() < 1e-14, "{got} for {want}");
    }

    let near = nearest_correlation(member, 4).unwrap();
    assert!(near.converged() && near.changed());
    assert!((near.min_eigenvalue_before() + 0.7).abs() < 1e-14);
    assert!(near.min_eigenvalue_after() >= 1e-8 - 1e-13);
    assert!(GaussianCopula::new(near.matrix(), 4).is_ok());
    // The repair keeps the two classes: the same value within each, and
    // one value between them, lower than 0.9.
    let x = near.matrix();
    assert!((x[1] - x[11]).abs() < 1e-9);
    for between in [x[3], x[6], x[7]] {
        assert!((between - x[2]).abs() < 1e-9);
    }
    assert!(x[2] < 0.9 && x[1] > 0.1);
}
