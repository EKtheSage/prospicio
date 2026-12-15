---
type: Finding
title: A correlation matrix with one value within each class and one between each pair of classes has the eigenvalues 1 - w_c on each class's contrasts and those of a reduced matrix over the classes
description: The matrix between the members of classes, with w_c between two members of class c (n_c members) and r_cd between members of classes c and d, has the eigenvalue 1 - w_c with multiplicity n_c - 1 for each class and the eigenvalues of the reduced matrix B over the classes, B_cc = 1 + (n_c - 1) w_c and B_cd = sqrt(n_c n_d) r_cd. So it is positive definite exactly when w_c < 1 for every class of two or more members and B is positive definite, which needs w_c > -1 / (n_c - 1). On a grid of 6125 matrices over classes of 1, 2 and 4 members the eigenvalues agree to 1e-12 and the rule agrees with a Cholesky factorisation of the member matrix in all 5732 cases that are not singular (461 positive definite, 5271 not).
tags: [correlation, copula, eigenvalues, block-matrix, positive-definite, numerics]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T18:00:00Z }
verified: { by: process:ci, at: 2026-12-09T18:00:00Z }
sources:
  - id: code
    resource: ../crates/prospicio-prob/src/correlation.rs
    title: expand_correlation, its module doc and the unit test the_rule_agrees_with_the_member_matrix_over_a_grid, run in every cargo test
  - id: test
    resource: ../validation/tests/probability_expand_correlation.rs
    title: Two matrices by hand with their eigenvalues in closed form
  - id: note
    resource: ../docs/design/risk.md
    title: Design note, a correlation matrix between classes expanded to their members
---

# The matrix

`expand_correlation` builds the correlation matrix `M` between the members
of classes from a matrix between the classes.[^code] Class `c` has `n_c`
members, the correlation `w_c` between two of them, and the correlation
`r_cd` between one of its members and a member of class `d`. So `M` has
the block `(1 - w_c) I + w_c J` on class `c` and the constant block
`r_cd J` between classes `c` and `d`, where `J` is a matrix of ones.

# Its eigenvalues

* A vector that is zero outside class `c` and sums to zero (a contrast of
  the class) is sent to zero by every `J`, so `M v = (1 - w_c) v`. These
  vectors span `n_c - 1` dimensions, so `1 - w_c` is an eigenvalue
  `n_c - 1` times.
* The remaining eigenvectors are orthogonal to every contrast, so they are
  constant on each class. With `u_c` the vector that is `1 / sqrt(n_c)` on
  class `c` and zero elsewhere,
  `M u_c = (1 + (n_c - 1) w_c) u_c + sum over d of sqrt(n_c n_d) r_cd u_d`.
  On the span of the `u_c`, `M` is the reduced matrix `B` over the classes
  that have members, with `B_cc = 1 + (n_c - 1) w_c` and
  `B_cd = sqrt(n_c n_d) r_cd`.

The eigenvalues of `M` are therefore `1 - w_c`, `n_c - 1` times for each
class, and those of `B`: as many as there are classes with members.

# When it is positive definite

`M` is positive definite exactly when

1. `w_c < 1` for every class with two or more members, and
2. `B` is positive definite.

The second needs a positive diagonal, `w_c > -1 / (n_c - 1)`: `n` variables
cannot each have a correlation below that with every other, and at the
bound their sum has no variance. With the diagonal positive, `B` fails
when the correlations between classes are too strong for those within
them, or for one another. Two classes of two members with 0.1 within a
class and 0.9 between them give `B = [[1.1, 1.8], [1.8, 1.1]]`, with the
eigenvalues -0.7 and 2.9, although every entry of `M` is a possible
correlation and the 2 by 2 class matrix is positive definite.[^test] With
0.9 within a class, the same 0.9 between the classes is allowed.

The size of `B` is the number of classes, so the test costs a
factorisation of a small matrix however many members there are.
`ExpandedCorrelation::is_positive_definite` is decided this way, and
`defect` names the first condition that fails.[^note]

# The check

A unit test runs the rule over classes of 1, 2 and 4 members: seven
within-class values from -0.4 to 1 for each of the two larger classes and
five values from -0.9 to 0.9 for each of the three between-class
correlations, 6125 matrices of seven members.[^code]

* The sorted eigenvalues of the member matrix agree with `1 - w_c` and the
  eigenvalues of `B`, built in the test from its formula, to `1e-12` in
  every case.
* 393 cases are singular in exact arithmetic, with a smallest eigenvalue
  within `1e-9` of zero: 384 with a within-class correlation of 1 and
  nothing else wrong, and 9 with a singular `B`. They are left out of the
  comparison with a factorisation of the member matrix, which decides
  them by rounding. The rule tests the within-class value itself, so it
  reports a correlation of 1 as not positive definite whatever the
  rounding.
* In the other 5732 cases the rule agrees with `linalg::cholesky` on the
  member matrix: 461 are positive definite and 5271 are not. The nearest
  of them to the boundary has a smallest eigenvalue of 0.0026 in absolute
  value, so the counts do not depend on rounding.
* By reason, in the order `defect` tests them: 1625 cases with a
  within-class correlation of 1, 750 with one too low for its class (-0.4
  in the class of four, whose bound is -1 / 3) and 3280 with a reduced
  matrix that is not positive definite, the 9 singular ones aside.

[^code]: `crates/prospicio-prob/src/correlation.rs`
[^test]: `validation/tests/probability_expand_correlation.rs`
[^note]: `docs/design/risk.md`
