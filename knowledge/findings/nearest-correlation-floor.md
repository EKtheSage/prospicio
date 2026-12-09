---
type: Finding
title: The nearest correlation matrix with an eigenvalue floor is finished by scaling the clipped iterate, and its iteration must test the distance between its two iterates
description: Higham's alternating projections with Dykstra's correction and a floor of 1e-8 on the eigenvalues took 18 to 76 sweeps at a tolerance of 1e-10 on matrices of 3 to 100 variables; the unit-diagonal iterate ended with its smallest eigenvalue 0.5% to 28% below the floor, and the clipped iterate scaled to a unit diagonal ended at the floor, so nearest_correlation returns the scaled one. Stopping on the change of the unit-diagonal iterate alone returned the identity for a 2 by 2 matrix with a diagonal of -2, so the distance between the two iterates is tested too. Pairwise correlations of 0.9, 0.9 and -0.9 have the closed-form answer of 0.5, 0.5 and -0.5 less half the floor.
tags: [correlation, copula, higham, dykstra, eigenvalues, numerics]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T12:00:00Z }
sources:
  - id: code
    resource: ../crates/prospicio-prob/src/correlation.rs
    title: nearest_correlation_with and its unit tests
  - id: test
    resource: ../validation/tests/probability_nearest_correlation.rs
    title: Higham's example and the closed form of the 0.9, 0.9, -0.9 matrix
  - id: note
    resource: ../docs/design/risk.md
    title: Design note, the nearest correlation matrix
---

# The two iterates and the floor

`nearest_correlation_with` alternates two projections, with Dykstra's
correction: one raises the eigenvalues below `min_eigenvalue` to it (the
clipped iterate `X`), the other sets the diagonal to 1 (the unit-diagonal
iterate `Y`).[^code] Both converge to the nearest matrix that has a unit
diagonal and eigenvalues at or above the floor, `X` from inside the
eigenvalue set and `Y` from outside it. When the iteration stops, `Y` has
the diagonal the copulas want and eigenvalues a little below the floor,
and `X` has the eigenvalues and a diagonal a little off 1.

Measured on 2026-12-09 with the defaults (a floor of `1e-8` and a
tolerance of `1e-10`), in a release build:

| matrix | sweeps | largest `abs(x_ii - 1)` | smallest eigenvalue of `Y` | of `X` scaled |
|---|---|---|---|---|
| 0.9, 0.9, -0.9 (3 variables) | 21 | 7.6e-11 | 9.92e-9 | 1.00e-8 |
| Higham's example (3) | 27 | 9.5e-11 | 9.94e-9 | 1.00e-8 |
| two blocks, one pair's sign flipped (10) | 22 | 1.7e-10 | 9.86e-9 | 1.00e-8 |
| the same (100) | 26 | 2.9e-9 | 7.22e-9 | 1.00e-8 |
| uniform entries in (-1, 1) (5) | 18 | 1.0e-10 | 9.95e-9 | 1.00e-8 |
| the same (20) | 45 | 4.2e-10 | 9.75e-9 | 1.00e-8 |
| the same (50) | 76 | 1.1e-9 | 9.22e-9 | 1.00e-8 |

So the result is `X` scaled to a unit diagonal, `x_ij / sqrt(x_ii x_jj)`.
The scaling is a congruence, which keeps the matrix positive definite, with
a smallest eigenvalue of at least the floor over the largest `x_ii`. With
the cyclic Jacobi eigenvalue routine of `prospicio-math`, a sweep took 5 to
10 milliseconds at 100 variables and 1 to 2 milliseconds at 50.

# The change of one iterate is not a stopping rule

Stopping when `Y` changes by at most the tolerance over a sweep is not
enough. For the matrix with -2 on the diagonal and 0.5 beside it, both
eigenvalues are below the floor on the first two sweeps, so `X` is the
floor times the identity twice and `Y` is the identity twice: the change is
zero and the iteration stopped there, returning the identity as converged.
The nearest correlation matrix has 0.5 beside the diagonal, since setting
the diagonal to 1 already gives a positive definite matrix. Dykstra's
correction is still moving at that point, by the difference of `X` and `Y`
each sweep, and the iteration reaches the answer on its fifth sweep.

The iteration therefore also requires the distance between `X` and `Y`,
which is all on the diagonal, to be at most the tolerance times the norm of
`Y`, as Higham's own test does. With the change of `Y` and that distance
both small, the correction has stopped moving as well, so the whole state
of the iteration is at rest. The sweeps in the table are under this rule;
it added at most four to any of them.[^code]

# A closed form for a test

Pairwise correlations of 0.9, 0.9 and -0.9 are `1.9 I - 2.7 v vᵀ` with
`v = (1, -1, -1) / √3`, with the eigenvalues -0.8, 1.9 and 1.9. The nearest
correlation matrix is unique, so it keeps its form under the changes of
order and sign that keep the matrix given: it has the off-diagonal entries
`c`, `c` and `-c` and the eigenvalues `1 - 2 c` and `1 + c`. The nearest
`c` to 0.9 that keeps `1 - 2 c` at or above the floor is
`(1 - floor) / 2`, at a Frobenius distance of `√6 (0.9 - c)`. The Rust,
Python and R tests assert it to `1e-10`.[^test]

[^code]: `crates/prospicio-prob/src/correlation.rs`, `nearest_correlation_with` and the test `a_diagonal_that_is_not_one_is_set_to_one`.
[^test]: `validation/tests/probability_nearest_correlation.rs`, `an_indefinite_matrix_is_repaired_to_one_the_gaussian_copula_accepts`.
