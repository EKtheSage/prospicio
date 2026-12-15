---
type: Finding
title: The nearest correlation matrix with an eigenvalue floor starts from a unit diagonal, tests the distance between its two iterates, and is finished by scaling the clipped iterate and mixing in the identity
description: Higham's alternating projections with Dykstra's correction and a floor of 1e-8 on the eigenvalues took 18 to 76 sweeps at a tolerance of 1e-10 on matrices of 3 to 100 variables; the unit-diagonal iterate ended with its smallest eigenvalue 0.5% to 28% below the floor, and the clipped iterate scaled to a unit diagonal below it by the floor times the tolerance (4e-11 under a floor of 0.5), so nearest_correlation mixes the scaled one with the identity up to the floor. Started from the diagonal given, a diagonal of -d cost about d sweeps, so it starts from a unit diagonal, which has the same answer. The change of the unit-diagonal iterate alone stops a slow iteration 2.5e-5 from the answer at a tolerance of 1e-6. Entries of size b cost about 3 times 2^-52 b of accuracy. Pairwise correlations of 0.9, 0.9 and -0.9 have the closed-form answer of 0.5, 0.5 and -0.5 less half the floor.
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

So the result starts as `X` scaled to a unit diagonal,
`x_ij / sqrt(x_ii x_jj)`. The scaling is a congruence, which keeps the
matrix positive definite, with a smallest eigenvalue of at least the floor
over the largest `x_ii`. With the cyclic Jacobi eigenvalue routine of
`prospicio-math`, a sweep took 5 to 10 milliseconds at 100 variables and 1
to 2 milliseconds at 50.

# The scaled iterate is still below the floor

The floor over the largest `x_ii` is below the floor by a share of it,
about the largest `x_ii - 1`, which the stopping rule holds to the tolerance
times the norm of the iterate. Under the default floor that is nothing
(`1e-18`). Under a larger floor or a looser tolerance it is far more than
rounding: on Higham's example at a tolerance of `1e-10` the scaled iterate
ended `6.2e-14` below a floor of `1e-3` and `4e-11` below a floor of 0.5.
The test of a matrix that passes already allows 64 ulps times the
dimension (`4e-14` for three variables), so such a result was moved again
when it was given back.

`nearest_correlation_with` therefore mixes the scaled iterate `C` with the
identity: `(1 - t) C + t I` keeps the unit diagonal and has the eigenvalues
`(1 - t) λ + t`, so `t = (floor - λ) / (1 - λ)` for the smallest
eigenvalue `λ` takes it to the floor, and moves an entry by `t` times its
size. The result is then within `1e-14` of the floor for floors of `1e-3`
to 0.9 and tolerances of `1e-10` to 0.1, also when the sweep limit is
reached, and comes back unchanged (the tests
`the_result_is_at_the_floor_under_any_floor_and_tolerance` and
`the_floor_is_tested_to_the_rounding_of_the_eigenvalues`).[^code]

The mixing would also bring `Y` to the floor, so the scaling is no longer
what makes the result valid. It still gives the nearer matrix: with both
brought to the floor, the scaled `X` was 1.3 to 2.5 times nearer the
answer than `Y` (the largest error of an entry against a run at a
tolerance of `1e-14`; Higham's example, the 10-variable block matrix and
the 4-variable matrix of the stopping rule below; floors of `1e-8`, 0.1
and 0.5; tolerances of `1e-10`, `1e-6` and `1e-3`). In all of them the
error of the result was 0.1 to 1.2 times the tolerance. No test tells the
two apart.

# Entries far outside [-1, 1]

Dykstra's correction grows to the size of the entries, so the iteration
loses what is below about `2^-52` times the largest of them. For the 2 by
2 matrix with `1e8` beside the diagonal, whose answer has `1 - floor`
there, the scaled iterate is the matrix of ones: the floor of `1e-8` is
rounded away, and before the mixing the result was reported as converged
with a smallest eigenvalue of zero, which the copulas refuse. Mixed with
the identity it has `1 - 1e-8` beside the diagonal (the test
`large_entries_still_give_a_matrix_at_the_floor`).[^code]

For three variables with `b`, `b` and `-b` (the 0.9, 0.9, -0.9 matrix with
larger entries, whose answer is the same), the largest error of an entry
was 2 to 3.5 times `2^-52 b` for `b` from 100 to `1e12`: `6.4e-7` at
`1e9`. At `1e15` the entries are wrong by 0.1. The result was at the floor,
and accepted by the Gaussian copula, for every `b` to `1e150`.

The iteration is also slow with such entries: the tridiagonal matrix with
100 beside the diagonal (Higham's example with larger entries) does not
converge in 1000 sweeps, and reports so.

# The diagonal given does not change the answer, but it cost sweeps

For a matrix `X` with a unit diagonal, `X - A = (X - U) + (U - A)`, where
`U` is `A` with its diagonal set to 1: the first term is zero on the
diagonal and the second off it, so the squared distances of `X` from `A`
and from `U` differ by a constant, and `A` and `U` have the same nearest
correlation matrix.

Started from the diagonal as given, the iteration took about as many
sweeps as the diagonal was below zero, since the correction takes one
unit of it per sweep. For the 2 by 2 matrix with `-d` on the diagonal and
0.5 beside it, whose answer has 0.5 there, it took 13 sweeps at `d = 10`,
103 at 100 and 503 at 500, and at 1500 it returned the identity after 1000
sweeps, reported as not converged. So the iteration starts from `U`,
where each of those takes one sweep and gives 0.5 exactly (the test
`a_diagonal_that_is_not_one_is_set_to_one`).[^code]

# The change of one iterate is not a stopping rule

Stopping when `Y` changes by at most the tolerance over a sweep is not
enough. Where the iteration is slow, the change over a sweep is small long
before `X` and `Y` meet. On the 4-variable matrix with 0, 20, -20, -22,
-18 and 0 above the diagonal (rows in order), at a tolerance of `1e-6`,
the change alone stops the iteration after 51 sweeps with an entry
`2.5e-5` from the answer; with the distance between `X` and `Y` tested
too it stops after 205, `1.4e-7` away (the test
`a_slow_iteration_is_not_stopped_by_a_small_change_alone`).[^code] On
random matrices of 2 to 6 variables with entries up to 1000, floors of 0
to 0.99 and tolerances of `1e-10` to 0.3, the two rules stopped on a
different sweep in 3601 of 8535 runs, and the worst error without the
second test was 5000 times the tolerance.

Started from the diagonal given, the change alone also failed at once on
the matrix with -2 on the diagonal and 0.5 beside it: both eigenvalues are
below the floor on the first two sweeps, so `X` is the floor times the
identity twice and `Y` is the identity twice, a change of zero.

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

A result can also be checked without a reference: `X` is the nearest
matrix to `A` exactly when `X - A = D + Z` for a diagonal `D` and a
positive semi-definite `Z` with `Z (X - floor I) = 0`. With one eigenvalue
at the floor, of the unit vector `v`, the off-diagonal entries of `X - A`
are those of `μ v vᵀ` with `μ >= 0`. The limit of the iteration without
Dykstra's correction, `7e-3` from the answer on Higham's example, fails
this; a search over mixtures of the result with other correlation matrices
did not find it (the tests
`the_result_meets_the_conditions_of_the_nearest_point` and
`no_correlation_matrix_nearby_is_nearer`).[^code]

[^code]: `crates/prospicio-prob/src/correlation.rs`, `nearest_correlation_with` and the unit tests named in the text.
[^test]: `validation/tests/probability_nearest_correlation.rs`, `an_indefinite_matrix_is_repaired_to_one_the_gaussian_copula_accepts`.
