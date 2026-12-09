"""The nearest correlation matrix (#1341), the twin of
validation/tests/probability_nearest_correlation.rs."""

import math

import numpy as np
import pytest

from prospicio.risk import GaussianCopula, StudentTCopula, nearest_correlation

# Pairwise correlations of 0.9, 0.9 and -0.9: no joint distribution has them.
INDEFINITE = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]


def test_highams_example():
    # Higham's example (2002): 0.7607 beside the diagonal and 0.1573 in the
    # corners, to four decimals, under a floor of zero.
    a = [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]
    near = nearest_correlation(a, min_eigenvalue=0.0)
    want = [[1.0, 0.7607, 0.1573], [0.7607, 1.0, 0.7607], [0.1573, 0.7607, 1.0]]
    assert near["converged"] and near["changed"]
    assert np.abs(near["matrix"] - np.array(want)).max() < 1e-4
    assert near["min_eigenvalue_before"] == pytest.approx(1.0 - math.sqrt(2.0), abs=1e-14)


def test_an_indefinite_matrix_is_repaired_to_one_the_copulas_accept():
    with pytest.raises(ValueError, match="positive definite"):
        GaussianCopula(INDEFINITE)
    near = nearest_correlation(INDEFINITE)
    x = near["matrix"]
    assert isinstance(x, np.ndarray) and x.shape == (3, 3) and x.dtype == np.float64
    assert (np.diag(x) == 1.0).all() and (x == x.T).all()
    assert near["converged"] and near["changed"] and near["iterations"] > 0
    assert GaussianCopula(x).dim == 3
    assert StudentTCopula(x.tolist(), 4.0).dim == 3
    # The closed form of the Rust test: the entries keep their signs at
    # c = (1 - floor) / 2, and six of them move by 0.9 - c.
    c = (1.0 - 1e-8) / 2.0
    assert np.abs(x - np.where(np.eye(3) == 1.0, 1.0, c * np.sign(INDEFINITE))).max() < 1e-10
    assert near["min_eigenvalue_before"] == pytest.approx(-0.8, abs=1e-14)
    assert near["min_eigenvalue_after"] == pytest.approx(1e-8, abs=1e-10)
    assert near["min_eigenvalue_after"] == pytest.approx(np.linalg.eigvalsh(x)[0], abs=1e-14)
    given = np.array(INDEFINITE)
    assert near["distance"] == pytest.approx(np.linalg.norm(x - given), abs=1e-15)
    assert near["distance"] == pytest.approx(math.sqrt(6.0) * (0.9 - c), abs=1e-10)
    assert near["max_change"] == pytest.approx(np.abs(x - given).max(), abs=1e-15)


def test_a_valid_matrix_comes_back_as_it_was():
    near = nearest_correlation(INDEFINITE)
    again = nearest_correlation(near["matrix"])
    assert not again["changed"] and again["iterations"] == 0 and again["converged"]
    assert again["distance"] == 0.0 and again["max_change"] == 0.0
    assert (again["matrix"] == near["matrix"]).all()


def test_the_result_is_at_any_floor_and_is_not_moved_again():
    # The iterate ends below its floor by about the floor times the
    # tolerance, which is more than rounding under a large floor, and is
    # brought to it: left there, a result under a floor of 0.5 was moved
    # again when it was given back.
    for floor in (1e-3, 0.5, 0.9):
        near = nearest_correlation(INDEFINITE, min_eigenvalue=floor)
        assert near["converged"]
        assert near["min_eigenvalue_after"] == pytest.approx(floor, abs=1e-14)
        again = nearest_correlation(near["matrix"], min_eigenvalue=floor)
        assert not again["changed"] and again["iterations"] == 0


def test_entries_far_outside_the_unit_interval_still_give_a_valid_matrix():
    # The answer has 1 - floor beside the diagonal. The iteration rounds the
    # floor away beside entries of 1e8, and the result is at it all the same.
    near = nearest_correlation([[1.0, 1e8], [1e8, 1.0]])
    assert near["converged"]
    assert near["matrix"][0, 1] == pytest.approx(1.0 - 1e-8, abs=1e-14)
    assert near["min_eigenvalue_after"] == pytest.approx(1e-8, abs=1e-14)
    assert GaussianCopula(near["matrix"]).dim == 2


def test_an_array_that_is_not_symmetric_is_measured_as_it_was_given():
    a = np.array([[1.0, 0.5, 0.2], [0.3, 1.0, 0.1], [0.4, 0.3, 1.0]])
    near = nearest_correlation(a)
    assert np.abs(near["matrix"] - (a + a.T) / 2.0).max() < 1e-15
    assert near["distance"] == pytest.approx(math.sqrt(0.06), abs=1e-14)
    assert near["iterations"] == 1


def test_a_diagonal_that_is_not_one_is_set_to_one():
    # Setting the diagonal to 1 already gives a positive definite matrix, so
    # the entry beside it stays, whatever the diagonal was: the iteration
    # starts from a unit diagonal, and one sweep finds nothing to change.
    for diagonal in (1.3, -2.0, -1500.0):
        near = nearest_correlation([[diagonal, 0.5], [0.5, diagonal]])
        assert near["converged"] and near["iterations"] == 1
        assert (near["matrix"] == np.array([[1.0, 0.5], [0.5, 1.0]])).all()
        assert near["max_change"] == abs(diagonal - 1.0)
        assert near["min_eigenvalue_before"] == pytest.approx(diagonal - 0.5, rel=1e-14)


def test_the_sweep_limit_is_reported_and_is_not_an_error():
    near = nearest_correlation(INDEFINITE, max_iterations=2)
    assert not near["converged"] and near["iterations"] == 2
    assert (np.diag(near["matrix"]) == 1.0).all()


def test_invalid_arguments_are_value_errors():
    good = [[1.0, 0.5], [0.5, 1.0]]
    with pytest.raises(ValueError, match="square"):
        nearest_correlation([[1.0, 0.5, 0.1], [0.5, 1.0, 0.2]])
    with pytest.raises(ValueError, match="non-empty"):
        nearest_correlation([])
    with pytest.raises(ValueError, match="finite"):
        nearest_correlation([[1.0, float("nan")], [0.5, 1.0]])
    for floor in (-1e-12, 1.0):
        with pytest.raises(ValueError, match="min_eigenvalue"):
            nearest_correlation(good, min_eigenvalue=floor)
    for tolerance in (0.0, 1.0):
        with pytest.raises(ValueError, match="tolerance"):
            nearest_correlation(good, tolerance=tolerance)
    with pytest.raises(ValueError, match="max_iterations"):
        nearest_correlation(good, max_iterations=0)
    with pytest.raises(TypeError):
        nearest_correlation(good, 1e-8)
