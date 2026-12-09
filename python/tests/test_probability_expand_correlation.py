"""A correlation matrix between classes expanded to their members (#1342),
the twin of validation/tests/probability_expand_correlation.rs."""

import numpy as np
import pytest

from prospicio.risk import GaussianCopula, expand_correlation, nearest_correlation

CLASSES = [[1.0, 0.3], [0.3, 1.0]]


def test_two_classes_and_three_members_by_hand():
    # The members are in classes 0, 0 and 1, with 0.5 between two members of
    # one class: the first two have 0.5, and each has 0.3 with the third.
    expanded = expand_correlation(CLASSES, [0, 0, 1], 0.5)
    x = expanded["matrix"]
    assert isinstance(x, np.ndarray) and x.shape == (3, 3) and x.dtype == np.float64
    assert x.tolist() == [[1.0, 0.5, 0.3], [0.5, 1.0, 0.3], [0.3, 0.3, 1.0]]
    assert expanded["is_positive_definite"] is True
    assert expanded["defect"] is None
    assert set(expanded) == {"matrix", "is_positive_definite", "defect"}
    assert GaussianCopula(x).dim == 3


def test_within_is_one_value_or_one_per_class():
    # The class of one member has a value that is not used.
    for within in ([0.5, -1.0], np.array([0.5, 1.0]), (0.5, 0.0)):
        expanded = expand_correlation(CLASSES, [0, 0, 1], within)
        assert expanded["matrix"].tolist() == [[1.0, 0.5, 0.3], [0.5, 1.0, 0.3], [0.3, 0.3, 1.0]]
        assert expanded["is_positive_definite"]
    # The classes as an array, the members as an array of integers in
    # another order, and a value per class.
    expanded = expand_correlation(np.array(CLASSES), np.array([1, 0, 1, 0]), [0.5, 0.2])
    want = [[1.0, 0.3, 0.2, 0.3], [0.3, 1.0, 0.3, 0.5], [0.2, 0.3, 1.0, 0.3], [0.3, 0.5, 0.3, 1.0]]
    assert expanded["matrix"].tolist() == want
    assert expanded["is_positive_definite"]


def test_one_member_per_class_returns_the_class_matrix():
    classes = np.array([[1.0, 0.45, -0.2], [0.45, 1.0, 0.35], [-0.2, 0.35, 1.0]])
    expanded = expand_correlation(classes, [0, 1, 2], 1.0)
    assert (expanded["matrix"] == classes).all()
    assert expanded["is_positive_definite"] and expanded["defect"] is None


def test_a_matrix_that_is_not_positive_definite_is_reported_and_can_be_repaired():
    # Two classes of two members, 0.1 within a class and 0.9 between them:
    # the reduced matrix [[1.1, 1.8], [1.8, 1.1]] has the eigenvalue -0.7.
    bad = expand_correlation([[1.0, 0.9], [0.9, 1.0]], [0, 0, 1, 1], 0.1)
    assert bad["is_positive_definite"] is False
    assert "reduced matrix" in bad["defect"]
    assert np.linalg.eigvalsh(bad["matrix"]) == pytest.approx([-0.7, 0.9, 0.9, 2.9], abs=1e-14)
    with pytest.raises(ValueError, match="positive definite"):
        GaussianCopula(bad["matrix"])
    near = nearest_correlation(bad["matrix"])
    assert near["changed"] and near["converged"]
    assert GaussianCopula(near["matrix"]).dim == 4


def test_each_reason():
    one = expand_correlation(CLASSES, [0, 0, 1], 1.0)
    assert not one["is_positive_definite"]
    assert one["defect"] == (
        "the within-class correlation of a class of 2 members is 1, "
        "so two of its members are one variable"
    )
    low = expand_correlation([[1.0]], [0, 0, 0], -0.6)
    assert not low["is_positive_definite"]
    assert low["defect"] == (
        "the within-class correlation -0.6 is too low for a class of 3 members: "
        "it must be above -1 / 2"
    )
    strong = expand_correlation([[1.0, 0.9], [0.9, 1.0]], [0, 0, 1, 1], [0.1, 0.1])
    assert strong["defect"] == (
        "the correlations between classes are too strong for those within the classes, "
        "or for one another: the reduced matrix over the classes is not positive definite"
    )


def test_invalid_arguments():
    with pytest.raises(ValueError, match="square"):
        expand_correlation([[1.0, 0.3, 0.1], [0.3, 1.0, 0.2]], [0, 1], 0.5)
    with pytest.raises(ValueError, match="non-empty"):
        expand_correlation([], [0], 0.5)
    with pytest.raises(ValueError, match="symmetric"):
        expand_correlation([[1.0, 0.3], [0.2, 1.0]], [0, 1], 0.5)
    with pytest.raises(ValueError, match="diagonal must be 1"):
        expand_correlation([[0.9, 0.3], [0.3, 1.0]], [0, 1], 0.5)
    with pytest.raises(ValueError, match="finite"):
        expand_correlation([[1.0, float("nan")], [0.3, 1.0]], [0, 1], 0.5)
    with pytest.raises(ValueError, match=r"entries must be in \[-1, 1\]"):
        expand_correlation([[1.0, 1.5], [1.5, 1.0]], [0, 1], 0.5)
    # An index at or above the number of classes, or below zero.
    with pytest.raises(ValueError, match="class indices must be below n_classes"):
        expand_correlation(CLASSES, [0, 2], 0.5)
    with pytest.raises(ValueError, match="count from zero"):
        expand_correlation(CLASSES, [0, -1], 0.5)
    with pytest.raises(ValueError, match="at least one member"):
        expand_correlation(CLASSES, [], 0.5)
    with pytest.raises(TypeError):
        expand_correlation(CLASSES, [0.0, 1.0], 0.5)
    # One value per class, each in [-1, 1].
    with pytest.raises(ValueError, match="one value per class"):
        expand_correlation(CLASSES, [0, 1], [0.5, 0.5, 0.5])
    for bad in (1.5, float("nan"), [0.5, -1.5]):
        with pytest.raises(ValueError, match="within"):
            expand_correlation(CLASSES, [0, 1], bad)
    # Neither a number nor a sequence of numbers: the error names within,
    # also when it is a sequence that holds something that is not a number.
    for bad in ("0.5", [0.5, None], ["a", "b"], {"a": 0.5}, None):
        with pytest.raises(TypeError, match="within must be a number or a sequence of numbers"):
            expand_correlation(CLASSES, [0, 1], bad)
