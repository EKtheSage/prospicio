"""The saved document of the copulas (#1317)."""

import json
import pickle

import pytest

from prospicio.risk import (
    ArchimedeanCopula,
    GaussianCopula,
    NestedArchimedeanCopula,
    StudentTCopula,
    copula_from_json,
)

R = [
    [1.0, 0.45, 0.2, -0.1],
    [0.45, 1.0, 0.35, 0.15],
    [0.2, 0.35, 1.0, 0.3],
    [-0.1, 0.15, 0.3, 1.0],
]


def copulas():
    return [
        GaussianCopula(R),
        StudentTCopula(R, 5.5),
        ArchimedeanCopula("clayton", 2.3, 3),
        ArchimedeanCopula("joe", 2.9, 3),
        NestedArchimedeanCopula("gumbel", (1.5, [0, (2.5, [1, (4.0, [2, 3])])])),
    ]


@pytest.mark.parametrize("copula", copulas(), ids=lambda c: type(c).__name__)
def test_a_copula_reloads_to_the_same_class_and_draws(copula):
    text = copula.to_json()
    back = copula_from_json(text)
    assert type(back) is type(copula)
    assert back.dim == copula.dim
    assert back.to_json() == text
    assert back.sample(25, seed=3) == copula.sample(25, seed=3)
    assert json.loads(text)["format"] == "risk_rs.copula"
    assert json.loads(text)["format_version"] == 1


def test_the_document_keeps_the_factor_as_pickle_does():
    c = GaussianCopula(R)
    doc = json.loads(c.to_json())
    assert doc["family"] == "gaussian"
    assert doc["dim"] == 4
    assert len(doc["factor"]) == 16
    assert "correlation" not in doc
    assert pickle.loads(pickle.dumps(c)).to_json() == c.to_json()


def test_a_correlation_document_is_read_through_the_constructor():
    text = json.dumps(
        {
            "format": "risk_rs.copula",
            "format_version": 1,
            "family": "student_t",
            "dim": 4,
            "nu": 5.5,
            "correlation": [x for row in R for x in row],
        }
    )
    back = copula_from_json(text)
    assert isinstance(back, StudentTCopula)
    assert back.sample(10, seed=1) == StudentTCopula(R, 5.5).sample(10, seed=1)


def chain(levels):
    """A Gumbel tree `levels` nodes deep, one leaf a node, the deepest two."""
    node = (float(levels), [levels - 1, levels])
    for k in range(levels - 1, 0, -1):
        node = (float(k), [k - 1, node])
    return NestedArchimedeanCopula("gumbel", node)


def test_a_tree_deeper_than_the_reader_takes_is_not_written():
    c = chain(63)
    back = copula_from_json(c.to_json())
    assert back.to_json() == c.to_json()
    assert back.sample(5, seed=2) == c.sample(5, seed=2)
    with pytest.raises(ValueError, match="64 levels"):
        chain(64).to_json()


def test_a_bad_document_is_a_value_error():
    good = json.loads(ArchimedeanCopula("clayton", 2.0, 2).to_json())
    for change in (
        {"format_version": 0},
        {"format_version": 2},
        {"format": "risk_rs.distribution"},
        {"family": "plackett"},
        {"family": "vine"},
        {"generator": "unknown"},
        {"theta": -1.0},
    ):
        with pytest.raises(ValueError):
            copula_from_json(json.dumps({**good, **change}))
    with pytest.raises(ValueError):
        copula_from_json("not json")
