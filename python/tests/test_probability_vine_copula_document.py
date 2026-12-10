"""The saved document of the vine copulas (#1318)."""

import json

import pytest

from prospicio.risk import PairCopula, RVineCopula, VineCopula, copula_from_json

MATRIX = [
    [2, 2, 4, 5, 5],
    [3, 4, 5, 4, 0],
    [4, 5, 2, 0, 0],
    [5, 3, 0, 0, 0],
    [1, 0, 0, 0, 0],
]


def pairs():
    return [
        [
            PairCopula("student", 0.5, nu=4.0),
            PairCopula("clayton", 1.2, 180),
            PairCopula("frank", 3.0),
        ],
        [PairCopula("independence"), PairCopula("gumbel", 1.4, 90)],
        [PairCopula("gaussian", -0.3)],
    ]


def r_vine(trees):
    g = PairCopula("gaussian", 0.4)
    every = [
        [PairCopula("gumbel", 1.6), PairCopula("student", 0.3, nu=6.0),
         PairCopula("clayton", 0.8, 270), g],
        [PairCopula("frank", 1.9), PairCopula("joe", 1.4, 180), PairCopula("independence")],
        [g, g],
        [g],
    ]
    return RVineCopula(MATRIX, every[:trees])


@pytest.mark.parametrize("kind,name", [("c", "canonical"), ("d", "drawable")])
def test_a_c_or_d_vine_reloads_as_itself(kind, name):
    for trees in (3, 1):
        v = VineCopula(kind, [2, 0, 3, 1], pairs()[:trees])
        text = v.to_json()
        doc = json.loads(text)
        assert doc["family"] == "vine"
        assert doc["kind"] == name
        assert doc["order"] == [2, 0, 3, 1]
        assert doc["trunc_level"] == trees
        back = copula_from_json(text)
        assert type(back) is VineCopula
        assert back.kind == kind
        assert back.order == v.order
        assert back.to_json() == text
        assert back.sample(25, seed=3) == v.sample(25, seed=3)


@pytest.mark.parametrize("trees", [4, 2])
def test_an_r_vine_reloads_full_or_truncated(trees):
    v = r_vine(trees)
    text = v.to_json()
    doc = json.loads(text)
    assert doc["family"] == "r_vine"
    assert doc["matrix"] == v.matrix
    assert doc["trunc_level"] == trees
    assert doc["pairs"][0][1] == {"family": "student", "parameter": 0.3, "rotation": 0, "nu": 6.0}
    back = copula_from_json(text)
    assert type(back) is RVineCopula
    assert back.trunc_level == trees
    assert back.matrix == v.matrix
    assert back.to_json() == text
    assert back.sample(25, seed=3) == v.sample(25, seed=3)


def test_a_bad_vine_document_is_a_value_error():
    good = json.loads(r_vine(2).to_json())
    for change in (
        {"trunc_level": 3},
        {"matrix": [[2, 2], [1, 0]]},
        {"family": "vine"},
    ):
        with pytest.raises(ValueError):
            copula_from_json(json.dumps({**good, **change}))
    # A rotation of 90 on a Gaussian pair.
    rotated = json.loads(json.dumps(good))
    rotated["pairs"][0][3]["rotation"] = 90
    with pytest.raises(ValueError, match="rotation"):
        copula_from_json(json.dumps(rotated))
    with pytest.raises(ValueError, match="trunc_level"):
        copula_from_json(json.dumps({**good, "trunc_level": 1}))
