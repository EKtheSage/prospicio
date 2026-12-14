"""Pairwise cessions, validation and documents (#1401)."""
import json

import pytest

from prospicio.reinsurance import Layer, Tower


def test_two_independent_pairs():
    q = Layer.quota_share
    layers = [q("X", 0.5), q("A", 0.1), q("Y", 0.25), q("B", 0.1)]
    edges = [("X", "A"), ("Y", "B")]
    t = Tower.inuring_graph(layers, edges[::-1])
    assert t.layer_names == ["X", "Y", "A", "B"]
    assert t.stages == [0, 0, 1, 1]
    assert t.inures_to == edges
    assert t.ceded([100.0]) == [50.0, 25.0, 5.0, 7.5]
    assert json.loads(t.to_json())["format_version"] == 15
    back = Tower.from_json(t.to_json())
    assert back.inures_to == edges
    assert back.ceded([100.0]) == t.ceded([100.0])
    assert Tower(layers).inures_to is None
    assert Tower.inuring_graph(layers, []).inures_to == []
    with pytest.raises(ValueError, match="cycle"):
        Tower.inuring_graph(layers, [("X", "A"), ("A", "X")])
    with pytest.raises(ValueError, match="unknown"):
        Tower.inuring_graph(layers, [("A", "Z")])
