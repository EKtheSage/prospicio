"""Tower and investor simulations retain every stream through the book."""

import pickle

import pytest

from prospicio.aggregate import EventSet
from prospicio.distributions import PredictiveDistribution
from prospicio.pricing import DealBook, DealRun
from prospicio.reinsurance import Layer, Tower
from prospicio.risk import iman_conover


def test_saved_book_keeps_the_tower_streams_on_both_sides(tmp_path):
    a = EventSet.from_years([[6.0], [8.0]], seed=17)
    b = EventSet.from_years([[4.0], [2.0]], seed=2**64 - 1)
    cover = Tower([Layer("cat", 10.0, 3.0, premium=1.0)])
    result = cover.apply(a.merge(b))
    buyer = DealRun.from_outwards("fund", cover, result, 10.0)
    seller = DealRun.from_tower("cover", cover, result, "cat")
    for deal in (buyer, seller):
        saved = pickle.loads(pickle.dumps(deal)).with_patterns([1.0], [1.0], [1.0])
        book = DealBook.from_json(DealBook([saved]).to_json())
        for table in (book.amounts(), book.calendar(2026)):
            assert table.provenance()["sources"] == result.provenance()["sources"]
            path = tmp_path / "output.arrow"
            table.write_ipc(path)
            copy = PredictiveDistribution.read_ipc(path)
            assert copy.provenance() == table.provenance()
            assert copy.draw_matrix() == table.draw_matrix()


@pytest.mark.parametrize("grouped", [False, True], ids=["components", "groups"])
def test_reusing_a_rank_key_after_saving_a_book_is_detected(grouped):
    def book(a, b):
        values = [[float(v)] for v in range(1, 33)]
        base = PredictiveDistribution.join(
            [("a", EventSet.from_years(values, seed=a).totals()),
             ("b", EventSet.from_years(values, seed=b).totals())], "line"
        )
        target = [[1.0, 0.5], [0.5, 1.0]]
        ranked = (
            base.reorder_groups("line", target, 99)
            if grouped
            else iman_conover(base, target, seed=99)
        )
        tower = Tower([Layer.stop_loss("annual", 10, 5)])
        result = tower.apply_aggregate(ranked)
        run = DealRun.from_tower("annual", tower, result, "annual")
        return DealBook.from_json(DealBook([run]).to_json()).amounts()

    with pytest.raises(ValueError, match="reuses seed 99"):
        PredictiveDistribution.join([("x", book(17, 55)), ("y", book(18, 54))], "portfolio")
