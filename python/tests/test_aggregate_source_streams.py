"""All original stream records survive repeated merges and saving."""

from prospicio.aggregate import EventSet
from prospicio.distributions import provenance_from_json


def test_merge_records_both_streams_and_preserves_duplicate_sources():
    a = EventSet.from_years([[1.0], []], seed=2**64 - 1)
    b = EventSet.from_years([[], [3.0]], seed=2**53 + 1)
    assert "sources" not in a.totals().provenance()
    draws = a.merge(b).merge(a).totals()
    record = draws.provenance()
    assert record["seed"] is None
    assert [p["seed"] for p in record["sources"]] == [2**64 - 1, 2**53 + 1, 2**64 - 1]
    assert all(p["stream_scheme"] is None for p in record["sources"])
    assert provenance_from_json(draws.provenance_to_json()) == record


def test_interchange_retains_streams_for_a_shared_occurrence(tmp_path):
    first = EventSet.from_years([[10.0], []], seed=2**64 - 1).with_occurrence_ids([7])
    second = EventSet.from_years([[12.0], []], seed=2**53 + 1).with_occurrence_ids([7])
    both = first.merge(second)
    draws = both.totals()
    original = draws.provenance()
    assert [p["seed"] for p in original["sources"]] == [2**64 - 1, 2**53 + 1]
    for data in (both, draws):
        path = tmp_path / "simulation.arrow"
        data.write_ipc(path)
        for copy in (type(data).read_ipc(path), type(data).from_json(data.to_json())):
            assert copy.to_json() == data.to_json()
            totals = copy.totals() if isinstance(copy, EventSet) else copy
            assert totals.provenance() == original


def test_shuffled_portfolios_that_share_only_rank_draws_are_dependent():
    import pytest

    from prospicio.distributions import PredictiveDistribution
    from prospicio.risk import ArchimedeanCopula, iman_conover

    def book(a, b):
        values = [[float(v)] for v in range(1, 33)]
        return PredictiveDistribution.join(
            [(label, EventSet.from_years(values, seed=key).totals())
             for label, key in (("a", a), ("b", b))], "line"
        )

    target = [[1.0, 0.4], [0.4, 1.0]]
    shuffled = book(17, 55).reorder_groups("line", target, 99)
    other = book(23, 65).reorder_groups_by_copula("line", ArchimedeanCopula("clayton", 2.0, 2), 99)
    for run in (shuffled, iman_conover(book(17, 55), target, seed=99)):
        saved = PredictiveDistribution.from_json(run.to_json())
        assert [p["seed"] for p in saved.provenance()["sources"]] == [17, 55, 99]
        with pytest.raises(ValueError, match="reuses seed 99"):
            PredictiveDistribution.join([("first", saved), ("second", other)], "portfolio")
