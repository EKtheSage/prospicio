"""Reopen Rust and Python runs without rebuilding their provenance (#1389)."""

import json

import numpy as np
import pytest

from helpers import VALIDATION
from prospicio.aggregate import EventSet, simulate_events
from prospicio.distributions import Lognormal, Poisson, PredictiveDistribution
from prospicio.reinsurance import Layer, Tower

REFERENCE = VALIDATION / "reference"


def round_trips(original, tmp_path):
    path = tmp_path / "stored years.arrow"
    original.write_ipc(path)
    cls = type(original)
    saved = original.to_json()
    copies = (cls.read_ipc(str(path)), cls.from_json(saved))
    for back in copies:
        assert back.to_json() == saved
        if cls is EventSet:
            # Equality of floats alone would not distinguish -0 from +0.
            assert back == original
            for a, b in zip(back.to_numpy(), original.to_numpy()):
                assert a.tobytes() == b.tobytes()
        else:
            assert back.provenance() == original.provenance()
            assert back.components() == original.components()
            assert np.asarray(back.draw_matrix()).tobytes() == np.asarray(
                original.draw_matrix()
            ).tobytes()
    return copies


def test_rust_event_set_keeps_years_occurrences_and_aggregate(tmp_path):
    years = EventSet.read_ipc(REFERENCE / "rust_event_set_v1.arrow")
    for e in round_trips(years, tmp_path):
        assert e.seed == 2**53 + 1
        losses, offsets = e.to_numpy()
        assert offsets.tolist() == [0, 0, 3, 3, 5, 5]
        assert losses.tobytes() == np.array([60, 40, 0.1 + 0.2, -0.0, 5e-324]).tobytes()
        assert e.counts() == [0, 3, 0, 2, 0]
        assert e.times(1) == [0.125, 0.125, 0.9]
        assert np.signbit(e.times(3)[0])
        assert e.sums_insured(1) == [70, 80, 1]
        assert e.occurrence_ids(1) == [17, 17, None]
        assert e.occurrence_ids(3) == [None, 2**53 - 1]
        assert e.occurrence_losses(1) == [100, 0.1 + 0.2]
        assert e.labels(1) == {
            "class": ["property", "marine", "property"],
            "peril": ["wind", "wind", "flood"],
        }
        assert e.aggregate_part_labels == [["property", ""], ["liability", ""]]
        assert e.aggregate_part(2) == [5, 6]
        assert np.signbit(e.aggregate_part(3)[1])
        record = json.loads(e.to_json())
        assert record["versions"] == [
            ["prospicio-prob", "0.6.0"],
            ["prospicio-aggregate", "0.6.0"],
        ]
        assert record["samplers"] == [["gamma", "marsaglia-tsang/2026-10"]]
        assert record["stream_scheme"] == "chacha20/sim-index/v1"
        assert record["input_hash"] == "blake3:ab"


def test_rust_distribution_keeps_typed_keys_draw_order_and_provenance(tmp_path):
    pd = PredictiveDistribution.read_ipc(REFERENCE / "rust_predictive_distribution_v1.arrow")
    expected = np.array([[-0.0, 0.1 + 0.2], [5e-324, -2.5], [1e300, -3.0]])
    for back in round_trips(pd, tmp_path):
        assert back.dims == ["line", "origin", "term"]
        assert back.components() == [("motor", "2019", -1), ("home", "2020Q2", 3)]
        assert np.asarray(back.draw_matrix()).shape == (3, 2)
        assert np.asarray(back.draw_matrix()).tobytes() == expected.tobytes()
        doc = json.loads(back.to_json())
        assert doc["components"][1][1] == {"period": {"start": "2020-04", "grain": "Q"}}
        p = back.provenance()
        assert p["model"] == "collective"
        assert p["parameters"][:2] == [("layer", "1m xs 1m"), ("layer", "2m xs 2m")]
        assert p["build"] == "git:" + "a" * 40
        assert p["seed"] == 18446744073709551557
        assert p["versions"][0] == ("prospicio-prob", "0.6.0")
        assert p["samplers"] == [("gamma", "marsaglia-tsang/2026-10")]
        assert p["input_hash"].startswith("blake3:ed7cae0b")


@pytest.mark.parametrize("version", [1, 2, 3])
def test_saved_event_documents_can_move_to_ipc(version, tmp_path):
    text = (REFERENCE / "artifacts" / f"event_set_v{version}.json").read_text("utf-8")
    original = json.loads(text)
    back, _ = round_trips(EventSet.from_json(text), tmp_path)
    saved = json.loads(back.to_json())
    assert back.seed == int(original["seed"])
    for key in ("stream_scheme", "samplers", "versions", "input_hash", "occurrence_ids"):
        assert saved.get(key) == original.get(key)


def test_python_two_class_run_can_be_repriced_after_loading(tmp_path):
    years = simulate_events(Poisson(3.2), Lognormal.from_mean_cv(3e6, 1.5), 10_000, 11)
    classes = ["property", "marine"]
    labels = [classes[i % 2] for i in range(sum(years.counts()))]
    small_claims = PredictiveDistribution(
        ["class"], [(name,) for name in classes],
        [[150_000 + i, 70_000 + i % 100] for i in range(years.n_sims)],
    )
    years = years.with_uniform_times().with_labels({"class": labels}).with_aggregate_part(small_claims)
    tower = Tower([Layer("5x5", 5e6, 5e6, reinstatements=1), Layer.quota_share("QS", 0.15)])
    expected = tower.apply(years).to_json()
    for reopened in round_trips(years, tmp_path):
        assert tower.apply(reopened).to_json() == expected


def test_python_files_preserve_empty_years_and_optional_fields(tmp_path):
    empty = EventSet.from_years([[], []], seed=2**64 - 1)
    insured = EventSet.from_years(
        [[-0.0, 5e-324], [], [0.1 + 0.2]],
        sums_insured=[[1.0, 1.0], [], [2.0]],
        times=[[0.0, 0.75], [], [1.0]],
    ).with_occurrence_ids([None, None, None])
    for run in (empty, insured, insured.totals()):
        round_trips(run, tmp_path)


@pytest.mark.parametrize(
    "cls,wrong",
    [
        (EventSet, "rust_predictive_distribution_v1.arrow"),
        (PredictiveDistribution, "rust_event_set_v1.arrow"),
    ],
)
def test_bad_files_are_python_exceptions(cls, wrong, tmp_path):
    path = tmp_path / "missing.arrow"
    with pytest.raises(OSError):
        cls.read_ipc(path)
    path.write_bytes(b"broken IPC file")
    with pytest.raises(ValueError):
        cls.read_ipc(path)
    with pytest.raises(ValueError):
        cls.read_ipc(REFERENCE / wrong)
    with pytest.raises(ValueError):
        cls.from_json("{}")
    valid = "rust_event_set_v1.arrow" if cls is EventSet else "rust_predictive_distribution_v1.arrow"
    run = cls.read_ipc(REFERENCE / valid)
    with pytest.raises(OSError):
        run.write_ipc(tmp_path / "missing" / "run.arrow")
