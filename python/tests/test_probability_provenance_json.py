"""The provenance record as a JSON document of its own (#1321): it reads back
to the dict ``provenance()`` returns, the random number seed stays exact
above 2^53, and a bad document is refused; the twin of
``R/prospicio/tests/test-probability-provenance-json.R``."""

import json

import pytest
from prospicio.aggregate import attritional_losses
from prospicio.distributions import Lognormal, PredictiveDistribution, provenance_from_json


def test_a_record_reads_back_to_the_dict_provenance_returns():
    plain = PredictiveDistribution(["line"], [("A",), ("B",)], [[1.0, 2.0], [3.0, 4.5]])
    simulated = attritional_losses(
        ["motor", "home"], [500.0, 200.0], [Lognormal.from_mean_cv(0.65, 0.1)] * 2, 10, 1344
    )
    for pd in [plain, simulated]:
        text = pd.provenance_to_json()
        assert provenance_from_json(text) == pd.provenance()
        doc = json.loads(text)
        assert doc["format"] == "risk_rs.provenance" and doc["format_version"] == 1
    assert provenance_from_json(simulated.provenance_to_json())["seed"] == 1344


def document(**keys):
    doc = {
        "format": "risk_rs.provenance",
        "format_version": 1,
        "model": "collective",
        "parameters": [["layer", "1m xs 1m"], ["layer", "2m xs 2m"]],
        "versions": [["prospicio-prob", "0.6.0"]],
    }
    doc.update(keys)
    return json.dumps(doc)


def test_the_random_number_seed_is_exact_and_every_pair_is_kept():
    p = provenance_from_json(document(seed="18446744073709551615"))
    assert p["seed"] == 2**64 - 1
    p = provenance_from_json(document(seed=str(2**53 + 1)))
    assert p["seed"] == 2**53 + 1
    assert p["parameters"] == [("layer", "1m xs 1m"), ("layer", "2m xs 2m")]
    assert p["samplers"] is None and p["stream_scheme"] is None and p["input_hash"] is None


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        document(format="risk_rs.predictive_distribution"),
        document(format_version=0),
        document(format_version=2),
        document(seed=-42),
        document(seed="042"),
        document(samplers=[["gamma", "a"], ["beta", "b"]]),
        document(parameters=[["n_sims", 10000]]),
    ],
)
def test_a_bad_document_is_refused(text):
    with pytest.raises(ValueError, match="provenance JSON"):
        provenance_from_json(text)
