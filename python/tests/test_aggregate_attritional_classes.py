"""Attritional losses by class and each simulation's paid pattern (#1344),
the twin of validation/tests/aggregate_attritional_classes.rs."""

import pytest

from prospicio.aggregate import EventSet, attritional_losses
from prospicio.distributions import Affine, Gamma, Lognormal, PredictiveDistribution
from prospicio.pricing import CashflowTerms, CollateralRequirement, paid_patterns_by_class
from prospicio.risk import GaussianCopula, simulate

NAMES = ["motor", "property", "liability"]
PREMIUMS = [500.0, 200.0, 300.0]
CORRELATION = [[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]]


def ratios():
    return [
        Lognormal.from_mean_cv(0.65, 0.08),
        Lognormal.from_mean_cv(0.5, 0.3),
        Gamma.from_mean_cv(0.7, 0.15),
    ]


def test_three_classes_under_a_gaussian_copula_are_simulate_bit_for_bit():
    copula = GaussianCopula(CORRELATION)
    losses = attritional_losses(NAMES, PREMIUMS, ratios(), 5_000, 1344, copula=copula)
    # The reference: the loss ratios scaled by the premiums, through
    # risk.simulate on the same copula and random number seed.
    scaled = [Affine(r, scale=p) for r, p in zip(ratios(), PREMIUMS)]
    keys = [(name,) for name in NAMES]
    direct = simulate(copula, scaled, 5_000, 1344, keys=keys, dims=["class"])
    assert losses.draw_matrix() == direct.draw_matrix()
    assert losses.dims == ["class"]
    assert losses.components() == keys

    # The provenance: the model, the premiums, the copula and the random
    # number seed.
    p = losses.provenance()
    parameters = dict(p["parameters"])
    assert p["model"] == "attritional_losses" and p["seed"] == 1344
    assert parameters["class:motor"].startswith("premium 500, loss ratio {")
    assert parameters["class:property"].startswith("premium 200, loss ratio {")
    assert parameters["class:liability"].startswith("premium 300, loss ratio {")
    assert '"family":"gamma"' in parameters["class:liability"]
    # The copula is recorded by its document, the family and the factor.
    assert parameters["copula"] == copula.to_json()

    # Other premiums are other inputs; another random number seed is not.
    def input_hash(premiums, seed):
        pd = attritional_losses(NAMES, premiums, ratios(), 50, seed, copula=copula)
        return pd.provenance()["input_hash"]

    assert input_hash(PREMIUMS, 1) == p["input_hash"]
    assert input_hash([500.0, 200.0, 301.0], 1344) != p["input_hash"]
    # Another correlation is another input.
    weaker = GaussianCopula([[1.0, 0.5, 0.2], [0.5, 1.0, 0.1], [0.2, 0.1, 1.0]])
    other = attritional_losses(NAMES, PREMIUMS, ratios(), 50, 1344, copula=weaker)
    assert other.provenance()["input_hash"] != p["input_hash"]


def test_without_a_copula_the_classes_are_independent_inverse_transforms():
    losses = attritional_losses(NAMES, PREMIUMS, ratios(), 20_000, 7)
    assert dict(losses.provenance()["parameters"])["copula"] == "independent"
    # Each class's mean is its premium times its expected loss ratio:
    # 325, 100 and 210, within five standard errors (sd / sqrt(20,000)).
    for name, mean, cv in zip(NAMES, [325.0, 100.0, 210.0], [0.08, 0.3, 0.15]):
        se = mean * cv / 20_000**0.5
        assert abs(losses.marginal((name,)).mean() - mean) < 5.0 * se
    # One column per class is what an event set's aggregate part takes.
    events = EventSet.from_years([[] for _ in range(20_000)], seed=7).with_aggregate_part(losses)
    assert events.totals().mean() == pytest.approx(losses.mean(), rel=1e-12)


def test_bad_classes_are_refused():
    one = [Lognormal.from_mean_cv(0.6, 0.1)]
    with pytest.raises(ValueError, match="at least one class"):
        attritional_losses([], [], [], 10, 1)
    with pytest.raises(ValueError, match="one of each per class"):
        attritional_losses(["a", "b"], [1.0], one, 10, 1)
    with pytest.raises(ValueError, match='two classes are named "a"'):
        attritional_losses(["a", "a"], [1.0, 2.0], one * 2, 10, 1)
    with pytest.raises(ValueError, match="premium"):
        attritional_losses(["a"], [0.0], one, 10, 1)
    with pytest.raises(ValueError, match="a class needs a name"):
        attritional_losses([""], [1.0], one, 10, 1)
    with pytest.raises(ValueError, match="dimension 3 for 1 classes"):
        attritional_losses(["a"], [1.0], one, 10, 1, copula=GaussianCopula(CORRELATION))
    with pytest.raises(TypeError):
        attritional_losses(["a"], [1.0], one, 10, 1, copula="gaussian")


def two_classes(rows):
    return PredictiveDistribution(["class"], [("motor",), ("liability",)], rows)


PATTERNS = {"motor": [0.5, 1.0], "liability": [0.2, 1.0]}


def test_two_classes_blend_to_the_hand_calculation():
    # A simulation with loss in one class pays by that class. Losses of 100
    # and 100 pay (100 * 0.5 + 100 * 0.2) / 200 = 0.35 in the first month.
    # No loss at all takes the fallback weights 3 and 1:
    # (3 * 0.5 + 1 * 0.2) / 4 = 0.425.
    losses = two_classes([[100.0, 0.0], [0.0, 50.0], [100.0, 100.0], [0.0, 0.0]])
    paid = paid_patterns_by_class(losses, PATTERNS, [3.0, 1.0])
    assert paid[:3] == [[0.5, 1.0], [0.2, 1.0], [0.35, 1.0]]
    assert paid[3] == pytest.approx([0.425, 1.0], abs=1e-15)
    # The patterns go by their names, not their order, and the weights by
    # the order of the patterns.
    swapped = {"liability": [0.2, 1.0], "motor": [0.5, 1.0]}
    assert paid_patterns_by_class(losses, swapped, [1.0, 3.0]) == paid
    # Another name for the dimension.
    by_lob = PredictiveDistribution(["lob"], [("motor",), ("liability",)], [[100.0, 100.0]])
    assert paid_patterns_by_class(by_lob, PATTERNS, [1.0, 1.0], dim="lob") == [[0.35, 1.0]]


def test_a_deal_paid_by_the_blend_pays_what_its_classes_pay():
    # Motor with premium 60 pays over 3 months, liability with premium 40
    # over 12: the deal's claims paid each month are the two classes' added.
    def ramp(months):
        return [min((t + 1) / months, 1.0) for t in range(12)]

    def deal(premium, paid):
        req = CollateralRequirement({"outstanding": 1.0})
        return CashflowTerms(premium, 12, [1.0] * 12, ramp(6), paid, req)

    rows = [[45.0, 10.0], [0.0, 70.0], [30.0, 30.0], [0.0, 0.0]]
    patterns = {"motor": ramp(3), "liability": ramp(12)}
    paid = paid_patterns_by_class(two_classes(rows), patterns, [60.0, 40.0])
    whole = deal(100.0, ramp(3))
    u = [(a + b) / 100.0 for a, b in rows]
    together = whole.run(u, paid_patterns=paid)
    motor = deal(60.0, ramp(3)).run([a / 60.0 for a, _ in rows])
    liability = deal(40.0, ramp(12)).run([b / 40.0 for _, b in rows])
    for j in range(len(rows)):
        for t in range(12):
            added = motor.flows[j][t] + liability.flows[j][t]
            assert together.flows[j][t] == pytest.approx(added, abs=1e-12)


def test_bad_patterns_are_refused():
    losses = two_classes([[100.0, 50.0]])
    with pytest.raises(ValueError, match='"liability" of the losses has no pattern'):
        paid_patterns_by_class(losses, {"motor": [0.5, 1.0]}, [1.0])
    with pytest.raises(ValueError, match='"marine", which is no class'):
        paid_patterns_by_class(losses, {**PATTERNS, "marine": [0.1, 1.0]}, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="one positive length"):
        paid_patterns_by_class(losses, {**PATTERNS, "liability": [0.2, 0.6, 1.0]}, [1.0, 1.0])
    with pytest.raises(ValueError, match="all zero"):
        paid_patterns_by_class(losses, PATTERNS, [0.0, 0.0])
    with pytest.raises(ValueError, match="1 fallback weights for 2 class patterns"):
        paid_patterns_by_class(losses, PATTERNS, [1.0])
    with pytest.raises(ValueError, match='no dimension "lob"'):
        paid_patterns_by_class(losses, PATTERNS, [1.0, 1.0], dim="lob")
    negative = two_classes([[100.0, -1.0]])
    with pytest.raises(ValueError, match='class "liability" has a loss of -1'):
        paid_patterns_by_class(negative, PATTERNS, [1.0, 1.0])
