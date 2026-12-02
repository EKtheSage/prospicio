"""Python bindings tests for prospicio.credibility logistic credibility
panel, held-out scoring, account-level bootstrap intervals and signal check
(issue #1233)."""

import math
import pytest

from helpers import reference
from prospicio.credibility import (
    ExperiencePanel,
    PanelStandardization,
    calibration_slope,
    score_predictions,
    signal_check,
    weighted_mse,
)

# Synthetic panel matching validation/scripts/logistic_credibility_reference.py.
SYNTHETIC_ROWS = [
    ("A", 2000, 100.0, 80.0, False),
    ("A", 2001, 120.0, 0.0, True),
    ("A", 2003, 140.0, 98.0, True),
    ("A", 2004, 150.0, 105.0, False),
    ("B", 2000, 0.0, 0.0, False),
    ("B", 2001, 200.0, 120.0, True),
    ("B", 2002, 220.0, 154.0, True),
    ("B", 2003, 240.0, 168.0, True),
    ("B", 2004, 250.0, 187.5, False),
    ("C", 2002, 500.0, 325.0, False),
    ("C", 2003, 550.0, 385.0, True),
    ("C", 2004, 600.0, 468.0, False),
    ("D", 2000, 900.0, 630.0, False),
    ("D", 2001, 950.0, 712.5, True),
    ("D", 2002, 1000.0, 700.0, True),
    ("D", 2003, 1050.0, 840.0, True),
    ("D", 2004, 1100.0, 825.0, False),
    ("E", 2000, 2500.0, 1500.0, False),
    ("E", 2001, 2600.0, 1690.0, True),
    ("E", 2002, 2700.0, 1755.0, True),
    ("E", 2003, 2800.0, 1960.0, True),
    ("E", 2004, 2900.0, 2030.0, False),
    ("F", 2000, 6000.0, 4800.0, False),
    ("F", 2001, 6200.0, 5270.0, True),
    ("F", 2002, 6400.0, 5120.0, True),
    ("F", 2003, 6600.0, 5610.0, True),
    ("F", 2004, 6800.0, 5440.0, False),
]


def _make_panel(calendar_normalization: bool = False) -> ExperiencePanel:
    return ExperiencePanel(
        [r[0] for r in SYNTHETIC_ROWS],
        [r[1] for r in SYNTHETIC_ROWS],
        [r[2] for r in SYNTHETIC_ROWS],
        [r[3] for r in SYNTHETIC_ROWS],
        [r[4] for r in SYNTHETIC_ROWS],
        input="amount",
        max_lags=4,
        calendar_normalization=calendar_normalization,
        exposure_bands=3,
    )


def test_panel_lags_standardization_and_unseen_scoring():
    ref = lambda **k: reference("logistic_credibility_reference.csv", **k)
    panel = _make_panel(calendar_normalization=False)
    assert panel.n_rows == len(SYNTHETIC_ROWS)
    assert panel.input == "amount"
    assert panel.counts is None
    assert panel.max_lags == 4
    assert not panel.calendar_normalization

    # Row 2 is (A, 2003): lag 1 missing, lag 2 explicit zero, lag 3 = 2000.
    assert panel.lag_present[2] == [False, True, True, False]
    assert panel.lag_exposures.shape == (len(SYNTHETIC_ROWS), 4)
    assert math.isnan(panel.lag_ratios[2, 0])
    assert panel.lag_ratios[2, 1] == 0.0
    assert panel.lookback_exposure[2] == pytest.approx(
        ref(case="synthetic_raw", quantity="lookback_exposure", arg="A:2003"), rel=1e-11
    )
    assert panel.past_average[2] == pytest.approx(
        ref(case="synthetic_raw", quantity="past_average", arg="A:2003"), rel=1e-11
    )
    assert panel.ewma_experience(0.5)[2] == pytest.approx(
        ref(case="synthetic_raw", quantity="ewma_0.5", arg="A:2003"), rel=1e-11
    )
    assert panel.cv[2] == pytest.approx(
        ref(case="synthetic_raw", quantity="cv", arg="A:2003"), rel=1e-11
    )

    # Zero-exposure row (B, 2000) and zero-lookback row (B, 2001) branch cleanly.
    assert math.isnan(panel.log_exposure_std[4])
    assert panel.lookback_exposure[5] == 0.0
    assert math.isnan(panel.log_lookback_exposure_std[5])

    # One-lag observation (C, 2003) retained.
    assert panel.lag_count[10] == 1
    assert panel.past_average[10] == pytest.approx(
        ref(case="synthetic_raw", quantity="past_average", arg="C:2003"), rel=1e-11
    )

    # Training-only standardization constants and tercile breaks.
    std = panel.standardization
    assert isinstance(std, PanelStandardization)
    assert std.log_exposure["mean"] == pytest.approx(
        ref(case="synthetic_raw", quantity="std_log_exposure_mean", arg="train"), rel=1e-11
    )
    assert std.log_lookback_exposure["sd"] == pytest.approx(
        ref(case="synthetic_raw", quantity="std_log_lookback_sd", arg="train"), rel=1e-11
    )
    assert std.exposure_band_breaks[0] == pytest.approx(
        ref(case="synthetic_raw", quantity="tercile_break", arg="0"), rel=1e-11
    )
    assert std.exposure_band_breaks[1] == pytest.approx(
        ref(case="synthetic_raw", quantity="tercile_break", arg="1"), rel=1e-11
    )
    assert std.exposure_band_names == ["Small", "Mid", "Large"]

    # Score unseen account Z_NEW using frozen training standardization.
    unseen = panel.score_new(["Z_NEW", "Z_NEW"], [2003, 2004], [800.0, 820.0], [560.0, 615.0])
    assert unseen.is_train == [False, False]
    assert unseen.log_exposure_std[1] == pytest.approx(
        ref(case="synthetic_raw", quantity="unseen_log_exposure_std", arg="Z_NEW:2004"),
        rel=1e-11,
    )
    assert unseen.log_lookback_exposure_std[1] == pytest.approx(
        ref(case="synthetic_raw", quantity="unseen_log_lookback_std", arg="Z_NEW:2004"),
        rel=1e-11,
    )
    assert unseen.log_account_mean_exposure_std[1] == pytest.approx(
        ref(case="synthetic_raw", quantity="unseen_log_ame_std", arg="Z_NEW:2004"),
        rel=1e-11,
    )


def test_calendar_normalization_and_signal_check():
    ref = lambda **k: reference("logistic_credibility_reference.csv", **k)
    cal = _make_panel(calendar_normalization=True)
    assert cal.calendar_normalization
    assert cal.period_means[2003] == pytest.approx(
        ref(case="synthetic_cal", quantity="period_mean", arg="2003"), rel=1e-11
    )
    assert cal.past_average[2] == pytest.approx(
        ref(case="synthetic_cal", quantity="past_average", arg="A:2003"), rel=1e-11
    )

    sig = signal_check(cal, training_only=True)
    assert sig["overall"]["slope"] == pytest.approx(
        ref(case="synthetic_cal", quantity="signal_slope", arg="overall"), rel=1e-11
    )
    assert sig["overall"]["r_squared"] == pytest.approx(
        ref(case="synthetic_cal", quantity="signal_r2", arg="overall"), rel=1e-11
    )
    by_band = {b["band"]: b for b in sig["by_band"]}
    for band in ("Small", "Mid", "Large"):
        assert by_band[band]["slope"] == pytest.approx(
            ref(case="synthetic_cal", quantity="signal_slope", arg=band), rel=1e-11
        )
        assert by_band[band]["r_squared"] == pytest.approx(
            ref(case="synthetic_cal", quantity="signal_r2", arg=band), rel=1e-11
        )


def test_scoring_calibration_and_bootstrap_reproducibility():
    ref = lambda **k: reference("logistic_credibility_reference.csv", **k)
    panel = _make_panel(calendar_normalization=False)
    test_idx = [i for i, r in enumerate(SYNTHETIC_ROWS) if r[1] == 2004]
    accounts = [panel.accounts[i] for i in test_idx]
    actual = [panel.raw_ratios[i] for i in test_idx]
    predicted = [panel.past_average[i] for i in test_idx]
    exposure = [panel.exposure[i] for i in test_idx]
    bands = [panel.exposure_band_labels[i] for i in test_idx]
    baseline = [0.75] * len(test_idx)

    assert weighted_mse(actual, predicted, exposure, scale="ratio") == pytest.approx(
        ref(case="synthetic_score", quantity="wmse_ratio", arg="overall"), rel=1e-11
    )
    assert weighted_mse(actual, predicted, exposure, scale="log") == pytest.approx(
        ref(case="synthetic_score", quantity="wmse_log", arg="overall"), rel=1e-11
    )

    cal_rep = calibration_slope(actual, predicted, exposure, bands=bands)
    assert cal_rep["overall"]["slope"] == pytest.approx(
        ref(case="synthetic_score", quantity="calibration_slope", arg="overall"), rel=1e-11
    )
    cal_by_band = {b["band"]: b for b in cal_rep["by_band"]}
    for band in ("Small", "Mid", "Large"):
        assert cal_by_band[band]["slope"] == pytest.approx(
            ref(case="synthetic_score", quantity="calibration_slope", arg=band), rel=1e-11
        )

    s1 = score_predictions(
        accounts, actual, predicted, exposure, bands=bands, reference=baseline,
        n_draws=250, level=0.90, seed=48,
    )
    s2 = score_predictions(
        accounts, actual, predicted, exposure, bands=bands, reference=baseline,
        n_draws=250, level=0.90, seed=48,
    )
    assert s1 == s2
    assert s1["n_accounts"] == 6
    assert s1["overall"]["normalized_gini"]["estimate"] == pytest.approx(
        ref(case="synthetic_score", quantity="normalized_gini", arg="overall"), rel=1e-11
    )
    assert s1["overall"]["wmse"]["lower"] <= s1["overall"]["wmse"]["upper"]
    assert s1["overall"]["wmse_change_vs_reference"] is not None


def test_count_semantics_and_error_validation():
    panel = ExperiencePanel(
        ["A", "A", "B", "B"],
        [2020, 2021, 2020, 2021],
        [10.0, 20.0, 5.0, 10.0],
        [2.0, 6.0, 0.0, 3.0],
        [False, True, False, True],
        input="count",
        max_lags=3,
    )
    assert panel.input == "count"
    assert panel.counts == [2.0, 6.0, 0.0, 3.0]
    assert panel.raw_ratios[0] == pytest.approx(0.2)
    assert panel.raw_ratios[2] == 0.0

    with pytest.raises(ValueError, match="whole"):
        ExperiencePanel(
            ["A", "A"], [2020, 2021], [10.0, 10.0], [1.5, 2.0], [False, True], input="count"
        )
    with pytest.raises(ValueError, match="input"):
        ExperiencePanel(
            ["A", "A"], [2020, 2021], [10.0, 10.0], [1.0, 2.0], [False, True], input="bad"
        )
    with pytest.raises(ValueError, match="scale"):
        weighted_mse([0.5, 0.6], [0.5, 0.6], [1.0, 1.0], scale="bad")
    with pytest.raises(ValueError, match="positive"):
        weighted_mse([0.0, 0.6], [0.5, 0.6], [1.0, 1.0], scale="log")
