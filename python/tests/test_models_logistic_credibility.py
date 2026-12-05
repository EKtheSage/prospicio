"""Python bindings tests for prospicio.credibility logistic credibility
panel, held-out scoring, account-level bootstrap intervals and signal check
(issue #1233)."""

import itertools
import math
from fractions import Fraction
from typing import Union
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


def _make_panel(calendar_normalization: Union[bool, str] = False) -> ExperiencePanel:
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
    assert panel.calendar_normalization == "none"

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

    # One-lag observation (C, 2003) retained with cv = NaN (ddof=1 undefined for <2 lags).
    assert panel.lag_count[10] == 1
    assert math.isnan(panel.cv[10])
    assert math.isnan(panel.cv_std[10])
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

    # Score unseen account Z_NEW using frozen training standardization (as-of each period).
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
    assert unseen.log_account_mean_exposure_std[0] == pytest.approx(
        ref(case="synthetic_raw", quantity="unseen_log_ame_std", arg="Z_NEW:2003"),
        rel=1e-11,
    )
    assert unseen.log_account_mean_exposure_std[1] == pytest.approx(
        ref(case="synthetic_raw", quantity="unseen_log_ame_std", arg="Z_NEW:2004"),
        rel=1e-11,
    )


def test_calendar_normalization_and_signal_check():
    ref = lambda **k: reference("logistic_credibility_reference.csv", **k)
    cal = _make_panel(calendar_normalization="retrospective")
    assert cal.calendar_normalization == "retrospective"
    assert cal.period_means[2003] == pytest.approx(
        ref(case="synthetic_cal", quantity="period_mean", arg="2003"), rel=1e-11
    )
    assert cal.past_average[2] == pytest.approx(
        ref(case="synthetic_cal", quantity="past_average", arg="A:2003"), rel=1e-11
    )

    # Default calendar_normalization=True is training-only and refuses non-training periods
    # when no explicit period_means are given.
    with pytest.raises(ValueError, match="missing period mean"):
        _make_panel(calendar_normalization=True)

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


def test_degeneracy_leakage_and_constant_feature_regressions():
    # 1. Constant predictor 0.1 -> NaN slope/intercept/R^2, zero valid bootstrap draws.
    cal = calibration_slope([1.0, 2.0, 4.0], [0.1] * 3, [1.0] * 3)
    assert math.isnan(cal["overall"]["slope"])
    assert math.isnan(cal["overall"]["intercept"])
    assert math.isnan(cal["overall"]["r_squared"])

    cal_zw = calibration_slope([1.0, 2.0, 4.0, 9.0], [0.1, 0.1, 0.1, 9.0], [1.0, 1.0, 1.0, 0.0])
    assert math.isnan(cal_zw["overall"]["slope"])

    sc_p = score_predictions(["A", "B", "C"], [1.0, 2.0, 4.0], [0.1] * 3, [1.0] * 3, n_draws=100, seed=42)
    assert math.isnan(sc_p["overall"]["calibration_slope"]["estimate"])
    assert sc_p["overall"]["calibration_slope"]["valid_draws"] == 0
    assert math.isnan(sc_p["overall"]["calibration_slope"]["lower"])
    assert math.isnan(sc_p["overall"]["calibration_slope"]["upper"])
    assert sc_p["overall"]["wmse"]["valid_draws"] == 100
    assert sc_p["overall"]["normalized_gini"]["estimate"] == 0.0

    # 2. Constant actual [0.7]*3 with [10, 3, 20] -> NaN Gini, 0 valid draws in both row orders.
    sc_g1 = score_predictions(["A", "A", "B"], [0.7] * 3, [1.0, 2.0, 3.0], [10.0, 3.0, 20.0], n_draws=200, seed=48)
    sc_g2 = score_predictions(["A", "A", "B"], [0.7] * 3, [2.0, 1.0, 3.0], [3.0, 10.0, 20.0], n_draws=200, seed=48)
    for sc in (sc_g1, sc_g2):
        assert math.isnan(sc["overall"]["normalized_gini"]["estimate"])
        assert sc["overall"]["normalized_gini"]["valid_draws"] == 0
        assert math.isnan(sc["overall"]["normalized_gini"]["lower"])
        assert math.isnan(sc["overall"]["normalized_gini"]["upper"])
        assert sc["overall"]["wmse"]["valid_draws"] == 200
        assert sc["overall"]["calibration_slope"]["estimate"] == 0.0

    # Genuine tiny variation in actual rates preserves normalized Gini = 1.0.
    sc_tiny = score_predictions(
        ["A", "B", "C"], [0.7, 0.7 + 1e-12, 0.7 + 2e-12], [1.0, 2.0, 3.0], [10.0, 3.0, 20.0], n_draws=0
    )
    assert sc_tiny["overall"]["normalized_gini"]["estimate"] == pytest.approx(1.0, rel=1e-12)

    # 3. Unseen-account as-of fallback: appending future period does not leak into period 1.
    tr = ExperiencePanel(["A", "B", "C"], [1, 1, 1], [1.0, 10.0, 100.0], [0.5, 0.6, 0.7], [True, True, True])
    z1 = tr.score_new(["Z"], [1], [2.0], [0.5])
    z12 = tr.score_new(["Z", "Z"], [1, 2], [2.0, 200.0], [0.5, 0.6])
    z21 = tr.score_new(["Z", "Z"], [2, 1], [200.0, 2.0], [0.6, 0.5])
    assert z1.account_mean_exposure == [2.0]
    assert z1.exposure_band_labels == ["Small"]
    assert z12.account_mean_exposure == [2.0, 101.0]
    assert z12.exposure_band_labels == ["Small", "Large"]
    assert z21.account_mean_exposure == [101.0, 2.0]
    assert z21.exposure_band_labels == ["Large", "Small"]

    # 4. Calendar normalization: training-only mixed mask, known-period reuse, explicit future means.
    p_mix1 = ExperiencePanel(["T", "H"], [2020, 2020], [100.0, 100.0], [0.2, 0.8], [True, False], calendar_normalization=True)
    p_mix2 = ExperiencePanel(["T", "H"], [2020, 2020], [100.0, 100.0], [0.2, 8.0], [True, False], calendar_normalization=True)
    assert p_mix1.calendar_normalization == "training_only"
    assert p_mix1.period_means == {2020: pytest.approx(0.2)}
    assert p_mix2.period_means == {2020: pytest.approx(0.2)}
    assert p_mix1.response[0] == pytest.approx(1.0)
    assert p_mix2.response[0] == pytest.approx(1.0)

    known = ExperiencePanel(["T1", "T2"], [2020, 2020], [100.0, 100.0], [0.4, 0.6], [True, True], calendar_normalization=True)
    assert known.standardization.period_means == {2020: pytest.approx(0.5)}
    s_one = known.score_new(["Z1"], [2020], [50.0], [0.2])
    s_two = known.score_new(["Z2"], [2020], [50.0], [0.8])
    s_bat = known.score_new(["Z1", "Z2"], [2020, 2020], [50.0, 50.0], [0.2, 0.8])
    assert s_one.response == pytest.approx([0.4])
    assert s_two.response == pytest.approx([1.6])
    assert s_bat.response == pytest.approx([0.4, 1.6])
    with pytest.raises(ValueError, match="missing period mean"):
        known.score_new(["Z1"], [2021], [50.0], [0.6])
    fut = known.score_new(["Z1", "Z1"], [2020, 2021], [50.0, 50.0], [0.2, 0.6], period_means={2021: 0.75})
    assert fut.response == pytest.approx([0.4, 0.8])

    # 5. Constant training feature (exposure = 6 three times) -> sd == 0.0, z == NaN in train and score_new.
    cpanel = ExperiencePanel(["A", "B", "C"], [2020, 2020, 2020], [6.0, 6.0, 6.0], [0.5, 0.6, 0.7], [True, True, True])
    assert cpanel.standardization.log_exposure["sd"] == 0.0
    assert cpanel.standardization.period["sd"] == 0.0
    assert all(math.isnan(z) for z in cpanel.log_exposure_std)
    assert all(math.isnan(z) for z in cpanel.period_std)
    cscored = cpanel.score_new(["Z"], [2021], [12.0], [0.5])
    assert math.isnan(cscored.log_exposure_std[0])
    assert math.isnan(cscored.period_std[0])

    # 6. Explicit period_means override covers zero observed training mean without breaking other periods.
    ov_panel = ExperiencePanel(
        ["A", "A"], [1, 2], [10.0, 10.0], [0.0, 1.0], [True, True],
        calendar_normalization=True, period_means={1: 0.5},
    )
    assert ov_panel.period_means == {1: pytest.approx(0.5), 2: pytest.approx(1.0)}
    assert ov_panel.response == pytest.approx([0.0, 1.0])
    ov_new = ov_panel.score_new(["Z", "Z"], [1, 2], [10.0, 10.0], [0.25, 0.5])
    assert ov_new.response == pytest.approx([0.5, 0.5])
    assert ov_new.past_average[1] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="positive"):
        ExperiencePanel(["A", "A"], [1, 2], [10.0, 10.0], [0.0, 1.0], [True, True], calendar_normalization=True)
    with pytest.raises(ValueError, match="positive"):
        ExperiencePanel(
            ["A", "A"], [1, 2], [10.0, 10.0], [0.0, 1.0], [True, True],
            calendar_normalization=True, period_means={1: 0.0},
        )

    # 7. Normalized Gini under extreme exposure ratios [1, 1, 1e16]: exact -1.0 / +1.0 and ties.
    g_rev = score_predictions(["A", "B", "C"], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [1.0, 1.0, 1e16], n_draws=0)
    g_perf = score_predictions(["A", "B", "C"], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 1.0, 1e16], n_draws=0)
    assert g_rev["overall"]["normalized_gini"]["estimate"] == pytest.approx(-1.0, abs=1e-12)
    assert g_perf["overall"]["normalized_gini"]["estimate"] == pytest.approx(1.0, abs=1e-12)

    # 8. Identical lag rates 0.1 with lag exposures [1, 3, 1] -> exact 0.1 past_average & NaN signal_check.
    sc_panel = ExperiencePanel(
        ["A", "A", "B", "B", "C", "C"],
        [1, 2, 1, 2, 1, 2],
        [1.0, 1.0, 3.0, 1.0, 1.0, 1.0],
        [0.1, 1.0, 0.1, 2.0, 0.1, 4.0],
        [False, True, False, True, False, True],
        input="ratio",
        max_lags=3,
        exposure_bands=1,
    )
    assert [sc_panel.past_average[i] for i in (1, 3, 5)] == [0.1, 0.1, 0.1]
    sig_const = signal_check(sc_panel, training_only=True)
    assert math.isnan(sig_const["overall"]["slope"])
    assert math.isnan(sig_const["overall"]["r_squared"])
    # Varying-rate control recovers exact slope.
    vc_panel = ExperiencePanel(
        ["A", "A", "B", "B", "C", "C"],
        [1, 2, 1, 2, 1, 2],
        [1.0, 1.0, 3.0, 1.0, 1.0, 1.0],
        [0.1, 1.2, 0.2, 1.4, 0.4, 1.8],
        [False, True, False, True, False, True],
        input="ratio",
        max_lags=3,
        exposure_bands=1,
    )
    sig_var = signal_check(vc_panel, training_only=True)
    assert sig_var["overall"]["slope"] == pytest.approx(2.0, rel=1e-12)
    assert sig_var["overall"]["r_squared"] == pytest.approx(1.0, rel=1e-12)

    # 9. Available-history contract: earlier known is_train=False row populates lag;
    # omitting a withheld period in score_new leaves that calendar lag missing without shifting older lags.
    hist_panel = ExperiencePanel(
        ["A", "A", "A"], [2000, 2001, 2002], [100.0, 100.0, 100.0], [0.4, 0.6, 0.8],
        [False, True, True], input="ratio", max_lags=3,
    )
    assert hist_panel.lag_present[1] == [True, False, False]
    assert hist_panel.lag_ratios[1, 0] == pytest.approx(0.4)
    scored_gap = hist_panel.score_new(["A", "A"], [2001, 2003], [100.0, 100.0], [0.6, 0.9])
    assert scored_gap.lag_present[1] == [False, True, False]
    assert math.isnan(scored_gap.lag_ratios[1, 0])
    assert scored_gap.lag_ratios[1, 1] == pytest.approx(0.6)

    # 10. Large finite lag rates [0, 1e308, 1e308] do not overflow past_average/past_raw_average/ewma_experience(1).
    big = ExperiencePanel(
        ["A", "A", "A", "A"],
        [1, 2, 3, 4],
        [0.25, 0.25, 0.25, 0.25],
        [0.0, 1e308, 1e308, 1.0],
        [False, False, False, True],
        input="ratio",
        max_lags=3,
        exposure_bands=1,
    )
    expected_big = 1e308 * (2.0 / 3.0)
    for got in (big.past_average[3], big.past_raw_average[3], big.ewma_experience(1.0)[3]):
        assert math.isfinite(got) and 0.0 <= got <= 1e308
        assert got == pytest.approx(expected_big, rel=1e-15)

    big_unequal = ExperiencePanel(
        ["A", "A", "A", "A"],
        [3, 1, 2, 4],
        [0.6, 0.3, 0.1, 0.25],
        [5e307, 1e308, 0.0, 1.0],
        [False, False, False, True],
        input="ratio",
        max_lags=3,
        exposure_bands=1,
    )
    expected_u = 1e308 * 0.6
    for got in (
        big_unequal.past_average[3],
        big_unequal.past_raw_average[3],
        big_unequal.ewma_experience(1.0)[3],
    ):
        assert math.isfinite(got) and 0.0 <= got <= 1e308
        assert got == pytest.approx(expected_u, rel=1e-15)

    # 11. Exact Fraction.from_float oracle across underflow, subnormal, extreme-weight,
    # and ordinary power-of-two cases plus permutations (including Astra's counterexample).
    def exact_weighted_mean(expos: list[float], vals: list[float]) -> float:
        num = sum(Fraction.from_float(w) * Fraction.from_float(v) for w, v in zip(expos, vals))
        den = sum(Fraction.from_float(w) for w in expos)
        return float(num / den)

    extreme_cases = [
        # Astra underflow counterexample: exact 2^-75 = 2.6469779601696886e-23
        ([2.0**500, 2.0**500, 2.0**-574], [2.0**-150, 2.0**-150, 2.0**1000]),
        # Subnormal exposure weight 2^-1074 * 2^1000 / 2^500 = 2^-574
        ([2.0**500, 2.0**-1074, 2.0**500], [0.0, 2.0**1000, 0.0]),
        # Subnormal rate with tiny & large weights
        ([2.0**-1050, 2.0**-1050, 2.0**-1050], [2.0**-1070, 2.0**-1060, 2.0**-1050]),
        # Overflowing sum of unscaled products (1e308 * 2 / 3)
        ([0.25, 0.25, 0.25], [0.0, 1e308, 1e308]),
        # High dynamic range with non-power-of-two weights and rates
        ([1.0, 2.0**400, 2.0**-400], [0.3, 0.1, 2.0**700]),
        # Ordinary unequal-weight nearby rates
        ([1.0, 3.0, 7.0], [0.1, 0.1 + 1e-12, 0.1 + 2e-12]),
    ]
    for expos, vals in extreme_cases:
        expected = exact_weighted_mean(expos, vals)
        lo, hi = min(vals), max(vals)
        for perm in itertools.permutations(range(len(vals))):
            p_ex = [expos[i] for i in perm] + [1.0]
            p_vl = [vals[i] for i in perm] + [1.0]
            panel_x = ExperiencePanel(
                ["A"] * 4,
                [1, 2, 3, 4],
                p_ex,
                p_vl,
                [False, False, False, True],
                input="ratio",
                max_lags=3,
                exposure_bands=1,
            )
            ewma1_x = panel_x.ewma_experience(1.0)
            for got in (panel_x.past_average[3], panel_x.past_raw_average[3], ewma1_x[3]):
                assert math.isfinite(got) and lo <= got <= hi
                assert got == pytest.approx(expected, rel=1e-14, abs=0.0)
