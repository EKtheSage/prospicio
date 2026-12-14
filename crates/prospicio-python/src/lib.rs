//! Python bindings, built with maturin from `python/`.
//!
//! Wrappers convert arguments, release the GIL around any real work, and map
//! [`prospicio_core::Error`] to Python exceptions. They hold no numerical code.
//! Each lane keeps its wrappers in its own module; this file only registers
//! them.
//!
//! The `///` comments on `#[pyclass]` and `#[pymethods]` items are the Python
//! docstrings, written in numpydoc style. `cargo xtask python` copies them
//! into `python/prospicio/prospicio_native.pyi` and the Python docs site
//! (docs/architecture.md, "Documentation").

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod aggregate;
mod arrays;
mod bayes_logistic_credibility;
mod bonus_malus;
mod book;
mod boosting;
mod cashflow;
mod casualty;
mod chf;
mod counts;
mod credibility;
mod discrete;
mod distributions;
mod earned;
mod emod;
mod esg;
mod excess;
mod experience;
mod grouped_fit;
mod logistic_credibility;
mod models;
mod multivariate;
mod natural;
#[cfg(feature = "nn")]
mod nn;
mod normal;
mod odp_glm;
mod pareto;
mod payout;
mod pnl;
mod pricing;
mod progress;
mod ratemaking;
mod reinsurance;
mod reserving;
mod reserving_apc;
mod reserving_counts;
mod reserving_discount;
mod reserving_expense;
mod reserving_ifrs17;
mod reserving_inflation;
mod reserving_inflation_draws;
mod reserving_separation;
mod retro;
mod risk;
mod target_fit;

fn to_py(e: prospicio_core::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The error for an option name not in a core enum's `NAMES` (#834): one
/// message format, `arg must be "a", "b" or "c", got "x"`.
pub(crate) fn unknown_name<T>(arg: &str, got: &str, names: &[(&str, T)]) -> PyErr {
    PyValueError::new_err(format!(
        "{arg} must be {}, got {got:?}",
        name_list(names.iter().map(|(n, _)| *n))
    ))
}

fn name_list<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let quoted: Vec<String> = names.map(|n| format!("{n:?}")).collect();
    match quoted.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
        None => String::new(),
    }
}

#[pymodule]
mod prospicio_native {
    #[pymodule_export]
    use super::aggregate::{
        PyApproximation, PyBivariateReport, PyClash, PyCompoundMoments, PyCompoundReport,
        PyEventLossTable, PyEventSet, PyExposure, PyFiniteRuin, PyGridAudit, PyGridSize, PyHawkes,
        PyHawkesFit, PyJointGrid, PyLatticeBucket, PyOccurrencePml, PyPicks, PyRenewalRuin, PyRuin,
        PyTimeline, PyUnitEventLossTables, PyValidation, attritional_losses, audit_grid,
        audit_portfolio_grid, compound_moments, day_hour_times, dyadic_lattice_step, eventual_ruin,
        fft, fft_auto, fft_bivariate, finite_horizon_ruin, lattice_bucket, lattice_candidates,
        layer_loss_picks, occurrence_exceedance, occurrence_pml, panjer, recommend_grid,
        recommend_portfolio_grid, round_bucket, simulate_events, simulate_events_weighted,
        validate_grid, wiener_hopf, year_correlation_for_ratio, ylt_from_json, ylt_hash,
        ylt_to_json,
    };
    #[pymodule_export]
    use super::bayes_logistic_credibility::{
        PyBayesLogisticCredibility, PyBayesLogisticCredibilityFit,
    };
    #[pymodule_export]
    use super::bonus_malus::PyBonusMalus;
    #[pymodule_export]
    use super::book::{PyBookCashflows, PyDealBook, PyDealRun};
    #[pymodule_export]
    use super::boosting::{
        base_score, mean_deviance, monotone_violations, pearson_dispersion, pearson_terms,
        weighted_quantile,
    };
    #[pymodule_export]
    use super::cashflow::{
        PyCashflowTerms, PyCashflows, PyCollateralRequirement, PyForward, PyPremiumAdjustment,
        PyValuation, condition_on_paid, deal_ave, paid_patterns_by_class,
        premium_patterns_by_class,
    };
    #[pymodule_export]
    use super::casualty::{
        PyCasualtyProfile, PyCasualtyRating, PyElfTable, PyIlfTable, PyParetoAnchor, poisson_tail,
    };
    #[pymodule_export]
    use super::chf::{
        PyChfDistribution, PyNormalInverseGaussian, PyStable, PyTemperedStable, PyTweediePower,
        PyVarianceGamma, invert_chf,
    };
    #[pymodule_export]
    use super::counts::{PyCount, count_from_json, count_to_json};
    #[pymodule_export]
    use super::credibility::{
        PyBuhlmannStraubFit, PyHachemeisterFit, PyHierarchicalCredibilityFit, PyLimitedFluctuation,
        buhlmann_straub, credibility_premiums, hachemeister, hierarchical_credibility,
    };
    #[pymodule_export]
    use super::discrete::PyDiscrete;
    #[pymodule_export]
    use super::distributions::{
        PyDiscretizationReport, PyGrid, PyLognormal, PyNegativeBinomial, PyPoisson,
        PyPredictiveDistribution, PySampled, from_json, provenance_from_json, to_json,
    };
    #[pymodule_export]
    use super::earned::{
        PyShortRate, PyShortRateTable, calendar_windows, earned_exposure, in_force,
    };
    #[pymodule_export]
    use super::emod::{experience_ratio_modification, split_plan_modification};
    #[pymodule_export]
    use super::esg::{
        PyCir, PyCycle, PyEsg, PyHullWhite, PyInflation, PyProjection, PyProjectionPaths,
        PyScenarios, PySuperimposed, PySvensson, PyVasicek,
    };
    #[pymodule_export]
    use super::excess::{
        PyExcessLayer, PyExcessPattern, PyParetoShape, PyScaleShift, layer_at_shift,
        layer_exposure, layer_share,
    };
    #[pymodule_export]
    use super::experience::{
        PyAsIf, PyBurningCost, PyDevelopmentPattern, PyIndexClause, PyLargeLossExperience,
        PyPreparedLosses,
    };
    #[pymodule_export]
    use super::grouped_fit::{
        PyGroupedFit, PyLevDistanceFit, fit_grouped, fit_lev_distance, grouped_goodness_of_fit,
    };
    #[pymodule_export]
    use super::logistic_credibility::{
        PyExperiencePanel, PyLogisticCredibility, PyLogisticCredibilityFit, PyPanelStandardization,
        calibration_slope, score_predictions, signal_check, weighted_mse,
    };
    #[pymodule_export]
    use super::models::{
        PyBayesGlm, PyBayesGlmFit, PyBayesGlmm, PyBayesGlmmFit, PyBayesStacking, PyCoding,
        PyCvPath, PyDesign, PyDoubleGlm, PyDoubleGlmFit, PyDraws, PyElasticNet, PyElasticNetFit,
        PyElpd, PyExpectileFit, PyExpectileRegression, PyGam, PyGamFit, PyGlm, PyGlmFit, PyGlmm,
        PyGlmmFit, PyHierarchicalStacking, PyHurdle, PyIsotonic, PyMarsFit, PyNegativeBinomialFit,
        PyNegativeBinomialGlm, PyQuantileFit, PyQuantileFits, PyQuantileRegression, PyRelaxedCv,
        PyStackingFit, PyTargetEncoding, PyTerms, PyTweedieFit, PyTweedieGlm, PyTwoPartFit,
        PyZeroInflated, actual_vs_expected, ale_categorical_distance, ale_grid, ale_intervals,
        ale_levels, ale_numeric, ale_numeric_distance, ale_order, balance_correction,
        bootstrap_rows, conformal_cqr, conformal_plus, conformal_split, confusion_matrix,
        count_log_likelihoods, crps, deviance, double_lift, elpd_loo, elpd_waic, f_test, gini,
        group_k_fold, isotonic, k_fold, ks_uniform, lift, likelihood_ratio_test, log_score,
        loo_pit, loss_ratio_chart, lppd, mars, mcmc_diagnostics, murphy, normalized_gini,
        permutation, pinball_loss, pit, pit_from_draws, pit_histogram, ppc_check,
        pseudo_bma_weights, quantile_residuals, recalibrate, reliability, roc, shap_exact,
        simulate_from_means, stacking_weights, target_encode, time_ordered, time_splits,
        tweedie_profile, vif, vuong, weighted_rmse,
    };
    #[pymodule_export]
    use super::multivariate::{PyMultivariateLognormal, PyMultivariateNormal};
    #[pymodule_export]
    use super::natural::{
        PyNaturalPrice, PyPentagon, PyPortfolio, PyPricingBounds, PyStandAlone,
        calibrate_classical, classical_premium, distortion_envelope,
    };
    #[cfg(feature = "nn")]
    #[pymodule_export]
    use super::nn::{
        PyAttentionCann, PyAttentionCannFit, PyCann, PyCannFit, PyHead, PyOnnxModel,
        PyOnnxPredictor, PyTabularNet, PyTabularNetFit, PyTokenAttention,
    };
    #[pymodule_export]
    use super::normal::{PyNormal, PyOgive};
    #[pymodule_export]
    use super::odp_glm::{PyOdpGlm, PyOdpGlmFit};
    #[pymodule_export]
    use super::pareto::{
        PyAffine, PyBeta, PyBinomial, PyBurr, PyCustom, PyExponential, PyGamma,
        PyGeneralizedPareto, PyInverseGamma, PyInverseGaussian, PyKappa, PyKumaraswamy,
        PyLogAffinePareto, PyLoglogistic, PyMixture, PyPareto, PyPiecewisePareto, PyPolicyLimits,
        PySeverityFit, PySizeOfLoss, PyTruncated, PyTweedie, PyWeibull, claim_count, fit_curves,
        fit_severity, goodness_of_fit, ks_bootstrap, local_pareto_to_piecewise, product_limit,
    };
    #[pymodule_export]
    use super::payout::{
        PyIrrResult, PyPaymentPattern, PyPayoutPrice, irr, leverage, moic, monthly_patterns,
        monthly_patterns_from_json, monthly_patterns_to_json, npv, npv_deflated, npv_with,
        price_over_payout, tiered_fee,
    };
    #[pymodule_export]
    use super::pnl::{
        PyBook, PyExpense, PyGroup, PyLedger, PyLeg, derive_premium, occurrence_source,
        pnl_program, pnl_program_stated, round_premium, size_premium, stack,
    };
    #[pymodule_export]
    use super::pricing::{
        PyCatBond, PyCatBondLosses, PyCollectiveModel, PyMbbefd, PyPortfolioPrice, PyPrice,
        PyQuote, PyReinstatementPrice, PyRiskProfile, PyTabulatedCurve, PyTowerModel, PyTowerQuote,
        alpha_between_frequencies, alpha_between_frequency_and_layer, alpha_between_layers,
        censored_las, fit_pml_curve, fit_references, frontier, ilf, layer_cv,
        loss_elimination_ratio, match_tower, pareto_extrapolation, price, price_portfolio,
        price_with_reinstatements, severity_exposure_curve,
    };
    #[pymodule_export]
    use super::ratemaking::{
        PyLossRatioExperience, PyPeriod, PyProvisions, PyPurePremiumExperience, PyRateHistory,
        PyRateLevel, PyTrendFit, credibility_weighted, cumulative_loss_ratio,
        premium_based_expenses, schedule_trend, trend_factor, trended_present_rates, year_fraction,
    };
    #[pymodule_export]
    use super::reinsurance::{
        PyAggregateLayerStatistics, PyAnnualGrids, PyCessionStatistics, PyDefaultFactor,
        PyJointLosses, PyLayer, PyLayerStatistics, PyLossSensitivePremium, PyPanel, PyPayout,
        PyReinsurer, PySetoff, PySolvency2Type1, PyStructuralPanel, PyStructuralReinsurer, PyTower,
        PyTowerGrids, PyTowerPrice, PyViewPrice, aggregate_layer_statistics,
        occurrence_cession_statistics, occurrence_layer_statistics, per_risk_inuring,
        per_risk_inuring_events, solvency2_probability_by_ratio, solvency2_probability_by_step,
        solvency2_reinsurance_lgd, solvency2_type1,
    };
    #[pymodule_export]
    use super::reserving::NotSupportedError;
    #[pymodule_export]
    use super::reserving::{
        PyBacktest, PyBayesBf, PyBayesBfFit, PyBayesBfNormalised, PyBayesBfNormalisedFit,
        PyBayesOdp, PyBayesOdpFit, PyBayesOdpFits, PyBayesOneYearFit, PyBayesOneYearFits,
        PyBenchmarkCurve, PyBenchmarkCurveFit, PyBenktander, PyBornhuetterFerguson,
        PyCalendarYearTest, PyCapeCod, PyCapeCodFit, PyChainLadder, PyChainLadderFit,
        PyClaimsDevelopmentResult, PyClarkCapeCod, PyClarkFit, PyClarkLdf, PyCompartmental,
        PyCompartmentalCandidate, PyCompartmentalFit, PyCompartmentalFits,
        PyCompartmentalOneYearFit, PyCompartmentalOneYearFits, PyCompartmentalPriors,
        PyCompletedTriangle, PyDevelopmentCorrelationTest, PyDevelopmentCurve,
        PyDevelopmentCurveFit, PyDevelopmentExhibit, PyDevelopmentPatterns, PyDiagonalOutcome,
        PyExpectedLoss, PyExpectedLossFit, PyGlmCandidate, PyHierarchicalBf, PyHierarchicalBfFit,
        PyHierarchicalBfOneYearFit, PyHierarchicalBfProgram, PyIndustryPrior, PyLatestDiagonal,
        PyLayerSharePrior, PyMack, PyMackBootstrap, PyMackBootstrapFit, PyMackFit, PyMeyers,
        PyMeyersFit, PyMeyersFits, PyMultiYearFit, PyMunichBootstrap, PyMunichBootstrapFit,
        PyMunichChainLadder, PyMunichFit, PyNewYear, PyOdpBootstrap, PyOdpBootstrapFit,
        PyOneYearFit, PyPaidIncurredChain, PyPaidIncurredFit, PyPatternPrior, PySelectedUltimates,
        PyTailBondy, PyTailConstant, PyTailCurve, PyTailLogLinear, PyTriangle, PyUltimateExhibit,
        PyUnderwritingBasis, calendar_year_effect, development_correlation, diagonal_backtest,
        reserving_versions,
    };
    #[pymodule_export]
    use super::reserving_apc::{PyApcGlm, PyApcGlmFit};
    #[pymodule_export]
    use super::reserving_counts::{
        PyCaseOutstanding, PyCaseOutstandingFit, PyDisposal, PyDisposalFit, PyFrequencySeverity,
        PyFrequencySeverityFit, PyTrended, average_case, berquist_sherman_adjust,
        case_adequacy_adjust, case_development_factor, exponential_trend, pooled_trend,
        ratio_column, settlement_rate_adjust, trend_by_age,
    };
    #[pymodule_export]
    use super::reserving_discount::{
        PyDiscountCurve, PyDiscountedReserves, PyRiskAdjustmentResult, PySegmentRiskAdjustment,
    };
    #[pymodule_export]
    use super::reserving_expense::{
        PyRatioDevelopment, PyRatioDevelopmentFit, PyUlaeEstimate, ulae_classical,
        ulae_conger_nolibos, ulae_kittel,
    };
    #[pymodule_export]
    use super::reserving_ifrs17::{PyIfrs17Group, PyPaaGroup, PyReinsuranceHeld};
    #[pymodule_export]
    use super::reserving_inflation::{PyCalendarIndex, PyFutureCells, PyIndexation, PyReinflated};
    #[pymodule_export]
    use super::reserving_inflation_draws::PyIndexPaths;
    #[pymodule_export]
    use super::reserving_separation::{PySeparation, PySeparationFit};
    #[pymodule_export]
    use super::retro::{
        PyDeductiblePlan, PyDeductibleQuote, PyDividendPlan, PyDividendResult, PyInsuranceCharge,
        PyRetroPlan,
    };
    #[pymodule_export]
    use super::risk::{
        PyAllocation, PyArchimedeanCopula, PyDistortion, PyGaussianCopula, PyGpd,
        PyLevelAllocation, PyMvnEstimate, PyNestedArchimedeanCopula, PyPairCopula, PyPairFit,
        PyPotTail, PyRVineCopula, PyStudentTCopula, PyVineCopula, PyVineFit, PyWeightedSample,
        allocate, bootstrap_se, calibrate, calibrate_distortions, capital, co_statistics,
        copula_from_json, covar, entropic, equal_risk, esscher, esscher_allocation,
        expand_correlation, fit_pair, fit_vine, haircut, hill, iman_conover, kendall_tau,
        marginal_expected_shortfall, mean_excess, mvn_cdf, nearest_correlation,
        pseudo_observations, rearrange, risk_ratios, select_pair, select_vine, shapley, simulate,
        sobol, statistics, threshold_diagnostics, worst_var,
    };
    #[pymodule_export]
    use super::target_fit::{PyTargetFit, fit_targets};

    /// Registers the build this module was compiled from (`build.rs`,
    /// #1323), so that every provenance record made in the process carries
    /// it. A release build, or one without git, has none. The private
    /// attribute `_build` holds the compiled id (empty when none), so a test
    /// can check that the records carry it.
    #[pymodule_init]
    fn init(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        use pyo3::types::PyModuleMethods;
        let id = env!("PROSPICIO_BUILD");
        m.add("_build", id)?;
        if !id.is_empty() {
            // The id is the same on every load of this library, so a second
            // registration is `Ok`.
            prospicio_prob::provenance::set_build(id).map_err(super::to_py)?;
        }
        Ok(())
    }
}
