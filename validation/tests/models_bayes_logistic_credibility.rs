//! The Bayesian fit of logistic credibility (Morris 2026; #1236): the
//! posterior mode is the MAP fit, a one-parameter posterior matches grid
//! integration of a gamma density written out here, and (ignored in CI, on
//! the hash-checked runtime Commercial Auto extract) the paper's tercile
//! posterior, held-out wMSE, worked conservative rates, LOO comparisons and
//! predictive coverage.
//!
//! Monte Carlo tolerances:
//!
//! - Grid integration: the sampled mean within 4 Monte Carlo standard
//!   errors (`mcse_mean`) of the integral, the sd within
//!   `4 sd / sqrt(2 ESS_bulk)`, and the fraction of draws below each grid
//!   quantile (5%, 50%, 95%) within `4 sqrt(p (1 - p) / ESS_p)`. A pull
//!   request runs one parameter on one seed; `RISK_RS_FULL_BAYES` runs two
//!   parameters on seeds 1 to 8.
//! - Commercial Auto: each paper number `x` with print rounding `h` (half a
//!   unit in its last printed digit) is met when `|x̂ - x| <= h + 4 s`,
//!   where `x̂` is the paper's seed (48) and `s` the sd of `x̂` over seeds 1
//!   to 10 of the same sampler (`knowledge/findings/logistic-credibility-bayes-comauto.md`
//!   has the table). The rule was fixed before the seed run was compared
//!   with the paper; each `s` below is from that first calibration, kept
//!   as declared. Before Listing 2's `Gamma(0.01, 0.01)` prior on the shape
//!   was added, `b_Z` missed (0.0505, gap 0.0075 against a tolerance of
//!   0.0069); with it the designated run gives 0.0520 (gap 0.0060), met.
//!   Run 48 also passes every comparison with SDs recomputed from calibration
//!   runs 1 to 10 (their `b_Z` range is [0.0511, 0.0568], SD 0.0021).
//!   Coverage of the scalar-decay fit is reported against Table 11, not
//!   asserted (no seed spread was measured for it).

use std::path::{Path, PathBuf};

use prospicio_bayes::credibility::{BayesLogisticCredibility, BayesLogisticCredibilityFit, Sampler};
use prospicio_bayes::{ess_bulk, ess_quantile, mcse_mean};
use prospicio_core::StreamRng;
use prospicio_glm::logistic_credibility::{
    CalendarNormalization, Dispersion, ExperienceInput, ExperiencePanel, ExperiencePanelOptions,
    FeatureDesign, LogisticCredibility, LogisticCredibilityBounds, LogisticCredibilityPriors,
    MseScale, PredictiveCoverage, weighted_mse,
};
use prospicio_math::special::ln_gamma;
use prospicio_prob::{Distribution, Gamma};
use prospicio_validation::{full_bayes, sha256_hex};

// ---------------------------------------------------------------------------
// A synthetic panel
// ---------------------------------------------------------------------------

/// `n` accounts over eight years (the last held out): lognormal exposures,
/// a lognormal account effect and gamma noise of shape `30 sqrt(E / 10)`,
/// the structure from `StreamRng(seed, 0)` and the noise from stream 1.
fn synthetic_panel(n: usize, seed: u64) -> ExperiencePanel {
    let mut rng = StreamRng::new(seed, 0);
    let mut normal = || {
        let (u1, u2) = (rng.next_open01(), rng.next_open01());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };
    let mut accounts = Vec::new();
    for _ in 0..n {
        let size = (3.0 + 0.9 * normal()).exp();
        let effect = (0.2 * normal()).exp();
        let jitter: Vec<f64> = (0..8).map(|_| (0.1 * normal()).exp()).collect();
        accounts.push((size, effect, jitter));
    }
    let mut u = StreamRng::new(seed, 1);
    let (mut acc, mut per, mut expo, mut ratio, mut train) =
        (vec![], vec![], vec![], vec![], vec![]);
    for (a, (size, effect, jitter)) in accounts.into_iter().enumerate() {
        for (t, j) in jitter.into_iter().enumerate() {
            let e = size * j;
            let shape = 30.0 * (e / 10.0).sqrt();
            let g = Gamma::new(shape, 1.0 / shape)
                .unwrap()
                .quantile(u.next_open01())
                .unwrap();
            acc.push(format!("A{a:03}"));
            per.push(2000 + t as i64);
            expo.push(e);
            ratio.push(0.65 * effect * g);
            train.push(t < 7);
        }
    }
    ExperiencePanel::new(
        &acc,
        &per,
        &expo,
        &ratio,
        ExperienceInput::Ratio,
        &train,
        ExperiencePanelOptions::new().max_lags(5).exposure_bands(3),
    )
    .unwrap()
}

fn sampler(seed: u64) -> Sampler {
    Sampler {
        chains: 4,
        tune: 500,
        draws: 1000,
        seed,
        target_accept: 0.9,
        max_depth: 10,
    }
}

fn listing_2(decay: Option<FeatureDesign>) -> LogisticCredibility {
    LogisticCredibility::new()
        .decay_features(decay)
        .priors(LogisticCredibilityPriors::listing_2())
}

// ---------------------------------------------------------------------------
// The mode is the MAP fit
// ---------------------------------------------------------------------------

#[test]
fn bayes_logistic_credibility_mode_is_the_map_fit() {
    let panel = synthetic_panel(60, 1);
    for model in [
        listing_2(Some(FeatureDesign::intercept_only())),
        listing_2(Some(FeatureDesign::exposure_bands(3))).dispersion(Dispersion::ByExposure),
    ] {
        let fit = BayesLogisticCredibility::new(model.clone())
            .sampler(sampler(11))
            .fit(&panel)
            .unwrap();
        // The start is the MAP fit of the unbounded model with the same
        // priors, refitted here independently.
        let unbounded = model.clone().bounds(LogisticCredibilityBounds::unbounded());
        let map = unbounded.fit(&panel).unwrap();
        assert!(map.converged());
        for (a, b) in fit.map().params().iter().zip(map.params()) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{a} against {b}");
        }
        // It is the density's maximum: zero gradient there, the density the
        // GLM's log posterior at every draw, and no draw above the start.
        let post = unbounded.posterior(&panel).unwrap();
        let start: Vec<f64> = post.free().iter().map(|&j| map.params()[j]).collect();
        let mut g = vec![0.0; start.len()];
        post.log_density(&start, Some(&mut g));
        let norm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(norm < 1e-4, "gradient at the MAP fit {g:?}");
        assert!(
            (fit.map_log_density() - map.log_posterior()).abs()
                < 1e-9 * (1.0 + map.log_posterior().abs())
        );
        let mut highest = f64::NEG_INFINITY;
        for d in 0..fit.draws().n_draws() {
            let theta = fit.params(d);
            let lp = post.log_density(fit.draws().draw(d), None);
            let glm = unbounded.log_likelihood(&panel, &theta).unwrap()
                + post.log_prior(&theta).unwrap();
            assert!((lp - glm).abs() < 1e-8 * (1.0 + glm.abs()));
            highest = highest.max(lp);
        }
        assert!(
            highest <= fit.map_log_density() + 1e-9,
            "{highest} above {}",
            fit.map_log_density()
        );
        let d = fit.diagnostics().unwrap();
        assert!(d.max_rhat < 1.01 && d.min_ess_bulk > 400.0, "{d:?}");
        assert_eq!(d.divergences.iter().sum::<usize>(), 0, "{d:?}");
    }
}

// ---------------------------------------------------------------------------
// A one-parameter posterior against grid integration
// ---------------------------------------------------------------------------

/// The free parameter's prior, as the grid writes it out.
#[derive(Clone, Copy)]
enum Prior {
    /// `N(mean, sd)` on the parameter.
    Normal(f64, f64),
    /// `Gamma(a, rate b)` on `e^x` (Listing 2's brms default on the shape),
    /// on `x` with its Jacobian: `a x - b e^x` up to a constant.
    ShapeGamma(f64, f64),
}

/// The exact log posterior of `model` (every parameter but `free` fixed at
/// `theta`) at `x`, up to a constant: the case-weighted gamma
/// log-likelihood written out here on the training rows with positive
/// exposure, the rates from `components`, plus the free parameter's prior.
fn written_out(
    model: &LogisticCredibility,
    panel: &ExperiencePanel,
    theta: &[f64],
    free: usize,
    prior: Prior,
    x: f64,
) -> f64 {
    let mut t = theta.to_vec();
    t[free] = x;
    let c = model.components(panel, &t, None).unwrap();
    let names = model.parameter_names(panel);
    let shape = t[names.iter().position(|n| n == "log_shape").unwrap()].exp();
    let rows: Vec<usize> = (0..panel.n_rows())
        .filter(|&i| panel.is_train()[i] && panel.exposure()[i] > 0.0)
        .collect();
    let omega = model.weight_exponent;
    let mean_w = rows
        .iter()
        .map(|&i| panel.exposure()[i].powf(omega))
        .sum::<f64>()
        / rows.len() as f64;
    let mut ll = 0.0;
    for &i in &rows {
        let w = panel.exposure()[i].powf(omega) / mean_w;
        let (y, mu) = (panel.response()[i], c.rate[i]);
        ll += w
            * (shape * (shape / mu).ln() + (shape - 1.0) * y.ln() - shape * y / mu
                - ln_gamma(shape));
    }
    match prior {
        Prior::Normal(mean, sd) => {
            let z = (x - mean) / sd;
            ll - 0.5 * z * z
        }
        Prior::ShapeGamma(a, b) => ll + a * x - b * x.exp(),
    }
}

fn check_against_grid(panel: &ExperiencePanel, name: &str, prior: Prior, seed: u64) {
    let base = listing_2(Some(FeatureDesign::intercept_only()))
        .bounds(LogisticCredibilityBounds::unbounded());
    let map = base.fit(panel).unwrap();
    let names = map.names().to_vec();
    let free = names.iter().position(|n| n == name).unwrap();
    // Hold every other parameter at the MAP fit.
    let mut model = base.clone();
    for (j, n) in names.iter().enumerate() {
        if j != free {
            model = model.fix(n, map.params()[j]);
        }
    }
    let fit = BayesLogisticCredibility::new(model.clone())
        .sampler(sampler(seed))
        .fit(panel)
        .unwrap();
    assert_eq!(fit.free_names(), [name]);
    // Grid: 12 model standard errors of the full MAP fit and, for a normal
    // prior, 10 prior standard deviations either side, whichever reaches
    // further, in 8001 points; the density must be negligible at both ends.
    let se = map.model_standard_errors()[free];
    let centre = map.params()[free];
    let (lo, hi) = match prior {
        Prior::Normal(mean, sd) => (
            (centre - 12.0 * se).min(mean - 10.0 * sd),
            (centre + 12.0 * se).max(mean + 10.0 * sd),
        ),
        Prior::ShapeGamma(..) => (centre - 12.0 * se, centre + 12.0 * se),
    };
    let m = 8001;
    let xs: Vec<f64> = (0..m)
        .map(|k| lo + (hi - lo) * k as f64 / (m - 1) as f64)
        .collect();
    let lp: Vec<f64> = xs
        .iter()
        .map(|&x| written_out(&model, panel, map.params(), free, prior, x))
        .collect();
    let top = lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let dens: Vec<f64> = lp.iter().map(|v| (v - top).exp()).collect();
    assert!(dens[0] < 1e-12 && dens[m - 1] < 1e-12, "grid too narrow for {name}");
    let h = xs[1] - xs[0];
    let mut cdf = vec![0.0; m];
    for k in 1..m {
        cdf[k] = cdf[k - 1] + 0.5 * h * (dens[k] + dens[k - 1]);
    }
    let z = cdf[m - 1];
    let trapezoid = |f: &dyn Fn(f64) -> f64| {
        (1..m)
            .map(|k| 0.5 * h * (f(xs[k]) * dens[k] + f(xs[k - 1]) * dens[k - 1]))
            .sum::<f64>()
            / z
    };
    let mean = trapezoid(&|x| x);
    let sd = trapezoid(&|x| (x - mean).powi(2)).sqrt();
    let quantile = |p: f64| {
        let k = cdf.iter().position(|c| c / z >= p).unwrap();
        let (c0, c1) = (cdf[k - 1] / z, cdf[k] / z);
        xs[k - 1] + (p - c0) / (c1 - c0) * h
    };
    let chains = fit.draws().parameter(0);
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    let all: Vec<f64> = chains.concat();
    let n = all.len() as f64;
    let s_mean = all.iter().sum::<f64>() / n;
    let s_sd = (all.iter().map(|v| (v - s_mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let mcse = mcse_mean(&refs).unwrap();
    let ess = ess_bulk(&refs).unwrap();
    eprintln!(
        "{name} seed {seed}: grid mean {mean:.5} sd {sd:.5}; NUTS mean {s_mean:.5} (mcse {mcse:.5}) sd {s_sd:.5} (ess {ess:.0})"
    );
    assert!(
        (s_mean - mean).abs() <= 4.0 * mcse,
        "{name} seed {seed}: mean {s_mean} against {mean}"
    );
    assert!(
        (s_sd - sd).abs() <= 4.0 * sd / (2.0 * ess).sqrt(),
        "{name} seed {seed}: sd {s_sd} against {sd}"
    );
    for p in [0.05, 0.5, 0.95] {
        let q = quantile(p);
        let below = all.iter().filter(|&&v| v <= q).count() as f64 / n;
        let ess_p = ess_quantile(&refs, p).unwrap();
        let tol = 4.0 * (p * (1.0 - p) / ess_p).sqrt();
        assert!(
            (below - p).abs() <= tol,
            "{name} seed {seed}: {below} of the draws below the grid's {p} quantile {q} (tolerance {tol})"
        );
    }
}

#[test]
fn bayes_logistic_credibility_one_parameter_posterior_matches_grid_integration() {
    let panel = synthetic_panel(60, 2);
    // The decay's logit (prior N(0, 1.5)) and the log shape (Listing 2's
    // Gamma(0.01, 0.01) on the shape) always; Z's slope (prior
    // N(0.5, 0.5)) too, and all three over eight seeds, in the full run.
    let shape = Prior::ShapeGamma(0.01, 0.01);
    check_against_grid(&panel, "decay.intercept", Prior::Normal(0.0, 1.5), 1);
    check_against_grid(&panel, "log_shape", shape, 1);
    if full_bayes() {
        for seed in 1..=8 {
            if seed > 1 {
                check_against_grid(&panel, "decay.intercept", Prior::Normal(0.0, 1.5), seed);
                check_against_grid(&panel, "log_shape", shape, seed);
            }
            check_against_grid(&panel, "z.log_lookback_exposure", Prior::Normal(0.5, 0.5), seed);
        }
    }
}

// ---------------------------------------------------------------------------
// Commercial Auto (runtime extract; ignored in CI)
// ---------------------------------------------------------------------------

/// sha256 of the extract the targets were recorded on (cas-schedule-p
/// 2026.6.13, publish 20260613_041006; `knowledge/datasets/morris-2026-comauto.md`).
const COMAUTO_SHA256: &str = "6ea2023f106fb21470237aa387d057c9e72890abebe24e060d82b080d15768f5";

fn target_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("target/logistic_credibility")
}

fn comauto_panel() -> ExperiencePanel {
    let path = target_dir().join("comauto_98_07_ult.csv");
    assert!(
        path.exists(),
        "Commercial Auto runtime extract missing at {}. Run `uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` first.",
        path.display()
    );
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(
        sha256_hex(&bytes),
        COMAUTO_SHA256,
        "{} is not the extract the targets were recorded on",
        path.display()
    );
    let text = String::from_utf8(bytes).unwrap();
    let (mut accounts, mut periods, mut exposure, mut loss, mut is_train) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for line in text.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split(',').collect();
        let yr: i64 = cols[1].parse().unwrap();
        accounts.push(cols[0].to_string());
        periods.push(yr);
        exposure.push(cols[2].parse::<f64>().unwrap());
        loss.push(cols[3].parse::<f64>().unwrap());
        is_train.push((2001..=2005).contains(&yr));
    }
    ExperiencePanel::new(
        &accounts,
        &periods,
        &exposure,
        &loss,
        ExperienceInput::Amount,
        &is_train,
        ExperiencePanelOptions::new()
            .max_lags(7)
            .calendar_normalization(CalendarNormalization::Retrospective)
            .exposure_bands(3),
    )
    .unwrap()
}

/// `|got - paper| <= half + 4 sd`: the paper's print rounding and four seed
/// standard deviations (seeds 1 to 10).
fn near_paper(what: &str, got: f64, paper: f64, half: f64, sd: f64) {
    let tol = half + 4.0 * sd;
    eprintln!("{what}: {got:.4} against the paper's {paper} (tolerance {tol:.4})");
    assert!(
        (got - paper).abs() <= tol,
        "{what}: {got} against the paper's {paper}, tolerance {tol}"
    );
}

fn paper_fit(panel: &ExperiencePanel, decay: Option<FeatureDesign>) -> BayesLogisticCredibilityFit {
    BayesLogisticCredibility::new(listing_2(decay))
        .sampler(BayesLogisticCredibility::paper_sampler())
        .fit(panel)
        .unwrap()
}

fn band_hits(c: &PredictiveCoverage) -> Vec<usize> {
    c.bands.iter().map(|b| b.covered).collect()
}

#[test]
#[ignore = "reads the runtime-extracted CAS Schedule P Commercial Auto panel (not committed per CAS Terms of Use); run `uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` first"]
fn bayes_logistic_credibility_comauto_matches_morris_2026() {
    let panel = comauto_panel();
    let fit = BayesLogisticCredibility::paper().fit(&panel).unwrap();
    let logistic = |x: f64| 1.0 / (1.0 + (-x).exp());

    // Sampler health: no divergence, R̂ below 1.01, bulk and tail ESS above
    // 400.
    let d = fit.diagnostics().unwrap();
    eprintln!("diagnostics {d:?}");
    assert_eq!(d.divergences.iter().sum::<usize>(), 0);
    assert!(
        d.max_rhat < 1.01 && d.min_ess_bulk > 400.0 && d.min_ess_tail > 400.0,
        "{d:?}"
    );

    // Posterior means (Table 10, Appendix D) and 95% intervals (Section
    // 3.4, Appendix D). The paper's λ are `plogis` of the logit's posterior
    // mean, the companion code's plug-in.
    let m = fit.posterior_mean();
    assert_eq!(
        fit.names()[5..],
        ["decay.band:Small", "decay.band:Mid", "decay.band:Large"]
    );
    near_paper("alpha", m[0], -0.222, 0.0005, 0.0014);
    near_paper("beta", m[1], 0.127, 0.0005, 0.0008);
    near_paper("a_Z", m[2], 0.561, 0.0005, 0.0021);
    // The rule's sd as first declared (0.0016); every corrected run lies
    // below the paper's 0.058 (module doc).
    near_paper("b_Z", m[3], 0.058, 0.0005, 0.0016);
    near_paper("lambda Small", logistic(m[5]), 0.60, 0.005, 0.0031);
    near_paper("lambda Mid", logistic(m[6]), 0.84, 0.005, 0.0027);
    near_paper("lambda Large", logistic(m[7]), 0.13, 0.005, 0.0008);
    let iv = fit.intervals(0.95).unwrap();
    let get = |name: &str| iv.iter().find(|p| p.name == name).unwrap().clone();
    let (a, b) = (get("complement.intercept"), get("complement.log_exposure"));
    near_paper("alpha lower", a.lower, -0.321, 0.0005, 0.0025);
    near_paper("alpha upper", a.upper, -0.121, 0.0005, 0.0042);
    near_paper("beta lower", b.lower, 0.072, 0.0005, 0.0022);
    near_paper("beta upper", b.upper, 0.180, 0.0005, 0.0017);
    // The paper prints the Small band's upper end as 0.9, one decimal,
    // so its half-unit is 0.05.
    for (band, lo, hi, h_hi, sd_lo, sd_hi) in [
        ("Small", 0.27, 0.9, 0.05, 0.0058, 0.0057),
        ("Mid", 0.44, 0.98, 0.005, 0.0153, 0.0015),
        ("Large", 0.03, 0.28, 0.005, 0.0015, 0.0021),
    ] {
        let p = get(&format!("lambda.band:{band}"));
        eprintln!("lambda {band}: posterior mean {:.4}, median {:.4}", p.mean, p.median);
        near_paper(&format!("lambda {band} lower"), p.lower, lo, 0.005, sd_lo);
        near_paper(&format!("lambda {band} upper"), p.upper, hi, h_hi, sd_hi);
    }

    // Held-out wMSE (Table 3, tercile row): the plug-in rate at the
    // posterior means on the absolute scale, 2006 and 2007.
    let test: Vec<bool> = panel.periods().iter().map(|&t| t >= 2006).collect();
    let pick = |v: &[f64]| {
        (0..panel.n_rows())
            .filter(|&i| test[i])
            .map(|i| v[i])
            .collect::<Vec<_>>()
    };
    let plug = fit.plug_in(&panel, None).unwrap();
    let wmse = weighted_mse(
        &pick(panel.raw_ratios()),
        &pick(&plug.absolute_rate),
        &pick(panel.exposure()),
        MseScale::Ratio,
    )
    .unwrap();
    near_paper("held-out wMSE (1e-3)", wmse * 1e3, 7.96, 0.005, 0.0040);

    // The worked example (Section 5.3, Table 10): posterior mean rate,
    // plug-in rate and R*(0.95), on the absolute scale, for 2007.
    let post = fit.account_posterior(&panel, Some(&test), 0.95, None).unwrap();
    let cons = fit
        .conservative_rate(&panel, 0.95, Some(&test), None)
        .unwrap();
    let row = |nep: f64| {
        post.rows
            .iter()
            .position(|&i| panel.periods()[i] == 2007 && panel.exposure()[i] == nep)
            .unwrap()
    };
    for (label, nep, mean, plug_in, r_star, sd) in [
        ("MWFB", 933.0, 1.41, 1.44, 1.59, [0.0011, 0.0010, 0.0044]),
        ("HN", 50347.0, 0.73, 0.73, 0.76, [0.0002, 0.0002, 0.0007]),
    ] {
        let k = row(nep);
        near_paper(&format!("{label} posterior mean rate"), post.absolute_rate.mean[k], mean, 0.005, sd[0]);
        near_paper(&format!("{label} plug-in rate"), post.plug_in_absolute_rate[k], plug_in, 0.005, sd[1]);
        near_paper(&format!("{label} R*(0.95)"), cons.absolute_rate[k], r_star, 0.005, sd[2]);
        eprintln!(
            "{label}: Z {:.3} [{:.3}, {:.3}], rate {:.3} [{:.3}, {:.3}], load {:.1} points",
            post.z.mean[k],
            post.z.lower[k],
            post.z.upper[k],
            post.absolute_rate.mean[k],
            post.absolute_rate.lower[k],
            post.absolute_rate.upper[k],
            100.0 * (cons.absolute_rate[k] - post.absolute_rate.mean[k])
        );
    }

    // PSIS-LOO (Section 3.4): tercile against scalar λ, and scalar against
    // λ = 1 (no decay), by the ELPD difference and its standard error.
    let scalar = paper_fit(&panel, Some(FeatureDesign::intercept_only()));
    let none = paper_fit(&panel, None);
    let c1 = fit.compare(&scalar).unwrap();
    let c2 = scalar.compare(&none).unwrap();
    near_paper("tercile - scalar ELPD", c1.elpd_diff, 7.3, 0.05, 0.2565);
    near_paper("its SE", c1.se, 3.4, 0.05, 0.0138);
    near_paper("scalar - no decay ELPD", c2.elpd_diff, 36.9, 0.05, 0.2838);
    near_paper("its SE", c2.se, 16.0, 0.05, 0.0908);
    for f in [&fit, &scalar, &none] {
        assert!(f.loo().unwrap().bad_observations().is_empty());
    }

    // Posterior predictive coverage at 95% on the 192 held-out rows
    // (Appendix C, Table 11 and its footnote: the tercile fit "about 67%").
    let cov = fit.coverage(&panel, &test, 0.95, 7, None).unwrap();
    let scov = scalar.coverage(&panel, &test, 0.95, 7, None).unwrap();
    let pcov = scalar.map().coverage(&panel, &test, 0.95, None).unwrap();
    eprintln!("tercile coverage {}/192 {:?} (paper about 67%)", cov.covered, band_hits(&cov));
    eprintln!(
        "scalar coverage {}/192 {:?}; its MAP plug-in {}/192 {:?} (Table 11: 67.2%, Small 35, Mid 41, Large 53)",
        scov.covered,
        band_hits(&scov),
        pcov.covered,
        band_hits(&pcov)
    );
    near_paper("tercile coverage (%)", 100.0 * cov.rate, 67.0, 0.5, 100.0 * 0.97 / 192.0);
}
