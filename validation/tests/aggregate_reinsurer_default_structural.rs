//! A structural reinsurer default model (`[reinsurer-default-structural]`,
//! `docs/design/reinsurer-default-structural.md`): a reinsurer fails when
//! its share of the industry's loss exceeds its capital.
//!
//! The cedant's gross loss `G` is fixed on a grid of lognormal quantiles,
//! and the industry's loss is `L = G / c + L_rest`, where `c` is the
//! cedant's share of the industry and `L_rest` the rest of the market's
//! loss, lognormal and drawn independently. Given `G`, reinsurer `r`
//! defaults with probability `P(L_rest > K_r / m_r - G / c)`, a lognormal
//! tail, so the mean credit loss and its standard error have closed forms
//! (with a one-dimensional quadrature for the pro-rata estate's recovery),
//! and the simulated years are checked against them. The same years show the
//! wrong-way risk the model gives without a correlation parameter: default
//! is far more frequent in the cedant's worst years.
//!
//! Default needs no random draw, so the results also have the same bits on
//! any number of threads.

use prospicio_aggregate::{EventSet, Layer, StructuralPanel, StructuralReinsurer, Tower};
use prospicio_core::StreamRng;
use prospicio_math::special::{norm_cdf, norm_quantile};
use prospicio_prob::{Empirical, KeyValue, PredictiveDistribution};

/// Distinct cedant losses on the quantile grid.
const N_GRID: usize = 1_000;
/// Years drawn at each cedant loss.
const REPS: usize = 200;
const N_YEARS: usize = N_GRID * REPS;

// The cedant's gross loss: lognormal, median 10.
const MU_G: f64 = std::f64::consts::LN_10;
const SIGMA_G: f64 = 1.0;
// The cedant's share of the industry.
const SHARE_CEDANT: f64 = 0.05;
// The rest of the market's loss: lognormal, median 800.
const MU_REST: f64 = 6.684_611_727_667_927;
const SIGMA_REST: f64 = 0.8;
// The cedant's layer: 40 xs 20.
const LIMIT: f64 = 40.0;
const ATTACHMENT: f64 = 20.0;

fn column(pd: &PredictiveDistribution, key: &[&str]) -> Vec<f64> {
    let key: Vec<KeyValue> = key.iter().map(|&k| KeyValue::from(k)).collect();
    Empirical::draws(&pd.marginal(&key).unwrap()).to_vec()
}

fn grid() -> Vec<f64> {
    (0..N_GRID)
        .map(|k| (MU_G + SIGMA_G * norm_quantile((k as f64 + 0.5) / N_GRID as f64)).exp())
        .collect()
}

/// Year `i`'s cedant loss and industry loss: grid point `i / REPS`, and
/// the rest of the market drawn from stream `i`.
fn years() -> (Vec<f64>, Vec<f64>) {
    let grid = grid();
    let gross: Vec<f64> = (0..N_YEARS).map(|i| grid[i / REPS]).collect();
    let industry = gross
        .iter()
        .enumerate()
        .map(|(i, &g)| {
            let z = norm_quantile(StreamRng::new(41, i as u64).next_open01());
            g / SHARE_CEDANT + (MU_REST + SIGMA_REST * z).exp()
        })
        .collect();
    (gross, industry)
}

fn ceded(g: f64) -> f64 {
    (g - ATTACHMENT).clamp(0.0, LIMIT)
}

// Re A: 10% of the industry, capital 250, a fixed 40% recovery, collateral
// 5, a 60% line. Re B: 5% of the industry, capital 120, a pro-rata estate
// with no haircut, a 40% line.
const M_A: f64 = 0.1;
const K_A: f64 = 250.0;
const R_A: f64 = 0.4;
const C_A: f64 = 5.0;
const S_A: f64 = 0.6;
const M_B: f64 = 0.05;
const K_B: f64 = 120.0;
const R_B: f64 = 1.0;
const S_B: f64 = 0.4;

fn panel() -> StructuralPanel {
    StructuralPanel::new(vec![
        StructuralReinsurer::new("Re A", M_A, K_A, R_A)
            .unwrap()
            .collateral(C_A)
            .unwrap(),
        StructuralReinsurer::new("Re B", M_B, K_B, R_B)
            .unwrap()
            .pro_rata_estate(true),
    ])
    .unwrap()
    .line("Re A", "cat", S_A)
    .unwrap()
    .line("Re B", "cat", S_B)
    .unwrap()
}

/// The probability that a reinsurer with share `m` and capital `k` fails
/// given the cedant's loss `g`: `P(L_rest > k / m - g / c)`.
fn p_default(m: f64, k: f64, g: f64) -> f64 {
    let t = k / m - g / SHARE_CEDANT;
    if t <= 0.0 {
        1.0
    } else {
        1.0 - norm_cdf((t.ln() - MU_REST) / SIGMA_REST)
    }
}

/// The first two moments of the share lost by a pro-rata estate with share
/// `m`, capital `k` and no haircut, `(1 - k / (m L)) 1{m L > k}`, given the
/// cedant's loss `g`, by the trapezoid rule over the rest of the market's
/// normal score (the integrand is continuous, 0 at the threshold).
fn estate_moments(m: f64, k: f64, g: f64) -> (f64, f64) {
    const N: usize = 16_000;
    const Z: f64 = 9.0;
    let h = 2.0 * Z / N as f64;
    let (mut m1, mut m2) = (0.0, 0.0);
    for j in 0..=N {
        let z = -Z + j as f64 * h;
        let l = g / SHARE_CEDANT + (MU_REST + SIGMA_REST * z).exp();
        let lost = if m * l > k { 1.0 - k / (m * l) } else { 0.0 };
        let w = if j == 0 || j == N { 0.5 } else { 1.0 } * h;
        let phi = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        m1 += w * phi * lost;
        m2 += w * phi * lost * lost;
    }
    (m1, m2)
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

#[test]
fn the_mean_credit_loss_matches_its_closed_form_given_the_cedants_loss() {
    let (gross, industry) = years();
    let tower = Tower::new(vec![Layer::xol("cat", LIMIT, ATTACHMENT).unwrap()]).unwrap();
    let result = tower.apply_annual(&gross).unwrap();
    let panel = panel();
    let by = panel.by_reinsurer(&result, &industry).unwrap();
    let after = panel.apply(&result, &industry).unwrap();

    // Exact conditional moments, one grid point at a time.
    let (mut mean_a, mut var_a, mut mean_b, mut var_b, mut pd_a) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &g in &grid() {
        let x = ceded(g);
        let p = p_default(M_A, K_A, g);
        let a = (1.0 - R_A) * (S_A * x - C_A).max(0.0);
        mean_a += a * p;
        var_a += a * a * p * (1.0 - p);
        pd_a += p;
        let (m1, m2) = estate_moments(M_B, K_B, g);
        let b = S_B * x;
        mean_b += b * m1;
        var_b += b * b * (m2 - m1 * m1);
    }
    let n = N_GRID as f64;
    let (mean_a, mean_b, pd_a) = (mean_a / n, mean_b / n, pd_a / n);
    // The simulated mean's standard error: REPS independent years at each
    // grid point.
    let se_a = (var_a / n / N_YEARS as f64).sqrt();
    let se_b = (var_b / n / N_YEARS as f64).sqrt();

    let sim_a = mean(&column(&by, &["credit_loss", "Re A"]));
    let sim_b = mean(&column(&by, &["credit_loss", "Re B"]));
    let z_a = (sim_a - mean_a) / se_a;
    let z_b = (sim_b - mean_b) / se_b;
    eprintln!("Re A {sim_a} against {mean_a} (z {z_a}); Re B {sim_b} against {mean_b} (z {z_b})");
    assert!(z_a.abs() < 4.0, "Re A: {sim_a} against {mean_a}, z {z_a}");
    assert!(z_b.abs() < 4.0, "Re B: {sim_b} against {mean_b}, z {z_b}");

    // The default frequency against its closed form (binomial error).
    let freq_a = mean(&column(&by, &["default", "Re A"]));
    let se_freq = (pd_a * (1.0 - pd_a) / N_YEARS as f64).sqrt();
    assert!(
        ((freq_a - pd_a) / se_freq).abs() < 4.0,
        "{freq_a} against {pd_a}"
    );

    // The layer's credit loss is the two reinsurers' together.
    let layer = mean(&column(&after, &["credit_loss", "cat"]));
    assert!((layer - (sim_a + sim_b)).abs() < 1e-9 * (1.0 + layer));
}

#[test]
fn default_clusters_in_the_cedants_worst_years() {
    let (gross, industry) = years();
    let tower = Tower::new(vec![Layer::xol("cat", LIMIT, ATTACHMENT).unwrap()]).unwrap();
    let result = tower.apply_annual(&gross).unwrap();
    let by = panel().by_reinsurer(&result, &industry).unwrap();
    let default = column(&by, &["default", "Re A"]);
    let lost = column(&by, &["credit_loss", "Re A"]);
    // The grid is in increasing order, so the last tenth of the years are the
    // cedant's worst tenth.
    let top = N_YEARS - N_YEARS / 10;
    let all = mean(&default);
    eprintln!("default frequency: all years {all}");
    let worst = mean(&default[top..]);
    let grid = grid();
    let exact_worst =
        grid[N_GRID - N_GRID / 10..].iter().map(|&g| p_default(M_A, K_A, g)).sum::<f64>()
            / (N_GRID / 10) as f64;
    let se = (exact_worst * (1.0 - exact_worst) / (N_YEARS / 10) as f64).sqrt();
    assert!(((worst - exact_worst) / se).abs() < 4.0, "{worst} against {exact_worst}");
    assert!(worst > 2.0 * all, "worst tenth {worst}, all years {all}");
    // The wrong-way risk: the mean credit loss is well above what the same
    // probability of default would give independently of the cedant's loss.
    let exposure: f64 = gross
        .iter()
        .map(|&g| (1.0 - R_A) * (S_A * ceded(g) - C_A).max(0.0))
        .sum::<f64>()
        / N_YEARS as f64;
    assert!(mean(&lost) > 2.0 * all * exposure, "{} against {}", mean(&lost), all * exposure);
}

fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

fn bits(pd: &PredictiveDistribution) -> Vec<u64> {
    pd.draw_matrix().iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_results_have_the_same_bits_on_any_number_of_threads() {
    const N: usize = 6_000;
    const T: usize = 3;
    let tower = Tower::new(vec![
        Layer::xol("1m xs 1m", 1e6, 1e6).unwrap(),
        Layer::xol("3m xs 2m", 3e6, 2e6).unwrap(),
    ])
    .unwrap();
    let loss = |i: usize, t: usize| {
        let u = StreamRng::new(7 + t as u64, i as u64).next_open01();
        (13.5 + 1.2 * norm_quantile(u)).exp()
    };
    let one = tower
        .apply_annual(&(0..N).map(|i| loss(i, 0)).collect::<Vec<_>>())
        .unwrap();
    let years: Vec<EventSet> = (0..T)
        .map(|t| EventSet::from_years((0..N).map(|i| vec![loss(i, t)]).collect(), t as u64).unwrap())
        .collect();
    let term = tower.apply_term(&years).unwrap();
    let industry: Vec<f64> = (0..N * T)
        .map(|k| 40.0 * loss(k, 9) + 3e7 * StreamRng::new(5, k as u64).next_open01())
        .collect();
    let panel = StructuralPanel::new(vec![
        StructuralReinsurer::new("Re A", 0.02, 1.5e6, 0.4)
            .unwrap()
            .collateral(5e5)
            .unwrap(),
        StructuralReinsurer::new("Re B", 0.05, 2e6, 0.9)
            .unwrap()
            .pro_rata_estate(true),
        StructuralReinsurer::new("Re C", 0.01, 4e5, 0.5).unwrap(),
    ])
    .unwrap()
    .line("Re A", "1m xs 1m", 0.5)
    .unwrap()
    .line("Re B", "1m xs 1m", 0.5)
    .unwrap()
    .line("Re A", "3m xs 2m", 0.3)
    .unwrap()
    .line("Re C", "3m xs 2m", 0.7)
    .unwrap();
    let run = || {
        [
            bits(&panel.apply(&one, &industry[..N]).unwrap()),
            bits(&panel.by_reinsurer(&one, &industry[..N]).unwrap()),
            bits(&panel.apply_term(&term, T, &industry).unwrap()),
            bits(&panel.by_reinsurer_term(&term, T, &industry).unwrap()),
        ]
    };
    let single = in_pool(1, run);
    // Some reinsurers default and some do not, so the check is not vacuous.
    let by = panel.by_reinsurer_term(&term, T, &industry).unwrap();
    let defaults: f64 = mean(&column_term(&by, "default", "Re A", 3));
    assert!(defaults > 0.0 && defaults < 1.0, "{defaults}");
    for threads in [2, 3, 8] {
        assert!(in_pool(threads, run) == single, "{threads} threads differ from one");
    }
}

fn column_term(pd: &PredictiveDistribution, kind: &str, name: &str, year: i64) -> Vec<f64> {
    let key = vec![KeyValue::from(kind), KeyValue::from(name), KeyValue::Int(year)];
    Empirical::draws(&pd.marginal(&key).unwrap()).to_vec()
}
