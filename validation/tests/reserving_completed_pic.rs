//! The completed paid triangle of Merz and Wüthrich's paid-incurred chain
//! (`docs/design/reserving-v02.md`, decision 38 item 18, #1249): each future
//! paid cell is its posterior mean given the origin's latest paid and latest
//! incurred value, with the square root of its mean squared error of
//! prediction, the last cell the fit's ultimate and `std_err`. R's
//! `PaidIncurredChain` gives only ultimates, so the cells are checked here
//! against a Monte Carlo run of the model that conditions on the latest
//! incurred by weighting, without the closed form's normal conditioning.

use prospicio_math::linalg::cholesky;
use prospicio_reserving::{
    CellStatus, CompletedTriangle, PaidIncurredChain, PicConvention, PicFit,
};
use prospicio_validation::{triangle, triangle_columns};

fn fit(dataset: &str, convention: PicConvention) -> (PicFit, CompletedTriangle) {
    let tri = triangle_columns(dataset, &["paid", "incurred"]);
    let fit = PaidIncurredChain {
        convention,
        ..Default::default()
    }
    .fit(&tri, "paid", "incurred")
    .unwrap();
    let completed = fit.completed(&tri, "paid").unwrap();
    (fit, completed)
}

#[test]
fn each_row_ends_at_the_ultimate_with_its_std_err() {
    for dataset in ["usaa", "dahms"] {
        for convention in [PicConvention::Model, PicConvention::RChainLadder] {
            let (fit, c) = fit(dataset, convention);
            let n = fit.ages.len();
            assert_eq!(c.development, fit.ages);
            assert!(!c.has_tail_age && c.spread.is_none());
            assert_eq!(c.column, "paid");
            for o in 0..n {
                let k = n - 1 - o;
                assert_eq!(c.latest_position[o], k);
                assert_eq!(c.get(o, k), Some(fit.latest_paid[o]));
                assert_eq!(c.get(o, n - 1), Some(fit.ultimate[o]));
                if o == 0 {
                    // The oldest origin is settled.
                    assert_eq!(c.status(0, n - 1), CellStatus::Observed);
                    assert_eq!(c.rmsep(0, n - 1), None);
                    continue;
                }
                let se = c.rmsep(o, n - 1).unwrap();
                let rel = (se / fit.std_err[o] - 1.0).abs();
                assert!(rel < 1e-10, "{dataset} {o}: {se} vs {}", fit.std_err[o]);
                // Every future cell is projected, with an error. The errors
                // need not grow along the row: the latest incurred bears on
                // the ultimate more than on the paid cells before it, so on
                // Dahms' 2003 origin the ultimate's error is below the
                // previous cell's.
                for j in k + 1..n {
                    assert_eq!(c.status(o, j), CellStatus::Projected);
                    assert!(c.rmsep(o, j).unwrap() > 0.0, "{dataset} {o} {j}");
                }
            }
            assert!(c.to_long().column("rmsep").is_some());
        }
    }
}

/// A uniform on (0, 1) from a 64-bit xorshift.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

#[test]
fn the_cells_are_the_models_conditional_means() {
    // Draw the parameters from the posterior and the paid log link ratios
    // from the model, and weight each draw by the density of the origin's
    // observed log(I/P) given them: the incurred side's sum of future log
    // link ratios is N(sum Psi, sum tau^2), independent of paid.
    let (fit, c) = fit("usaa", PicConvention::Model);
    let n = fit.ages.len();
    let dim = fit.posterior_mean.len();
    let chol = cholesky(&fit.posterior_covariance, dim).unwrap();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let draws = 400_000;
    for o in [3, n / 2, n - 1] {
        let k = n - 1 - o;
        let y = (fit.latest_incurred[o] / fit.latest_paid[o]).ln();
        let t2: f64 = fit.tau[k..].iter().map(|t| t * t).sum();
        let mut sums = vec![0.0; n];
        let mut total_weight = 0.0;
        for _ in 0..draws {
            let z: Vec<f64> = (0..dim).map(|_| rng.normal()).collect();
            let theta: Vec<f64> = (0..dim)
                .map(|r| fit.posterior_mean[r] + (0..=r).map(|s| chol[r * dim + s] * z[s]).sum::<f64>())
                .collect();
            let mut log_paid = fit.latest_paid[o].ln();
            let mut path = vec![0.0; n];
            for (m, slot) in path.iter_mut().enumerate().skip(k + 1) {
                log_paid += theta[m] + fit.sigma[m] * rng.normal();
                *slot = log_paid;
            }
            let incurred_mean: f64 = theta[n + k..].iter().sum();
            let gap = log_paid - fit.latest_paid[o].ln() - incurred_mean - y;
            let w = (-0.5 * gap * gap / t2).exp();
            total_weight += w;
            for j in k + 1..n {
                sums[j] += w * path[j].exp();
            }
        }
        for (j, sum) in sums.iter().enumerate().skip(k + 1) {
            let mc = sum / total_weight;
            let got = c.get(o, j).unwrap();
            let rel = (mc / got - 1.0).abs();
            assert!(rel < 3e-3, "origin {o} period {j}: {got} vs Monte Carlo {mc}");
        }
    }
}

#[test]
fn another_triangle_is_refused() {
    let (fit, _) = fit("usaa", PicConvention::Model);
    assert!(fit.completed(&triangle("raa"), "values").is_err());
    let tri = triangle_columns("usaa", &["paid", "incurred"]);
    assert!(fit.completed(&tri, "incurred").is_err());
}

#[test]
fn the_incurred_triangle_runs_from_the_latest_incurred_to_the_ultimate() {
    for dataset in ["usaa", "dahms"] {
        for convention in [PicConvention::Model, PicConvention::RChainLadder] {
            let tri = triangle_columns(dataset, &["paid", "incurred"]);
            let fit = PaidIncurredChain {
                convention,
                ..Default::default()
            }
            .fit(&tri, "paid", "incurred")
            .unwrap();
            let c = fit.completed_incurred(&tri, "incurred").unwrap();
            let paid = fit.completed(&tri, "paid").unwrap();
            let n = fit.ages.len();
            assert_eq!(c.column, "incurred");
            for o in 0..n {
                let k = n - 1 - o;
                assert_eq!(c.get(o, k), Some(fit.latest_incurred[o]));
                if o == 0 {
                    // The oldest origin is settled at its last paid; its
                    // incurred row is all observed, its last cell the last
                    // incurred.
                    assert_eq!(c.status(0, n - 1), CellStatus::Observed);
                    continue;
                }
                assert_eq!(c.get(o, n - 1), Some(fit.ultimate[o]));
                // The last cell is the paid triangle's: the ultimate and its
                // error.
                let (se, want) = (c.rmsep(o, n - 1).unwrap(), paid.rmsep(o, n - 1).unwrap());
                assert!((se / want - 1.0).abs() < 1e-10, "{dataset} {o}");
                for j in k + 1..n {
                    assert_eq!(c.status(o, j), CellStatus::Projected);
                    assert!(c.rmsep(o, j).unwrap() > 0.0, "{dataset} {o} {j}");
                }
            }
        }
    }
    let (fit, _) = fit("usaa", PicConvention::Model);
    let tri = triangle_columns("usaa", &["paid", "incurred"]);
    assert!(fit.completed_incurred(&tri, "paid").is_err());
}

#[test]
fn the_incurred_cells_are_the_models_conditional_means() {
    // As for paid, with the incurred cell given the draw: log I[j] =
    // log P[J] - sum_{n>=j} Psi_n - E_j, where E_j, the sum of the incurred
    // noise from j on, given the whole sum from k on (fixed by the observed
    // log(I/P)), is normal with mean gap T_j / T_k and variance
    // T_j (1 - T_j / T_k); its exponential is averaged in closed form.
    let (fit, _) = fit("usaa", PicConvention::Model);
    let tri = triangle_columns("usaa", &["paid", "incurred"]);
    let c = fit.completed_incurred(&tri, "incurred").unwrap();
    let n = fit.ages.len();
    let dim = fit.posterior_mean.len();
    let chol = cholesky(&fit.posterior_covariance, dim).unwrap();
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let draws = 400_000;
    let tail = |j: usize| fit.tau[j.min(n - 1)..].iter().map(|t| t * t).sum::<f64>();
    for o in [3, n / 2, n - 1] {
        let k = n - 1 - o;
        let y = (fit.latest_incurred[o] / fit.latest_paid[o]).ln();
        let t_k = tail(k);
        let mut sums = vec![0.0; n];
        let mut total_weight = 0.0;
        for _ in 0..draws {
            let z: Vec<f64> = (0..dim).map(|_| rng.normal()).collect();
            let theta: Vec<f64> = (0..dim)
                .map(|r| fit.posterior_mean[r] + (0..=r).map(|s| chol[r * dim + s] * z[s]).sum::<f64>())
                .collect();
            let mut log_paid = fit.latest_paid[o].ln();
            for (mean, sigma) in theta[k + 1..n].iter().zip(&fit.sigma[k + 1..n]) {
                log_paid += mean + sigma * rng.normal();
            }
            let incurred_mean: f64 = theta[n + k..].iter().sum();
            let gap = log_paid - fit.latest_paid[o].ln() - incurred_mean - y;
            let w = (-0.5 * gap * gap / t_k).exp();
            total_weight += w;
            for (j, sum) in sums.iter_mut().enumerate().skip(k + 1) {
                let t_j = tail(j);
                let psi: f64 = theta[n + j..].iter().sum();
                let (mean, var) = (gap * t_j / t_k, t_j * (1.0 - t_j / t_k));
                *sum += w * (log_paid - psi - mean + var / 2.0).exp();
            }
        }
        for (j, sum) in sums.iter().enumerate().skip(k + 1) {
            let mc = sum / total_weight;
            let got = c.get(o, j).unwrap();
            let rel = (mc / got - 1.0).abs();
            assert!(rel < 3e-3, "origin {o} period {j}: {got} vs Monte Carlo {mc}");
        }
    }
}
