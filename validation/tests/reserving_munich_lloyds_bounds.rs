//! Lloyd's projected cells and total outstanding claims against a calculation
//! that integrates the Normal process using conditional moment bounds.
//! See scripts/reserving_munich_lloyds_bounds.py and decision 39.
use prospicio_prob::Distribution;
use prospicio_reserving::MunichBootstrap;
use prospicio_validation::{reference, triangle_columns};

const SIMS: usize = 1024;
const BATCHES: usize = 24;

fn estimate(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let se = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    (mean, se)
}

#[test]
fn every_projected_mean_and_variance_matches_the_conditioned_process() {
    check_arm("reserving_munich_lloyds_bounds.csv", None);
    check_arm("reserving_munich_lloyds_fixed_bounds.csv", Some([0.1; 2]));
}

fn check_arm(file: &str, sigmas: Option<[f64; 2]>) {
    let tri = triangle_columns("lloyds_liu_verrall", &["paid", "incurred"]);
    let cases = reference(file);
    assert_eq!(cases.len(), 2 * (45 + 1));
    let mut values = vec![(Vec::new(), Vec::new()); cases.len()];
    for k in 0..BATCHES {
        let model = MunichBootstrap {
            n_sims: SIMS,
            seed: 127500 + k as u64,
            cell_levels: vec![0.5],
            ..Default::default()
        };
        let fit = match sigmas {
            Some(pair) => model.fit_with_terminal_sigmas(&tri, "paid", "incurred", pair),
            None => model.fit(&tri, "paid", "incurred"),
        }
        .unwrap();
        let paid = fit.completed_paid(&tri, "paid", &[]).unwrap();
        let incurred = fit.completed_incurred(&tri, "incurred", &[]).unwrap();
        for (case, (means, variances)) in cases.iter().zip(&mut values) {
            let (cells, reserves) = match case.get("column") {
                "paid" => (&paid, &fit.reserves_paid),
                "incurred" => (&incurred, &fit.reserves_incurred),
                other => panic!("unexpected column {other}"),
            };
            let (mean, sd) = if case.get("origin") == "total" {
                let total = reserves.total();
                (total.mean(), total.std_dev())
            } else {
                let o = case.get("origin").parse::<usize>().unwrap() - 2001;
                let j = case.get("age").parse::<usize>().unwrap() / 12 - 1;
                (cells.get(o, j).unwrap(), cells.std_dev(o, j).unwrap())
            };
            means.push(mean);
            // Both public summaries divide by n. Compare unbiased within-batch
            // variances with the sample parameter variance plus process bounds.
            variances.push(sd.powi(2) * SIMS as f64 / (SIMS - 1) as f64);
        }
    }

    for (case, (means, variances)) in cases.iter().zip(&values) {
        let number = |key| case.number(key).unwrap();
        let (mean, se_mean) = estimate(means);
        let (variance, se_variance) = estimate(variances);
        let lower = number("lower");
        let upper = number("upper");
        assert!(0. < lower && lower <= upper);
        // Independent simulations and refits. Six combined Monte Carlo SEs
        // allow for simultaneous checks on 90 cells and both reserve totals.
        let location = format!(
            "{file}: {} {} age {}",
            case.get("column"),
            case.get("origin"),
            case.get("age")
        );
        assert!(
            (mean - number("mean")).abs() <= 6. * se_mean.hypot(number("se_mean")),
            "{location}: mean {mean} (SE {se_mean}), expected {}",
            number("mean")
        );
        assert!(
            variance >= lower - 6. * se_variance.hypot(number("se_lower"))
                && variance <= upper + 6. * se_variance.hypot(number("se_upper")),
            "{location}: variance {variance} (SE {se_variance}), expected {lower} to {upper}"
        );
    }
}
