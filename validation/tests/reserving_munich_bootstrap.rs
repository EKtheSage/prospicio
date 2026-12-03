//! Liu and Verrall's (2010) bootstrap of the Munich chain ladder
//! (`MunichBootstrap`, `reserving-v02.md` decision 39) on Quarg and Mack's
//! example (`data/mcl.csv`) and Liu and Verrall's Lloyd's example
//! (`data/lloyds_liu_verrall.csv`), against
//! `reference/reserving_munich_bootstrap_python.csv`
//! (`scripts/reserving_munich_bootstrap_python.py`): a numpy port written
//! from the paper, whose resampled parameters `MunichBootstrapFit::resampled`
//! reproduces to round-off for fixed picks, and whose simulated moments the
//! bootstrap's match within four combined Monte Carlo standard errors; and
//! the Munich point reserves against the paper's Table 8 (the
//! `liu_verrall_2010;munich` rows).

use prospicio_prob::Distribution;
use prospicio_reserving::{
    CellStatus, Error, MackProcess, MunichBootstrap, MunichBootstrapFit, MunichChainLadder, Tail,
    Triangle,
};
use prospicio_validation::{Case, check, reference, triangle_columns};

const REFERENCE: &str = "reserving_munich_bootstrap_python.csv";

fn triangle(dataset: &str) -> Triangle {
    let name = match dataset {
        "mcl" => "mcl",
        "lloyds" => "lloyds_liu_verrall",
        other => panic!("unknown dataset {other}"),
    };
    triangle_columns(name, &["paid", "incurred"])
}

fn boot(n_sims: usize, seed: u64) -> MunichBootstrap {
    MunichBootstrap {
        n_sims,
        seed,
        ..Default::default()
    }
}

fn fit(dataset: &str, n_sims: usize, seed: u64) -> MunichBootstrapFit {
    boot(n_sims, seed)
        .fit(&triangle(dataset), "paid", "incurred")
        .unwrap()
}

fn picks(scheme: &str, n: usize) -> Vec<usize> {
    match scheme {
        "identity" => (0..n).collect(),
        "stride" => (0..n).map(|s| (7 * s + 3) % n).collect(),
        "reverse" => (0..n).rev().collect(),
        other => panic!("unknown picks {other}"),
    }
}

fn n_quadruples(fit: &MunichBootstrapFit) -> usize {
    fit.residuals_paid.iter().filter(|r| !r.is_nan()).count()
}

#[test]
fn resampled_parameters_match_the_numpy_port() {
    let cases: Vec<Case> = reference(REFERENCE)
        .into_iter()
        .filter(|c| c.get("test").starts_with("resampled;"))
        .collect();
    let fits = [("mcl", fit("mcl", 10, 0)), ("lloyds", fit("lloyds", 10, 0))];
    check(&cases, |case| {
        let f = &fits.iter().find(|(d, _)| *d == case.get("dataset"))?.1;
        let scheme = case.get("test").strip_prefix("resampled;")?;
        let r = f.resampled(&picks(scheme, n_quadruples(f))).ok()?;
        let k = || case.number("arg").map(|a| a as usize);
        let origin = || {
            let year = case.number("arg")? as i32;
            f.munich
                .origins
                .iter()
                .position(|p| p.start().year() == year)
        };
        match case.get("quantity") {
            "ldf_paid" => r.ldf_paid.get(k()?).copied(),
            "sigma_paid" => r.sigma_paid.get(k()?).copied(),
            "ldf_incurred" => r.ldf_incurred.get(k()?).copied(),
            "sigma_incurred" => r.sigma_incurred.get(k()?).copied(),
            "q" => r.q.get(k()?).copied(),
            "q_inverse" => r.q_inverse.get(k()?).copied(),
            "rho_paid" => r.rho_paid.get(k()?).copied(),
            "rho_incurred" => r.rho_incurred.get(k()?).copied(),
            "lambda_paid" => Some(r.lambda_paid),
            "lambda_incurred" => Some(r.lambda_incurred),
            "ultimate_paid" => Some(r.ultimate_paid[origin()?]),
            "ultimate_incurred" => Some(r.ultimate_incurred[origin()?]),
            _ => None,
        }
    });
}

/// The mean and standard deviation of a reserve's simulated column, `arg`
/// an origin year or `total`.
fn moment(f: &MunichBootstrapFit, case: &Case) -> Option<f64> {
    let (stat, response) = case.get("quantity").split_once('_')?;
    let (stat, response) = match (stat, response) {
        ("mean", r) => ("mean", r),
        ("std", r) => ("std_dev", r.strip_prefix("dev_")?),
        _ => return None,
    };
    let draws = match response {
        "paid" => &f.reserves_paid,
        "incurred" => &f.reserves_incurred,
        _ => return None,
    };
    let sampled = match case.get("arg") {
        "total" => draws.total().clone(),
        year => {
            let year: i32 = year.parse().ok()?;
            let at = f
                .munich
                .origins
                .iter()
                .position(|p| p.start().year() == year)?;
            draws.marginal(&draws.components()[at].clone())?
        }
    };
    Some(match stat {
        "mean" => sampled.mean(),
        _ => sampled.std_dev(),
    })
}

#[test]
fn simulated_moments_match_the_numpy_port() {
    let cases: Vec<Case> = reference(REFERENCE)
        .into_iter()
        .filter(|c| c.get("test") == "simulated")
        .collect();
    // The reference's tolerance counts a run of 50,000 simulations.
    let fits = [
        ("mcl", fit("mcl", 50_000, 7)),
        ("lloyds", fit("lloyds", 50_000, 7)),
    ];
    check(&cases, |case| {
        let f = &fits.iter().find(|(d, _)| *d == case.get("dataset"))?.1;
        moment(f, case)
    });
}

#[test]
fn the_papers_munich_reserves_are_reproduced() {
    // The deterministic Munich fit behind the bootstrap against Liu and
    // Verrall's Table 8 (MCL column) on the Lloyd's data. The paper's
    // bootstrap moments are not reference rows (see the generator).
    let cases: Vec<Case> = reference(REFERENCE)
        .into_iter()
        .filter(|c| c.get("test") == "liu_verrall_2010;munich")
        .collect();
    let f = MunichChainLadder::default()
        .fit(&triangle("lloyds"), "paid", "incurred")
        .unwrap();
    let reserve = |o: usize, quantity: &str| match quantity {
        "reserve_paid" => Some(f.ultimate_paid[o] - f.latest_paid[o]),
        "reserve_incurred" => Some(f.ultimate_incurred[o] - f.latest_paid[o]),
        _ => None,
    };
    check(&cases, |case| {
        let quantity = case.get("quantity");
        match case.get("arg") {
            "total" => (0..f.origins.len()).map(|o| reserve(o, quantity)).sum(),
            year => {
                let year: i32 = year.parse().ok()?;
                let o = f.origins.iter().position(|p| p.start().year() == year)?;
                reserve(o, quantity)
            }
        }
    });
}

#[test]
fn a_seed_reproduces_its_draws() {
    let tri = triangle("mcl");
    let a = boot(500, 3).fit(&tri, "paid", "incurred").unwrap();
    let b = boot(500, 3).fit(&tri, "paid", "incurred").unwrap();
    assert_eq!(a.reserves_paid.draw_matrix(), b.reserves_paid.draw_matrix());
    assert_eq!(
        a.reserves_incurred.draw_matrix(),
        b.reserves_incurred.draw_matrix()
    );
    assert_eq!(a.cell_summary_paid, b.cell_summary_paid);
    let c = boot(500, 4).fit(&tri, "paid", "incurred").unwrap();
    assert_ne!(a.reserves_paid.draw_matrix(), c.reserves_paid.draw_matrix());
    // The point estimate is the Munich fit's, whatever the simulation.
    let point = MunichChainLadder::default()
        .fit(&tri, "paid", "incurred")
        .unwrap();
    assert_eq!(a.munich, point);
}

#[test]
fn the_completed_triangles_summarise_the_simulated_cells() {
    let tri = triangle("lloyds");
    let f = fit("lloyds", 4_000, 5);
    for (paid, column) in [(true, "paid"), (false, "incurred")] {
        let full = if paid {
            f.completed_paid(&tri, column, &[])
        } else {
            f.completed_incurred(&tri, column, &[])
        }
        .unwrap();
        assert!(!full.has_tail_age);
        assert_eq!(full.development, f.munich.development);
        let latest = if paid {
            &f.munich.latest_paid
        } else {
            &f.munich.latest_incurred
        };
        for (o, &latest_o) in latest.iter().enumerate() {
            let last = f.munich.latest_position[o];
            for d in 0..full.development.len() {
                if d <= last {
                    assert_eq!(full.status(o, d), CellStatus::Observed);
                    assert!(full.std_dev(o, d).is_none());
                } else {
                    assert_eq!(full.status(o, d), CellStatus::Projected);
                    let (lo, mid, hi) = (
                        full.percentile(o, d, 0).unwrap(),
                        full.percentile(o, d, 1).unwrap(),
                        full.percentile(o, d, 2).unwrap(),
                    );
                    assert!(lo <= mid && mid <= hi && full.std_dev(o, d).unwrap() > 0.0);
                }
            }
            // Each row ends at the latest plus the mean simulated reserve:
            // the paid one, or for incurred the incurred projection's less
            // the case reserve.
            let draws = if paid {
                &f.reserves_paid
            } else {
                &f.reserves_incurred
            };
            let mean = draws
                .marginal(&draws.components()[o].clone())
                .unwrap()
                .mean();
            let shift = if paid {
                0.0
            } else {
                f.munich.latest_incurred[o] - f.munich.latest_paid[o]
            };
            let end = full.ultimate[o];
            assert!(
                (end - (latest_o + mean - shift)).abs() <= 1e-6 * end.abs().max(1.0),
                "origin {o}: {end} against {}",
                latest_o + mean - shift
            );
        }
        // The standard deviation of the last cell is the reserve's.
        let o = full.origins.len() - 1;
        let nd = full.development.len();
        let sd = if paid {
            &f.reserves_paid
        } else {
            &f.reserves_incurred
        }
        .marginal(&f.reserves_paid.components()[o].clone())
        .unwrap()
        .std_dev();
        assert!((full.std_dev(o, nd - 1).unwrap() / sd - 1.0).abs() < 1e-9);
    }
    // Another column, or a level not kept, is refused.
    assert!(matches!(
        f.completed_paid(&tri, "incurred", &[]),
        Err(Error::Completed(_))
    ));
    assert!(matches!(
        f.completed_paid(&tri, "paid", &[0.75]),
        Err(Error::Completed(_))
    ));
    let none = MunichBootstrap {
        n_sims: 100,
        cell_levels: vec![],
        ..Default::default()
    }
    .fit(&tri, "paid", "incurred")
    .unwrap();
    assert!(none.cell_summary_paid.is_none());
    assert!(matches!(
        none.completed_incurred(&tri, "incurred", &[]),
        Err(Error::NotSupported { .. })
    ));
}

#[test]
fn paid_and_incurred_move_together() {
    // The incurred projection corrects the paid one and back, so the two
    // reserves of one simulation are strongly correlated (the separate
    // chain ladders' would not be).
    let f = fit("lloyds", 10_000, 9);
    assert!(f.correlation() > 0.9, "{}", f.correlation());
    let f = fit("mcl", 10_000, 9);
    assert!(f.correlation() > 0.5, "{}", f.correlation());
}

#[test]
fn processes_and_settings() {
    let tri = triangle("mcl");
    for process in [
        MackProcess::Gamma,
        MackProcess::Lognormal,
        MackProcess::Residuals,
        MackProcess::None,
    ] {
        let f = MunichBootstrap {
            n_sims: 2_000,
            seed: 1,
            process,
            ..Default::default()
        }
        .fit(&tri, "paid", "incurred")
        .unwrap();
        assert!(f.reserves_paid.std_dev() > 0.0, "{process:?}");
    }
    // A tail is refused.
    let tailed = MunichBootstrap {
        munich: MunichChainLadder {
            tail_paid: Tail::from(1.05),
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(matches!(
        tailed.fit(&tri, "paid", "incurred"),
        Err(Error::NotSupported {
            setting: "tail_paid",
            ..
        })
    ));
    // A level outside [0, 1] is refused.
    let bad = MunichBootstrap {
        cell_levels: vec![1.5],
        ..Default::default()
    };
    assert!(matches!(
        bad.fit(&tri, "paid", "incurred"),
        Err(Error::InvalidSetting { .. })
    ));
}
