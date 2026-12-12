//! The last link's sigma in the Munich chain ladder on Quarg and Mack's
//! example (`data/mcl.csv`), against R ChainLadder under three conventions
//! (`reference/reserving_munich_terminal_sigma_r.csv`,
//! `scripts/reserving_munich_terminal_sigma_r.R`; `reserving-v02.md`
//! decision 39 item 9):
//!
//! - `est.sigma = "Mack"` is prospicio's `SigmaInterpolation::Mack`, to
//!   round-off;
//! - R's default, `"log-linear"`, falls back to Mack's rule on this data
//!   with two warnings, so it gives the same numbers;
//! - `est.sigma = 0.1` sets the last link's sigma to 0.1 and nothing else
//!   (lambda, the rhos and the other sigmas are the Mack arm's), and its
//!   totals are Liu and Verrall's (2010) Table 3 MCL column, 6846 and 7163.
//!   `reserving_munich_fixed_sigmas.rs` checks this option in prospicio.
//!   The default, log-linear without R's
//!   fallback, gives 6919 and 7183.
//!
//! The reference's `lloyds` rows, the same three arms on Liu and Verrall's
//! Lloyd's data, are checked in `reserving_munich_lloyds.rs`.

use prospicio_reserving::{
    Development, MunichChainLadder, MunichFit, SigmaInterpolation, Triangle,
};
use prospicio_validation::{Case, check, reference, triangle_columns};

const REFERENCE: &str = "reserving_munich_terminal_sigma_r.csv";

fn tri() -> Triangle {
    triangle_columns("mcl", &["paid", "incurred"])
}

fn fit(sigma: SigmaInterpolation) -> MunichFit {
    let development = Development {
        sigma_interpolation: sigma,
        ..Default::default()
    };
    MunichChainLadder {
        paid: development.clone(),
        incurred: development,
        ..Default::default()
    }
    .fit(&tri(), "paid", "incurred")
    .unwrap()
}

/// prospicio's value of a row, from `fit`.
fn value(fit: &MunichFit, case: &Case) -> Option<f64> {
    let at_age = || {
        let age = case.number("arg")?;
        fit.development.iter().position(|&a| a as f64 == age)
    };
    let origin = || {
        let year = case.number("arg")? as i32;
        fit.origins.iter().position(|p| p.start().year() == year)
    };
    let reserve = |ultimate: &[f64]| -> Option<f64> {
        if case.get("arg") == "total" {
            Some(
                ultimate
                    .iter()
                    .zip(&fit.latest_paid)
                    .map(|(u, l)| u - l)
                    .sum(),
            )
        } else {
            let o = origin()?;
            Some(ultimate[o] - fit.latest_paid[o])
        }
    };
    let (dp, di) = (
        &fit.paid.chain_ladder.development,
        &fit.incurred.chain_ladder.development,
    );
    match case.get("quantity") {
        "lambda_paid" => Some(fit.lambda_paid),
        "lambda_incurred" => Some(fit.lambda_incurred),
        "reserve_paid" => reserve(&fit.ultimate_paid),
        "reserve_incurred" => reserve(&fit.ultimate_incurred),
        "rho_paid" => fit.rho_paid.get(at_age()?).copied(),
        "rho_incurred" => fit.rho_incurred.get(at_age()?).copied(),
        "sigma_paid" => dp.sigma.get(at_age()?).copied(),
        "sigma_incurred" => di.sigma.get(at_age()?).copied(),
        _ => None,
    }
}

fn arm(name: &str) -> Vec<Case> {
    reference(REFERENCE)
        .into_iter()
        .filter(|c| c.get("dataset") == "mcl")
        .filter(|c| c.get("test") == name && c.get("quantity") != "warnings")
        .collect()
}

fn warnings(name: &str) -> f64 {
    reference(REFERENCE)
        .into_iter()
        .find(|c| c.get("dataset") == "mcl" && c.get("test") == name && c.get("quantity") == "warnings")
        .and_then(|c| c.number("expected"))
        .unwrap()
}

#[test]
fn r_mack_and_its_log_linear_fallback_are_prospicios_mack() {
    let mack = fit(SigmaInterpolation::Mack);
    assert_eq!(warnings("est.sigma=Mack"), 0.0);
    assert_eq!(warnings("est.sigma=log-linear"), 2.0);
    for name in ["est.sigma=Mack", "est.sigma=log-linear"] {
        check(&arm(name), |case| value(&mack, case));
    }
}

#[test]
fn a_last_sigma_of_one_tenth_gives_liu_and_verralls_table_3() {
    assert_eq!(warnings("est.sigma=0.1"), 0.0);
    let mack = fit(SigmaInterpolation::Mack);
    let last = 12.0 * (mack.development.len() - 1) as f64;
    let rows = arm("est.sigma=0.1");
    let expected = |quantity: &str, arg: &str| -> f64 {
        rows.iter()
            .find(|c| c.get("quantity") == quantity && c.get("arg") == arg)
            .and_then(|c| c.number("expected"))
            .unwrap()
    };
    // Everything but the last link's sigma, and the reserves it moves, is
    // the Mack arm's.
    let same: Vec<Case> = rows
        .iter()
        .filter(|c| !c.get("quantity").starts_with("reserve"))
        .filter(|c| {
            !(c.get("quantity").starts_with("sigma") && c.number("arg") == Some(last))
        })
        .cloned()
        .collect();
    assert!(same.len() > 20);
    check(&same, |case| value(&mack, case));
    for column in ["paid", "incurred"] {
        assert_eq!(expected(&format!("sigma_{column}"), &format!("{last}")), 0.1);
    }
    // The paper's Table 3 MCL column, printed to the unit.
    assert!((expected("reserve_paid", "total") - 6846.0).abs() < 0.5);
    assert!((expected("reserve_incurred", "total") - 7163.0).abs() < 0.5);
    // prospicio's default, log-linear without R's fallback, is neither.
    let default = MunichChainLadder::default()
        .fit(&tri(), "paid", "incurred")
        .unwrap();
    let total: f64 = default
        .ultimate_paid
        .iter()
        .zip(&default.latest_paid)
        .map(|(u, l)| u - l)
        .sum();
    assert!((total - 6918.53).abs() < 0.01, "{total}");
}
