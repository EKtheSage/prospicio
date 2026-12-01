//! `PRO.RES.BAYES.ODP`, the Bayesian ODP chain ladder sampled with NUTS,
//! reached through the catalogue as Excel reaches it:
//!
//! * at its defaults, against the same model in CmdStan 2.39
//!   (`validation/reference/reserving_bayes_stan.csv`, 4 chains of 25,000
//!   draws) on RAA and GenIns: every parameter's posterior mean and SD and
//!   every origin's and the total's reserve mean, SD and 5%, 50% and 95%
//!   quantiles, at the file's tolerances (four times the Monte Carlo error
//!   of these defaults);
//! * every view is the library's own fit with the same settings, exactly,
//!   since the fit is reproducible by seed;
//! * the chains converge at the defaults (R-hat under 1.01, no
//!   divergences), and short chains are flagged on the sheet, one R-hat
//!   warning for each parameter above 1.01;
//! * the cache returns the fit a refit gives, and a new seed a new fit.

use crate::common;

use common::{genins, n, num, raa, reference, t, text};
use prospicio_bayes::nuts::Sampler;
use prospicio_prob::Distribution;
use prospicio_reserving::bayes::BayesOdp;
use prospicio_xll::call;
use prospicio_xll::reserving::triangle;
use prospicio_xll::sheet::{Grid, Value};

/// `PRO.RES.BAYES.ODP(RAA, output, 500, 4, 7, 4000)`: small enough for a
/// debug build.
fn small(output: &str) -> Grid {
    call(
        "pro_res_bayes_odp",
        vec![raa(), t(output), n(500.0), n(4.0), n(7.0), n(4000.0)],
    )
}

#[test]
fn views_are_the_library_fit() {
    let model = BayesOdp {
        sampler: Sampler {
            chains: 4,
            tune: 500,
            draws: 500,
            ..BayesOdp::default().sampler
        },
        n_sims: 4000,
        seed: 7,
        ..BayesOdp::default()
    };
    let fit = model.fit(&triangle(&raa()).unwrap(), "values").unwrap();

    let ex = small("reserves");
    assert_eq!((ex.rows, ex.columns), (12, 9), "{:?}", ex.as_scalar());
    assert_eq!(ex.get(11, 0), &Value::from("Total"));
    let total = num(ex.get(11, 2));
    assert_eq!(total, fit.reserves.mean());

    let ps = small("params");
    let summary = fit.summary().unwrap();
    assert_eq!(ps.rows, summary.len() + 1);
    assert_eq!(ps.get(1, 0), &Value::from("c"));
    for (r, p) in summary.iter().enumerate() {
        assert_eq!(ps.get(r + 1, 0), &Value::Text(p.name.clone()));
        assert_eq!(num(ps.get(r + 1, 1)), p.mean);
        assert_eq!(num(ps.get(r + 1, 6)), p.rhat);
    }

    let d = small("diagnostics");
    assert_eq!(num(d.get(0, 1)), fit.diagnostics.max_rhat);
    assert_eq!(num(d.get(3, 1)), fit.diagnostics.divergences as f64);
    assert_eq!(num(d.get(6, 1)), fit.scale);
}

#[test]
fn matches_stan_at_the_defaults() {
    let ps = Grid::from_rows(vec![vec![
        Value::Number(0.05),
        Value::Number(0.5),
        Value::Number(0.95),
    ]]);
    let mut checked = 0;
    for (dataset, tri, first) in [("raa", raa(), 1981), ("genins", genins().0, 2001)] {
        let ex = call(
            "pro_res_bayes_odp",
            vec![
                tri.clone(),
                Grid::missing(),
                Grid::missing(),
                Grid::missing(),
                Grid::missing(),
                Grid::missing(),
                ps.clone(),
            ],
        );
        let params = call("pro_res_bayes_odp", vec![tri.clone(), t("params")]);
        let diag = call("pro_res_bayes_odp", vec![tri, t("diagnostics")]);
        assert!(
            num(diag.get(0, 1)) < 1.01,
            "{dataset} R-hat {:?}",
            diag.get(0, 1)
        );
        assert_eq!(num(diag.get(3, 1)), 0.0, "{dataset} divergences");
        assert_eq!(diag.get(diag.rows - 1, 1), &Value::from("none"));
        for row in reference("reserving_bayes_stan.csv") {
            if row[0] != dataset || row[1] != "bayes_odp" {
                continue;
            }
            let (quantity, arg) = (row[2].as_str(), row[3].as_str());
            let got = match quantity {
                "scale" => num(diag.get(6, 1)),
                "mean" | "sd" => {
                    let r = (1..params.rows)
                        .find(|&r| params.get(r, 0) == &Value::from(arg))
                        .unwrap_or_else(|| panic!("{dataset} {arg}"));
                    num(params.get(r, if quantity == "mean" { 1 } else { 2 }))
                }
                q if q.starts_with("reserve_") => {
                    let r = if arg == "total" {
                        ex.rows - 1
                    } else {
                        arg.parse::<usize>().unwrap() - first + 1
                    };
                    let col = match q {
                        "reserve_mean" => 2,
                        "reserve_sd" => 3,
                        "reserve_q05" => 5,
                        "reserve_q50" => 6,
                        "reserve_q95" => 7,
                        other => panic!("{other}"),
                    };
                    num(ex.get(r, col))
                }
                _ => continue,
            };
            let expected: f64 = row[4].parse().unwrap();
            let (abs_tol, rel_tol): (f64, f64) = (row[5].parse().unwrap(), row[6].parse().unwrap());
            assert!(
                (got - expected).abs() <= abs_tol.max(rel_tol * expected.abs()),
                "{dataset} {quantity} {arg}: {got} vs {expected} (tol {abs_tol}, {rel_tol})"
            );
            checked += 1;
        }
    }
    assert!(checked > 150, "checked {checked}");
}

/// The diagnostics view of `PRO.RES.BAYES.ODP(RAA, , draws, 4, 7, 4000)`
/// against its params view: the largest R-hat is the params view's, and
/// each parameter above 1.01 has exactly one R-hat warning, reading
/// `<name>: R-hat <its params view R-hat to four decimals> is above 1.01`,
/// and the others none. With `must_warn`, the largest R-hat is above 1.01
/// too.
///
/// A fit is a pure function of its inputs on one build but not across C
/// runtimes or machines: the same fit's draws differed between Windows
/// MSVC, Windows GNU and Linux (#1244). So no check leans on which side of
/// 1.01 a statistic near it falls.
fn check_rhat_warnings(draws: f64, must_warn: bool) {
    let args = |output: &str| vec![raa(), t(output), n(draws), n(4.0), n(7.0), n(4000.0)];
    let params = call("pro_res_bayes_odp", args("params"));
    let diag = call("pro_res_bayes_odp", args("diagnostics"));
    assert_eq!(params.get(0, 6), &Value::from("R-hat"));
    assert_eq!(diag.get(0, 0), &Value::from("Max R-hat"));
    assert_eq!(num(diag.get(5, 1)), draws);
    let rhats: Vec<(String, f64)> = (1..params.rows)
        .map(|r| match params.get(r, 0) {
            Value::Text(name) => (name.clone(), num(params.get(r, 6))),
            other => panic!("row {r}: {other:?}"),
        })
        .collect();
    let max = rhats.iter().map(|&(_, r)| r).fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(num(diag.get(0, 1)), max);
    if must_warn {
        assert!(max > 1.01, "{draws} draws: largest R-hat {max}");
    }
    // Rows 0 to 6 are the figures, then one row per warning or a single
    // "Warnings", "none".
    let warnings: Vec<&str> = (7..diag.rows)
        .filter_map(|r| match (diag.get(r, 0), diag.get(r, 1)) {
            (Value::Text(l), Value::Text(w)) if l == "Warning" => Some(w.as_str()),
            (Value::Text(l), Value::Text(w)) if l == "Warnings" && w == "none" && diag.rows == 8 => {
                None
            }
            other => panic!("row {r}: {other:?}"),
        })
        .collect();
    for (name, rhat) in &rhats {
        // Any R-hat warning for this parameter, and the one whose text and
        // figure are the params view's R-hat to four decimals.
        let prefix = format!("{name}: R-hat ");
        let expected = format!("{name}: R-hat {rhat:.4} is above 1.01");
        let any = warnings.iter().filter(|w| w.starts_with(&prefix)).count();
        let exact = warnings.iter().filter(|w| **w == expected).count();
        let want = usize::from(*rhat > 1.01);
        assert_eq!(
            (any, exact),
            (want, want),
            "{draws} draws: {name} R-hat {rhat}, expected {expected:?}, warnings {warnings:?}"
        );
    }
    assert_eq!(
        warnings.iter().filter(|w| w.contains(": R-hat ")).count(),
        rhats.iter().filter(|&&(_, r)| r > 1.01).count(),
    );
}

#[test]
fn short_chains_are_flagged_on_the_sheet() {
    // Chains of 50 draws: the largest R-hat of seed 7 is near 1.10, and
    // above 1.04 on each of seeds 1 to 20 (#1244), far enough from 1.01
    // that no platform's last bit moves it across.
    check_rhat_warnings(50.0, true);
    // Chains of 500 draws: the largest R-hat of seed 7 sits close to 1.01,
    // under it on Windows and over it on Linux (#1244), so only the views'
    // agreement is checked.
    check_rhat_warnings(500.0, false);
}

#[test]
fn the_cache_returns_the_refit_and_a_new_seed_a_new_fit() {
    let a = small("reserves");
    let b = small("reserves");
    assert_eq!(a, b);
    let c = call(
        "pro_res_bayes_odp",
        vec![raa(), Grid::missing(), n(500.0), n(4.0), n(8.0), n(4000.0)],
    );
    assert_ne!(num(a.get(11, 2)), num(c.get(11, 2)));
    // A different view of a kept fit is cheap and consistent.
    let p = small("params");
    assert_eq!(p.get(0, 6), &Value::from("R-hat"));
}

#[test]
fn errors_come_back_as_text() {
    let e = |a: Vec<Grid>| text(&call("pro_res_bayes_odp", a)).to_owned();
    assert!(e(vec![raa(), t("trace")]).contains("output must be"));
    assert!(e(vec![raa(), Grid::missing(), n(0.0)]).contains("draws"));
    assert!(e(vec![raa(), Grid::missing(), Grid::missing(), n(9.0)]).contains("chains"));
    let mut a = vec![raa()];
    a.extend(vec![Grid::missing(); 6]);
    a.push(n(-1.0));
    assert!(e(a).contains("prior_sd"));
}
