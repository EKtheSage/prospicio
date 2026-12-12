//! Liu and Verrall's (2010) Lloyd's example (`data/lloyds_liu_verrall.csv`,
//! their Tables 6 and 7) against their Tables 8 and 9 (`reserving-v02.md`
//! decision 39, item 9).
//!
//! - **Table 8, MCL column** (deterministic): R ChainLadder's
//!   `MunichChainLadder` with the last link's sigma fixed at 0.1 in both
//!   columns (`reference/reserving_munich_terminal_sigma_r.csv`, the `lloyds`
//!   rows of `scripts/reserving_munich_terminal_sigma_r.R`) rounds to the
//!   paper's column at every origin and in both totals, paid and incurred.
//!   See `reserving_munich_fixed_sigmas.rs` for the public numeric option.
//!   The stock default (log-linear) and Mack's
//!   rule are R's arms of the same names to round-off, and the default
//!   misses the printed column by up to 4.6 on a paid origin (2008's
//!   1322.6 against 1318) and 1 on the paid total (16193 against 16192).
//! - **Table 9** (stochastic, opt-in): `table_9_diagnostic`, `#[ignore]`d,
//!   prints prospicio's public bootstrap against the printed prediction
//!   errors. Run it in release:
//!
//!   ```text
//!   cargo test --release -p prospicio-validation --test validation \
//!       reserving_munich_lloyds::table_9_diagnostic -- --ignored --nocapture
//!   ```
//!
//!   `LLOYDS_RUNS` sets the number of independent runs (default 100) and
//!   `LLOYDS_SIMS` the draws per run (default 10,000). The paper reports a draw count
//!   for Example 1 (p. 131) and leaves the Lloyd's count unspecified.

use prospicio_prob::Distribution;
use prospicio_reserving::{
    Development, DevelopmentColumn, Grain, Lag, Long, Month, MunichBootstrap, MunichChainLadder,
    MunichFit, SigmaInterpolation, Triangle,
};
use prospicio_validation::{Case, check, reference, triangle_columns};

const REFERENCE: &str = "reserving_munich_terminal_sigma_r.csv";

/// Liu and Verrall (2010), Variance 4(2), Table 8, MCL column: the Munich
/// point reserves (each less the latest paid), origins 2001 to 2010.
const TABLE_8_MCL_PAID: [f64; 10] = [
    0.0, 19.0, 71.0, 139.0, 246.0, 373.0, 579.0, 1318.0, 3707.0, 9740.0,
];
const TABLE_8_MCL_INCURRED: [f64; 10] = [
    45.0, 139.0, 245.0, 237.0, 354.0, 454.0, 624.0, 1366.0, 3787.0, 9840.0,
];
const TABLE_8_MCL_TOTALS: (f64, f64) = (16192.0, 17092.0);

fn tri() -> Triangle {
    triangle_columns("lloyds_liu_verrall", &["paid", "incurred"])
}

fn rows(test: &str) -> Vec<Case> {
    reference(REFERENCE)
        .into_iter()
        .filter(|c| c.get("dataset") == "lloyds" && c.get("test") == test)
        .collect()
}

fn r_value(test: &str, quantity: &str, arg: &str) -> f64 {
    rows(test)
        .into_iter()
        .find(|c| c.get("quantity") == quantity && c.get("arg") == arg)
        .and_then(|c| c.number("expected"))
        .unwrap_or_else(|| panic!("no {test} {quantity} {arg} row"))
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

/// prospicio's reserves by origin, paid and incurred, each less the latest
/// paid as in the paper's tables.
fn reserves(f: &MunichFit) -> (Vec<f64>, Vec<f64>) {
    let less = |u: &[f64]| -> Vec<f64> { u.iter().zip(&f.latest_paid).map(|(u, l)| u - l).collect() };
    (less(&f.ultimate_paid), less(&f.ultimate_incurred))
}

fn value(f: &MunichFit, case: &Case) -> Option<f64> {
    let (paid, incurred) = reserves(f);
    let at_age = || {
        let age = case.number("arg")?;
        f.development.iter().position(|&a| a as f64 == age)
    };
    let by_origin = |r: &[f64]| -> Option<f64> {
        if case.get("arg") == "total" {
            return Some(r.iter().sum());
        }
        let year = case.number("arg")? as i32;
        let o = f.origins.iter().position(|p| p.start().year() == year)?;
        Some(r[o])
    };
    let (dp, di) = (
        &f.paid.chain_ladder.development,
        &f.incurred.chain_ladder.development,
    );
    match case.get("quantity") {
        "lambda_paid" => Some(f.lambda_paid),
        "lambda_incurred" => Some(f.lambda_incurred),
        "reserve_paid" => by_origin(&paid),
        "reserve_incurred" => by_origin(&incurred),
        "rho_paid" => f.rho_paid.get(at_age()?).copied(),
        "rho_incurred" => f.rho_incurred.get(at_age()?).copied(),
        "sigma_paid" => dp.sigma.get(at_age()?).copied(),
        "sigma_incurred" => di.sigma.get(at_age()?).copied(),
        _ => None,
    }
}

#[test]
fn prospicios_default_and_mack_rule_are_rs_arms_on_the_lloyds_data() {
    for (test, sigma) in [
        ("est.sigma=log-linear", SigmaInterpolation::LogLinear),
        ("est.sigma=Mack", SigmaInterpolation::Mack),
    ] {
        assert_eq!(r_value(test, "warnings", ""), 0.0, "{test}");
        let f = fit(sigma);
        let cases: Vec<Case> = rows(test)
            .into_iter()
            .filter(|c| c.get("quantity") != "warnings")
            .collect();
        check(&cases, |case| value(&f, case));
    }
}

#[test]
fn a_last_sigma_of_one_tenth_rounds_to_table_8s_mcl_column() {
    let test = "est.sigma=0.1";
    assert_eq!(r_value(test, "warnings", ""), 0.0);
    // The arm is the Mack arm but for the last link's sigma, 0.1 in both
    // columns, and the reserves that sigma moves.
    let mack = fit(SigmaInterpolation::Mack);
    let last = 12.0 * (mack.development.len() - 1) as f64;
    let same: Vec<Case> = rows(test)
        .into_iter()
        .filter(|c| c.get("quantity") != "warnings" && !c.get("quantity").starts_with("reserve"))
        .filter(|c| !(c.get("quantity").starts_with("sigma") && c.number("arg") == Some(last)))
        .collect();
    assert!(same.len() > 30);
    check(&same, |case| value(&mack, case));
    for column in ["paid", "incurred"] {
        assert_eq!(r_value(test, &format!("sigma_{column}"), &format!("{last}")), 0.1);
    }
    // Every origin and both totals round to the printed column.
    for (column, table, total) in [
        ("paid", TABLE_8_MCL_PAID, TABLE_8_MCL_TOTALS.0),
        ("incurred", TABLE_8_MCL_INCURRED, TABLE_8_MCL_TOTALS.1),
    ] {
        let quantity = format!("reserve_{column}");
        for (o, printed) in table.iter().enumerate() {
            let r = r_value(test, &quantity, &format!("{}", 2001 + o));
            assert_eq!(r.round(), *printed, "{column} {}: R {r}", 2001 + o);
        }
        let r = r_value(test, &quantity, "total");
        assert_eq!(r.round(), total, "{column} total: R {r}");
    }
    assert!((r_value(test, "reserve_paid", "total") - 16191.749).abs() < 1e-3);
    assert!((r_value(test, "reserve_incurred", "total") - 17092.315).abs() < 1e-3);
}

#[test]
fn the_stock_default_misses_table_8_by_its_last_sigma() {
    // prospicio's default, log-linear: the totals round to 16193 and 17092,
    // and seven of the ten paid origins round off the printed column, by at
    // most 4.6 (2008's 1322.58 against 1318), where 0.1 rounds to every one.
    let (paid, incurred) = reserves(&MunichChainLadder::default().fit(&tri(), "paid", "incurred").unwrap());
    let total_paid: f64 = paid.iter().sum();
    let total_incurred: f64 = incurred.iter().sum();
    assert!((total_paid - 16193.08).abs() < 0.01, "{total_paid}");
    assert!((total_incurred - 17092.07).abs() < 0.01, "{total_incurred}");
    assert_eq!(total_paid.round(), TABLE_8_MCL_TOTALS.0 + 1.0);
    assert_eq!(total_incurred.round(), TABLE_8_MCL_TOTALS.1);
    let off = |r: &[f64], t: &[f64]| -> Vec<usize> {
        (0..t.len()).filter(|&o| r[o].round() != t[o]).collect()
    };
    assert_eq!(off(&paid, &TABLE_8_MCL_PAID), vec![1, 2, 4, 6, 7, 8, 9]);
    let worst = paid
        .iter()
        .zip(TABLE_8_MCL_PAID)
        .map(|(r, t)| (r - t).abs())
        .fold(0.0, f64::max);
    assert!((worst - 4.58).abs() < 0.01, "{worst}");
    assert!(incurred.iter().zip(TABLE_8_MCL_INCURRED).all(|(r, t)| (r - t).abs() < 1.1));
}

/// Liu and Verrall (2010), Table 9, as printed: bootstrap prediction errors
/// (paid, incurred) of the youngest origin (2010), the one before (2009)
/// and the total, for the MCL and CL columns.
const TABLE_9: [(&str, &str, f64, f64); 6] = [
    ("MCL", "2009", 573.0, 592.0),
    ("MCL", "2010", 1762.0, 1818.0),
    ("MCL", "total", 1911.0, 1994.0),
    ("CL", "2009", 987.0, 973.0),
    ("CL", "2010", 1940.0, 1963.0),
    ("CL", "total", 2277.0, 2305.0),
];

/// Liu and Verrall (2010), Table 8, Bootstrap column: the bootstrap's mean
/// reserves (paid, incurred), the same three rows.
const TABLE_8_BOOTSTRAP: [(&str, f64, f64); 3] = [
    ("2009", 3758.0, 3811.0),
    ("2010", 9874.0, 9962.0),
    ("total", 16451.0, 17218.0),
];

/// The Lloyd's triangle with `column` of the file twice, as measures `a`
/// and `b`: the Munich bootstrap of two equal columns has both lambdas 0
/// and is the bootstrap of that column's chain ladder alone.
fn two_copies(column: &str) -> Triangle {
    let t = triangle_columns("lloyds_liu_verrall", &[column]);
    let (mut origin, mut age, mut value) = (Vec::new(), Vec::new(), Vec::new());
    for (o, p) in t.origins().iter().enumerate() {
        for (d, &lag) in t.development().iter().enumerate() {
            if let Some(v) = t.get(0, 0, o, d) {
                origin.push(Month::january(p.start().year()));
                age.push(lag as Lag);
                value.push(v);
            }
        }
    }
    Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&age),
        values: &[("a", &value), ("b", &value)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Per run, (mean, standard deviation) of the simulated reserves of origins
/// 2009 and 2010 and of the total, in that order.
type Moments = [(f64, f64); 3];

fn moments(d: &prospicio_prob::PredictiveDistribution) -> Moments {
    let comps = d.components();
    let at = |year: i32| {
        let j = comps
            .iter()
            .position(|k| k[0].to_string().starts_with(&year.to_string()))
            .unwrap_or_else(|| panic!("no origin {year}"));
        let m = d.marginal(&comps[j].clone()).unwrap();
        (m.mean(), m.std_dev())
    };
    let t = d.total();
    [at(2009), at(2010), (t.mean(), t.std_dev())]
}

struct Summary {
    mean: f64,
    between_sd: f64,
}

fn summarise(xs: &[f64]) -> Summary {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    Summary {
        mean,
        between_sd: var.sqrt(),
    }
}

#[test]
#[ignore = "opt-in diagnostic, minutes in release: see the module doc"]
fn table_9_diagnostic() {
    let runs = env_usize("LLOYDS_RUNS", 100);
    let sims = env_usize("LLOYDS_SIMS", 10_000);
    assert!(runs >= 2);
    let boot = |seed: u64| MunichBootstrap {
        n_sims: sims,
        seed,
        ..Default::default()
    };
    let munich = tri();
    let (cl_paid, cl_incurred) = (two_copies("paid"), two_copies("incurred"));
    // Per run: the Munich bootstrap's paid and incurred, and the chain
    // ladder controls' (the `a` column of two copies of paid, of incurred).
    let mut out: Vec<[Moments; 4]> = Vec::with_capacity(runs);
    for run in 0..runs {
        let seed = 1_000 + run as u64;
        let m = boot(seed).fit(&munich, "paid", "incurred").unwrap();
        let p = boot(seed).fit(&cl_paid, "a", "b").unwrap();
        let i = boot(seed).fit(&cl_incurred, "a", "b").unwrap();
        out.push([
            moments(&m.reserves_paid),
            moments(&m.reserves_incurred),
            moments(&p.reserves_paid),
            moments(&i.reserves_paid),
        ]);
    }
    println!(
        "Lloyd's example, prospicio's public MunichBootstrap at its defaults \
         (log-linear sigma, normal process, no fixed sigma), {runs} independent runs \
         of {sims} simulations, seeds 1000 to {}.",
        999 + runs
    );
    println!(
        "Statistic: the within-run standard deviation of the simulated reserve \
         (the bootstrap prediction error); mean over runs, between-run SD of it, \
         and the Monte Carlo error of the mean (between-run SD / sqrt(runs)). \
         CL rows: the same bootstrap on two copies of one column (both lambdas 0); \
         their reserve is ultimate less that column's latest, which shifts the mean \
         but not the SD."
    );
    println!(
        "{:<4} {:<9} {:<6} {:>8} {:>9} {:>8} {:>8} {:>10} {:>10}",
        "", "column", "origin", "printed", "mean SD", "btw SD", "MC err", "z(btw SD)", "z(MC err)"
    );
    let labels = ["2009", "2010", "total"];
    for (model, column, k) in [
        ("MCL", "paid", 0),
        ("MCL", "incurred", 1),
        ("CL", "paid", 2),
        ("CL", "incurred", 3),
    ] {
        for (r, label) in labels.iter().enumerate() {
            let sds: Vec<f64> = out.iter().map(|o| o[k][r].1).collect();
            let s = summarise(&sds);
            let printed = TABLE_9
                .iter()
                .find(|t| t.0 == model && t.1 == *label)
                .map(|t| if column == "paid" { t.2 } else { t.3 })
                .unwrap();
            assert!(s.mean.is_finite() && s.mean > 0.0);
            println!(
                "{model:<4} {column:<9} {label:<6} {printed:>8.0} {:>9.2} {:>8.2} {:>8.2} {:>10.1} {:>10.1}",
                s.mean,
                s.between_sd,
                s.between_sd / (runs as f64).sqrt(),
                (s.mean - printed) / s.between_sd,
                (s.mean - printed) / (s.between_sd / (runs as f64).sqrt())
            );
        }
    }
    println!("Mean reserves against Table 8's Bootstrap column (MCL):");
    for (column, k) in [("paid", 0), ("incurred", 1)] {
        for (r, label) in labels.iter().enumerate() {
            let means: Vec<f64> = out.iter().map(|o| o[k][r].0).collect();
            let s = summarise(&means);
            let printed = TABLE_8_BOOTSTRAP
                .iter()
                .find(|t| t.0 == *label)
                .map(|t| if column == "paid" { t.1 } else { t.2 })
                .unwrap();
            println!(
                "MCL  {column:<9} {label:<6} {printed:>8.0} {:>9.2} {:>8.2} {:>8.2}",
                s.mean,
                s.between_sd,
                s.between_sd / (runs as f64).sqrt()
            );
        }
    }
}
