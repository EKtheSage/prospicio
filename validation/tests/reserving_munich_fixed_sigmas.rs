//! A supplied final sigma is shared by the fit, the column Mack errors and every refit.
use prospicio_reserving::{MunichBootstrap, MunichChainLadder, Triangle};
use prospicio_validation::{check, reference, triangle_columns};

fn data() -> Triangle {
    triangle_columns("lloyds_liu_verrall", &["paid", "incurred"])
}

#[test]
fn fixed_final_sigmas_match_both_r_examples_by_origin_and_in_total() {
    for (dataset, name) in [("mcl", "mcl"), ("lloyds", "lloyds_liu_verrall")] {
        let t = triangle_columns(name, &["paid", "incurred"]);
        let f = MunichChainLadder::default()
            .fit_with_terminal_sigmas(&t, "paid", "incurred", [0.1; 2])
            .unwrap();
        let cases: Vec<_> = reference("reserving_munich_terminal_sigma_r.csv")
            .into_iter()
            .filter(|c| {
                c.get("dataset") == dataset
                    && c.get("test") == "est.sigma=0.1"
                    && c.get("quantity").starts_with("reserve_")
            })
            .collect();
        assert_eq!(cases.len(), 2 * (f.origins.len() + 1));
        check(&cases, |case| {
            let ultimate = match case.get("quantity") {
                "reserve_paid" => &f.ultimate_paid,
                "reserve_incurred" => &f.ultimate_incurred,
                _ => return None,
            };
            let reserve = |o: usize| ultimate[o] - f.latest_paid[o];
            if case.get("arg") == "total" {
                Some((0..ultimate.len()).map(reserve).sum())
            } else {
                let year = case.number("arg")? as i32;
                f.origins
                    .iter()
                    .position(|p| p.start().year() == year)
                    .map(reserve)
            }
        });
    }
}

#[test]
fn the_column_standard_errors_use_the_same_fixed_scale() {
    let f = MunichChainLadder::default()
        .fit_with_terminal_sigmas(&data(), "paid", "incurred", [0.1; 2])
        .unwrap();
    let dp = &f.paid.chain_ladder.development;
    // The 2001 origin has 7506 at 108 months. Only the last factor
    // remains for 2002, with 9455 paid so far.
    assert_eq!(dp.sigma[8], 0.1);
    assert_eq!(dp.std_err[8], 0.1 / 7506_f64.sqrt());
    assert!((f.paid.process_risk[1] - 0.1 * 9455_f64.sqrt()).abs() < 1e-12);
    assert!((f.paid.parameter_risk[1] - 9455. * dp.std_err[8]).abs() < 1e-12);
}

#[test]
fn each_simulation_and_a_replayed_resample_keep_the_column_order() {
    let t = data();
    let model = MunichBootstrap {
        n_sims: 32,
        seed: 63,
        ..Default::default()
    };
    let fit = model
        .fit_with_terminal_sigmas(&t, "paid", "incurred", [0.1, 0.2])
        .unwrap();
    let n = fit.residuals_paid.iter().filter(|x| x.is_finite()).count();
    for picks in [(0..n).collect::<Vec<_>>(), (0..n).rev().collect()] {
        let step = fit.resampled(&picks).unwrap();
        assert_eq!(step.sigma_paid.last(), Some(&0.1));
        assert_eq!(step.sigma_incurred.last(), Some(&0.2));
    }
    for result in [&fit.reserves_paid, &fit.reserves_incurred] {
        let p = &result.provenance().parameters;
        assert!(p.contains(&("terminal_sigma_paid".into(), "0.1".into())));
        assert!(p.contains(&("terminal_sigma_incurred".into(), "0.2".into())));
    }
    // A zero final sigma removes both the Munich correction and all
    // process variance for the only future step of origin 2002.
    let zero = model
        .fit_with_terminal_sigmas(&t, "paid", "incurred", [0.; 2])
        .unwrap();
    let one = |fit: &prospicio_reserving::MunichBootstrapFit| {
        (0..model.n_sims)
            .map(|j| fit.reserves_paid.row(j).unwrap()[1])
            .collect::<Vec<_>>()
    };
    assert!(one(&zero).windows(2).all(|v| v[0] == v[1]));
    assert!(one(&fit).windows(2).any(|v| v[0] != v[1]));
}

#[test]
fn reject_bad_values_tails_and_replacing_an_estimable_link() {
    let t = data();
    let mut model = MunichChainLadder::default();
    for bad in [[-0.1, 0.1], [0.1, f64::INFINITY], [f64::NAN, 0.2]] {
        assert!(
            model
                .fit_with_terminal_sigmas(&t, "paid", "incurred", bad)
                .is_err()
        );
    }
    let mut long = t.to_long();
    // Drop development 120, leaving two links to 108 months.
    let n = long.development.iter().position(|&age| age == 120).unwrap();
    long.origin.remove(n);
    long.development.remove(n);
    let columns: Vec<_> = long
        .values
        .iter_mut()
        .map(|(name, values)| {
            values.remove(n);
            (name.as_str(), values.as_slice())
        })
        .collect();
    let shorter = Triangle::from_long(&prospicio_reserving::Long {
        keys: &[],
        origin: &long.origin,
        development: prospicio_reserving::DevelopmentColumn::Age(&long.development),
        values: &columns,
        origin_grain: prospicio_reserving::Grain::Year,
        development_grain: prospicio_reserving::Grain::Year,
        cumulative: true,
    })
    .unwrap();
    assert!(model.fit(&shorter, "paid", "incurred").is_ok());
    assert!(
        model
            .fit_with_terminal_sigmas(&shorter, "paid", "incurred", [0.1; 2])
            .unwrap_err()
            .to_string()
            .contains("one observed")
    );
    model.tail_paid = 1.01.into();
    assert!(
        model
            .fit_with_terminal_sigmas(&t, "paid", "incurred", [0.1; 2])
            .unwrap_err()
            .to_string()
            .contains("no tail")
    );
}
