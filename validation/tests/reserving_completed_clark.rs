//! The completed triangle of Clark's LDF and Cape Cod methods
//! (`docs/design/reserving-v02.md`, decision 38 item 16, #1249): each
//! reserve emerges by the fitted growth curve, the grid gains an age for the
//! ultimate unless `max_age` is the last age, and each projected cell
//! carries its standard error, the last one the origin's.

use prospicio_reserving::{
    CellStatus, ClarkCapeCod, ClarkFit, ClarkLdf, CompletedTriangle, GrowthCurve, Triangle,
};
use prospicio_validation::{triangle, triangle_columns};

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(1e-12)
}

fn check(fit: &ClarkFit, tri: &Triangle, column: &str) -> CompletedTriangle {
    let c = fit.completed(tri, column).unwrap();
    let cl = &fit.chain_ladder;
    let ages = &cl.development.development;
    assert_eq!(c.has_tail_age, fit.max_age.is_none_or(|m| m > f64::from(*ages.last().unwrap())));
    assert_eq!(c.development.len(), ages.len() + usize::from(c.has_tail_age));
    assert!(c.spread.is_none());
    let last = c.development.len() - 1;
    let g_max = fit.growth(fit.max_age.unwrap_or(f64::INFINITY));
    for (o, &l) in cl.latest_position.iter().enumerate() {
        let latest = cl.latest[o];
        assert_eq!(c.get(o, l), Some(latest));
        if l == last {
            continue;
        }
        // The row ends at the ultimate, with the origin's standard error.
        assert_eq!(c.get(o, last), Some(fit.ultimate[o]));
        let se = c.rmsep(o, last).unwrap();
        assert!(close(se, fit.standard_error[o], 1e-12), "{o}: {se} vs {}", fit.standard_error[o]);
        let g_l = fit.growth(f64::from(ages[l]));
        let mut previous = (latest, 0.0);
        for (k, &age) in ages.iter().enumerate().skip(l + 1) {
            assert_eq!(c.status(o, k), CellStatus::Projected);
            let g = fit.growth(f64::from(age));
            let want = match &fit.exposure {
                // Cape Cod: the expected ultimate's emergence.
                Some(_) => latest + fit.expected_ultimate[o] * (g - g_l),
                // LDF: the latest developed by the curve.
                None => latest * g / g_l,
            };
            let got = c.get(o, k).unwrap();
            assert!(close(got, want, 1e-9), "{o} {age}: {got} vs {want}");
            assert!(close(
                got,
                latest + fit.reserves()[o] * (g - g_l) / (g_max - g_l),
                1e-9
            ));
            // Values and errors grow along the row.
            let r = c.rmsep(o, k).unwrap();
            assert!(got >= previous.0 && r > previous.1, "{o} {age}");
            previous = (got, r);
        }
        assert!(fit.ultimate[o] >= previous.0 && se >= previous.1);
    }
    assert_eq!(c.rmsep(0, 0), None);
    assert!(c.to_long().column("rmsep").is_some());
    c
}

#[test]
fn the_ldf_method_completes_by_its_curve() {
    for dataset in ["genins", "raa"] {
        let tri = triangle(dataset);
        for curve in [GrowthCurve::LogLogistic, GrowthCurve::Weibull] {
            for max_age in [None, Some(240.0), Some(120.0)] {
                let fit = ClarkLdf { curve, max_age }.fit(&tri, "values").unwrap();
                let c = check(&fit, &tri, "values");
                // At max_age 120 the oldest origin is fully developed.
                if max_age == Some(120.0) {
                    assert!(!c.has_tail_age);
                    assert_eq!(c.rmsep(0, 9), None);
                } else {
                    assert_eq!(c.development.last(), Some(&132));
                    assert!(c.rmsep(0, 10).unwrap() > 0.0);
                }
            }
        }
    }
}

#[test]
fn the_cape_cod_method_completes_by_its_curve() {
    let tri = triangle_columns("genins_premium", &["paid", "premium"]);
    for curve in [GrowthCurve::LogLogistic, GrowthCurve::Weibull] {
        for max_age in [None, Some(240.0)] {
            let fit = ClarkCapeCod { curve, max_age }
                .fit(&tri, "paid", "premium")
                .unwrap();
            check(&fit, &tri, "paid");
        }
    }
}

#[test]
fn another_triangle_is_refused() {
    let fit = ClarkLdf::default().fit(&triangle("genins"), "values").unwrap();
    assert!(fit.completed(&triangle("raa"), "values").is_err());
}
