//! The Federal Reserve's Svensson Treasury curve (Gürkaynak, Sack and Wright
//! 2007, `feds200628.csv`; `esg-dfa.md` validation 3): each day's published
//! parameters give its published zero yields, and a fit to those yields
//! recovers the published curve to a basis point.

use prospicio_esg::Svensson;
use prospicio_validation::{reference, Case};

fn days() -> Vec<Case> {
    let days = reference("svensson_gsw_feds200628.csv");
    assert!(days.len() >= 30, "{} days", days.len());
    days
}

/// The day's curve from its published parameters, in decimals.
fn published(day: &Case) -> Svensson {
    let p = |c: &str| day.number(c).unwrap() / 100.0;
    let tau = |c: &str| day.number(c).unwrap();
    Svensson::new(
        [p("BETA0"), p("BETA1"), p("BETA2"), p("BETA3")],
        [tau("TAU1"), tau("TAU2")],
    )
    .unwrap()
}

/// The day's published zero yields at 1 to 30 years, in decimals.
fn yields(day: &Case) -> Vec<f64> {
    (1..=30)
        .map(|m| day.number(&format!("SVENY{m:02}")).unwrap() / 100.0)
        .collect()
}

#[test]
fn the_published_parameters_give_the_published_yields() {
    for day in days() {
        let curve = published(&day);
        for (k, y) in yields(&day).iter().enumerate() {
            let m = (k + 1) as f64;
            // The yields are published to four decimals of a percent on
            // some days: half a unit of that is 0.005 basis points.
            assert!(
                (curve.spot(m) - y).abs() < 1e-6,
                "{} at {m} years: {} against {y}",
                day.get("Date"),
                curve.spot(m)
            );
        }
    }
}

#[test]
fn a_fit_to_the_published_yields_recovers_the_curve_to_a_basis_point() {
    let maturities: Vec<f64> = (1..=30).map(f64::from).collect();
    for day in days() {
        let truth = published(&day);
        let fit = Svensson::fit(&maturities, &yields(&day)).unwrap();
        for m in [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0] {
            assert!(
                (fit.spot(m) - truth.spot(m)).abs() < 1e-4,
                "{} at {m} years: {} against {}",
                day.get("Date"),
                fit.spot(m),
                truth.spot(m)
            );
        }
        // Between the knots too, and the bond prices with them.
        for m in [1.5, 4.5, 12.5, 27.5] {
            assert!((fit.spot(m) - truth.spot(m)).abs() < 1e-4, "{} at {m}", day.get("Date"));
            assert!(
                (fit.discount(m) / truth.discount(m) - 1.0).abs() < 1e-4 * m,
                "{} at {m}",
                day.get("Date")
            );
        }
    }
}
