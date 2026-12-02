//! The completed triangles of the methods on claim counts
//! (`docs/design/reserving-v02.md`, decision 38 item 19, #1249) on
//! Friedland's examples: the disposal rate method's paid claims and closed
//! counts (chapter 11, Exhibit VI) and case outstanding development's paid
//! and incurred claims (chapter 12, Exhibit I), each projected cell the
//! method's own cumulative projection and the step to ultimate one more age
//! holding the ultimate. Frequency-severity projects ultimates only and has
//! no completed triangle.

use prospicio_reserving::{
    CaseOutstanding, CellStatus, CompletedTriangle, Disposal, Error, Lag, Period, Selection,
    UltimateCounts,
};

use crate::reserving_counts::{XYZ, load};

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b}");
}

/// Each row: observed to its latest age, then projected, the last cell
/// (the step to ultimate) `ultimate`, and the cell before each projected
/// one plus `increment(o, d)`.
fn check_rows(c: &CompletedTriangle, ultimate: &[f64], increment: impl Fn(usize, usize) -> f64) {
    assert!(c.has_tail_age);
    assert!(c.spread.is_none() && c.prediction_error.is_none());
    let last = c.development.len() - 1;
    for (o, &l) in c.latest_position.iter().enumerate() {
        assert_eq!(c.status(o, l), CellStatus::Observed);
        assert_eq!(c.get(o, last), Some(ultimate[o]));
        for d in l + 1..=last {
            assert_eq!(c.status(o, d), CellStatus::Projected);
            let want = c.get(o, d - 1).unwrap() + increment(o, d);
            close(c.get(o, d).unwrap(), want, 1e-9 * want.abs(), "cell");
        }
    }
}

fn xyz_disposal() -> Disposal {
    let reported = [1455., 1554., 1629., 2258., 2390., 1657., 1264., 1036.];
    let cdf = [1.000, 1.000, 1.001, 1.002, 1.005, 1.013, 1.035, 1.131];
    let mut factors = vec![0.670; 5];
    factors.extend([0.750, 1.0, 1.0]);
    let printed = [0.244, 0.572, 0.704, 0.814, 0.910, 0.952, 0.982, 0.994];
    Disposal {
        closed_counts: "closed_counts".into(),
        paid: "paid".into(),
        ultimate_counts: UltimateCounts::Given(
            reported.iter().zip(cdf).map(|(r, c)| r * c).collect(),
        ),
        disposal_rates: Selection::Given(
            printed
                .iter()
                .enumerate()
                .map(|(k, &r)| (12 + 12 * k as Lag, r))
                .collect(),
        ),
        severities: Selection::latest(2),
        tail_severity_from: Some(84),
        trend: 0.05,
        base: Some(Period::year(2008)),
        factors,
    }
}

#[test]
fn the_disposal_method_completes_paid_and_closed_counts() {
    let tri = load("friedland_xyz", XYZ, 2001, 2008, 96);
    let fit = xyz_disposal().fit(&tri).unwrap();
    let paid = fit.completed(&tri, "paid").unwrap();
    assert_eq!(paid.development, [12, 24, 36, 48, 60, 72, 84, 96, 108]);
    check_rows(&paid, &fit.ultimate, |o, d| fit.incremental_paid[o][d].unwrap());
    // 2001 is observed to 96 months: only the step to ultimate is left.
    assert_eq!(paid.latest_position[0], 7);
    assert_eq!(paid.reserves(), fit.reserves());

    let counts = fit.completed_counts(&tri, "closed_counts").unwrap();
    check_rows(&counts, &fit.ultimate_counts, |o, d| {
        fit.incremental_counts[o][d].unwrap()
    });
    // Sheet 2: 2008 closes 276 at 12 months and then, rounded, 389, 156,
    // 130, 114, 50, 36, 14 and 7 to ultimate.
    let mut want = 276.0;
    for (d, step) in [389., 156., 130., 114., 50., 36., 14.].iter().enumerate() {
        want += step;
        close(counts.get(7, d + 1).unwrap(), want, 2.0, "2008 closed counts");
    }
    // Another column is not the closed counts the fit projected.
    assert!(matches!(
        fit.completed_counts(&tri, "reported_counts"),
        Err(Error::Completed(_))
    ));
}

#[test]
fn case_outstanding_completes_paid_and_incurred() {
    let tri = load("friedland_us_auto", &["reported", "paid"], 1998, 2007, 120);
    let fit = CaseOutstanding {
        paid: "paid".into(),
        incurred: "reported".into(),
        paid_on_case: Selection::latest(3),
        case_on_case: Selection::latest(3),
        paid_to_ultimate: 1.10,
    }
    .fit(&tri)
    .unwrap();
    let paid = fit.completed(&tri, "paid").unwrap();
    assert_eq!(paid.development.last(), Some(&132));
    check_rows(&paid, &fit.ultimate, |o, d| fit.incremental_paid[o][d].unwrap());
    let incurred = fit.completed_incurred(&tri, "reported").unwrap();
    check_rows(&incurred, &fit.ultimate, |o, d| {
        // Incurred moves by the payment and the change in case outstanding.
        let case = |k: usize| fit.case_outstanding[o].get(k).copied().flatten().unwrap_or(0.0);
        fit.incremental_paid[o][d].unwrap() + case(d) - case(d - 1)
    });
    // Each projected incurred cell is the projected paid plus the projected
    // case outstanding.
    let last = paid.development.len() - 1;
    for o in 0..fit.origins.len() {
        let first = paid.latest_position[o] + 1;
        for (d, case) in fit.case_outstanding[o].iter().enumerate().take(last).skip(first) {
            let want = paid.get(o, d).unwrap() + case.unwrap();
            close(incurred.get(o, d).unwrap(), want, 1e-9 * want, "incurred");
        }
    }
    // Every row's IBNR is the fit's.
    let ibnr: Vec<f64> = (0..fit.origins.len())
        .map(|o| incurred.get(o, last).unwrap() - fit.latest_incurred[o])
        .collect();
    assert_eq!(ibnr, fit.ibnr());
    // Another triangle, or the paid fit read on incurred, is refused.
    let other = load("friedland_us_auto", &["reported", "paid"], 1999, 2007, 120);
    assert!(matches!(fit.completed(&other, "paid"), Err(Error::Completed(_))));
    assert!(matches!(fit.completed(&tri, "reported"), Err(Error::Completed(_))));
}
