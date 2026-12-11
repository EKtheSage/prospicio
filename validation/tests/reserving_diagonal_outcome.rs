//! The outcome of a new diagonal (`docs/design/reserving-v02.md`, decision
//! 40, #1388): expected and actual increments, actual less expected, the
//! opening and closing ultimates and the claims development result, on a
//! small triangle against values worked by hand.
//!
//! The closing triangle is
//!
//! ```text
//!         12   24   36   48
//! 2020   100  150  165  170
//! 2021   110  170  180
//! 2022   120  175
//! 2023   130
//! ```
//!
//! and the opening one is the same less its latest diagonal. The opening
//! chain ladder's factors are 320 / 210 and 1.1, so 2021 expects
//! 170 x 0.1 = 17, 2022 expects 120 x (320 / 210 - 1) = 62.857 and 2020,
//! at the oldest age with no tail, 0.

use prospicio_reserving::{
    Apriori, BornhuetterFerguson, CellStatus, ChainLadder, CompletedTriangle, DevelopmentColumn,
    DiagonalOutcome, Grain, Long, Month, Tail, TailConstant, Triangle,
};

const TOL: f64 = 1e-9;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOL * b.abs().max(1.0)
}

fn assert_all(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            close(*g, *w) || (g.is_nan() && w.is_nan()),
            "{got:?} vs {want:?}"
        );
    }
}

/// A triangle of `column` from `(origin year, age, value)` rows, with a
/// premium of 200, 220, 240 and 260 for the origins 2020 to 2023.
fn triangle(column: &str, rows: &[(i32, u32, f64)]) -> Triangle {
    let origin: Vec<Month> = rows.iter().map(|r| Month::january(r.0)).collect();
    let age: Vec<u32> = rows.iter().map(|r| r.1).collect();
    let values: Vec<f64> = rows.iter().map(|r| r.2).collect();
    let premium: Vec<f64> = rows
        .iter()
        .map(|r| 200.0 + 20.0 * f64::from(r.0 - 2020))
        .collect();
    Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&age),
        values: &[(column, &values), ("premium", &premium)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

const OPENING: [(i32, u32, f64); 6] = [
    (2020, 12, 100.0),
    (2020, 24, 150.0),
    (2020, 36, 165.0),
    (2021, 12, 110.0),
    (2021, 24, 170.0),
    (2022, 12, 120.0),
];

const DIAGONAL: [(i32, u32, f64); 4] = [
    (2020, 48, 170.0),
    (2021, 36, 180.0),
    (2022, 24, 175.0),
    (2023, 12, 130.0),
];

fn closing_rows() -> Vec<(i32, u32, f64)> {
    OPENING.iter().chain(&DIAGONAL).copied().collect()
}

fn completed(cl: &ChainLadder, rows: &[(i32, u32, f64)]) -> CompletedTriangle {
    let tri = triangle("paid", rows);
    cl.fit(&tri, "paid").unwrap().completed(&tri, "paid").unwrap()
}

fn outcome(cl: &ChainLadder, closing: &[(i32, u32, f64)]) -> DiagonalOutcome {
    completed(cl, &OPENING)
        .diagonal_outcome(&completed(cl, closing))
        .unwrap()
}

/// Every row with an actual satisfies `cdr = opening reserve - actual -
/// closing reserve`, and the totals are the sums of the rows.
fn check_identities(out: &DiagonalOutcome) {
    for o in 0..out.origins.len() {
        let actual = out.actual[o];
        if actual.is_nan() {
            assert!(out.actual_less_expected[o].is_nan());
            continue;
        }
        let opening_reserve = out.opening_ultimate[o] - out.opening_latest[o];
        let closing_reserve = out.closing_ultimate[o] - (out.opening_latest[o] + actual);
        assert!(close(out.cdr[o], opening_reserve - actual - closing_reserve));
        assert!(close(out.actual_less_expected[o], actual - out.expected[o]));
    }
    let with_actual = |v: &[f64]| -> f64 {
        v.iter()
            .zip(&out.actual)
            .filter(|(_, a)| !a.is_nan())
            .map(|(x, _)| x)
            .sum()
    };
    assert!(close(out.total_expected, with_actual(&out.expected)));
    assert!(close(out.total_actual, with_actual(&out.actual)));
    assert!(close(
        out.total_actual_less_expected,
        with_actual(&out.actual_less_expected)
    ));
    assert!(close(out.total_cdr, out.cdr.iter().sum()));
    assert!(close(
        out.total_cdr,
        out.total_opening_ultimate - out.total_closing_ultimate
    ));
}

#[test]
fn the_chain_ladder_without_a_tail() {
    let out = outcome(&ChainLadder::default(), &closing_rows());
    // The new origin 2023 has no opening ultimate and is left out.
    assert_eq!(out.origins.len(), 3);
    assert_eq!(out.column, "paid");
    assert_eq!(out.opening_age, [36, 24, 12]);
    assert_eq!(out.closing_age, [48, 36, 24]);
    assert_all(&out.opening_latest, &[165.0, 170.0, 120.0]);
    let f1 = 320.0 / 210.0;
    assert_all(&out.expected, &[0.0, 17.0, 120.0 * (f1 - 1.0)]);
    assert_all(&out.actual, &[5.0, 10.0, 55.0]);
    assert_all(
        &out.actual_less_expected,
        &[5.0, -7.0, 55.0 - 120.0 * (f1 - 1.0)],
    );
    assert_all(&out.opening_ultimate, &[165.0, 187.0, 120.0 * f1 * 1.1]);
    // Refitted: 495 / 330, 345 / 320 and 170 / 165.
    let (g2, g3) = (345.0 / 320.0, 170.0 / 165.0);
    assert_all(&out.closing_ultimate, &[170.0, 180.0 * g3, 175.0 * g2 * g3]);
    // Adverse on 2020 (the ultimate rose by 5), favourable on the others.
    assert_all(
        &out.cdr,
        &[-5.0, 187.0 - 180.0 * g3, 120.0 * f1 * 1.1 - 175.0 * g2 * g3],
    );
    assert!(close(out.total_expected, 17.0 + 120.0 * (f1 - 1.0)));
    assert!(close(out.total_actual, 70.0));
    check_identities(&out);
}

#[test]
fn a_constant_tail_is_expected_in_one_step() {
    let cl = ChainLadder {
        tail: Tail::Constant(TailConstant {
            factor: 1.05,
            ..Default::default()
        }),
        ..Default::default()
    };
    let out = outcome(&cl, &closing_rows());
    // 2020 steps past the oldest age into the tail: the whole tail of
    // 165 x 0.05 is expected; the other origins develop as without a tail.
    let f1 = 320.0 / 210.0;
    assert_all(&out.expected, &[8.25, 17.0, 120.0 * (f1 - 1.0)]);
    assert_all(&out.actual_less_expected[..1], &[5.0 - 8.25]);
    assert!(close(out.opening_ultimate[0], 165.0 * 1.05));
    assert!(close(out.closing_ultimate[0], 170.0 * 1.05));
    assert!(close(out.cdr[0], -5.25));
    check_identities(&out);
}

#[test]
fn bornhuetter_ferguson_expects_its_reserve_to_emerge_by_the_pattern() {
    let bf = BornhuetterFerguson {
        apriori: Apriori::All(0.8),
        chain_ladder: ChainLadder::default(),
    };
    let fit = |rows: &[(i32, u32, f64)]| {
        let tri = triangle("paid", rows);
        bf.fit(&tri, "paid", "premium")
            .unwrap()
            .completed(&tri, "paid")
            .unwrap()
    };
    let out = fit(&OPENING).diagonal_outcome(&fit(&closing_rows())).unwrap();
    // Expected loss 160, 176, 192; percent developed 210/352 at 12 and
    // 320/352 at 24. 2021 expects 176 x (1 - 320/352) = 16, 2022
    // 192 x (320 - 210) / 352 = 60: not the chain ladder's 17 and 62.86.
    assert_all(&out.expected, &[0.0, 16.0, 60.0]);
    assert_all(&out.actual_less_expected, &[5.0, -6.0, -5.0]);
    assert_all(&out.opening_ultimate, &[165.0, 186.0, 120.0 + 192.0 * 142.0 / 352.0]);
    // Refitted percent developed: 33/34 at 36, 1 / (345/320 x 34/33) at 24.
    let q24 = 1.0 / (345.0 / 320.0 * 34.0 / 33.0);
    assert_all(
        &out.closing_ultimate,
        &[170.0, 180.0 + 176.0 / 34.0, 175.0 + 192.0 * (1.0 - q24)],
    );
    check_identities(&out);
}

#[test]
fn an_origin_with_no_actual() {
    // The closing triangle adds no age, so 2020 has no cell after 36.
    let rows: Vec<_> = closing_rows().into_iter().filter(|r| r.1 != 48).collect();
    let out = outcome(&ChainLadder::default(), &rows);
    assert!(out.actual[0].is_nan() && out.actual_less_expected[0].is_nan());
    // It would have reached 48 months; without a tail nothing was expected.
    assert_eq!(out.closing_age[0], 48);
    assert_eq!(out.expected[0], 0.0);
    assert_eq!(out.cdr[0], 0.0);
    assert!(close(out.total_actual, 65.0));
    check_identities(&out);

    // With a tail it expected the whole tail, which the totals of actual
    // and expected leave out with its missing actual.
    let tail = ChainLadder {
        tail: Tail::Constant(TailConstant {
            factor: 1.05,
            ..Default::default()
        }),
        ..Default::default()
    };
    let out = outcome(&tail, &rows);
    assert!(close(out.expected[0], 8.25));
    let f1 = 320.0 / 210.0;
    assert!(close(out.total_expected, 17.0 + 120.0 * (f1 - 1.0)));
    assert!(out.cdr[0].abs() < TOL);
    check_identities(&out);
}

#[test]
fn the_actual_runs_from_the_opening_value_through_a_restatement() {
    // The closing triangle restates 2021 at 24 months from 170 to 172.
    let rows: Vec<_> = closing_rows()
        .into_iter()
        .map(|r| if (r.0, r.1) == (2021, 24) { (r.0, r.1, 172.0) } else { r })
        .collect();
    let out = outcome(&ChainLadder::default(), &rows);
    assert!(close(out.actual[1], 10.0));
    check_identities(&out);
}

#[test]
fn the_long_table_has_one_row_per_opening_origin() {
    let out = outcome(&ChainLadder::default(), &closing_rows());
    let table = out.to_long();
    assert_eq!(table.n_rows(), 3);
    assert_eq!(table.origin.as_deref(), Some(&out.origins[..]));
    assert_all(table.column("cdr").unwrap(), &out.cdr);
    assert_all(table.column("actual").unwrap(), &out.actual);
    assert_all(table.column("closing_age").unwrap(), &[48.0, 36.0, 24.0]);
}

#[test]
fn mismatched_triangles_are_refused() {
    let cl = ChainLadder::default();
    let opening = completed(&cl, &OPENING);
    let closing = completed(&cl, &closing_rows());
    let message = |r: prospicio_reserving::Result<DiagonalOutcome>| r.unwrap_err().to_string();
    // The closing triangle must be valued after the opening one.
    assert!(message(closing.diagonal_outcome(&opening)).contains("not after"));
    // Of one measure.
    let tri = triangle("incurred", &closing_rows());
    let incurred = cl.fit(&tri, "incurred").unwrap().completed(&tri, "incurred").unwrap();
    assert!(message(opening.diagonal_outcome(&incurred)).contains("one measure"));
    // With every opening origin.
    let later: Vec<_> = closing_rows().into_iter().filter(|r| r.0 != 2020).collect();
    assert!(message(opening.diagonal_outcome(&completed(&cl, &later))).contains("origin 2020"));
    // Observed in the closing triangle at an age no earlier than in the
    // opening one: here 2021 is observed in the closing one at no age.
    let mut unobserved = closing.clone();
    let nd = unobserved.development.len();
    let cell = nd + unobserved.latest_position[1];
    unobserved.status[cell] = CellStatus::Missing;
    unobserved.values[cell] = None;
    let refused = message(opening.diagonal_outcome(&unobserved));
    assert!(refused.contains("origin 2021") && refused.contains("at no age"), "{refused}");
}
