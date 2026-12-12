//! The actual worksheet calls for the investor after buying cover (#1384).

use crate::common::{n, num, text};
use prospicio_xll::call;
use prospicio_xll::sheet::{
    Grid, Value,
    Value::{Empty, Number},
};

fn layers() -> Grid {
    Grid::from_rows(vec![
        [
            "name",
            "kind",
            "stage",
            "share",
            "limit",
            "attachment",
            "premium",
            "reinstatements",
            "commission",
        ]
        .map(Value::from)
        .to_vec(),
        vec![
            "QS".into(),
            "quota_share".into(),
            Number(1.0),
            Number(0.5),
            Empty,
            Empty,
            Number(100.0),
            Empty,
            Number(0.2),
        ],
        vec![
            "cat".into(),
            "xol".into(),
            Number(2.0),
            Empty,
            Number(10.0),
            Number(10.0),
            Number(2.0),
            Number(1.0),
            Empty,
        ],
    ])
}

fn years() -> Grid {
    call(
        "pro_cap_tower_apply",
        vec![
            Grid::column(&[30.0, 60.0, 30.0, 30.0, 60.0]),
            layers(),
            Grid::column(&[2.0, 3.0, 4.0, 4.0, 4.0]),
        ],
    )
}

#[test]
fn investor_reads_the_year_table_and_runs_each_net_premium() {
    let cols = call("pro_cap_tower_investor", vec![years(), layers(), n(100.0)]);
    assert_eq!((cols.rows, cols.columns), (5, 4), "{cols:?}");
    assert_eq!(
        cols.cells[..4],
        ["Year", "Premium", "Loss", "ceding_commission"].map(Value::from)
    );
    let terms = Grid::from_rows(vec![
        vec!["premium".into(), Number(100.0)],
        vec!["commutation_month".into(), Number(1.0)],
        vec!["deduct_commission".into(), Value::Bool(true)],
    ]);
    let requirement = Grid::from_rows(vec![vec!["outstanding".into(), Number(1.0)]]);
    let flows = call(
        "pro_cap_tower_investor",
        vec![years(), layers(), terms, Grid::row(&[1.0; 3]), requirement],
    );
    assert_eq!((flows.rows, flows.columns), (5, 7), "{flows:?}");
    assert_eq!(
        flows.cells[4..7],
        ["Loss ratio", "Commission rate", "Month 0"].map(Value::from)
    );
    for (i, (p, loss, margin)) in [
        (48.0, 0.0, 58.0),
        (47.0, 10.0, 47.0),
        (46.0, 20.0, 36.0),
        (46.0, 40.0, 16.0),
    ]
    .into_iter()
    .enumerate()
    {
        let j = i + 1;
        for (col, v) in [j as f64, p, loss, -10.0].into_iter().enumerate() {
            assert_eq!(num(cols.get(j, col)), v);
            assert_eq!(num(flows.get(j, col)), v);
        }
        assert_eq!(num(flows.get(j, 4)), loss / p);
        assert_eq!(num(flows.get(j, 5)), -10.0 / p);
        assert!((num(flows.get(j, 6)) - margin).abs() < 1e-12);
    }
}

#[test]
fn mismatched_or_partial_inputs_fail_as_worksheet_errors() {
    let bad = |args| text(&call("pro_cap_tower_investor", args)).to_owned();
    assert!(bad(vec![years(), layers(), n(0.0)]).contains("gross_premium"));
    assert!(bad(vec![years(), layers(), n(100.0), Grid::row(&[1.0; 3])]).contains("terms"));
    let mut changed = layers();
    changed.cells[18] = "other".into();
    assert!(bad(vec![years(), changed, n(100.0)]).contains("other"));
    let mut missing = years();
    missing.cells[4] = "ceded:wrong".into();
    assert!(bad(vec![missing, layers(), n(100.0)]).contains("net"));
}
