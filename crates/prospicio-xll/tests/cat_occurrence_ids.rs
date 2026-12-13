//! Occurrence ids in a year loss table on a sheet (`docs/design/xll.md`
//! decision 70, #1383): the `occurrence_ids` column of `PRO.CAP.YLT.STATS`,
//! `PRO.CAP.YLT.OEP` and `PRO.CAP.TOWER.APPLY`, reached through the
//! catalogue as Excel reaches it:
//!
//! * a storm that hits two classes is one occurrence: its total is the
//!   largest occurrence, the occurrences are counted once, and a layer reads
//!   the total and splits its recovery back, bit for bit against
//!   `YearLossTable::with_occurrence_ids` and `Tower::apply`;
//! * rows out of year order keep their ids (the table sorts the rows);
//! * without the column, with a blank column and with an id on every row
//!   apart, every result is the bits of today's call, on Alder Mutual's
//!   table (`examples/data/cat_book_yelt.csv`);
//! * the errors.

use crate::common;

use common::{fails, n, num, ok, t, validation};
use prospicio_aggregate::ylt::{Expansion, YearLossTable};
use prospicio_aggregate::{EventSet, Layer, Tower};
use prospicio_xll::sheet::{Grid, Value};

fn none() -> Grid {
    Grid::missing()
}

/// A column of ids, `None` a blank cell.
fn ids(values: &[Option<f64>]) -> Grid {
    Grid::from_rows(
        values
            .iter()
            .map(|v| vec![v.map_or(Value::Empty, Value::Number)])
            .collect(),
    )
}

/// The value beside `label` in a two-column exhibit.
fn get(g: &Grid, label: &str) -> f64 {
    (0..g.rows)
        .find(|&r| g.get(r, 0) == &Value::from(label))
        .map(|r| num(g.get(r, 1)))
        .unwrap_or_else(|| panic!("no row {label:?} in {g:?}"))
}

/// Two results equal cell for cell, numbers by their bits.
fn same(a: &Grid, b: &Grid) {
    assert_eq!((a.rows, a.columns), (b.rows, b.columns));
    for (k, (x, y)) in a.cells.iter().zip(&b.cells).enumerate() {
        match (x, y) {
            (Value::Number(x), Value::Number(y)) => {
                assert_eq!(x.to_bits(), y.to_bits(), "cell {k}: {x} and {y}")
            }
            _ => assert_eq!(x, y, "cell {k}"),
        }
    }
}

/// The table: years out of order, a storm (id 7) hitting property (60)
/// and marine (40) in year 2, a lone loss in year 2, two losses in year 1
/// with ids of their own and a year 3 that shares no id.
const YEARS: [usize; 6] = [2, 1, 2, 3, 1, 2];
const LOSSES: [f64; 6] = [60.0, 30.0, 5.0, 70.0, 20.0, 40.0];
const IDS: [Option<u64>; 6] = [Some(7), Some(1), None, Some(7), Some(2), Some(7)];

fn columns() -> (Grid, Grid, Grid) {
    (
        Grid::column(&YEARS.map(|y| y as f64)),
        Grid::column(&LOSSES),
        ids(&IDS.map(|id| id.map(|i| i as f64))),
    )
}

fn core_events() -> EventSet {
    YearLossTable::new(&YEARS, &LOSSES)
        .unwrap()
        .with_occurrence_ids(IDS.to_vec())
        .unwrap()
        .events(None, Expansion::Tile)
        .unwrap()
}

#[test]
fn a_storm_across_classes_is_one_occurrence() {
    let (years, losses, ids) = columns();
    let st = ok(
        "pro_cap_ylt_stats",
        vec![
            years.clone(),
            losses.clone(),
            none(),
            none(),
            none(),
            none(),
            none(),
            none(),
            ids.clone(),
        ],
    );
    assert_eq!(get(&st, "Losses"), 6.0);
    // Year 1: two occurrences; year 2: the storm and the lone loss; year 3: one.
    assert_eq!(get(&st, "Occurrences"), 5.0);
    assert_eq!(get(&st, "Occurrences a year"), 5.0 / 3.0);
    assert_eq!(get(&st, "Largest occurrence"), 100.0);
    // The totals do not move.
    let plain = ok("pro_cap_ylt_stats", vec![years.clone(), losses.clone()]);
    assert_eq!(get(&plain, "Occurrences"), 6.0);
    assert_eq!(get(&plain, "Largest occurrence"), 70.0);
    for label in ["Mean", "SD", "Min", "Max", "VaR 99%", "TVaR 99%"] {
        assert_eq!(get(&st, label).to_bits(), get(&plain, label).to_bits());
    }

    // Each year's largest occurrence against the core's occurrence totals.
    let events = core_events();
    assert_eq!(events.occurrence_counts(), [2, 2, 1]);
    let maxima: Vec<f64> = (0..3)
        .map(|y| events.occurrence_losses(y).iter().copied().fold(0.0, f64::max))
        .collect();
    assert_eq!(maxima, [30.0, 100.0, 70.0]);
    let oep = ok(
        "pro_cap_ylt_oep",
        vec![
            years,
            losses,
            none(),
            Grid::row(&[50.0, 80.0]),
            none(),
            none(),
            none(),
            none(),
            none(),
            ids,
        ],
    );
    // OEP: years whose largest occurrence is above 50 (years 2, 3), 80 (year 2).
    assert_eq!(num(oep.get(1, 1)), 2.0 / 3.0);
    assert_eq!(num(oep.get(2, 1)), 1.0 / 3.0);
    // AEP is of the totals: 50, 105, 70.
    assert_eq!(num(oep.get(1, 2)), 2.0 / 3.0);
    assert_eq!(num(oep.get(2, 2)), 1.0 / 3.0);
}

#[test]
fn a_tower_reads_occurrence_totals_as_the_core_does() {
    let (years, losses, ids) = columns();
    let tower = Tower::new(vec![Layer::xol("50x50", 50.0, 50.0).unwrap()]).unwrap();
    let pd = tower.apply(&core_events()).unwrap();
    let layers = Grid::from_rows(vec![
        ["name", "kind", "limit", "attachment"]
            .map(Value::from)
            .to_vec(),
        vec![
            Value::from("50x50"),
            Value::from("xol"),
            Value::Number(50.0),
            Value::Number(50.0),
        ],
    ]);
    let sheet = ok(
        "pro_cap_tower_apply",
        vec![
            losses.clone(),
            layers.clone(),
            years.clone(),
            none(),
            none(),
            none(),
            none(),
            none(),
            none(),
            ids,
        ],
    );
    assert_eq!(sheet.rows, 4);
    for y in 0..3 {
        for (j, x) in pd.row(y).unwrap().iter().enumerate() {
            assert_eq!(num(sheet.get(y + 1, j + 1)).to_bits(), x.to_bits());
        }
    }
    // The storm of 100 cedes 50 (year 2); its losses apart cede nothing.
    let ceded = |g: &Grid, y: usize| num(g.get(y, 2));
    assert_eq!(ceded(&sheet, 2), 50.0);
    assert_eq!(ceded(&sheet, 3), 20.0);
    let plain = ok("pro_cap_tower_apply", vec![losses, layers, years]);
    assert_eq!(ceded(&plain, 2), 10.0);
}

/// Alder Mutual's year loss table: years and losses.
fn alder() -> (Grid, Grid) {
    let file = validation("../examples/data/cat_book_yelt.csv");
    let mut lines = file.lines();
    let head: Vec<&str> = lines.next().unwrap().split(',').collect();
    let col = |name: &str| head.iter().position(|h| *h == name).unwrap();
    let (y, c, l) = (col("year"), col("cedent"), col("loss"));
    let (mut years, mut losses) = (vec![], vec![]);
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        if f[c] == "alder" {
            years.push(f[y].parse::<f64>().unwrap());
            losses.push(f[l].parse::<f64>().unwrap());
        }
    }
    (Grid::column(&years), Grid::column(&losses))
}

#[test]
fn without_shared_ids_every_result_is_as_before() {
    let (years, losses) = alder();
    let k = years.cells.len();
    let blank = ids(&vec![None; k]);
    let apart = ids(&(0..k).map(|i| Some(i as f64)).collect::<Vec<_>>());
    let stats = |occ: Grid| {
        ok(
            "pro_cap_ylt_stats",
            vec![
                years.clone(),
                losses.clone(),
                n(2000.0),
                none(),
                none(),
                none(),
                none(),
                none(),
                occ,
            ],
        )
    };
    let oep = |occ: Grid, amounts: Grid| {
        ok(
            "pro_cap_ylt_oep",
            vec![
                years.clone(),
                losses.clone(),
                none(),
                amounts,
                n(2000.0),
                none(),
                none(),
                none(),
                none(),
                occ,
            ],
        )
    };
    let before = ok(
        "pro_cap_ylt_stats",
        vec![years.clone(), losses.clone(), n(2000.0)],
    );
    let curve = ok(
        "pro_cap_ylt_oep",
        vec![
            years.clone(),
            losses.clone(),
            none(),
            none(),
            n(2000.0),
        ],
    );
    let amounts = Grid::row(&[30.0, 70.0, 110.0]);
    let at = oep(none(), amounts.clone());
    for occ in [none(), blank, apart] {
        same(&stats(occ.clone()), &before);
        same(&oep(occ.clone(), none()), &curve);
        same(&oep(occ, amounts.clone()), &at);
    }
}

#[test]
fn the_errors() {
    let (years, losses, _) = columns();
    let stats = |occ: Grid, hours: Grid, times: Grid| {
        fails(
            "pro_cap_ylt_stats",
            vec![
                years.clone(),
                losses.clone(),
                none(),
                none(),
                none(),
                times,
                hours,
                none(),
                occ,
            ],
        )
    };
    let six = |id: f64| ids(&[Some(1.0), Some(1.0), Some(id), None, None, None]);
    assert!(stats(six(1.5), none(), none()).contains("row 3: occurrence_ids are whole"));
    assert!(stats(six(-1.0), none(), none()).contains("got -1"));
    assert!(stats(six(2f64.powi(53)), none(), none()).contains("below 2^53"));
    assert!(stats(ids(&[Some(1.0); 4]), none(), none()).contains("4 cells for the 6 cells of years"));
    let times = Grid::column(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
    assert!(stats(six(1.0), n(72.0), times).contains("not both"));
    let text = Grid::from_rows(vec![vec![Value::from("storm")]; 6]);
    assert!(stats(text, none(), none()).contains("must be a number"));

    // A row blank in years and losses, the empty end of a range, has no id.
    let padded = |x: &[f64]| {
        let mut rows: Vec<Vec<Value>> = x.iter().map(|&v| vec![Value::Number(v)]).collect();
        rows.push(vec![Value::Empty]);
        Grid::from_rows(rows)
    };
    let msg = fails(
        "pro_cap_ylt_stats",
        vec![
            padded(&YEARS.map(|y| y as f64)),
            padded(&LOSSES),
            none(),
            none(),
            none(),
            none(),
            none(),
            none(),
            ids(&[Some(1.0); 7]),
        ],
    );
    assert!(msg.contains("row 7: occurrence_ids is 1 but the row has no loss"));

    // A tower on annual losses has no year loss table to key.
    let layers = Grid::from_rows(vec![
        ["name", "kind", "limit", "attachment"]
            .map(Value::from)
            .to_vec(),
        vec![
            Value::from("L"),
            Value::from("xol"),
            Value::Number(10.0),
            Value::Number(10.0),
        ],
    ]);
    let msg = fails(
        "pro_cap_tower_apply",
        vec![
            losses.clone(),
            layers,
            none(),
            none(),
            none(),
            none(),
            t("years"),
            none(),
            none(),
            ids(&[Some(1.0); 6]),
        ],
    );
    assert!(msg.contains("occurrence_ids apply to a year loss table"));
}
