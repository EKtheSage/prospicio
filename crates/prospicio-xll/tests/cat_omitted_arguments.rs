//! Direct Rust calls can omit the same trailing arguments as the catalogue.
//! The last optional column was added for shared occurrences (#1383).

use crate::common::ok;
use prospicio_xll::cat::{ylt_oep, ylt_stats};
use prospicio_xll::sheet::{Grid, Value};
use prospicio_xll::tower_panel::tower_apply;

fn check_prefixes(
    symbol: &str,
    direct: fn(&[Grid]) -> Result<Grid, String>,
    mut args: Vec<Grid>,
    old_arity: usize,
) {
    let expected = ok(symbol, args.clone());
    let required = args.len();
    args.resize_with(old_arity + 1, Grid::missing);
    for count in (required..=args.len()).rev() {
        assert_eq!(
            direct(&args[..count]).unwrap(),
            expected,
            "{symbol} with {count} arguments"
        );
    }
}

#[test]
fn year_loss_statistics_and_exceedance_curves() {
    let table = vec![Grid::column(&[1., 3., 3.]), Grid::column(&[5., 7., 2.])];
    check_prefixes("pro_cap_ylt_stats", ylt_stats, table.clone(), 8);
    check_prefixes("pro_cap_ylt_oep", ylt_oep, table, 9);
}

#[test]
fn tower_on_annual_losses_and_on_a_year_loss_table() {
    let layers = Grid::from_rows(vec![
        ["name", "kind", "limit", "attachment"]
            .map(Value::from)
            .to_vec(),
        vec![
            "L".into(),
            "xol".into(),
            Value::Number(5.),
            Value::Number(3.),
        ],
    ]);
    let mut args = vec![Grid::column(&[5., 7., 2.]), layers];
    check_prefixes("pro_cap_tower_apply", tower_apply, args.clone(), 9);
    args.push(Grid::column(&[1., 3., 3.]));
    check_prefixes("pro_cap_tower_apply", tower_apply, args, 9);
}
