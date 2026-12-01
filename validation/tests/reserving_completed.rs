//! The completed triangle of a fit (`docs/design/reserving-v02.md`,
//! decision 38, issue #1245) against chainladder-python's `full_triangle_`
//! (`reference/reserving_completed_python.csv`, from
//! `scripts/reserving_completed_python.py`): every projected cell of the
//! chain ladder on GenIns, without a tail and with a constant tail of 1.05,
//! and of Bornhuetter-Ferguson, Benktander and Cape Cod on the CAS workers'
//! compensation triangle.
//!
//! With a tail chainladder-python spreads the tail over two columns past
//! the oldest age, where prospicio has one tail age at the ultimate, so the
//! reference holds the cells up to the oldest age and the ultimate.

use std::collections::HashMap;

use prospicio_core::Period;
use prospicio_reserving::{
    Benktander, BornhuetterFerguson, CapeCod, CellStatus, ChainLadder, CompletedTriangle,
};
use prospicio_validation::{Case, check, reference, triangle, triangle_columns};

#[test]
fn the_projected_cells_match_chainladder_python() {
    let cases = reference("reserving_completed_python.csv");
    let mut fits: HashMap<(String, String), CompletedTriangle> = HashMap::new();
    check(&cases, |case: &Case| {
        let (dataset, method) = (case.get("dataset"), case.get("method"));
        let full = fits
            .entry((dataset.to_string(), method.to_string()))
            .or_insert_with(|| {
                let param = |name| case.param("method", name);
                if dataset == "genins" {
                    let tri = triangle(dataset);
                    return ChainLadder {
                        tail: param("tail").into(),
                        ..Default::default()
                    }
                    .fit(&tri, "values")
                    .unwrap()
                    .completed(&tri, "values")
                    .unwrap();
                }
                let tri = triangle_columns(dataset, &["paid", "premium"]);
                let fit = match method.split(';').next().unwrap() {
                    "bornhuetter_ferguson" => BornhuetterFerguson {
                        apriori: param("apriori").into(),
                        ..Default::default()
                    }
                    .fit(&tri, "paid", "premium"),
                    "benktander" => Benktander {
                        apriori: param("apriori").into(),
                        n_iters: param("n_iters") as usize,
                        ..Default::default()
                    }
                    .fit(&tri, "paid", "premium"),
                    "cape_cod" => CapeCod {
                        trend: param("trend"),
                        decay: param("decay"),
                        ..Default::default()
                    }
                    .fit(&tri, "paid", "premium")
                    .map(|f| f.expected_loss),
                    other => panic!("unknown method {other}"),
                }
                .unwrap();
                fit.completed(&tri, "paid").unwrap()
            });
        let (origin, age) = case.get("arg").split_once(':')?;
        let year = Period::year(origin.parse().ok()?);
        let o = full.origins.iter().position(|p| *p == year)?;
        if age == "ultimate" {
            // Each row's last cell is the ultimate.
            let last = full.development.len() - 1;
            return (full.get(o, last)? == full.ultimate[o]).then_some(full.ultimate[o]);
        }
        let age: u32 = age.parse().ok()?;
        let d = full.development.iter().position(|a| *a == age)?;
        (full.status(o, d) == CellStatus::Projected).then(|| full.get(o, d))?
    });
}
