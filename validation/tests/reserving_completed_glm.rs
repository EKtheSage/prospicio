//! The completed triangle of the ODP GLM and the APC GLM
//! (`docs/design/reserving-v02.md`, decision 38 item 14, #1248) on GenIns:
//! the ODP GLM's cells are the chain ladder's, each row's last cell's
//! prediction error is its reserve's, and the simulated cells' means agree
//! with the analytic ones, their spreads with the delta method's.

use prospicio_reserving::{
    ApcEffects, ApcGlm, CellStatus, ChainLadder, CompletedTriangle, Error, OdpGlm,
};
use prospicio_validation::triangle;

fn projected(c: &CompletedTriangle) -> Vec<(usize, usize)> {
    let nd = c.development.len();
    (0..c.origins.len())
        .flat_map(|o| (0..nd).map(move |d| (o, d)))
        .filter(|&(o, d)| c.status(o, d) == CellStatus::Projected)
        .collect()
}

#[test]
fn the_odp_glm_completes_as_the_chain_ladder_with_its_prediction_errors() {
    let tri = triangle("genins");
    let fit = OdpGlm::default().fit(&tri, "values").unwrap();
    let glm = fit.completed(&tri, "values").unwrap();
    let cl = ChainLadder::default()
        .fit(&tri, "values")
        .unwrap()
        .completed(&tri, "values")
        .unwrap();
    assert_eq!(glm.development, cl.development);
    assert_eq!(glm.status, cl.status);
    assert!(glm.spread.is_none());
    for (a, b) in glm.values.iter().zip(&cl.values) {
        let (a, b) = (a.unwrap(), b.unwrap());
        assert!((a - b).abs() <= 1e-8 * b.abs(), "{a} vs {b}");
    }
    let errors = fit.prediction_error().unwrap();
    let last = glm.development.len() - 1;
    for (o, error) in errors.by_origin.iter().enumerate() {
        match glm.rmsep(o, last) {
            Some(r) => assert!((r - error.rmsep()).abs() <= 1e-9 * error.rmsep()),
            // 2001's row is fully developed.
            None => assert_eq!(error.rmsep(), 0.0),
        }
    }
    // Errors grow along each row and exist only on projected cells.
    for (o, d) in projected(&glm) {
        let r = glm.rmsep(o, d).unwrap();
        assert!(r > 0.0);
        if glm.status(o, d - 1) == CellStatus::Projected {
            assert!(r > glm.rmsep(o, d - 1).unwrap());
        }
    }
    assert_eq!(glm.rmsep(0, 0), None);
    let long = glm.to_long();
    assert!(long.column("rmsep").is_some());
    assert!(long.column("std_dev").is_none());
}

#[test]
fn the_simulated_cells_agree_with_the_analytic_ones() {
    let tri = triangle("genins");
    let fit = OdpGlm::default().fit(&tri, "values").unwrap();
    let point = fit.completed(&tri, "values").unwrap();
    let sim = fit
        .completed_simulated(&tri, "values", &[], 20_000, 11)
        .unwrap();
    let spread = sim.spread.as_ref().unwrap();
    assert_eq!(spread.levels, [0.05, 0.5, 0.95]);
    assert_eq!(spread.n_sims, 20_000);
    assert_eq!(sim.prediction_error, point.prediction_error);
    for (o, d) in projected(&sim) {
        let (mean, want) = (sim.get(o, d).unwrap(), point.get(o, d).unwrap());
        let (sd, rmsep) = (sim.std_dev(o, d).unwrap(), sim.rmsep(o, d).unwrap());
        // The parameter draws preserve the mean; the spread is near the
        // delta method's.
        assert!((mean - want).abs() <= 4.0 * sd / 20_000f64.sqrt() + 1e-9 * want);
        // The simulated spread is the delta method's or a little wider
        // (1.00 to 1.15 here): the parameter draws are lognormal on the
        // cell's scale, where the delta method is linear.
        let ratio = sd / rmsep;
        assert!((0.98..1.2).contains(&ratio), "{o} {d}: {sd} vs {rmsep}");
        let q = |l| sim.percentile(o, d, l).unwrap();
        assert!(q(0) < q(1) && q(1) < q(2));
    }
    // The same seed gives the same cells; other levels read as asked.
    let again = fit
        .completed_simulated(&tri, "values", &[0.25, 0.75], 20_000, 11)
        .unwrap();
    assert_eq!(again.values, sim.values);
    assert_eq!(again.spread.unwrap().levels, [0.25, 0.75]);
    assert!(matches!(
        fit.completed_simulated(&tri, "values", &[1.5], 100, 1),
        Err(Error::InvalidSetting { .. })
    ));
}

#[test]
fn the_apc_glm_completes_with_its_extrapolated_effects() {
    let tri = triangle("genins");
    let fit = ApcGlm {
        effects: ApcEffects::Apc,
        ..ApcGlm::default()
    }
    .fit(&tri, "values")
    .unwrap();
    let apc = fit.completed(&tri, "values").unwrap();
    assert_eq!(apc, fit.fit.completed(&tri, "values").unwrap());
    let last = apc.development.len() - 1;
    let errors = fit.prediction_error().unwrap();
    for o in 0..apc.origins.len() {
        let latest = apc.get(o, apc.latest_position[o]).unwrap();
        let reserve = fit.fit.reserves[o];
        assert!((apc.get(o, last).unwrap() - latest - reserve).abs() <= 1e-8 * latest);
        if let Some(r) = apc.rmsep(o, last) {
            let want = errors.by_origin[o].rmsep();
            assert!((r - want).abs() <= 1e-9 * want);
        }
    }
    let sim = fit
        .completed_simulated(&tri, "values", &[0.5], 2_000, 3)
        .unwrap();
    assert_eq!(sim.spread.unwrap().levels, [0.5]);
}

#[test]
fn another_triangle_is_refused() {
    let tri = triangle("genins");
    let fit = OdpGlm::default().fit(&tri, "values").unwrap();
    let other = triangle("raa");
    assert!(matches!(
        fit.completed(&other, "values"),
        Err(Error::Completed(_))
    ));
}
