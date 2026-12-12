//! Verify the estimation step on the actual pseudo triangle, with fixed draws.

use super::*;
use crate::{Average, triangle::tests::raa};

#[test]
fn each_pseudo_factor_uses_its_own_average_on_the_retained_origins() {
    let segment = raa().segment("values").unwrap();
    let (fit, pool) = prepare(&segment, &segment.ages, Tail::default()).unwrap();
    let nd = segment.n_dev;
    let mut kept = vec![true; (nd - 1) * segment.n_origins];
    kept[0] = false;
    kept[1] = false;
    let sim = Simulation {
        segment: &segment,
        latest: &fit.chain_ladder.latest_position,
        fitted: &fit.fitted,
        pool: &pool,
        scale: fit.scale,
        process: ProcessDistribution::None,
        tail: None,
        blend: None,
        kept: Some(&kept),
        averages: &[Average::Simple, Average::Regression],
    };
    let (pseudo, factors) = sim.resample(&mut StreamRng::new(1399, 5), None).unwrap();
    let rows = pseudo.chunks_exact(nd).zip(sim.latest).skip(1);
    let simple: Vec<_> = rows
        .clone()
        .filter(|(_, last)| **last >= 1)
        .map(|(r, _)| r[1] / r[0])
        .collect();
    let reg: Vec<_> = rows
        .filter(|(_, last)| **last >= 2)
        .map(|(r, _)| r)
        .collect();
    let xy = reg.iter().map(|r| r[1] * r[2]).sum::<f64>();
    let xx = reg.iter().map(|r| r[1] * r[1]).sum::<f64>();
    assert_eq!(factors[0], simple.iter().sum::<f64>() / simple.len() as f64);
    assert_eq!(factors[1], xy / xx);
}
