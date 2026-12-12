//! A per-risk recovery must not leave a negative loss for the next layer.
use prospicio_aggregate::per_risk::{per_risk_inuring, per_risk_inuring_events};
use prospicio_aggregate::{EventSet, Layer};

#[test]
fn a_fully_covered_small_event_after_a_larger_event() {
    let layer = Layer::xol("risk", 1e18, 0.0).unwrap();
    for amounts in [[0.1, 0.2], [1e16, 3.0], [1e16, 0.25]] {
        let events = EventSet::from_years(vec![amounts.to_vec()], 0).unwrap();
        let result = per_risk_inuring_events(&layer, None, &events).unwrap();
        assert_eq!(result.net.events(0), [0.0, 0.0]);
        assert_eq!(result.ceded_events.events(0), amounts);
    }
}

#[test]
fn nested_years_keep_the_0_7_0_recoveries() {
    let layer = Layer::xol("risk", 0.1, 0.0).unwrap();
    let years = vec![vec![vec![1.0], vec![2.0], vec![3.0]]];
    let run = per_risk_inuring(&layer, None, &years, None, 42).unwrap();
    // Captured on v0.7.0. Subtracting successive cumulative recoveries
    // places the third result two binary64 steps above the nominal cap.
    let expected = [0.1_f64, 0.1, 0.10000000000000003];
    assert_eq!(run.ceded_by_event[0], expected);
    assert_eq!(run.ceded[0], 0.30000000000000004);
}
