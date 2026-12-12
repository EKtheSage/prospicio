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
        let nested = vec![vec![vec![amounts[0]], vec![amounts[1]]]];
        let plain = per_risk_inuring(&layer, None, &nested, None, 0).unwrap();
        assert_eq!(plain.net.events(0), [0.0, 0.0]);
        assert_eq!(plain.ceded_by_event[0], amounts);
    }
}
