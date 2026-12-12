//! Reinsurer defaults use a separate random stream shared across panel views (#1395).
use prospicio_aggregate::{EventSet, Layer, Panel, Payout, Reinsurer, Tower};
use prospicio_prob::{Empirical, KeyValue, PredictiveDistribution, portfolio::Pairing};

fn years(key: u64) -> EventSet {
    let rows = (0..256)
        .map(|i| vec![20. + ((i + key) % 30) as f64])
        .collect();
    EventSet::from_years(rows, key)
        .unwrap()
        .drawn_by_this_build()
}

fn setup() -> (Tower, Panel) {
    let tower = Tower::new(vec![Layer::xol("cat", 10., 5.).unwrap()]).unwrap();
    let panel = Panel::new(vec![Reinsurer::new("r", 0.5, 0.1).unwrap()])
        .unwrap()
        .line("r", "cat", 1.)
        .unwrap();
    (tower, panel)
}

fn independent(
    a: &PredictiveDistribution,
    b: &PredictiveDistribution,
) -> prospicio_core::Result<PredictiveDistribution> {
    PredictiveDistribution::join(&[("a", a), ("b", b)], "portfolio", Pairing::Independent)
}

#[test]
fn equal_default_draws_are_detected_after_saving_even_when_no_event_stream_matches() {
    let (tower, panel) = setup();
    let losses = |key| {
        tower
            .apply(&years(key).merge(&years(key + 1)).unwrap())
            .unwrap()
    };
    let (a, b) = (losses(17), losses(55));
    independent(&a, &b).unwrap();
    let one = panel.by_reinsurer(&a, 99).unwrap();
    let two = panel.by_reinsurer(&b, 99).unwrap();
    let key = vec![KeyValue::from("default"), KeyValue::from("r")];
    let defaults = one.marginal(&key).unwrap();
    assert!(defaults.draws().contains(&0.) && defaults.draws().contains(&1.));
    assert_eq!(defaults.draws(), two.marginal(&key).unwrap().draws());
    let saved = PredictiveDistribution::from_json(&one.to_json()).unwrap();
    let err = independent(&saved, &two).unwrap_err();
    assert!(err.to_string().contains("reuses seed 99"), "{err}");
    let p = saved.provenance();
    assert!(p.replays_same_draws(one.provenance()));
    assert!(p.shares_streams(a.provenance()));
    let records = p.source_records();
    assert_eq!(
        records.iter().map(|r| r.seed).collect::<Vec<_>>(),
        [Some(17), Some(18), Some(99)]
    );
    assert_eq!(
        records[2].stream_scheme.as_deref(),
        Some("chacha20/reinsurer-default/v1")
    );
    let distinct = panel.by_reinsurer(&b, 100).unwrap();
    independent(&saved, &distinct).unwrap();
    assert!(!p.replays_same_draws(panel.by_reinsurer(&a, 100).unwrap().provenance()));
}

#[test]
fn single_term_and_payout_views_share_a_default_stream_but_losses_use_another_block() {
    let (tower, panel) = setup();
    let annual = tower.apply(&years(17)).unwrap();
    let first = panel.apply(&annual, 99).unwrap();
    assert_eq!(first.provenance().seed, Some(17));
    let b = tower.apply(&years(55)).unwrap();
    let payout = Payout::new(vec![0.3, 0.7]).unwrap();
    let term = tower.apply_term(&[years(101), years(102)]).unwrap();
    for other in [
        panel.apply(&b, 99).unwrap(),
        panel.by_reinsurer(&b, 99).unwrap(),
        panel.apply_term(&term, 2, 99).unwrap(),
        panel.by_reinsurer_term(&term, 2, 99).unwrap(),
        panel.apply_payout(&b, &payout, 99).unwrap(),
        panel.by_reinsurer_payout(&b, &payout, 99).unwrap(),
    ] {
        assert!(first.provenance().shares_streams(other.provenance()));
        let err = independent(&first, &other).unwrap_err();
        assert!(err.to_string().contains("reuses seed 99"), "{err}");
    }
    // With a loss key of 99 and a default key of 17, the numbers match
    // but neither stream block overlaps.
    let disjoint = panel.apply(&tower.apply(&years(99)).unwrap(), 17).unwrap();
    independent(&first, &disjoint).unwrap();
    let same_losses = panel.apply(&annual, 100).unwrap();
    assert!(first.provenance().shares_streams(same_losses.provenance()));
    assert!(
        !first
            .provenance()
            .replays_same_draws(same_losses.provenance())
    );
}

#[test]
fn drawing_defaults_does_not_make_manual_losses_replayable() {
    let (tower, panel) = setup();
    let manual = tower.apply_annual(&[10., 80., 20.]).unwrap();
    let result = panel.apply(&manual, u64::MAX).unwrap();
    let saved = PredictiveDistribution::from_json(&result.to_json()).unwrap();
    let p = saved.provenance();
    let sources = p.source_records();
    assert_eq!(sources.len(), 2);
    assert_eq!(sources[0].seed, None);
    assert_eq!(sources[1].seed, Some(u64::MAX));
    assert!(!p.replays_same_draws(result.provenance()));
    assert!(p.shares_streams(result.provenance()));
}
