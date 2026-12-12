//! Tower stream identities must survive deal conversion and persistence (#1395).
use prospicio_aggregate::{EventSet, Layer, Tower};
use prospicio_pricing::book::{DealBook, DealRun};
use prospicio_pricing::cashflow::MonthlyPatterns;
use prospicio_prob::{PredictiveDistribution, portfolio::Pairing};
use serde_json::{Value, json};

fn events(key: u64) -> EventSet {
    EventSet::from_years(vec![vec![6.], vec![8.]], key)
        .unwrap()
        .drawn_by_this_build()
}

fn cover() -> (Tower, PredictiveDistribution) {
    let tower = Tower::new(vec![
        Layer::xol("cat", 10., 3.)
            .unwrap()
            .deposit_premium(1.)
            .unwrap(),
    ])
    .unwrap();
    let merged = events(17).merge(&events(u64::MAX)).unwrap();
    let result = tower.apply(&merged).unwrap();
    (tower, result)
}

fn keys(pd: &PredictiveDistribution) -> Vec<Option<u64>> {
    pd.provenance()
        .source_records()
        .iter()
        .map(|p| p.seed)
        .collect()
}

#[test]
fn written_deals_keep_the_tower_streams_in_amounts_and_calendar() {
    let (tower, result) = cover();
    let run = DealRun::from_tower_with("cover", &tower, &result, "cat", false)
        .unwrap()
        .patterns(MonthlyPatterns::new(vec![1.], vec![1.], vec![1.]).unwrap())
        .unwrap()
        .inception(3);
    let original = DealBook::new(vec![run.clone()]).unwrap();
    let book = DealBook::from_json(&original.to_json()).unwrap();
    assert_eq!(book, original);
    assert_eq!(DealRun::from_json(&run.to_json()).unwrap(), run);
    for pd in [book.amounts().unwrap(), book.calendar(2026).unwrap()] {
        assert_eq!(keys(&pd), [Some(17), Some(u64::MAX)]);
        let other = events(u64::MAX).totals().unwrap();
        let e = PredictiveDistribution::join(
            &[("book", &pd), ("reused", &other)],
            "portion",
            Pairing::Independent,
        )
        .unwrap_err();
        assert!(
            e.to_string().contains("reuses seed 18446744073709551615"),
            "{e}"
        );
    }
}

#[test]
fn old_runs_stay_manual_and_the_optional_document_is_validated() {
    let manual = DealRun::new("manual", vec![5., 4.], vec![2., 3.]).unwrap();
    let text = manual.to_json();
    assert_eq!(DealRun::from_json(&text).unwrap().to_json(), text);
    let mut doc: Value = serde_json::from_str(&text).unwrap();
    assert!(doc["deal"].get("tower_provenance").is_none());
    assert!(keys(&DealBook::new(vec![manual]).unwrap().amounts().unwrap()).is_empty());
    for bad in [
        Value::Null,
        json!("not a record"),
        json!({"format": "other"}),
    ] {
        doc["deal"]["tower_provenance"] = bad;
        assert!(DealRun::from_json(&doc.to_string()).is_err());
    }
}

#[test]
fn a_mixed_book_keeps_duplicates_and_marks_a_manual_deal_unknown() {
    let (tower, result) = cover();
    let investor = DealRun::from_outwards("buyer", &tower, &result, 100.).unwrap();
    let columns = tower.investor_columns(&result, 100.).unwrap();
    let plain = DealRun::from_columns("manual", columns).unwrap();
    assert_eq!(investor.premium(), plain.premium());
    assert_eq!(investor.loss(), plain.loss());
    let seller = DealRun::from_tower("seller", &tower, &result, "cat").unwrap();
    let book = DealBook::new(vec![investor, plain, seller]).unwrap();
    let text = book.to_json();
    let doc: Value = serde_json::from_str(&text).unwrap();
    let record = &doc["deals"][0]["tower_provenance"];
    assert_eq!(record["format"], "risk_rs.provenance");
    assert_eq!(record["sources"][1]["seed"], u64::MAX.to_string());
    assert!(doc["deals"][1].get("tower_provenance").is_none());
    let from_file = DealBook::from_json(&text).unwrap();
    let a = from_file.amounts().unwrap();
    assert_eq!(a.draw_matrix(), book.amounts().unwrap().draw_matrix());
    assert_eq!(
        keys(&a),
        [Some(17), Some(u64::MAX), None, Some(17), Some(u64::MAX)]
    );
    assert!(!a.provenance().replays_same_draws(a.provenance()));
    let selected = from_file
        .select(&["seller"])
        .unwrap()
        .shifted("seller", 9)
        .unwrap();
    let known = selected.amounts().unwrap();
    assert_eq!(keys(&known), [Some(17), Some(u64::MAX)]);
    assert!(known.provenance().replays_same_draws(result.provenance()));
    let mut broken = doc;
    broken["deals"][2]["tower_provenance"]["format_version"] = json!(0);
    assert!(DealBook::from_json(&broken.to_string()).is_err());
}
