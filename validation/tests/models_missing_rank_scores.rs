use prospicio_models::metrics::{gini, normalized_gini, roc};

#[test]
fn missing_scores_are_rejected_by_every_rank_metric() {
    let y = [0.0, 1.0];
    let missing = [0.5, f64::NAN];
    assert!(gini(&y, &missing, None).is_err());
    assert!(normalized_gini(&y, &missing, None).is_err());
    assert!(normalized_gini(&missing, &y, None).is_err());
    assert!(roc(&y, &missing, None).is_err());
}

#[test]
fn tied_scores_assign_half_credit() {
    let y = [0.0, 1.0];
    let scores = [-0.0, 0.0];
    assert_eq!(gini(&y, &scores, None).unwrap(), 0.0);
    assert_eq!(normalized_gini(&y, &scores, None).unwrap(), 0.0);
    let curve = roc(&y, &scores, None).unwrap();
    assert_eq!(curve.auc, 0.5);
    assert_eq!(curve.thresholds.len(), 2);
}
