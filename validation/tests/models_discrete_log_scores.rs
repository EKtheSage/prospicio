use prospicio_models::{Family, metrics::log_score};

#[test]
fn finite_log_scores_for_probabilities_below_binary64_range() {
    let score = |family, y, mu, w| log_score(family, &[y], &[mu], 1.0, Some(&[w])).unwrap();
    assert_eq!(score(Family::Poisson, 0.0, 1000.0, 1.0), 1000.0);
    assert!((score(Family::Poisson, 1.0, 2.0, 1.0) - (2.0 - 2.0_f64.ln())).abs() < 1e-13);
    assert!((score(Family::Binomial, 1.0, 0.5, 2000.0) - 2000.0 * 2.0_f64.ln()).abs() < 1e-10);
    let geometric = Family::NegativeBinomial { theta: 1.0 };
    assert!((score(geometric, 2000.0, 1.0, 1.0) - 2001.0 * 2.0_f64.ln()).abs() < 1e-10);
    assert_eq!(score(Family::Poisson, 0.0, 0.0, 1.0), 0.0);
    for (family, y, mu) in [
        (Family::Poisson, 1.0, 0.0),
        (Family::Poisson, 0.5, 4.0),
        (Family::Binomial, 2.0, 0.5),
        (Family::Binomial, 1.0, 0.0),
        (geometric, 0.5, 1.0),
    ] {
        assert_eq!(score(family, y, mu, 1.0), f64::INFINITY);
    }
}
