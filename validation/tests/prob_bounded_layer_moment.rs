use prospicio_prob::{Beta, Severity};

#[test]
fn wide_layers_cover_the_support_of_a_uniform_loss() {
    let loss = Beta::new(1.0, 1.0, 1000.0).unwrap();
    for attachment in [0.0_f64, 250.0, 1000.0, 1500.0] {
        // Integrate (x - a)^3 / 1000 with respect to x from a to 1000.
        let want = (1000.0 - attachment).max(0.0).powi(4) / 4000.0;
        for limit in [1_000_000.0, f64::INFINITY] {
            let got = loss.layer_third_moment(limit, attachment);
            assert!(
                (got - want).abs() <= 1e-12 * want,
                "limit {limit}, attachment {attachment}: {got}"
            );
        }
    }
}
