use prospicio_prob::Distribution;
use prospicio_reserving::{
    DevelopmentColumn, DiscountCurve, Discounting, Grain, Long, MackBootstrap, Month, PaymentBasis,
    PaymentTiming, Triangle, discounted_reserves,
};

#[test]
fn incurred_pattern_is_shared_only_on_the_same_ages() {
    let discounting = Discounting {
        curve: DiscountCurve::flat(0.0).unwrap(),
        timing: PaymentTiming::MidPeriod,
    };
    let basis = |segments: usize| PaymentBasis::Incurred {
        paid_pattern: vec![0.3, 0.6, 0.8, 1.0],
        latest_paid: [165.0, 175.0, 175.0, 120.0].repeat(segments),
    };
    for shift in [0, 12] {
        let mut labels = Vec::new();
        let mut origins = Vec::new();
        let mut ages = Vec::new();
        let mut losses = Vec::new();
        for (label, offset) in [("A", 0), ("B", shift)] {
            for (year, row) in [
                (2019, &[100.0, 150.0, 170.0, 175.0][..]),
                (2020, &[110.0, 160.0, 185.0]),
                (2021, &[120.0, 185.0]),
                (2022, &[130.0]),
            ] {
                for (j, &loss) in row.iter().enumerate() {
                    labels.push(label);
                    origins.push(Month::january(year));
                    ages.push(12 * (j as u32 + 1) + offset);
                    losses.push(loss);
                }
            }
        }
        let triangle = Triangle::from_long(&Long {
            keys: &[("line", &labels)],
            origin: &origins,
            development: DevelopmentColumn::Age(&ages),
            values: &[("incurred", &losses)],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let fit = MackBootstrap {
            n_sims: 12,
            seed: 11,
            ..Default::default()
        }
        .fit_segments(&triangle, "incurred")
        .unwrap();
        let joint = discounted_reserves(&fit, &discounting, &basis(2));
        if shift == 0 {
            let joint = joint.unwrap();
            // Each of eight origins holds a case reserve of 10.
            assert!((joint.best_estimate - fit.reserves.total().mean() - 80.0).abs() < 1e-9);
        } else {
            let err = joint.unwrap_err().to_string();
            assert!(
                err.contains("[12, 24, 36, 48]") && err.contains("[24, 36, 48, 60]"),
                "{err}"
            );
            assert!(err.contains("discount each segment separately"), "{err}");
            assert!(discounted_reserves(&fit, &discounting, &PaymentBasis::Paid).is_ok());
        }
        for line in ["A", "B"] {
            let single = fit.segment(&[("line", line)]).unwrap();
            let pv = discounted_reserves(&single, &discounting, &basis(1)).unwrap();
            assert!((pv.best_estimate - single.reserves.total().mean() - 40.0).abs() < 1e-9);
        }
    }
}
