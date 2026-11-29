use prospicio_pricing::returns::{IrrOptions, irr};

#[test]
fn scale_preserves_brackets_roots_and_range_flags() {
    let options = IrrOptions {
        bisections: 65,
        newton_steps: 0,
        ..IrrOptions::default()
    };
    for scale in [1.0, 1e-200] {
        let one_year = |end: f64, options: &IrrOptions| {
            irr(&[-scale, end * scale], &[0.0, 1.0], options).unwrap()
        };
        let r = one_year(1.1, &options);
        assert!(r.found && (r.rate - 0.1).abs() < 1e-12);
        let multiple = irr(
            &[-scale, 2.3 * scale, -1.32 * scale],
            &[0.0, 1.0, 2.0],
            &options,
        )
        .unwrap();
        assert_eq!(multiple.sign_changes, 2);
        assert!((multiple.rate - 0.1).abs() < 1e-12);
        let outside = one_year(4.125, &options);
        assert!(!outside.found && outside.root_above);
        let extended = one_year(
            4.125,
            &IrrOptions {
                extend: true,
                ..options
            },
        );
        assert!(extended.found && (extended.rate - 3.125).abs() < 1e-12);
    }
}
