//! Liu and Verrall Table 4. Is final factor uncertainty enough to
//! explain the ordinary chain ladder columns? Decision 39, #1275.
use crate::reserving_munich_chain_controls::{LastFactor, check_public_fit, controls};
use prospicio_reserving::{Development, Mack, SigmaInterpolation};
use prospicio_validation::triangle_columns;

#[test]
fn one_shared_final_draw_restores_macks_oldest_open_origin_error() {
    for (column, printed, raw_total) in [
        (
            "paid",
            [15., 53., 68., 72., 289., 897., 991.],
            (998.07, 998.45),
        ),
        (
            "incurred",
            [9., 82., 105., 117., 216., 869., 980.],
            (997.72, 997.89),
        ),
    ] {
        let tri = triangle_columns("mcl", &[column]);
        let mack = Mack {
            development: Development {
                sigma_interpolation: SigmaInterpolation::Mack,
                ..Default::default()
            },
            ..Default::default()
        }
        .fit(&tri, column)
        .unwrap();
        // Hold the fitted scale fixed in all three arms, including
        // the public comparison. Refilling it per draw is a different test.
        let sigma = *mack.chain_ladder.development.sigma.last().unwrap();
        let (fixed, _) = controls(&tri, sigma, LastFactor::Fixed);
        let (raw, _) = controls(&tri, sigma, LastFactor::Donor);
        let (standard, _) = controls(&tri, sigma, LastFactor::Standardised);
        check_public_fit(&tri, column, sigma, &fixed);

        // Origin 2 has only this link to go. There is no uncertainty
        // about its starting value. Its process SD and parameter SD
        // can be checked separately against the analytic Mack fit.
        let first = 1;
        assert!((fixed[first].low.sqrt() - mack.process_risk[first]).abs() < 1e-10);
        assert!((standard[first].low.sqrt() - mack.standard_error[first]).abs() < 1e-10);
        assert_eq!(standard[first].low, standard[first].high);
        assert_ne!(fixed[first].low.sqrt().round(), printed[0]);
        assert_eq!(raw[first].low.sqrt().round(), printed[0]);
        assert_eq!(standard[first].low.sqrt().round(), printed[0]);

        let total = tri.origins().len();
        let mut separate = 0.;
        for (i, &target) in (1..=total).zip(&printed) {
            let (a, b, c) = (fixed[i], raw[i], standard[i]);
            assert_eq!(a.mean, c.mean);
            assert!(b.low > a.high && c.low > a.high);
            let row = if i < total {
                separate += c.low - a.low;
                format!("origin {}", i + 1)
            } else {
                "total".to_string()
            };
            println!(
                "{column} {row}, published {target}, fixed {:.2}-{:.2}, donor {:.2}-{:.2}, standardised {:.2}-{:.2}",
                a.low.sqrt(),
                a.high.sqrt(),
                b.low.sqrt(),
                b.high.sqrt(),
                c.low.sqrt(),
                c.high.sqrt()
            );
        }
        // A shared draw adds covariance across origins. Neither draw
        // convention recovers the printed total as a population SD.
        assert!(standard[total].low - fixed[total].low > separate);
        assert!((raw[total].low.sqrt() - raw_total.0).abs() < 0.005);
        assert!((raw[total].high.sqrt() - raw_total.1).abs() < 0.005);
        assert!(raw[total].low.sqrt() > printed[6] && standard[total].low.sqrt() > printed[6]);
    }
}
