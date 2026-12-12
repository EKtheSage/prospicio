//! Infinite endpoints are exact values, never tolerance bounds.
use super::Case;

#[test]
fn only_an_infinity_of_the_same_sign_matches() {
    for want in [f64::INFINITY, f64::NEG_INFINITY, 3.0, f64::NAN] {
        let case = Case {
            fields: [
                ("expected".into(), want.to_string()),
                ("abs_tol".into(), "1e-9".into()),
                ("rel_tol".into(), "1e-9".into()),
            ]
            .into(),
        };
        for got in [f64::INFINITY, f64::NEG_INFINITY, 3.0, f64::NAN] {
            assert_eq!(case.passes(got), got == want, "{got} against {want}");
        }
    }
}
