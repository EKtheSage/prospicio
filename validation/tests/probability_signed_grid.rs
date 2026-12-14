//! A lattice aligned to zero, with amounts below and above it.

use prospicio_prob::{Affine, Dist, Distribution, Grid, Normal, Severity, SeverityDist};

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-12, "{x} versus {y}");
}

#[test]
fn moments_tails_and_limits_use_amounts_instead_of_indices() {
    let x = Grid::new(1.0, vec![0.25, 0.0, 0.25, 0.5])
        .unwrap()
        .with_zero_index(2)
        .unwrap();
    assert_eq!(x.origin(), -2.0);
    assert_eq!(x.lower_bound(), -2.0);
    assert_eq!(x.x(2), 0.0);
    assert!(x.require_non_negative("loss").is_err());
    close(x.mean(), 0.0);
    close(x.variance(), 1.5);
    close(x.third_moment().unwrap(), -1.5);
    close(x.fourth_moment().unwrap(), 4.5);
    close(x.cdf(-2.0), 0.25);
    close(x.survival(-2.0), 0.75);
    close(x.cdf(-2.0_f64.next_up()), 0.0);
    close(x.cdf(-0.5), 0.25);
    close(x.quantile(0.25).unwrap(), -2.0);
    close(x.quantile(0.5).unwrap(), 0.0);
    close(x.quantile(1.0).unwrap(), 1.0);
    close(x.lev(-1.0), -1.25);
    close(x.stop_loss(-1.0), 1.25);
    close(x.lev(0.0), -0.5);
    close(x.stop_loss(0.0), 0.5);
    close(x.tvar(0.5).unwrap(), 1.0);
    assert_eq!(x.remove_fuzz(f64::EPSILON), x);
    let (reversed, exact) = x.map(|v| -v).unwrap();
    assert!(exact);
    assert_eq!(reversed.origin(), -1.0);
    assert_eq!(reversed.probs(), &[0.5, 0.25, 0.0, 0.25]);
    let (split, exact) = x.map(|v| v - 0.5).unwrap();
    assert!(!exact);
    close(split.mean(), -0.5);
    assert_eq!(x.map(|_| -1e-15).unwrap().0.probs(), &[1.0]);
}

#[test]
fn clip_both_tails_and_preserve_mass_already_on_a_point() {
    let x = Grid::new(1.0, vec![0.125, 0.25, 0.25, 0.125, 0.25])
        .unwrap()
        .with_zero_index(2)
        .unwrap();
    for (grid, report) in [
        Grid::local_moment_on(&x, 1.0, 3, 1).unwrap(),
        Grid::rounding_on(&x, 1.0, 3, 1).unwrap(),
        Grid::lower_on(&x, 1.0, 3, 1).unwrap(),
    ] {
        assert_eq!(grid.probs(), &[0.375, 0.25, 0.375]);
        close(report.lower_tail_mass, 0.125);
        close(report.tail_mass, 0.25);
        close(report.grid_mean, 0.0);
        close(report.source_mean, 0.125);
    }
    let (grid, report) = Grid::rounding_on(&Normal::new(0.0, 1.0).unwrap(), 0.5, 9, 4).unwrap();
    close(report.lower_tail_mass, report.tail_mass);
    close(grid.mean(), 0.0);
    assert!(Grid::rounding(&x, 1.0, 3).is_err());
    assert!(Grid::rounding_on(&x, 1.0, 3, 3).is_err());
    assert!(
        Grid::new(1.0, vec![1.0])
            .unwrap()
            .with_zero_index(1)
            .is_err()
    );
}

#[test]
fn shifted_losses_keep_their_negative_mean_and_zero_atom() {
    // A policy layer clamps its attachment to zero. It cannot be used
    // as the integral of survival on the negative half of this window.
    let base = Grid::new(1.0, vec![0.5, 0.25, 0.25]).unwrap();
    let shifted =
        Affine::new(SeverityDist::try_from(Dist::from(base)).unwrap(), 1.0, -1.0).unwrap();
    let (g, _) = Grid::local_moment_on(&shifted, 1.0, 3, 1).unwrap();
    assert_eq!(g.probs(), &[0.5, 0.25, 0.25]);
    close(g.mean(), shifted.mean());
    assert!(Grid::local_moment(&shifted, 1.0, 3).is_err());
}

#[test]
fn decimal_boundaries_and_document_round_trip() {
    let a = Grid::new(0.1, vec![0.25, 0.125, 0.125, 0.25, 0.25]).unwrap();
    let old = Dist::from(a.clone()).to_json().unwrap();
    assert!(!old.contains("zero_index"));
    let signed = a.with_zero_index(3).unwrap();
    for i in 0..signed.len() {
        let value = signed.x(i);
        close(
            signed.cdf(value) - signed.cdf(value.next_down()),
            signed.probs()[i],
        );
    }
    let text = Dist::from(signed.clone()).to_json().unwrap();
    assert!(text.contains("signed_grid"));
    let back = Dist::from_json(&text).unwrap();
    close(back.lower_bound(), signed.origin());
    close(back.mean(), signed.mean());
    assert_eq!(back.to_json().unwrap(), text);
    for replacement in ["0", "1.5", "5", "null"] {
        assert!(
            Dist::from_json(
                &text.replace("\"zero_index\":3", &format!("\"zero_index\":{replacement}"))
            )
            .is_err()
        );
    }
}
