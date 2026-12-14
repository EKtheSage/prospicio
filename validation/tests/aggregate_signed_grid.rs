//! A joint severity must retain both marginal origins (#1368).
use prospicio_aggregate::{JointGrid, Layer, Tower, fft_bivariate};
use prospicio_prob::{Distribution, Grid, Poisson};

#[test]
fn a_joint_grid_remembers_both_origins_and_adds_them_in_a_sum() {
    let x = Grid::new(1.0, vec![0.25, 0.25, 0.5])
        .unwrap()
        .with_zero_index(2)
        .unwrap();
    for h in [1.0, 2.0] {
        let y = Grid::new(h, vec![0.5, 0.25, 0.25])
            .unwrap()
            .with_zero_index(1)
            .unwrap();
        let joint = JointGrid::independent(&x, &y);
        assert_eq!(joint.marginal(0).unwrap(), x);
        assert_eq!(joint.marginal(1).unwrap(), y);
        assert_eq!(joint.mean(0), x.mean());
        assert_eq!(joint.mean(1), y.mean());
        assert_eq!(joint.covariance(), 0.0);
        let total = joint.total().unwrap();
        assert_eq!(total.origin(), x.origin() + y.origin());
        assert_eq!(total.mean(), x.mean() + y.mean());
        if h == 2.0 {
            // A quarter of the mass is at x = -1. On the coarser grid
            // that half-step splits equally between -2 and 0. Convolving
            // (3/8, 5/8) with (1/2, 1/4, 1/4) gives these four masses.
            assert_eq!(total.probs(), &[0.1875, 0.40625, 0.25, 0.15625]);
            assert_eq!(total.variance(), x.variance() + y.variance() + 0.25);
            continue;
        }
        assert_eq!(total.variance(), x.variance() + y.variance());
        // Equal steps make every sum exactly representable.
        for (i, &p) in total.probs().iter().enumerate() {
            let mut want = 0.0;
            for (a, &pa) in x.probs().iter().enumerate() {
                for (b, &pb) in y.probs().iter().enumerate() {
                    if x.x(a) + y.x(b) == total.x(i) {
                        want += pa * pb;
                    }
                }
            }
            assert_eq!(p, want);
        }
    }
}

#[test]
fn nonnegative_models_never_read_a_negative_point_as_a_positive_loss() {
    let n = Poisson::new(1.0).unwrap();
    let x = Grid::new(1.0, vec![0.25, 0.5, 0.25])
        .unwrap()
        .with_zero_index(1)
        .unwrap();
    let joint = JointGrid::independent(&x, &x);
    assert!(fft_bivariate(&n, &joint, [8, 8]).is_err());
    let t = Tower::new(vec![Layer::xol("layer", 1.0, 0.0).unwrap()]).unwrap();
    assert!(t.on_grid(&n, &x, 16).is_err());
    // A padding point with zero mass is still an index displacement.
    let padded = Grid::new(1.0, vec![0.0, 0.0, 1.0])
        .unwrap()
        .with_zero_index(1)
        .unwrap();
    assert!(t.on_grid(&n, &padded, 16).is_err());
    assert!(prospicio_aggregate::pnl::occurrence_source(&n, &padded, &t, [8, 8]).is_err());
    assert!(prospicio_aggregate::ruin::finite_horizon(&padded, &n, 1.0, 2, 16).is_err());
}
