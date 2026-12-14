//! The three annual views keep the same claims and the same ceded amounts.
use prospicio_aggregate::{JointGrid, Layer, Tower, simulate_events};
use prospicio_prob::{Binomial, Distribution, Empirical, Grid, Poisson};

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-9, "{x} vs {y}");
}

fn same(a: &Grid, b: &Grid) {
    close(a.step(), b.step());
    for j in 0..a.len().max(b.len()) {
        close(
            a.probs().get(j).copied().unwrap_or(0.0),
            b.probs().get(j).copied().unwrap_or(0.0),
        );
    }
}

fn severity() -> Grid {
    Grid::new(1.0, vec![0.0, 0.5, 0.3, 0.0, 0.2]).unwrap()
}

#[test]
fn all_six_marginals_match_the_single_axis_calculation() {
    let n = Poisson::new(2.0).unwrap();
    let sev = severity();
    let layer = Layer::xol("occ", 2.0, 2.0).unwrap();
    for t in [
        Tower::new(vec![layer.clone()]).unwrap(),
        Tower::new(vec![layer.clone().share(0.375).unwrap()]).unwrap(),
        Tower::inuring(vec![
            vec![layer.clone()],
            vec![Layer::xol("next", 1.0, 1.0).unwrap()],
        ])
        .unwrap(),
        Tower::new(vec![
            layer
                .clone()
                .aggregate_deductible(1.0)
                .unwrap()
                .aggregate_limit(2.0)
                .unwrap()
                .share(0.5)
                .unwrap(),
        ])
        .unwrap(),
    ] {
        let a = t.on_grid(&n, &sev, 96).unwrap();
        let b = t.joint_on_grid(&n, &sev, 96).unwrap();
        assert!(b.report.aliasing_mass.iter().all(|&p| p < 1e-12));
        same(&a.gross, &b.gross_ceded.marginal(0).unwrap());
        same(&a.gross, &b.gross_net.marginal(0).unwrap());
        let c = a.total_ceded.unwrap();
        same(&c, &b.gross_ceded.marginal(1).unwrap());
        same(&c, &b.ceded_net.marginal(0).unwrap());
        let net = b.gross_net.marginal(1).unwrap();
        same(&net, &b.ceded_net.marginal(1).unwrap());
        if let Some(net_1d) = a.net {
            same(&net, &net_1d);
        }
        close(a.gross.mean(), net.mean() + c.mean());
    }
}

#[test]
fn an_annual_deductible_is_taken_once_and_the_share_is_applied_last() {
    // In the two-claim year (probability 1/4), each four cedes two. The year loses one
    // to the deductible and places half. Net six and a half splits.
    let n = Binomial::new(2, 0.5).unwrap();
    let x = Grid::new(1.0, vec![0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let t = Tower::new(vec![
        Layer::xol("occ", 2.0, 2.0)
            .unwrap()
            .share(0.5)
            .unwrap()
            .aggregate_deductible(1.0)
            .unwrap(),
    ])
    .unwrap();
    let j = t.joint_on_grid(&n, &x, 16).unwrap();
    close(j.gross_ceded.prob(8, 3), 0.25);
    // The one-claim year cedes 0.5 and the two-claim year 1.5.
    close(j.ceded_net.mean(0), 0.625);
    close(j.gross_net.prob(8, 6), 0.125);
    close(j.ceded_net.prob(3, 7), 0.125);
    close(j.gross_net.conditional_mean_above(0, 7.0).unwrap(), 6.5);
}

#[test]
fn form_the_net_before_clipping_each_axis() {
    // With probability 1/4, gross 8 and ceded 6 are both clipped to 4.
    let n = Binomial::new(2, 0.5).unwrap();
    let x = Grid::new(1.0, vec![0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let t = Tower::new(vec![Layer::xol("occ", 3.0, 1.0).unwrap()]).unwrap();
    let j = t.joint_on_grid(&n, &x, 5).unwrap();
    close(j.gross_ceded.prob(4, 4), 0.25);
    close(j.gross_net.prob(4, 2), 0.25);
    close(j.ceded_net.prob(4, 2), 0.25);
    close(j.report.tail_mass[0], 0.25);
    close(j.report.tail_mass[1], 0.25);
}

#[test]
fn project_net_directly_after_a_fractional_deductible_and_share() {
    let n = Binomial::new(1, 0.5).unwrap();
    let x = Grid::new(1.0, vec![0., 0., 1.]).unwrap();
    let t = Tower::new(vec![
        Layer::stop_loss("annual", 12., 0.5)
            .unwrap()
            .share(0.6)
            .unwrap(),
    ])
    .unwrap();
    let g = t.on_grid(&n, &x, 16).unwrap();
    let j = t.joint_on_grid(&n, &x, 16).unwrap();
    // With one claim the retained amount is 2 - 0.6(2 - 0.5) = 1.1.
    close(j.gross_net.prob(2, 1), 0.45);
    close(j.gross_net.prob(2, 2), 0.05);
    let net = g.net.unwrap();
    same(&net, &j.gross_net.marginal(1).unwrap());
    same(&net, &j.ceded_net.marginal(1).unwrap());
    same(&g.total_ceded.unwrap(), &j.ceded_net.marginal(0).unwrap());
}

#[test]
fn apply_annual_terms_before_capping_at_the_output_window() {
    let n = Binomial::new(2, 0.5).unwrap();
    let x = Grid::new(1.0, vec![0., 0., 0., 0., 1.]).unwrap();
    let t = Tower::new(vec![Layer::stop_loss("annual", 3., 4.).unwrap()]).unwrap();
    let j = t.joint_on_grid(&n, &x, 5).unwrap();
    // Two claims give gross 8, ceded 3 and net 5. Only then do both
    // gross and net move to 4. One claim does not pierce the deductible.
    close(j.gross_ceded.prob(4, 3), 0.25);
    close(j.ceded_net.prob(3, 4), 0.25);
    close(j.gross_ceded.mean(1), 0.75);
    close(j.report.tail_mass[1], 0.25);
}

#[test]
fn reject_a_negative_net_instead_of_clamping_it_to_zero() {
    let n = Binomial::new(1, 0.5).unwrap();
    let t = Tower::new(vec![
        Layer::quota_share("A", 0.8).unwrap(),
        Layer::quota_share("B", 0.6).unwrap(),
    ])
    .unwrap();
    let err = t.joint_on_grid(&n, &severity(), 16).unwrap_err();
    assert!(err.to_string().contains("no greater than gross"));
}

#[test]
fn conditional_means_use_strict_amount_thresholds_on_either_axis() {
    let j = JointGrid::new([2.0, 3.0], [2, 3], vec![0.25, 0.25, 0.0, 0.0, 0.125, 0.375]).unwrap();
    close(j.conditional_mean_above(0, 0.0).unwrap(), 5.25);
    close(j.conditional_mean_above(1, 3.0).unwrap(), 2.0);
    assert!(j.conditional_mean_above(0, 2.0).is_err());
    assert!(j.conditional_mean_above(2, 0.0).is_err());
    assert!(j.conditional_mean_above(1, f64::NAN).is_err());
}

#[test]
fn correlation_and_conditional_net_agree_with_a_simulated_book() {
    let (n, x) = (Poisson::new(2.0).unwrap(), severity());
    let t = Tower::new(vec![
        Layer::xol("occ", 2.0, 2.0)
            .unwrap()
            .aggregate_deductible(1.0)
            .unwrap(),
    ])
    .unwrap();
    let j = t.joint_on_grid(&n, &x, 96).unwrap();
    let years = 100_000;
    let sim = t
        .apply(&simulate_events(&n, &x, years, 682).unwrap())
        .unwrap();
    let col = |a: &str, b: &str| sim.marginal(&vec![a.into(), b.into()]).unwrap();
    let g = col("gross", "ground_up");
    let c = col("ceded", "occ");
    let r = col("net", "retained");
    let mut count = 0;
    let (mut above, mut cross) = (0.0, 0.0);
    for ((&gross, &ceded), &net) in g.draws().iter().zip(c.draws()).zip(r.draws()) {
        cross += ceded * net;
        if gross > 4.0 {
            count += 1;
            above += net;
        }
    }
    let rho = (cross / years as f64 - c.mean() * r.mean()) / (c.std_dev() * r.std_dev());
    assert!((rho - j.ceded_net.correlation()).abs() < 0.015);
    assert!(
        (above / count as f64 - j.gross_net.conditional_mean_above(0, 4.0).unwrap()).abs() < 0.06
    );
}

#[test]
fn invalid_windows_and_annual_terms_on_multiple_layers_are_refused() {
    let (n, x) = (Poisson::new(2.0).unwrap(), severity());
    let l = Layer::xol("occ", 1.0, 1.0)
        .unwrap()
        .aggregate_limit(3.0)
        .unwrap();
    let t = Tower::new(vec![l.clone()]).unwrap();
    for points in [0, 2049, usize::MAX] {
        assert!(t.joint_on_grid(&n, &x, points).is_err());
    }
    let t = Tower::new(vec![l, Layer::xol("higher", 2.0, 2.0).unwrap()]).unwrap();
    assert!(t.joint_on_grid(&n, &x, 32).is_err());
}

#[test]
fn empty_conditions_and_constant_axes_are_not_created_by_fft_roundoff() {
    let x = Grid::new(1., vec![0.0, 0.5, 0.5]).unwrap();
    let n = Binomial::new(2, 0.5).unwrap();
    let tower = |limit, attachment| {
        Tower::new(vec![Layer::xol("occ", limit, attachment).unwrap()]).unwrap()
    };
    for points in [8, 64, 128] {
        let j = tower(1., 1.).joint_on_grid(&n, &x, points).unwrap();
        // At most two claims of two. Gross above three forces two
        // recoveries of one, while gross above four is impossible.
        close(j.gross_net.conditional_mean_above(0, 3.).unwrap(), 2.);
        assert!(j.gross_net.conditional_mean_above(0, 4.).is_err());
        assert!(j.gross_net.conditional_mean_above(1, 2.).is_err());
        let full = tower(10., 0.).joint_on_grid(&n, &x, points).unwrap();
        assert!(full.gross_net.correlation().is_nan());
        let none = tower(1., 15.).joint_on_grid(&n, &x, points).unwrap();
        assert!(none.ceded_net.correlation().is_nan());
    }
    // A small but resolved conditioning event is still valid.
    let j = JointGrid::new([1., 2.], [2, 2], vec![1. - 1e-12, 0., 0., 1e-12]).unwrap();
    close(j.conditional_mean_above(0, 0.).unwrap(), 2.);
    let dust = JointGrid::new([1., 2.], [2, 2], vec![1., 0., 0., 1e-17]).unwrap();
    assert!(dust.conditional_mean_above(0, 0.).is_err());
}
