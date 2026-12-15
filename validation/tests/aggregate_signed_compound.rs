//! Compound signed probability mass in amount coordinates (#1368).
use prospicio_aggregate::{
    AuditSettings, ExactCompound, Sizing, ValidationFlag, audit_signed_grid, fft, fft_on,
    fft_signed_auto, panjer, recommend_signed_grid, validate_signed_grid,
};
use prospicio_prob::{
    Affine, Binomial, Counting, Dist, Distribution, Gamma, Grid, Poisson, SeverityDist,
};

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-10, "{x} vs {y}");
}
fn signed() -> Grid {
    Grid::new(1.0, vec![0.5, 0.0, 0.0, 0.5])
        .unwrap()
        .with_zero_index(2)
        .unwrap()
}

#[test]
fn each_count_moves_the_origin_by_its_own_number_of_jumps() {
    // N ~ Binomial(2,1/2). Losses -2 and 1 are equally likely.
    // The two-claim convolution puts 1/16, 2/16, 1/16 at -4,-1,2.
    let n = Binomial::new(2, 0.5).unwrap();
    let (g, r) = fft_on(&n, &signed(), 7, 4, None).unwrap();
    let oracle = ExactCompound::with_origin(&[1, 2, 1], &[1, 0, 0, 1], -2).unwrap();
    assert_eq!(g.origin(), oracle.origin() as f64);
    for ((&p, q), w) in g
        .probs()
        .iter()
        .zip(oracle.probabilities())
        .zip([1, 0, 4, 2, 4, 4, 1])
    {
        close(p, w as f64 / 16.0);
        close(p, q);
    }
    close(g.mean(), -0.5);
    close(g.variance(), 2.375);
    assert!(r.validation.passes(), "{:?}", r.validation);
    assert!(r.aliasing_error < 1e-13);
    let (automatic, _) = fft(&n, &signed(), 7).unwrap();
    assert_eq!(g.probs(), automatic.probs());
}

#[test]
fn narrow_windows_keep_aggregate_tails_on_their_own_side() {
    // Four opportunities for jumps from -1 to 2 can reach +8. An FFT
    // of length 16 would put that atom at -8. Compare with integer
    // convolution for narrow, asymmetric, one-point and full windows.
    for m in 1..=9u64 {
        let n = Binomial::new(m, 0.5).unwrap();
        let mut count = vec![1u64];
        for k in 0..m {
            count.push(count[k as usize] * (m - k) / (k + 1));
        }
        for (z, w) in [
            (1, &[1, 0, 1][..]),
            (1, &[1, 1, 1, 1]),
            (3, &[2, 1, 0, 0, 1]),
            (1, &[1, 0]),
            (2, &[1, 1, 1]),
            (2, &[0, 0, 1]),
            (2, &[0, 0, 0, 0, 1]),
        ] {
            let sum = w.iter().sum::<u64>() as f64;
            let x = Grid::new(1., w.iter().map(|&v| v as f64 / sum).collect())
                .unwrap()
                .with_zero_index(z)
                .unwrap();
            let oracle = ExactCompound::with_origin(&count, w, -(z as i64)).unwrap();
            for (points, zero) in [(129, 64), (5, 2), (3, 1), (1, 0), (3, 0), (4, 3)] {
                let (g, report) = fft_on(&n, &x, points, zero, None).unwrap();
                let mut expected = vec![0.; points];
                let (mut lower, mut upper) = (0., 0.);
                for (i, p) in oracle.probabilities().into_iter().enumerate() {
                    let at = oracle.origin() + i as i64 + zero as i64;
                    if at < 0 {
                        lower += p;
                    }
                    if at >= points as i64 {
                        upper += p;
                    }
                    expected[at.clamp(0, points as i64 - 1) as usize] += p;
                }
                for (&actual, target) in g.probs().iter().zip(expected) {
                    close(actual, target);
                }
                close(report.lower_tail_mass, lower);
                close(report.tail_mass, upper);
                if points == 129 {
                    assert!(report.validation.passes(), "{:?}", report.validation);
                }
            }
        }
    }
}

#[test]
fn both_tails_clip_without_cancelling_the_deficit() {
    let x = Grid::new(1.0, vec![0.5, 0.0, 0.5])
        .unwrap()
        .with_zero_index(1)
        .unwrap();
    let n = Binomial::new(2, 0.5).unwrap();
    let (g, r) = fft_on(&n, &x, 3, 1, None).unwrap();
    close(g.mean(), 0.0);
    close(r.lower_tail_mass, 1.0 / 16.0);
    close(r.tail_mass, 1.0 / 16.0);
    close(r.validation.tail_mass, 1.0 / 8.0);
    assert!(r.validation.flags.contains(&ValidationFlag::Defective));
    assert!(r.validation.flags.contains(&ValidationFlag::AggregateCv));
    let (full, ok) = fft_on(&n, &x, 5, 2, None).unwrap();
    close(full.variance(), 1.0);
    assert!(ok.validation.passes(), "{:?}", ok.validation);
    assert!(ok.validation.terms.aggregate_mean.is_some());
    assert!(ok.validation.terms.aggregate_skew.is_some());
    assert!(fft_on(&n, &x, 5, 5, None).is_err());
    assert!(fft_on(&n, &x, 0, 0, None).is_err());
}

#[test]
fn panjer_reflects_a_one_sided_book_and_rejects_mixed_signs() {
    let n = Poisson::new(2.0).unwrap();
    let x = Grid::new(1.0, vec![0.25, 0.5, 0.25])
        .unwrap()
        .with_zero_index(2)
        .unwrap();
    let (p, r) = panjer(&n, &x, 64).unwrap();
    let (f, _) = fft(&n, &x, 64).unwrap();
    assert_eq!(p.origin(), -63.0);
    for (&a, &b) in p.probs().iter().zip(f.probs()) {
        close(a, b);
    }
    close(p.mean(), -2.0);
    assert!(r.validation.passes(), "{:?}", r.validation);
    let (_, short) = panjer(&n, &x, 3).unwrap();
    assert!(short.lower_tail_mass > 0.0);
    close(short.tail_mass, 0.0);
    assert!(panjer(&n, &signed(), 64).is_err());
}

#[test]
fn a_shifted_severity_at_break_even_has_a_two_sided_auditable_size() {
    let x = Affine::new(
        SeverityDist::try_from(Dist::from(Gamma::new(4.0, 2.5).unwrap())).unwrap(),
        1.0,
        -10.0,
    )
    .unwrap();
    let n = Poisson::new(5.0).unwrap();
    let control = Sizing {
        log2: 13,
        ..Sizing::default()
    };
    let size = recommend_signed_grid(&n, &x, &control).unwrap();
    assert!(size.points <= 8192 && size.zero_index > 0 && size.zero_index + 1 < size.points);
    let (annual, report, actual) = fft_signed_auto(&n, &x, &control).unwrap();
    assert_eq!(size, actual);
    assert_eq!(annual.zero_index(), size.zero_index);
    assert!(annual.mean().abs() < 1e-4);
    assert!((annual.variance() - 125.0).abs() < 0.02);
    let v = validate_signed_grid(&n, &x, size.step, size.points, size.zero_index, 1e-4).unwrap();
    assert_eq!(report.validation, v);
    assert!(v.passes(), "{v:?}");
    let audit = audit_signed_grid(
        &n,
        &x,
        size.step,
        size.points.trailing_zeros(),
        size.zero_index,
        &AuditSettings::default(),
    )
    .unwrap();
    assert_eq!(audit.cells[0].validation.as_ref(), Some(&v));
    assert!(audit.best().zero_index > 0);
    assert!(validate_signed_grid(&n, &x, 1.0, 8, 8, 1e-4).is_err());
}

#[test]
fn the_grid_matches_independent_compound_draws() {
    let (n, x) = (Poisson::new(3.0).unwrap(), signed());
    let (law, r) = fft_on(&n, &x, 97, 64, None).unwrap();
    assert!(r.validation.passes());
    // Independently sample from the count and amount laws.
    let runs = 100_000;
    let mut cdf = [0usize; 5];
    let cuts = [-5.0, -2.0, 0.0, 1.0, 3.0];
    let mut rng = prospicio_core::StreamRng::new(932, 0);
    for _ in 0..runs {
        let count = n.quantile(rng.next_open01()).unwrap() as usize;
        let total: f64 = (0..count)
            .map(|_| x.quantile(rng.next_open01()).unwrap())
            .sum();
        for (k, &cut) in cuts.iter().enumerate() {
            cdf[k] += usize::from(total <= cut);
        }
    }
    for (k, &cut) in cuts.iter().enumerate() {
        assert!((cdf[k] as f64 / runs as f64 - law.cdf(cut)).abs() < 0.007);
    }
}

#[test]
fn deterministic_signed_amounts_distinguish_roundoff_from_a_real_split() {
    use prospicio_prob::count_families::EmpiricalCount;

    for count in [1, 2, 3, 5, 10, 21] {
        let mut probabilities = vec![0.0; count + 1];
        probabilities[count] = 1.0;
        let n = EmpiricalCount::new(probabilities).unwrap();
        for step in [0.1, 1.0, 2000.0] {
            for at in 0..3 {
                let mut weights = vec![0.0; 3];
                weights[at] = 1.0;
                let g = Grid::new(step, weights)
                    .unwrap()
                    .with_zero_index(1)
                    .unwrap();
                let (a, r) = fft_on(&n, &g, 64, 32, None).unwrap();
                assert!(
                    r.validation.passes(),
                    "{count} {step} {at} {:?}",
                    r.validation
                );
                let k = (32 + count * at) - count;
                close(a.probs()[k], 1.0);
            }
        }
    }
    // A fixed -0.5 between adjacent lattice points has the right
    // discretized mean but the wrong variance. Both checks must catch it.
    let n = EmpiricalCount::new(vec![0.0, 1.0]).unwrap();
    let x = Grid::new(0.5, vec![1.0, 0.0])
        .unwrap()
        .with_zero_index(1)
        .unwrap();
    let (g, _) = Grid::local_moment_on(&x, 1.0, 3, 1).unwrap();
    let (a, r) = fft_on(&n, &g, 64, 32, Some(&x)).unwrap();
    close(a.mean(), -0.5);
    assert!(r.validation.flags.contains(&ValidationFlag::SeverityCv));
    assert!(r.validation.flags.contains(&ValidationFlag::AggregateCv));
}

#[test]
fn distant_totals_do_not_reappear_at_zero_or_in_the_opposite_tail() {
    let near_period = Binomial::new(1 << 21, 1.0 - 1e-11).unwrap();
    let past_midpoint = Poisson::new(1_101_004.8).unwrap();
    for n in [&near_period as &dyn Counting, &past_midpoint] {
        for (weights, end) in [
            (vec![0.0, 0.0, 1.0], 4),
            (vec![1.0, 0.0, 0.0], 0),
            (vec![0.01, 0.0, 0.99], 4),
            (vec![0.99, 0.0, 0.01], 0),
        ] {
            let x = Grid::new(1.0, weights).unwrap().with_zero_index(1).unwrap();
            let (g, r) = fft_on(n, &x, 5, 2, None).unwrap();
            close(g.probs()[end], 1.0);
            close(r.lower_tail_mass, if end == 0 { 1.0 } else { 0.0 });
            close(r.tail_mass, if end == 4 { 1.0 } else { 0.0 });
            assert!(!r.validation.passes());
        }
    }
    // This distribution spans many periods and neither side dominates.
    let broad = Poisson::new(1e12).unwrap();
    let jumps = Grid::new(1., vec![0.5, 0., 0.5])
        .unwrap()
        .with_zero_index(1)
        .unwrap();
    let err = fft_on(&broad, &jumps, 5, 2, None).unwrap_err();
    assert!(err.to_string().contains("separate the tails"));
}
