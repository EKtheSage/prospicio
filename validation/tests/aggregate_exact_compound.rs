//! Finite, rational examples independent of either floating-point algorithm.

use prospicio_aggregate::{ExactCompound, fft, panjer};
use prospicio_prob::{Binomial, Grid};

#[test]
fn counts_and_severities_need_not_have_the_same_denominator() {
    // (1 + 2 A + 3 A^2)/6 with A = (1 + 3z^2)/4.
    let result = ExactCompound::new(&[1, 2, 3], &[1, 0, 3]).unwrap();
    assert_eq!(result.origin(), 0);
    assert_eq!(result.numerators(), [27, 0, 42, 0, 27]);
    assert_eq!(result.denominator(), 96);
    assert_eq!(
        result,
        ExactCompound::new(&[4, 8, 12, 0], &[2, 0, 6, 0]).unwrap()
    );
    assert_eq!(result.log_probabilities()[1], f64::NEG_INFINITY);
    let mut p = result.probabilities();
    p[0] *= 0.75;
    p[1] = 1e-18;
    p[2] = 0.0;
    let errors = result.relative_errors(&p).unwrap();
    assert_eq!(errors, [0.25, f64::INFINITY, 1.0, 0.0, 0.0]);
    assert!(result.relative_errors(&p[..4]).is_err());
    assert!(result.relative_errors(&[f64::NAN; 5]).is_err());
}

#[test]
fn a_signed_sum_preserves_the_zero_count_and_does_not_wrap() {
    // N is zero or two. For two draws from {-2, 1}, the possible sums
    // are -4, -1 and 2 with probabilities 1/4, 1/2 and 1/4.
    let result = ExactCompound::with_origin(&[1, 0, 1], &[1, 0, 0, 1], -2).unwrap();
    assert_eq!(result.origin(), -4);
    assert_eq!(result.numerators(), [1, 0, 0, 2, 4, 0, 1]);
    assert_eq!(result.denominator(), 8);
    let fixed = ExactCompound::with_origin(&[2, 3], &[7], -2).unwrap();
    assert_eq!(fixed.numerators(), [3, 0, 2]);
    assert_eq!(
        ExactCompound::new(&[0, 0, 1], &[1, 1, 1, 1, 1])
            .unwrap()
            .numerators(),
        [1, 2, 3, 4, 5, 4, 3, 2, 1]
    );
    assert_eq!(ExactCompound::new(&[1], &[2, 3]).unwrap().numerators(), [1]);
    assert_eq!(ExactCompound::new(&[2, 3], &[1]).unwrap().numerators(), [5]);
}

#[test]
fn neither_single_prime_can_hold_the_middle_coefficient() {
    let mut count = vec![0; 101];
    count[100] = 1;
    let result = ExactCompound::new(&count, &[1, 1]).unwrap();
    assert_eq!(result.denominator(), 1_u128 << 100);
    assert_eq!(
        result.numerators()[50],
        100_891_344_545_564_193_334_812_497_256
    );
    assert_eq!(result.numerators()[0], 1);
    assert_eq!(result.numerators()[100], 1);
    assert_eq!(
        result.numerators().iter().sum::<u128>(),
        result.denominator()
    );
}

#[test]
fn fft_and_panjer_against_an_exact_thinned_binomial_including_the_far_tail() {
    // Binomial(32, 1/2) claims with a Bernoulli(1/4) cost.
    // The aggregate is Binomial(32, 1/8), with last probability 2^-96.
    let mut c = vec![1_u64];
    for k in 1..=32 {
        c.push(c.last().unwrap() * (33 - k) / k);
    }
    let result = ExactCompound::new(&c, &[3, 1]).unwrap();
    let exact = result.probabilities();
    assert_eq!(result.denominator(), 1_u128 << 96);
    assert_eq!(result.numerators()[32], 1);
    assert!((result.log_probabilities()[32] + 96.0 * std::f64::consts::LN_2).abs() < 1e-13);
    let frequency = Binomial::new(32, 0.5).unwrap();
    let severity = Grid::new(1.0, vec![0.75, 0.25]).unwrap();
    for (grid, _) in [
        fft(&frequency, &severity, 33).unwrap(),
        panjer(&frequency, &severity, 33).unwrap(),
    ] {
        let errors = result.relative_errors(grid.probs()).unwrap();
        for (i, (&p, &q)) in exact.iter().zip(grid.probs()).enumerate() {
            assert!((p - q).abs() < 5e-14, "{i}: {p} versus {q}");
            if p > 1e-4 {
                assert!(errors[i] < 1e-10);
            }
        }
        // Absolute agreement alone can conceal a lost or inflated tail.
        let tail = grid.probs()[32];
        if tail == 0.0 {
            assert_eq!(errors[32], 1.0);
        } else {
            let from_logs = (tail.ln() - result.log_probabilities()[32]).exp_m1().abs();
            assert!((from_logs - errors[32]).abs() <= 2e-13 * errors[32].max(1.0));
        }
    }
}

#[test]
fn reject_empty_inputs_and_excessive_denominators_or_support_before_allocating() {
    for bad in [&[][..], &[0], &[0, 0]] {
        assert!(ExactCompound::new(bad, &[1]).is_err());
        assert!(ExactCompound::new(&[1], bad).is_err());
    }
    let mut c = vec![0; 129];
    c[128] = 1;
    assert!(ExactCompound::new(&c, &[1, 1]).is_err());
    assert!(ExactCompound::new(&[0, 0, 1], &[u64::MAX - 1, 1]).is_err());
    assert!(ExactCompound::with_origin(&[0, 1], &[1, 1], i64::MAX).is_err());
    assert!(ExactCompound::with_origin(&[0, 1], &[1], i64::MIN).is_err());
}
