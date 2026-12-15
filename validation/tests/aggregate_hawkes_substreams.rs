//! Hawkes event sets draw the year's times and its severities from two
//! sub-streams of the year's stream (#1324): times from sub-stream 0, the
//! start of `StreamRng::new(seed, i)` as before, and loss `j` of the year
//! from the `j`-th uniform of sub-stream 1. So a change of the baseline
//! rate (a frequency parameter), which changes how many uniforms the times
//! take, leaves the losses that both runs have bit for bit as they were,
//! and the times and counts are the ones drawn before the change.
//!
//! The simulations that draw the count from one uniform and then a fixed
//! number for each loss were already stable that way and stay on one
//! stream; the last test shows it.

use prospicio_aggregate::{
    EventLossTable, EventSet, Hawkes, TailMixture, simulate_events, simulate_events_weighted,
};
use prospicio_core::StreamRng;
use prospicio_prob::provenance::current_samplers;
use prospicio_prob::{Distribution, Lognormal, NegativeBinomial, Poisson};

fn severity() -> Lognormal {
    Lognormal::from_mean_cv(10.0, 1.5).unwrap()
}

/// FNV-1a over the little-endian bytes of each value.
fn fnv(values: impl IntoIterator<Item = u64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Checks that loss `j` of each year is the same in `a` and `b` wherever
/// both have it, and returns how many losses were compared and in how many
/// years the counts differ.
fn shared_losses_agree(a: &EventSet, b: &EventSet, what: &str) -> (usize, usize) {
    let (mut compared, mut different_counts) = (0, 0);
    for y in 0..a.n_sims() {
        let (x, z) = (a.events(y), b.events(y));
        let m = x.len().min(z.len());
        different_counts += usize::from(x.len() != z.len());
        compared += m;
        for j in 0..m {
            assert_eq!(x[j].to_bits(), z[j].to_bits(), "{what}, year {y}, loss {j}");
        }
    }
    (compared, different_counts)
}

fn all_times(e: &EventSet) -> Vec<f64> {
    (0..e.n_sims())
        .flat_map(|y| e.times(y).unwrap().to_vec())
        .collect()
}

#[test]
fn a_change_of_baseline_leaves_the_shared_losses_bit_for_bit() {
    let sev = severity();
    let a = Hawkes::new(2.0, 12.0, 24.0).unwrap();
    let b = Hawkes::new(3.5, 12.0, 24.0).unwrap();
    for burn_in in [0.0, 0.5] {
        let ea = a.event_set(&sev, 2_000, burn_in, 17).unwrap();
        let eb = b.event_set(&sev, 2_000, burn_in, 17).unwrap();
        let (compared, different_counts) =
            shared_losses_agree(&ea, &eb, &format!("burn-in {burn_in}"));
        // The check has teeth: many shared losses, and most years' counts
        // differ between the two baselines.
        assert!(compared > 5_000, "{compared}");
        assert!(different_counts > 1_000, "{different_counts}");
    }
}

/// Checksums of the times (the bits of every time, years in order) and of
/// `annual_counts` of `Hawkes::new(2.0, 12.0, 24.0)` over 500 years with
/// the random number seed 2024, taken on the commit before the change
/// (77f92d29), on Windows x86_64: `(burn_in, times, counts, total count)`.
const BEFORE: [(f64, u64, u64, u64); 2] = [
    (0.0, 0xb426_1ac2_f13f_0ee1, 0x4e53_3517_eee7_80ed, 1_858),
    (0.5, 0xee81_baf4_2f9f_e015, 0xe089_3bca_c0cf_2097, 1_944),
];

#[test]
fn the_times_and_counts_are_those_drawn_before_the_change() {
    let h = Hawkes::new(2.0, 12.0, 24.0).unwrap();
    for (burn_in, times, counts, total) in BEFORE {
        let e = h.event_set(&severity(), 500, burn_in, 2024).unwrap();
        let n = h.annual_counts(500, burn_in, 2024).unwrap();
        assert_eq!(n.iter().sum::<u64>(), total, "burn-in {burn_in}");
        assert_eq!(fnv(n.iter().copied()), counts, "burn-in {burn_in}");
        let per_year: Vec<u64> = (0..500).map(|y| e.events(y).len() as u64).collect();
        assert_eq!(per_year, n);
        // The child delays go through the platform's `ln`, so the bits of
        // the times are pinned only where they were taken; the next check
        // ties them to the stream's start on every platform.
        if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
            assert_eq!(
                fnv(all_times(&e).iter().map(|t| t.to_bits())),
                times,
                "burn-in {burn_in}"
            );
        }
        // Sub-stream 0 is the start of the year's stream: the times are
        // `simulate` on `StreamRng::new(seed, i)`, after the burn-in.
        for y in 0..500 {
            let path = h
                .simulate(&mut StreamRng::new(2024, y as u64), 1.0 + burn_in)
                .unwrap();
            let want: Vec<u64> = path
                .into_iter()
                .filter(|&t| t >= burn_in)
                .map(|t| (t - burn_in).to_bits())
                .collect();
            let got: Vec<u64> = e.times(y).unwrap().iter().map(|t| t.to_bits()).collect();
            assert_eq!(got, want, "burn-in {burn_in}, year {y}");
        }
    }
}

#[test]
fn loss_j_is_the_severity_at_uniform_j_of_sub_stream_1() {
    let sev = severity();
    let h = Hawkes::new(2.0, 12.0, 24.0).unwrap();
    let e = h.event_set(&sev, 300, 0.5, 99).unwrap();
    for y in 0..300 {
        let mut rng = StreamRng::new(99, y as u64).substream(1);
        let want: Vec<u64> = e
            .events(y)
            .iter()
            .map(|_| sev.quantile(rng.next_open01()).unwrap().to_bits())
            .collect();
        let got: Vec<u64> = e.events(y).iter().map(|x| x.to_bits()).collect();
        assert_eq!(got, want, "year {y}");
    }
}

#[test]
fn the_event_set_records_the_samplers_with_the_hawkes_id() {
    let h = Hawkes::new(2.0, 12.0, 24.0).unwrap();
    let e = h.event_set(&severity(), 10, 0.0, 1).unwrap();
    let samplers = current_samplers();
    assert_eq!(e.samplers(), Some(samplers.as_slice()));
    assert!(
        samplers.contains(&("hawkes_event_set".to_string(), "substreams/2026-12".to_string()))
    );
    assert_eq!(e.totals().unwrap().provenance().samplers, Some(samplers));
}

#[test]
fn a_count_from_one_uniform_already_leaves_the_shared_losses_as_they_were() {
    let sev = severity();
    let (fa, fb) = (Poisson::new(3.0).unwrap(), Poisson::new(5.5).unwrap());
    let nb = NegativeBinomial::from_mean_variance(4.0, 9.0).unwrap();
    let a = simulate_events(&fa, &sev, 2_000, 17).unwrap();
    for (b, what) in [
        (simulate_events(&fb, &sev, 2_000, 17).unwrap(), "simulate_events"),
        (simulate_events(&nb, &sev, 2_000, 17).unwrap(), "another family"),
    ] {
        let (compared, different) = shared_losses_agree(&a, &b, what);
        assert!(compared > 5_000 && different > 1_000, "{what}");
    }
    let proposal = Poisson::new(8.0).unwrap();
    for tail in [None, Some(TailMixture { threshold: 30.0, share: 0.3 })] {
        let (a, _) = simulate_events_weighted(&fa, &sev, 2_000, None, tail, 17).unwrap();
        let (b, _) = simulate_events_weighted(&fb, &sev, 2_000, None, tail, 17).unwrap();
        shared_losses_agree(&a, &b, "simulate_events_weighted");
        let (b, _) =
            simulate_events_weighted(&fa, &sev, 2_000, Some(&proposal), tail, 17).unwrap();
        shared_losses_agree(&a, &b, "a count proposal");
    }
    // Every rate doubled: the row picks read `u Λ` against the cumulative
    // rates, both doubled exactly, so each event picks the same row.
    let rates = [0.4, 1.1, 0.7];
    let table_with = |r: &[f64]| {
        EventLossTable::new(
            r,
            &[10.0, 50.0, 25.0],
            &[3.0, 20.0, 10.0],
            &[1.0, 5.0, 2.0],
            &[100.0, 300.0, 200.0],
        )
        .unwrap()
    };
    let table = |scale: f64| table_with(&rates.map(|x| x * scale));
    let (a, _) = table(1.0).simulate(2_000, 17).unwrap();
    let (b, _) = table(2.0).simulate(2_000, 17).unwrap();
    let (compared, different) = shared_losses_agree(&a, &b, "EventLossTable::simulate");
    assert!(compared > 3_000 && different > 1_000);
    // One row's rate changed: the cumulative rates move by different
    // factors, so some events pick another row and their losses differ.
    let (c, _) = table_with(&[0.8, 1.1, 0.7]).simulate(2_000, 17).unwrap();
    let differing_years = (0..a.n_sims())
        .filter(|&y| {
            let (x, z) = (a.events(y), c.events(y));
            x.iter().zip(z).any(|(p, q)| p.to_bits() != q.to_bits())
        })
        .count();
    assert!(differing_years > 100, "{differing_years}");
}
