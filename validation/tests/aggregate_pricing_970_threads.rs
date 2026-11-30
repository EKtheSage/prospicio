//! The simulation loops of #970 beyond the tower give the same bits whatever
//! the number of threads: `simulate_events`, `simulate_events_weighted`,
//! `EventLossTable::simulate`, `Hawkes::annual_counts` and `event_set` draw
//! each year from its own stream, and the frontiers evaluate each structure
//! from its own inputs, so a parallel split changes no number.
//!
//! The ignored `bench_970_other_loops` times each loop on realistic sizes:
//! `cargo test --release -p prospicio-validation --test validation
//! aggregate_pricing_970_threads::bench -- --ignored --nocapture`, with
//! `RAYON_NUM_THREADS=1` for one thread. Its checksums show whether a change
//! moved any number.

use std::hint::black_box;
use std::time::{Duration, Instant};

use prospicio_aggregate::{
    EventLossTable, EventSet, Hawkes, TailMixture, simulate_events, simulate_events_weighted,
};
use prospicio_pricing::frontier::{
    CededPrice, Frontier, LayerKind, RetainedRisk, frontier_annual, frontier_events,
    frontier_grid,
};
use prospicio_prob::{Distortion, Grid, Lognormal, NegativeBinomial, Poisson};

/// Enough years that every thread count below splits them into many tasks.
const N_SIMS: usize = 6_000;

fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

fn event_bits(events: &EventSet) -> Vec<Vec<u64>> {
    (0..events.n_sims())
        .map(|i| events.events(i).iter().map(|x| x.to_bits()).collect())
        .collect()
}

fn time_bits(events: &EventSet) -> Vec<Vec<u64>> {
    (0..events.n_sims())
        .map(|i| {
            events
                .times(i)
                .unwrap_or(&[])
                .iter()
                .map(|x| x.to_bits())
                .collect()
        })
        .collect()
}

fn frontier_bits(f: &Frontier) -> Vec<(u64, u64, u64, u64, u64, u64, bool)> {
    f.points
        .iter()
        .map(|p| {
            (
                p.retention.to_bits(),
                p.limit.to_bits(),
                p.premium.to_bits(),
                p.expected_ceded.to_bits(),
                p.margin.to_bits(),
                p.net_risk.to_bits(),
                p.efficient,
            )
        })
        .collect()
}

fn elt() -> EventLossTable {
    let n = 500;
    let rates: Vec<f64> = (0..n).map(|k| 0.002 + 0.0001 * (k % 7) as f64).collect();
    let means: Vec<f64> = (0..n).map(|k| 10.0 + 3.0 * k as f64).collect();
    let sd_i: Vec<f64> = means.iter().map(|m| 0.3 * m).collect();
    let sd_c: Vec<f64> = means.iter().map(|m| 0.2 * m).collect();
    let exposures: Vec<f64> = means.iter().map(|m| 8.0 * m).collect();
    EventLossTable::new(&rates, &means, &sd_i, &sd_c, &exposures).unwrap()
}

fn price() -> CededPrice {
    CededPrice::Rule {
        rule: prospicio_pricing::risk_load::PremiumRule::cost_of_capital(0.1).unwrap(),
        assets: Distortion::tvar(0.99).unwrap(),
    }
}

fn exponential_grid(n: usize, h: f64) -> Grid {
    let mut probs: Vec<f64> = (0..n)
        .map(|k| (-(k as f64) * h).exp() * (1.0 - (-h).exp()))
        .collect();
    let rest = 1.0 - probs.iter().sum::<f64>();
    *probs.last_mut().unwrap() += rest;
    Grid::new(h, probs).unwrap()
}

#[test]
fn the_simulated_years_are_the_same_on_any_number_of_threads() {
    let frequency = Poisson::new(2.5).unwrap();
    let severity = Lognormal::from_mean_cv(10.0, 2.0).unwrap();
    let proposal = NegativeBinomial::new(4.0, 1.0).unwrap();
    let tail = TailMixture {
        threshold: 60.0,
        share: 0.3,
    };
    let table = elt();
    let hawkes = Hawkes::new(4.0, 2.0, 5.0).unwrap();
    let run = || {
        let plain = simulate_events(&frequency, &severity, N_SIMS, 11).unwrap();
        let (weighted, w) = simulate_events_weighted(
            &frequency,
            &severity,
            N_SIMS,
            Some(&proposal),
            Some(tail),
            12,
        )
        .unwrap();
        let (cat, ids) = table.simulate(N_SIMS, 13).unwrap();
        let counts = hawkes.annual_counts(N_SIMS, 0.5, 14).unwrap();
        let clustered = hawkes.event_set(&severity, N_SIMS, 0.5, 15).unwrap();
        (
            event_bits(&plain),
            event_bits(&weighted),
            w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            event_bits(&cat),
            ids,
            counts,
            event_bits(&clustered),
            time_bits(&clustered),
        )
    };
    let one = in_pool(1, run);
    for threads in [2, 3, 8] {
        assert!(
            in_pool(threads, run) == one,
            "{threads} threads differ from one"
        );
    }
}

/// Each year is drawn from `StreamRng::new(seed, year)` alone: the years of
/// a short run are the first years of a long one, whatever the threads.
#[test]
fn a_year_depends_only_on_its_seed_and_index() {
    let frequency = Poisson::new(2.5).unwrap();
    let severity = Lognormal::from_mean_cv(10.0, 2.0).unwrap();
    let table = elt();
    let hawkes = Hawkes::new(4.0, 2.0, 5.0).unwrap();
    let short = in_pool(1, || {
        (
            event_bits(&simulate_events(&frequency, &severity, 300, 21).unwrap()),
            event_bits(&table.simulate(300, 22).unwrap().0),
            hawkes.annual_counts(300, 0.0, 23).unwrap(),
            event_bits(&hawkes.event_set(&severity, 300, 0.0, 24).unwrap()),
        )
    });
    let long = in_pool(8, || {
        (
            event_bits(&simulate_events(&frequency, &severity, N_SIMS, 21).unwrap()),
            event_bits(&table.simulate(N_SIMS, 22).unwrap().0),
            hawkes.annual_counts(N_SIMS, 0.0, 23).unwrap(),
            event_bits(&hawkes.event_set(&severity, N_SIMS, 0.0, 24).unwrap()),
        )
    });
    assert_eq!(short.0[..], long.0[..300]);
    assert_eq!(short.1[..], long.1[..300]);
    assert_eq!(short.2[..], long.2[..300]);
    assert_eq!(short.3[..], long.3[..300]);
}

#[test]
fn the_frontiers_are_the_same_on_any_number_of_threads() {
    let events = simulate_events(
        &Poisson::new(3.0).unwrap(),
        &Lognormal::from_mean_cv(10.0, 1.5).unwrap(),
        4_000,
        2,
    )
    .unwrap();
    let annual: Vec<f64> = (0..events.n_sims())
        .map(|i| events.events(i).iter().sum())
        .collect();
    let grid = exponential_grid(4_000, 0.01);
    let retentions: Vec<f64> = (0..12).map(|k| 5.0 * k as f64).collect();
    let limits = [10.0, 25.0, 50.0, 100.0, f64::INFINITY];
    let grid_retentions: Vec<f64> = (0..40).map(|k| 0.05 * k as f64).collect();
    let grid_limits = [0.5, 1.0, 5.0, f64::INFINITY];
    let price = price();
    let run = || {
        let mut out = Vec::new();
        for risk in [RetainedRisk::Var(0.99), RetainedRisk::Tvar(0.99)] {
            for kind in [LayerKind::PerOccurrence, LayerKind::Aggregate] {
                let f = frontier_events(&events, kind, &retentions, &limits, &price, risk);
                out.push(frontier_bits(&f.unwrap()));
            }
            let f = frontier_annual(&annual, &retentions, &limits, &price, risk).unwrap();
            out.push(frontier_bits(&f));
            let f = frontier_grid(&grid, &grid_retentions, &grid_limits, &price, risk).unwrap();
            out.push(frontier_bits(&f));
        }
        out
    };
    let one = in_pool(1, run);
    for threads in [2, 3, 8] {
        assert!(
            in_pool(threads, run) == one,
            "{threads} threads differ from one"
        );
    }
}

/// The first bad input in the order of the retentions, then the limits, is
/// the one reported, as when the structures ran one after the other.
#[test]
fn a_frontier_reports_its_first_bad_structure() {
    let grid = Grid::new(1.0, vec![0.1, 0.2, 0.3, 0.2, 0.1, 0.1]).unwrap();
    let price = price();
    let risk = RetainedRisk::Var(0.9);
    let message = |r: &[f64], l: &[f64]| {
        in_pool(8, || {
            frontier_grid(&grid, r, l, &price, risk)
                .unwrap_err()
                .to_string()
        })
    };
    // Retention 0 is fine and limit 1.5 is not on the grid: the limit is
    // reported before the later bad retention.
    let m = message(&[0.0, 0.5], &[1.0, 1.5]);
    assert!(m.contains("limits") && m.contains("1.5"), "{m}");
    let m = message(&[0.5, 0.0], &[1.0, 1.5]);
    assert!(m.contains("retentions") && m.contains("0.5"), "{m}");
}

/// FNV-1a over the bits of each value, in order.
fn checksum(values: impl IntoIterator<Item = f64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn events_checksum(events: &EventSet) -> u64 {
    checksum(
        events
            .offsets()
            .iter()
            .map(|&o| o as f64)
            .chain((0..events.n_sims()).flat_map(|i| events.events(i).to_vec()))
            .chain((0..events.n_sims()).flat_map(|i| events.times(i).unwrap_or(&[]).to_vec())),
    )
}

fn frontier_checksum(f: &Frontier) -> u64 {
    checksum(f.points.iter().flat_map(|p| {
        [
            p.premium,
            p.expected_ceded,
            p.net_risk,
            f64::from(u8::from(p.efficient)),
        ]
    }))
}

fn median_of(runs: usize, mut f: impl FnMut() -> u64) -> (Duration, u64) {
    let mut times = Vec::with_capacity(runs);
    let mut sum = 0;
    for _ in 0..runs {
        let t = Instant::now();
        sum = black_box(f());
        times.push(t.elapsed());
    }
    times.sort();
    (times[runs / 2], sum)
}

#[test]
#[ignore = "a benchmark: run in release with --ignored --nocapture"]
fn bench_970_other_loops() {
    let runs = 5;
    let years = 200_000;
    let frequency = Poisson::new(3.0).unwrap();
    let severity = Lognormal::from_mean_cv(10.0, 2.0).unwrap();
    let proposal = NegativeBinomial::new(4.0, 1.0).unwrap();
    let tail = TailMixture {
        threshold: 60.0,
        share: 0.3,
    };
    let table = elt();
    let hawkes = Hawkes::new(4.0, 2.0, 5.0).unwrap();
    let report = |name: &str, (t, sum): (Duration, u64)| {
        println!("{name:<32} {:>10.2} ms  {sum:016x}", t.as_secs_f64() * 1e3);
    };
    report(
        "simulate_events 200k",
        median_of(runs, || {
            events_checksum(&simulate_events(&frequency, &severity, years, 1).unwrap())
        }),
    );
    report(
        "simulate_events 1k",
        median_of(runs, || {
            events_checksum(&simulate_events(&frequency, &severity, 1_000, 1).unwrap())
        }),
    );
    report(
        "simulate_events_weighted 200k",
        median_of(runs, || {
            let (e, w) = simulate_events_weighted(
                &frequency,
                &severity,
                years,
                Some(&proposal),
                Some(tail),
                2,
            )
            .unwrap();
            events_checksum(&e) ^ checksum(w)
        }),
    );
    report(
        "EventLossTable::simulate 200k",
        median_of(runs, || {
            let (e, ids) = table.simulate(years, 3).unwrap();
            events_checksum(&e) ^ checksum(ids.iter().flatten().map(|&k| k as f64))
        }),
    );
    report(
        "EventLossTable::simulate 1k",
        median_of(runs, || events_checksum(&table.simulate(1_000, 3).unwrap().0)),
    );
    report(
        "Hawkes::annual_counts 200k",
        median_of(runs, || {
            checksum(
                hawkes
                    .annual_counts(years, 1.0, 4)
                    .unwrap()
                    .into_iter()
                    .map(|n| n as f64),
            )
        }),
    );
    report(
        "Hawkes::annual_counts 1k",
        median_of(runs, || {
            checksum(
                hawkes
                    .annual_counts(1_000, 1.0, 4)
                    .unwrap()
                    .into_iter()
                    .map(|n| n as f64),
            )
        }),
    );
    report(
        "Hawkes::event_set 200k",
        median_of(runs, || {
            events_checksum(&hawkes.event_set(&severity, years, 1.0, 5).unwrap())
        }),
    );
    let events = simulate_events(&frequency, &severity, 50_000, 6).unwrap();
    let annual: Vec<f64> = (0..events.n_sims())
        .map(|i| events.events(i).iter().sum())
        .collect();
    let retentions: Vec<f64> = (0..20).map(|k| 5.0 * k as f64).collect();
    let limits = [10.0, 25.0, 50.0, 100.0, 250.0, f64::INFINITY];
    let price = price();
    let risk = RetainedRisk::Tvar(0.99);
    report(
        "frontier_events 50k x 120",
        median_of(runs, || {
            frontier_checksum(
                &frontier_events(
                    &events,
                    LayerKind::PerOccurrence,
                    &retentions,
                    &limits,
                    &price,
                    risk,
                )
                .unwrap(),
            )
        }),
    );
    report(
        "frontier_annual 50k x 120",
        median_of(runs, || {
            frontier_checksum(&frontier_annual(&annual, &retentions, &limits, &price, risk).unwrap())
        }),
    );
    report(
        "frontier_annual 1k x 4",
        median_of(runs, || {
            frontier_checksum(
                &frontier_annual(&annual[..1_000], &[0.0, 10.0], &[50.0, f64::INFINITY], &price, risk)
                    .unwrap(),
            )
        }),
    );
    let grid = exponential_grid(20_000, 0.001);
    let grid_retentions: Vec<f64> = (0..100).map(|k| 0.01 * k as f64).collect();
    let grid_limits = [0.5, 1.0, 2.0, 5.0, f64::INFINITY];
    report(
        "frontier_grid 20k x 500",
        median_of(runs, || {
            frontier_checksum(
                &frontier_grid(&grid, &grid_retentions, &grid_limits, &price, risk).unwrap(),
            )
        }),
    );
}
