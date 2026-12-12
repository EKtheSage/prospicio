//! Work boundaries must not change the random stream assigned to any row.
use std::cell::RefCell;

use prospicio_aggregate::{Layer, Tower, simulate_events, simulate_events_observed};
use prospicio_core::{Error, RunObserver};
use prospicio_glm::Glm;
use prospicio_models::Terms;
use prospicio_pricing::book::{DealBook, DealRun};
use prospicio_pricing::cashflow::{Base, CashflowTerms, MonthlyPatterns, Requirement, Term};
use prospicio_pricing::returns::{Irr, IrrOptions};
use prospicio_prob::{Lognormal, Poisson};
use prospicio_reserving::{
    ChainLadder, GlmCandidate, MackBootstrap, MunichBootstrap, OdpBootstrap, OneYearMethod,
    TriangleFrame, diagonal_backtest, diagonal_backtest_observed,
};
use prospicio_validation::{triangle, triangle_columns};
use rayon::ThreadPoolBuilder;

#[derive(Default)]
struct Recorder {
    calls: RefCell<Vec<(usize, usize)>>,
    cancel_at: Option<usize>,
}

impl RunObserver for Recorder {
    fn progress(&self, done: usize, total: usize) {
        self.calls.borrow_mut().push((done, total));
    }

    fn cancelled(&self) -> bool {
        self.calls
            .borrow()
            .last()
            .is_some_and(|&(done, _)| self.cancel_at == Some(done))
    }
}

fn cancel_at(done: usize) -> Recorder {
    Recorder {
        cancel_at: Some(done),
        ..Recorder::default()
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn event_and_tower_blocks_keep_the_streams_and_labels() {
    let freq = Poisson::new(1.4).unwrap();
    let sev = Lognormal::from_mean_cv(100.0, 1.0).unwrap();
    let tower = Tower::new(vec![Layer::xol("cat", 75.0, 25.0).unwrap()]).unwrap();
    let n = 8195;
    let expected = simulate_events(&freq, &sev, n, 87).unwrap();
    for threads in [1, 4] {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let log = Recorder::default();
                let years = simulate_events_observed(&freq, &sev, n, 87, Some(&log)).unwrap();
                assert_eq!(years.offsets(), expected.offsets());
                assert_eq!(bits(years.losses()), bits(expected.losses()));
                assert_eq!(*log.calls.borrow(), [(0, n), (4096, n), (8192, n), (n, n)]);
                let classes = (0..years.losses().len())
                    .map(|i| (i % 2).to_string())
                    .collect();
                let labelled = years
                    .clone()
                    .with_labels(vec![("class".into(), classes)])
                    .unwrap();
                for events in [&years, &labelled] {
                    let plain = tower.apply(events).unwrap();
                    let observed = tower.apply_observed(events, Some(&log)).unwrap();
                    assert_eq!(plain.components(), observed.components());
                    assert_eq!(plain.provenance(), observed.provenance());
                    assert_eq!(bits(plain.draw_matrix()), bits(observed.draw_matrix()));
                    assert!(matches!(
                        tower.apply_observed(events, Some(&cancel_at(4096))),
                        Err(Error::Cancelled)
                    ));
                }
            });
    }
    assert!(matches!(
        simulate_events_observed(&freq, &sev, n, 87, Some(&cancel_at(4096))),
        Err(Error::Cancelled)
    ));
}

#[test]
fn lifetime_and_one_year_draws_are_invariant_and_cancellable() {
    let tri = triangle("raa");
    let method = OneYearMethod::ChainLadder(ChainLadder::default());
    let n = 513;
    let odp = OdpBootstrap {
        n_sims: n,
        seed: 1385,
        ..Default::default()
    };
    let mack = MackBootstrap {
        n_sims: n,
        seed: 1385,
        ..Default::default()
    };
    let baseline = [
        bits(odp.fit(&tri, "values").unwrap().reserves.draw_matrix()),
        bits(mack.fit(&tri, "values").unwrap().reserves.draw_matrix()),
        bits(
            odp.one_year(&tri, "values", &method)
                .unwrap()
                .cdr
                .draw_matrix(),
        ),
        bits(
            mack.one_year(&tri, "values", &method)
                .unwrap()
                .cdr
                .draw_matrix(),
        ),
    ];
    for threads in [1, 4] {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let log = Recorder::default();
                let obs = Some(&log as &dyn RunObserver);
                assert_eq!(
                    bits(
                        odp.fit_observed(&tri, "values", false, obs)
                            .unwrap()
                            .reserves
                            .draw_matrix()
                    ),
                    baseline[0]
                );
                assert_eq!(*log.calls.borrow(), [(0, n), (256, n), (512, n), (n, n)]);
                assert_eq!(
                    bits(
                        mack.fit_observed(&tri, "values", false, obs)
                            .unwrap()
                            .reserves
                            .draw_matrix()
                    ),
                    baseline[1]
                );
                assert_eq!(
                    bits(
                        odp.one_year_observed(&tri, "values", &method, obs)
                            .unwrap()
                            .cdr
                            .draw_matrix()
                    ),
                    baseline[2]
                );
                assert_eq!(
                    bits(
                        mack.one_year_observed(&tri, "values", &method, obs)
                            .unwrap()
                            .cdr
                            .draw_matrix()
                    ),
                    baseline[3]
                );
            });
    }
    use prospicio_reserving::Error::Core;
    let stop = cancel_at(256);
    assert!(matches!(
        odp.fit_observed(&tri, "values", false, Some(&stop)),
        Err(Core(Error::Cancelled))
    ));
    assert!(matches!(
        mack.one_year_segments_observed(&tri, "values", &method, Some(&stop)),
        Err(Core(Error::Cancelled))
    ));
}

#[test]
fn munich_reports_joint_draws_and_backtests_report_model_fits() {
    let tri = triangle_columns("mcl", &["paid", "incurred"]);
    let munich = MunichBootstrap {
        n_sims: 257,
        seed: 3,
        ..Default::default()
    };
    let log = Recorder::default();
    let a = munich.fit(&tri, "paid", "incurred").unwrap();
    let b = munich
        .fit_observed(&tri, "paid", "incurred", Some(&log))
        .unwrap();
    assert_eq!(
        bits(a.reserves_paid.draw_matrix()),
        bits(b.reserves_paid.draw_matrix())
    );
    assert_eq!(
        bits(a.reserves_incurred.draw_matrix()),
        bits(b.reserves_incurred.draw_matrix())
    );
    assert_eq!(*log.calls.borrow(), [(0, 257), (256, 257), (257, 257)]);
    let cells = TriangleFrame::new(&triangle("raa"), "values", None).unwrap();
    let model = GlmCandidate {
        name: "odp".into(),
        terms: Terms::new()
            .intercept()
            .factor("origin")
            .factor("development"),
        glm: Glm::over_dispersed_poisson(),
    };
    let plain = diagonal_backtest(&cells, &[&model], 2, 100, 42, 0.9).unwrap();
    let log = Recorder::default();
    let bt = diagonal_backtest_observed(&cells, &[&model], 2, 100, 42, 0.9, Some(&log)).unwrap();
    assert_eq!(*log.calls.borrow(), [(0, 2), (1, 2), (2, 2)]);
    for j in 0..bt.metrics().len() {
        assert_eq!(bits(bt.split_scores(0, j)), bits(plain.split_scores(0, j)));
    }
    assert!(matches!(
        diagonal_backtest_observed(&cells, &[&model], 2, 100, 42, 0.9, Some(&cancel_at(1))),
        Err(prospicio_reserving::Error::Core(Error::Cancelled))
    ));
}

// Missing roots carry NaN rates and NPVs. Compare their bit patterns too.
fn same_returns(a: &[Irr], b: &[Irr]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.rate.to_bits(), b.rate.to_bits());
        assert_eq!(a.npv.to_bits(), b.npv.to_bits());
        assert_eq!(a.found, b.found);
        assert_eq!(a.sign_changes, b.sign_changes);
        assert_eq!(a.root_above, b.root_above);
        assert_eq!(a.root_below, b.root_below);
    }
}

#[test]
fn cashflows_and_portfolio_returns_survive_a_partial_final_block() {
    let ramp = |months: f64| (1..=24).map(|t| (f64::from(t) / months).min(1.0)).collect();
    let patterns = MonthlyPatterns::new(ramp(12.0), ramp(18.0), ramp(24.0)).unwrap();
    let req = Requirement::new(vec![Term::new(Base::Outstanding, 1.0)]);
    let mut terms = CashflowTerms::new(100.0, 24, patterns, req).unwrap();
    terms.operating.opening_fixed = 20.0;
    let u: Vec<_> = (0..259).map(|i| 0.4 + (i % 9) as f64 / 10.0).collect();
    let c = vec![0.25; u.len()];
    let log = Recorder::default();
    let a = terms.run(&u, &c).unwrap();
    let b = terms.run_observed(&u, &c, Some(&log)).unwrap();
    assert_eq!(bits(a.flows()), bits(b.flows()));
    assert_eq!(*log.calls.borrow(), [(0, 259), (256, 259), (259, 259)]);
    assert!(matches!(
        terms.run_observed(&u, &c, Some(&cancel_at(256))),
        Err(Error::Cancelled)
    ));
    let deal = |name| {
        DealRun::new(
            name,
            vec![100.0; u.len()],
            u.iter().map(|x| x * 100.0).collect(),
        )
        .unwrap()
        .cashflows(&terms, &a)
        .unwrap()
    };
    let book = DealBook::new(vec![deal("a"), deal("b")]).unwrap();
    let irr = IrrOptions::default();
    let a = book.cashflows(0.05, &irr).unwrap();
    let b = book.cashflows_observed(0.05, &irr, Some(&log)).unwrap();
    assert_eq!(bits(&a.flows), bits(&b.flows));
    assert_eq!(bits(&a.npv), bits(&b.npv));
    assert_eq!(bits(&a.moic), bits(&b.moic));
    assert_eq!(a.mean_by_deal, b.mean_by_deal);
    same_returns(&a.irr, &b.irr);
    assert_eq!(a.irr_by_deal.len(), b.irr_by_deal.len());
    for (x, y) in a.irr_by_deal.iter().zip(&b.irr_by_deal) {
        same_returns(x, y);
    }
    assert!(matches!(
        book.cashflows_observed(0.05, &irr, Some(&cancel_at(256))),
        Err(Error::Cancelled)
    ));
}
