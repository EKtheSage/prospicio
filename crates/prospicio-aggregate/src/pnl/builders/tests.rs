use super::*;

fn gross() -> Source {
    Source::new(
        vec![2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
        vec![0.25, 0.3, 0.09, 0.2, 0.12, 0.04],
    )
    .unwrap()
}

/// Every spelling Python, R or Excel took before #956 still resolves, and
/// the canonical name round-trips.
#[test]
fn face_names_cover_every_front_end() {
    for name in ["peel-top-down", "top-down", "Top_Down", " peel top down "] {
        assert_eq!(Face::from_name(name), Some(Face::PeelTopDown), "{name}");
    }
    for name in ["peel-bottom-up", "bottom-up", "BOTTOM UP"] {
        assert_eq!(Face::from_name(name), Some(Face::PeelBottomUp), "{name}");
    }
    assert_eq!(Face::from_name("Walk"), Some(Face::Walk));
    assert_eq!(Face::from_name("sideways"), None);
    for &(_, f) in Face::NAMES {
        assert_eq!(Face::from_name(f.name()), Some(f));
    }
}

#[test]
fn expense_names_follow_aggregate() {
    let book = Book::new("B", 10.0)
        .expense(Expense::premium(0.1))
        .expense(Expense::loss(0.05))
        .expense(Expense::fixed(1.0))
        .expense(Expense::premium(0.02));
    let l = book.ledger(&gross(), None, Face::Consolidated).unwrap();
    for label in [
        "premium expense",
        "loss expense",
        "fixed expense",
        "premium expense (2)",
    ] {
        assert!(l.row(label).is_some(), "{label}");
    }
    let mixed = Book::new("B", 10.0)
        .expense(Expense::premium(0.1).and(ExpenseBasis::Loss, 0.05))
        .ledger(&gross(), None, Face::Consolidated)
        .unwrap();
    assert!((mixed.row("expense").unwrap().mean() + 1.19).abs() < 1e-12);
}

#[test]
fn consolidated_loss_expense_at_each_atom() {
    let book = Book::new("B", 10.0).expense(Expense::loss(0.1));
    let cover = Tower::new(vec![
        Layer::stop_loss("SL", 3.0, 5.0)
            .unwrap()
            .deposit_premium(1.0)
            .unwrap(),
    ])
    .unwrap();
    let c = book
        .ledger(&gross(), Some(&cover), Face::Consolidated)
        .unwrap();
    let w = book.ledger(&gross(), Some(&cover), Face::Walk).unwrap();
    // The consolidated margin is the walk's net margin at every level.
    for q in [0.01, 0.25, 0.5, 0.9, 0.99] {
        let (a, b) = (
            c.result().quantile(q).unwrap(),
            w.result().quantile(q).unwrap(),
        );
        assert!((a - b).abs() < 1e-12, "{q}: {a} {b}");
    }
    assert!((c.result().sd() - w.result().sd()).abs() < 1e-12);
    // At the expected loss: the same mean, a constant leg.
    let m = book
        .clone()
        .expense_at_expected_loss()
        .ledger(&gross(), Some(&cover), Face::Consolidated)
        .unwrap();
    assert!((m.result().mean() - c.result().mean()).abs() < 1e-12);
    assert_eq!(m.row("expense").unwrap().sd(), 0.0);
    assert!(c.row("expense").unwrap().sd() > 0.0);
}

/// The cedant's ledger books a deal's commission, on its sections'
/// loss ratio together, with the cover that buys its last section:
/// two 50% quota shares in one deal are one 100% quota share with the
/// deal's scale as its own.
#[test]
fn a_deal_commission_is_booked_with_its_last_section() {
    let scale = vec![(0.35, 0.3), (0.15, 0.9)];
    let half = |name: &str| {
        Layer::quota_share(name, 0.5)
            .unwrap()
            .premium_rate(1.0, 10.0)
            .unwrap()
    };
    let deal = Tower::new(vec![half("A"), half("B")])
        .unwrap()
        .deal_scale(
            crate::DealScale::new("deal", ["A", "B"])
                .unwrap()
                .sliding_scale(scale.clone())
                .unwrap()
                .brokerage(0.02)
                .unwrap(),
        )
        .unwrap();
    let whole = Tower::new(vec![
        Layer::quota_share("QS", 1.0)
            .unwrap()
            .premium_rate(1.0, 10.0)
            .unwrap()
            .sliding_scale(scale)
            .unwrap(),
    ])
    .unwrap();
    let book = Book::new("B", 10.0);
    let walk = book.ledger(&gross(), Some(&deal), Face::Walk).unwrap();
    // At each atom, the commission apply_annual gives the deal.
    let sims = deal.apply_annual(gross().values()).unwrap();
    let key = vec!["ceding_commission".into(), "deal".into()];
    let expected = prospicio_prob::Empirical::draws(&sims.marginal(&key).unwrap()).to_vec();
    let row = walk.row("deal commission").unwrap();
    assert!(
        row.values()
            .iter()
            .zip(&expected)
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    assert!(row.values()[0] != row.values()[5]);
    // Brokerage comes out of what the reinsurer receives: not booked.
    assert!(walk.rows().iter().all(|r| !r.label.contains("brokerage")));
    // The peel books it on the last section too; every face agrees.
    let w = book.ledger(&gross(), Some(&whole), Face::Walk).unwrap();
    for face in [
        Face::Walk,
        Face::PeelTopDown,
        Face::PeelBottomUp,
        Face::Consolidated,
    ] {
        let l = book.ledger(&gross(), Some(&deal), face).unwrap();
        for q in [0.01, 0.3, 0.6, 0.99] {
            let (a, b) = (
                l.result().quantile(q).unwrap(),
                w.result().quantile(q).unwrap(),
            );
            assert!((a - b).abs() < 1e-12, "{face:?} {q}: {a} {b}");
        }
    }
}

#[test]
fn built_where_aggregate_refuses() {
    // A walk over a retro book: the one gross group (aggregate's xpnl
    // refuses retro; prospicio's walk has nothing to walk through).
    let retro = Book::new("R", 2.0)
        .retro(LossSensitivePremium::new(2.0, 1.1, Some(3.0), Some(9.0)).unwrap());
    let w = retro.ledger(&gross(), None, Face::Walk).unwrap();
    let c = retro.ledger(&gross(), None, Face::Consolidated).unwrap();
    assert!((w.result().mean() - c.result().mean()).abs() < 1e-12);
    // A peel of a single reinstated occurrence layer is its walk.
    let joint = Source::joint(
        vec![2.0, 4.0, 6.0],
        vec![1.0, 2.0, 4.0],
        vec![0.5, 0.3, 0.2],
    )
    .unwrap();
    let occ = Tower::new(vec![
        Layer::xol("XL", 2.0, 2.0)
            .unwrap()
            .paid_reinstatements(1.0, vec![1.0])
            .unwrap(),
    ])
    .unwrap();
    let b = Book::new("B", 10.0);
    let walk = b.occurrence_ledger(&joint, &occ, None, Face::Walk).unwrap();
    let peel = b
        .occurrence_ledger(&joint, &occ, None, Face::PeelTopDown)
        .unwrap();
    assert_eq!(walk.rows().len(), peel.rows().len());
    for (r, s) in walk.rows().iter().zip(peel.rows()) {
        assert_eq!(r.label, s.label);
        assert!((r.mean() - s.mean()).abs() < 1e-12);
    }
}

#[test]
fn stitched_peel() {
    use prospicio_prob::Poisson;
    let sev = Grid::new(1.0, vec![0.0, 0.4, 0.3, 0.0, 0.2, 0.0, 0.1]).unwrap();
    let occ = Tower::new(vec![
        Layer::xol("a", 1.0, 1.0)
            .unwrap()
            .deposit_premium(1.0)
            .unwrap(),
        Layer::xol("b", 2.0, 2.0)
            .unwrap()
            .deposit_premium(1.0)
            .unwrap(),
    ])
    .unwrap();
    let n = Poisson::new(2.0).unwrap();
    let book = Book::new("S", 20.0);
    let peel = book
        .occurrence_peel(&n, &sev, &occ, None, Face::PeelBottomUp, 64)
        .unwrap();
    assert!(peel.is_stitched());
    // The mean column foots: the grand result is the gross less the net
    // cost of the covers.
    let gross = peel.row("Gross result").unwrap().mean();
    let grand = peel.result().mean();
    let covers: f64 = ["a result", "b result"]
        .iter()
        .map(|l| peel.row(l).unwrap().mean())
        .sum();
    assert!((grand - gross - covers).abs() < 1e-9);
    assert!(peel.scenarios(0.5).is_err());
    assert!(peel.extend(&peel, Layout::new("x")).is_err());
    let impact = peel.row("total impact").unwrap();
    assert!(impact.is_delta());
    assert!(
        (impact.sd() - (peel.result().sd() - peel.row("Gross result").unwrap().sd())).abs() < 1e-15
    );
    // Refusals: a walk, fixed terms only on the occurrence layers.
    assert!(
        book.occurrence_peel(&n, &sev, &occ, None, Face::Walk, 64)
            .is_err()
    );
    let capped = Tower::new(vec![
        Layer::xol("a", 1.0, 1.0)
            .unwrap()
            .aggregate_limit(2.0)
            .unwrap(),
    ])
    .unwrap();
    assert!(
        book.occurrence_peel(&n, &sev, &capped, None, Face::PeelTopDown, 64)
            .is_err()
    );
    assert!(
        book.occurrence_peel(&n, &sev, &occ, None, Face::PeelTopDown, 4)
            .is_err()
    );
}

#[test]
fn occurrence_refusals() {
    let book = Book::new("B", 10.0);
    let occ = Tower::new(vec![Layer::xol("a", 1.0, 1.0).unwrap()]).unwrap();
    // Not a joint source.
    assert!(
        book.occurrence_ledger(&gross(), &occ, None, Face::Walk)
            .is_err()
    );
    let joint = Source::joint(vec![2.0, 4.0], vec![1.0, 2.0], vec![0.5, 0.5]).unwrap();
    assert!(
        book.occurrence_ledger(&joint, &occ, None, Face::Walk)
            .is_ok()
    );
    // Annual terms on a single occurrence layer apply to the joint's
    // annual cession; on a tier of several they cannot.
    let capped = Layer::xol("a", 1.0, 1.0)
        .unwrap()
        .aggregate_limit(1.5)
        .unwrap();
    let one = Tower::new(vec![capped.clone()]).unwrap();
    let l = book
        .occurrence_ledger(&joint, &one, None, Face::Walk)
        .unwrap();
    // Ceded 1 and 2, capped at 1.5: a recovery of 1.25.
    assert!((l.row("a recovery").unwrap().mean() - 1.25).abs() < 1e-12);
    let annual = Tower::new(vec![capped, Layer::xol("b", 2.0, 2.0).unwrap()]).unwrap();
    assert!(
        book.occurrence_ledger(&joint, &annual, None, Face::Walk)
            .is_err()
    );
    // A peel through two occurrence layers.
    let two = Tower::new(vec![
        Layer::xol("a", 1.0, 1.0).unwrap(),
        Layer::xol("b", 2.0, 2.0).unwrap(),
    ])
    .unwrap();
    assert!(
        book.occurrence_ledger(&joint, &two, None, Face::Walk)
            .is_ok()
    );
    assert!(
        book.occurrence_ledger(&joint, &two, None, Face::PeelTopDown)
            .is_err()
    );
}

#[test]
fn refusals() {
    let book = Book::new("B", 10.0);
    assert!(book.ledger(&gross(), None, Face::PeelTopDown).is_err());
    let pc = Layer::stop_loss("SL", 3.0, 5.0)
        .unwrap()
        .deposit_premium(1.0)
        .unwrap()
        .profit_commission(0.2, 0.1)
        .unwrap();
    let t = Tower::new(vec![pc]).unwrap();
    assert!(book.ledger(&gross(), Some(&t), Face::Walk).is_ok());
    // Reinstatement premiums, and retro with a cover.
    let reinstated = Layer::xol("XL", 2.0, 2.0)
        .unwrap()
        .paid_reinstatements(1.0, vec![1.0])
        .unwrap();
    let r = Tower::new(vec![reinstated]).unwrap();
    assert!(book.ledger(&gross(), Some(&r), Face::Walk).is_err());
    let retro = Book::new("R", 2.0)
        .retro(LossSensitivePremium::new(2.0, 1.1, Some(3.0), Some(9.0)).unwrap());
    assert!(retro.ledger(&gross(), Some(&t), Face::Walk).is_err());
    let plain = retro.ledger(&gross(), None, Face::Consolidated).unwrap();
    assert!((plain.row("Premium").unwrap().mean() - 6.108).abs() < 1e-12);
    assert!(derive_premium(1.0, &[Expense::loss(0.1)]).is_err());
    assert!(derive_premium(1.0, &[Expense::premium(1.0)]).is_err());
}

/// Ties share one interval of ranks, unsorted atoms get their own, and the
/// intervals partition [0, 1].
#[test]
fn rank_bounds_share_ties() {
    let b = rank_bounds(&[3.0, 1.0, 3.0, 2.0], &[0.25, 0.25, 0.25, 0.25]);
    assert_eq!(b, vec![(0.5, 1.0), (0.0, 0.25), (0.5, 1.0), (0.25, 0.5)]);
}

/// The factor's probability of default averaged over a rank interval is
/// the midpoint-rule integral of `p(u)` over it, the widths-weighted
/// averages over a partition sum to `p`, and they rise with the rank.
#[test]
fn the_default_given_rank_averages_the_factor() {
    let (p, rho) = (0.1_f64, 0.5_f64);
    let q = norm_quantile(p);
    let given = |u: f64| norm_cdf((q + rho.sqrt() * norm_quantile(u)) / (1.0 - rho).sqrt());
    for (lo, hi) in [(0.2, 0.3), (0.9, 0.95), (0.0, 0.01), (0.99, 1.0)] {
        let n = 200_000;
        let h = (hi - lo) / n as f64;
        let quad: f64 = (0..n)
            .map(|i| given(lo + (i as f64 + 0.5) * h))
            .sum::<f64>()
            / n as f64;
        let got = default_given_rank(p, q, rho, lo, hi);
        assert!(
            (got - quad).abs() < 1e-6 * quad.max(1e-3),
            "({lo}, {hi}]: {got} vs {quad}"
        );
    }
    let cuts = [0.0, 0.1, 0.35, 0.5, 0.8, 0.97, 0.999, 1.0];
    let averages: Vec<f64> = cuts
        .windows(2)
        .map(|w| default_given_rank(p, q, rho, w[0], w[1]))
        .collect();
    let total: f64 = cuts
        .windows(2)
        .zip(&averages)
        .map(|(w, a)| (w[1] - w[0]) * a)
        .sum();
    assert!((total - p).abs() < 1e-14, "{total}");
    assert!(averages.windows(2).all(|w| w[0] < w[1]), "{averages:?}");
    // Without the factor, or at a certain probability, it is p.
    assert_eq!(default_given_rank(p, q, 0.0, 0.2, 0.3), p);
    assert_eq!(default_given_rank(1.0, f64::INFINITY, rho, 0.2, 0.3), 1.0);
    assert_eq!(
        default_given_rank(0.0, f64::NEG_INFINITY, rho, 0.2, 0.3),
        0.0
    );
    // A point interval takes the value at the point.
    assert!((default_given_rank(p, q, rho, 0.5, 0.5) - given(0.5)).abs() < 1e-15);
}

/// A source whose masses sum to less than 1 (an FFT grid that dropped its
/// tail) ranks on the masses it kept: the intervals are each atom's share
/// of the kept mass and still partition [0, 1], so the widths-weighted
/// probabilities of default average to `p`, conditional on the kept grid.
#[test]
fn rank_bounds_normalise_a_truncated_mass() {
    let (values, kept) = ([1.0, 2.0, 3.0, 4.0], [0.3, 0.3, 0.2, 0.1]);
    let b = rank_bounds(&values, &kept);
    let total: f64 = kept.iter().sum();
    let mut below = 0.0;
    for ((lo, hi), p) in b.iter().zip(&kept) {
        assert!((lo - below / total).abs() < 1e-15, "{b:?}");
        below += p;
        assert!((hi - below / total).abs() < 1e-15, "{b:?}");
    }
    assert_eq!(b[3].1, 1.0);
    let (p, rho) = (0.1_f64, 0.5_f64);
    let q = norm_quantile(p);
    let average: f64 = b
        .iter()
        .map(|&(lo, hi)| (hi - lo) * default_given_rank(p, q, rho, lo, hi))
        .sum();
    assert!((average - p).abs() < 1e-14, "{average}");
}

/// A panel's lines on the covers: same-named layers share a line, a line
/// on a layer the covers lack, lines that do not sum to 1, a driver and a
/// name both towers use are refused, and the occurrence tier is one column
/// at a reinsurer's common line.
#[test]
fn panel_lines_on_the_covers() {
    let panel = |lines: &[(&str, &str, f64)]| {
        let mut p = Panel::new(vec![
            crate::Reinsurer::new("R", 0.1, 0.4).unwrap(),
            crate::Reinsurer::new("S", 0.0, 0.0).unwrap(),
        ])
        .unwrap();
        for &(r, l, s) in lines {
            p = p.line(r, l, s).unwrap();
        }
        p
    };
    let full = panel(&[("R", "A", 0.6), ("S", "A", 0.4)]);
    let got = panel_lines(&full, &["A", "B", "A"], 3).unwrap();
    assert_eq!(
        got,
        vec![vec![(0, 0.6), (2, 0.6)], vec![(0, 0.4), (2, 0.4)]]
    );
    // Lines that sum to 1 only to 1e-9 are divided by their sum, as
    // `Panel::apply` divides them.
    let over = panel(&[("R", "A", 0.500_000_000_5), ("S", "A", 0.5)]);
    let total = 0.500_000_000_5 + 0.5;
    assert_eq!(
        panel_lines(&over, &["A"], 1).unwrap(),
        vec![vec![(0, 0.500_000_000_5 / total)], vec![(0, 0.5 / total)]]
    );
    assert!(panel_lines(&panel(&[("R", "Z", 1.0)]), &["A"], 1).is_err());
    assert!(panel_lines(&panel(&[("R", "A", 0.6)]), &["A"], 1).is_err());
    let driven = full.clone().driver(vec![1.0, 2.0]).unwrap();
    assert!(panel_lines(&driven, &["A"], 1).is_err());
    // The ledger's bad debt has no set-off.
    let netted = full
        .clone()
        .setoff(crate::Setoff::per_layer().reinstatement_premiums());
    let e = panel_lines(&netted, &["A"], 1).unwrap_err().to_string();
    assert!(e.contains("set-off"), "{e}");
    // "A" in both towers, with a line on it.
    assert!(panel_lines(&full, &["A", "A"], 1).is_err());

    let agg = Tower::new(vec![Layer::xol("A", 10.0, 5.0).unwrap()]).unwrap();
    let occ = Tower::new(vec![
        Layer::xol("O1", 5.0, 5.0).unwrap(),
        Layer::xol("O2", 10.0, 10.0).unwrap(),
    ])
    .unwrap();
    let even = panel(&[
        ("R", "A", 1.0),
        ("R", "O1", 0.5),
        ("R", "O2", 0.5),
        ("S", "O1", 0.5),
        ("S", "O2", 0.5),
    ]);
    let got = ledger_lines(&even, Some(&occ), Some(&agg)).unwrap();
    assert_eq!(got, vec![vec![(0, 1.0), (1, 0.5)], vec![(1, 0.5)]]);
    let uneven = panel(&[
        ("R", "O1", 0.5),
        ("R", "O2", 0.3),
        ("S", "O1", 0.5),
        ("S", "O2", 0.7),
    ]);
    assert!(ledger_lines(&uneven, Some(&occ), None).is_err());
    // A layer with no share cedes nothing, so its line is not compared.
    let mut dead = occ.clone();
    dead.layers[1].share = 0.0;
    assert!(ledger_lines(&uneven, Some(&dead), None).is_ok());
}
