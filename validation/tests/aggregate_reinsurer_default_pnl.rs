//! The reinsurance bad debt row of the P&L ledger (`[reinsurer-default-pnl]`,
//! `docs/design/pnl.md` decision 9): a [`Book`] placed with a [`Panel`]
//! books the panel's expected credit loss at each atom of the gross source.
//!
//! The gross loss is the reference's lognormal on equal-probability quantile
//! atoms, so the row's mean is a quadrature of the closed form
//! `E[(1 - R) (E - C)^+ p(U)]` that `reinsurer_default.csv` holds (the
//! exposure at each cell's midpoint, the factor's probability of default
//! averaged exactly over the cell). The quadrature converges as the cells
//! narrow; the finest grid matches the reference to `1e-7` relative. The
//! ledger's identities (legs to group results, group results to the running
//! nets, the grand result and the total impact) hold at every atom and in
//! every scenario column to `1e-12`.
//!
//! On a walk or a peel the row is split into each cover's `<cover> bad
//! debt` leg (#1221), whose own checks are in
//! `aggregate_reinsurer_default_pnl_layers.rs`; here the legs are summed.

use prospicio_aggregate::pnl::{Group, Layout, Leg, Book, Expense, Face, LADDER, Ledger, LegKind, RowKind, Side, Source};
use prospicio_aggregate::{Layer, Panel, Reinsurer, Tower};
use prospicio_math::special::norm_quantile;
use prospicio_prob::KeyValue;
use prospicio_validation::{Case, reference};

/// The tower's layers, as the generator names them.
const LAYERS: [&str; 2] = ["A", "B"];
/// The bad debt row's label.
const BAD_DEBT: &str = "reinsurance bad debt";
/// Every face the builders lay a tower out in.
const FACES: [Face; 4] = [
    Face::Consolidated,
    Face::Walk,
    Face::PeelTopDown,
    Face::PeelBottomUp,
];

/// `n` equal-probability atoms of the reference's lognormal gross loss, at
/// the midpoints of their rank cells.
fn gross(case: &Case, n: usize) -> Source {
    let (meanlog, sdlog) = (case.param("params", "meanlog"), case.param("params", "sdlog"));
    let values = (0..n)
        .map(|i| (meanlog + sdlog * norm_quantile((i as f64 + 0.5) / n as f64)).exp())
        .collect();
    Source::new(values, vec![1.0 / n as f64; n]).unwrap()
}

/// The reference's two layers, each bought for a premium with a flat
/// ceding commission so every leg kind is on the ledger.
fn tower(case: &Case) -> Tower {
    Tower::new(
        LAYERS
            .iter()
            .map(|&l| {
                let (limit, attach) = (
                    case.param("params", &format!("limit_{l}")),
                    case.param("params", &format!("attach_{l}")),
                );
                Layer::xol(l, limit, attach)
                    .unwrap()
                    .deposit_premium(2.0)
                    .unwrap()
                    .ceding_commission(0.1)
                    .unwrap()
            })
            .collect(),
    )
    .unwrap()
}

/// The case's panel, from its `params`.
fn panel(case: &Case) -> Panel {
    let at = |name: &str| case.param("params", name);
    let names: Vec<String> = (1..=at("reinsurers") as usize)
        .map(|k| format!("R{k}"))
        .collect();
    let reinsurers = names
        .iter()
        .map(|r| {
            Reinsurer::new(r, at(&format!("p_{r}")), at(&format!("rec_{r}")))
                .unwrap()
                .collateral(at(&format!("col_{r}")))
                .unwrap()
                .correlation(at(&format!("rho_{r}")))
                .unwrap()
        })
        .collect();
    let mut panel = Panel::new(reinsurers).unwrap();
    for r in &names {
        for l in LAYERS {
            let line = at(&format!("line_{r}_{l}"));
            if line > 0.0 {
                panel = panel.line(r, l, line).unwrap();
            }
        }
    }
    panel
}

fn book() -> Book {
    Book::new("Book", 40.0)
        .expense(Expense::premium(0.1))
        .expense(Expense::loss(0.05))
}

/// The bad debt legs, label and signed values (negative): the
/// consolidated face's one row, or each cover's `<cover> bad debt` leg on a
/// walk or a peel.
fn debt_legs(l: &Ledger) -> Vec<(String, Vec<f64>)> {
    l.rows()
        .iter()
        .filter(|r| {
            matches!(r.kind, RowKind::Leg { .. })
                && (r.label == BAD_DEBT || r.label.ends_with(" bad debt"))
        })
        .map(|r| {
            assert_eq!(r.leg_kind, Some(LegKind::Loss), "{}", r.label);
            (r.label.clone(), r.values().to_vec())
        })
        .collect()
}

/// The panel's bad debt at each atom (positive, the expected credit loss):
/// the sum of its legs.
fn bad_debt(l: &Ledger) -> Vec<f64> {
    let legs = debt_legs(l);
    assert!(!legs.is_empty(), "no bad debt leg");
    (0..l.probs().len())
        .map(|k| -legs.iter().map(|(_, v)| v[k]).sum::<f64>())
        .collect()
}

fn mean(values: &[f64], probs: &[f64]) -> f64 {
    values.iter().zip(probs).map(|(v, p)| v * p).sum()
}

fn close(a: f64, b: f64, scale: f64, what: &str) {
    assert!(
        (a - b).abs() <= 1e-12 * (1.0 + scale),
        "{what}: {a} against {b}"
    );
}

/// The ledger's identities on one column of cells, `v[i]` row `i`'s.
fn foots(l: &Ledger, v: &[f64], what: &str) {
    let rows = l.rows();
    let scale: f64 = v.iter().map(|x| x.abs()).sum();
    let legs = |keep: &dyn Fn(usize, Side) -> bool| -> f64 {
        rows.iter()
            .zip(v)
            .filter_map(|(r, x)| match r.kind {
                RowKind::Leg { group, side, .. } if keep(group, side) => Some(*x),
                _ => None,
            })
            .sum()
    };
    let results: Vec<(usize, f64)> = rows
        .iter()
        .zip(v)
        .filter_map(|(r, x)| match r.kind {
            RowKind::GroupResult(g) => Some((g, *x)),
            _ => None,
        })
        .collect();
    let result_of = |g: usize| results.iter().find(|(h, _)| *h == g).map(|(_, x)| *x).unwrap();
    for (r, &x) in rows.iter().zip(v) {
        let want = match r.kind {
            RowKind::GroupResult(g) => legs(&|h, _| h == g),
            RowKind::GroupTotal { group, side } => legs(&|h, s| h == group && s == side),
            RowKind::GrandTotal(side) => legs(&|_, s| s == side),
            RowKind::RunningNet(g) => results.iter().filter(|(h, _)| *h <= g).map(|(_, x)| x).sum(),
            RowKind::GrandResult => results.iter().map(|(_, x)| x).sum(),
            RowKind::TotalImpact => results.iter().map(|(_, x)| x).sum::<f64>() - result_of(0),
            _ => continue,
        };
        close(x, want, scale, &format!("{what}, {}", r.label));
    }
    close(
        v[rows.iter().position(|r| std::ptr::eq(r, l.result())).unwrap()],
        results.iter().map(|(_, x)| x).sum(),
        scale,
        &format!("{what}, the result"),
    );
}

/// Every atom and every scenario column of `l` foots.
fn foots_everywhere(l: &Ledger, what: &str) {
    for k in 0..l.probs().len() {
        let v: Vec<f64> = l.rows().iter().map(|r| r.values()[k]).collect();
        foots(l, &v, &format!("{what}, atom {k}"));
    }
    for q in LADDER {
        foots(l, &l.scenarios(q).unwrap(), &format!("{what}, kappa {q}"));
    }
}

/// The row's mean over a fine grid matches the reference's closed-form
/// expected credit loss for every case, with and without the factor, and
/// the error shrinks as the grid refines.
#[test]
fn the_bad_debt_matches_the_closed_forms() {
    let cases = reference("reinsurer_default.csv");
    let mut checked = 0;
    for case in &cases {
        if case.get("quantity") != "credit_loss_mean" {
            continue;
        }
        let arg = case.get("arg");
        let total = case.param("params", "reinsurers") as usize;
        // The row is the panel's total: a one-reinsurer case's `R1`, or a
        // panel's `total`.
        if !(arg == "total" || (total == 1 && arg == "R1")) {
            continue;
        }
        let want = case.number("expected").unwrap();
        let tower = tower(case);
        let book = book().panel(panel(case));
        let mut errors = Vec::new();
        for n in [2_000, 20_000, 200_000] {
            let source = gross(case, n);
            let l = book.ledger(&source, Some(&tower), Face::Walk).unwrap();
            errors.push((mean(&bad_debt(&l), l.probs()) - want).abs() / want);
        }
        let name = case.get("distribution");
        assert!(errors[2] < 1e-7, "{name}: relative errors {errors:?}");
        assert!(
            errors[2] <= errors[0],
            "{name}: the quadrature does not converge, {errors:?}"
        );
        checked += 1;
    }
    // a_independent, b_collateral, c_two_reinsurers, d_factor, d_independent.
    assert_eq!(checked, 5);
}

/// Every face books the same bad debt and the same margin at every atom,
/// the margin is the no-panel margin less the bad debt, every other row is
/// the no-panel ledger's bit for bit, and every identity foots at every
/// atom and in every scenario column.
#[test]
fn the_bad_debt_foots_on_every_face() {
    let cases = reference("reinsurer_default.csv");
    for name in ["c_two_reinsurers", "d_factor"] {
        let case = cases
            .iter()
            .find(|c| c.get("distribution") == name)
            .unwrap();
        let tower = tower(case);
        let source = gross(case, 400);
        let with = book().panel(panel(case));
        let consolidated = with.ledger(&source, Some(&tower), Face::Consolidated).unwrap();
        let reference_debt = bad_debt(&consolidated);
        assert!(reference_debt.iter().any(|&d| d > 0.0), "{name}: no bad debt");
        for face in FACES {
            let what = format!("{name}, {}", face.name());
            let l = with.ledger(&source, Some(&tower), face).unwrap();
            let without = book().ledger(&source, Some(&tower), face).unwrap();
            assert!(l.validation().is_empty(), "{what}: no leg has a step");
            foots_everywhere(&l, &what);
            let debt = bad_debt(&l);
            for k in 0..debt.len() {
                close(debt[k], reference_debt[k], reference_debt[k], &what);
                close(
                    l.result().values()[k],
                    consolidated.result().values()[k],
                    consolidated.result().values()[k].abs(),
                    &format!("{what}, margin at {k}"),
                );
                close(
                    l.result().values()[k],
                    without.result().values()[k] - debt[k],
                    without.result().values()[k].abs(),
                    &format!("{what}, margin less bad debt at {k}"),
                );
            }
            for r in without.rows() {
                if matches!(r.kind, RowKind::Leg { .. }) {
                    assert_eq!(
                        l.row(&r.label).unwrap().values(),
                        r.values(),
                        "{what}: {}",
                        r.label
                    );
                }
            }
        }
    }
}

/// The panel's row in hand-checkable cases: no default leaves the ledger's
/// margin as it was, a certain default loses `(1 - R)(E - C)^+` at each
/// atom, and one collateral nets one reinsurer's exposure across both
/// layers.
#[test]
fn the_bad_debt_at_each_atom() {
    let source = Source::new(
        vec![5.0, 20.0, 30.0, 45.0, 60.0, 90.0],
        vec![0.3, 0.2, 0.2, 0.15, 0.1, 0.05],
    )
    .unwrap();
    let tower = Tower::new(vec![
        Layer::xol("A", 20.0, 15.0).unwrap().deposit_premium(2.0).unwrap(),
        Layer::xol("B", 40.0, 35.0).unwrap().deposit_premium(1.0).unwrap(),
    ])
    .unwrap();
    let ceded = |x: f64| ((x - 15.0).clamp(0.0, 20.0), (x - 35.0).clamp(0.0, 40.0));
    let one = |p: f64, collateral: f64, rho: f64| {
        let r = Reinsurer::new("R", p, 0.4)
            .unwrap()
            .collateral(collateral)
            .unwrap()
            .correlation(rho)
            .unwrap();
        Panel::new(vec![r])
            .unwrap()
            .line("R", "A", 0.6)
            .unwrap()
            .line("R", "B", 0.3)
            .unwrap()
    };
    // A second reinsurer takes the rest of each layer and never defaults.
    let with_rest = |p: f64, collateral: f64, rho: f64| {
        let r = Reinsurer::new("R", p, 0.4)
            .unwrap()
            .collateral(collateral)
            .unwrap()
            .correlation(rho)
            .unwrap();
        let safe = Reinsurer::new("S", 0.0, 0.0).unwrap();
        Panel::new(vec![r, safe])
            .unwrap()
            .line("R", "A", 0.6)
            .unwrap()
            .line("R", "B", 0.3)
            .unwrap()
            .line("S", "A", 0.4)
            .unwrap()
            .line("S", "B", 0.7)
            .unwrap()
    };
    let without = book().ledger(&source, Some(&tower), Face::Walk).unwrap();

    // p = 0: the row is 0 at every atom and the margin is the same.
    for p in [with_rest(0.0, 0.0, 0.5), with_rest(0.0, 3.0, 0.0)] {
        let l = book().panel(p).ledger(&source, Some(&tower), Face::Walk).unwrap();
        assert!(bad_debt(&l).iter().all(|&d| d == 0.0));
        assert_eq!(l.result().values(), without.result().values());
        foots_everywhere(&l, "p = 0");
    }

    // p = 1, at any correlation: (1 - R)(0.6 X_A + 0.3 X_B - C)^+ exactly.
    for (collateral, rho) in [(0.0, 0.0), (4.0, 0.0), (4.0, 0.7)] {
        let l = book()
            .panel(with_rest(1.0, collateral, rho))
            .ledger(&source, Some(&tower), Face::Walk)
            .unwrap();
        let got = bad_debt(&l);
        for (k, &x) in source.values().iter().enumerate() {
            let (a, b) = ceded(x);
            let want = 0.6 * (0.6 * a + 0.3 * b - collateral).max(0.0);
            close(got[k], want, want, &format!("p = 1, C = {collateral}, at {x}"));
        }
        foots_everywhere(&l, "p = 1");
    }

    // Independent: p (1 - R)(E - C)^+, the collateral netted once across
    // both layers (not per layer).
    let l = book()
        .panel(one(0.2, 5.0, 0.0))
        .ledger(&source, Some(&tower), Face::Walk);
    // The lines of "one" do not sum to 1 on either layer: refused.
    assert!(l.is_err());
    let l = book()
        .panel(with_rest(0.2, 5.0, 0.0))
        .ledger(&source, Some(&tower), Face::Walk)
        .unwrap();
    let got = bad_debt(&l);
    for (k, &x) in source.values().iter().enumerate() {
        let (a, b) = ceded(x);
        let want = 0.2 * 0.6 * (0.6 * a + 0.3 * b - 5.0).max(0.0);
        let per_layer = 0.2 * 0.6 * ((0.6 * a - 5.0).max(0.0) + (0.3 * b - 5.0).max(0.0));
        close(got[k], want, want, &format!("collateral at {x}"));
        if x == 90.0 {
            assert!(want > per_layer, "the collateral is netted once");
        }
    }

    // With the factor the probability of default rises with the gross loss,
    // and its mean over the atoms is still p: at a constant exposure the
    // row's mean is p (1 - R) E.
    let flat = Source::new(vec![50.0, 60.0, 70.0, 80.0], vec![0.4, 0.3, 0.2, 0.1]).unwrap();
    let whole = Tower::new(vec![
        Layer::xol("A", 20.0, 15.0).unwrap(),
        Layer::xol("B", 40.0, 35.0).unwrap(),
    ])
    .unwrap();
    let l = book()
        .panel(
            Panel::new(vec![
                Reinsurer::new("R", 0.1, 0.4)
                    .unwrap()
                    .correlation(0.5)
                    .unwrap(),
            ])
            .unwrap()
            .line("R", "A", 1.0)
            .unwrap(),
        )
        .ledger(&flat, Some(&whole), Face::Walk)
        .unwrap();
    let got = bad_debt(&l);
    // Layer A is exhausted at every atom: E = 20.
    let p: Vec<f64> = got.iter().map(|d| d / (0.6 * 20.0)).collect();
    assert!(p.windows(2).all(|w| w[0] < w[1]), "{p:?}");
    close(mean(&p, l.probs()), 0.1, 0.1, "the mean probability of default");
}

/// What a panel cannot be booked on.
#[test]
fn a_panel_is_refused_where_it_cannot_apply() {
    let source = Source::new(vec![10.0, 40.0], vec![0.5, 0.5]).unwrap();
    let tower = Tower::new(vec![Layer::xol("A", 20.0, 15.0).unwrap()]).unwrap();
    let panel = Panel::new(vec![Reinsurer::new("R", 0.1, 0.4).unwrap()])
        .unwrap()
        .line("R", "A", 1.0)
        .unwrap();
    let with = book().panel(panel.clone());
    // No tower: nothing to default on.
    assert!(with.ledger(&source, None, Face::Walk).is_err());
    // A driver ranks simulated years, not the source's atoms.
    for d in [vec![1.0, 2.0], vec![1.0, 2.0, 3.0]] {
        let driven = book().panel(panel.clone().driver(d).unwrap());
        assert!(driven.ledger(&source, Some(&tower), Face::Walk).is_err());
    }
    // A line on a layer the tower does not have.
    let stray = Panel::new(vec![Reinsurer::new("R", 0.1, 0.4).unwrap()])
        .unwrap()
        .line("R", "Z", 1.0)
        .unwrap();
    assert!(
        book()
            .panel(stray)
            .ledger(&source, Some(&tower), Face::Walk)
            .is_err()
    );
    // A name both towers use is ambiguous for a line on the occurrence
    // ledger.
    let joint = Source::joint(vec![10.0, 40.0], vec![0.0, 20.0], vec![0.5, 0.5]).unwrap();
    assert!(
        with.occurrence_ledger(&joint, &tower, Some(&tower), Face::Walk)
            .is_err()
    );
}

/// The row counts in the ratios' `L` and leaves the card whole, and the
/// `All aggregate` span of a peel holds the covers' bad debt legs.
#[test]
fn the_bad_debt_in_the_views() {
    let cases = reference("reinsurer_default.csv");
    let case = cases
        .iter()
        .find(|c| c.get("distribution") == "c_two_reinsurers")
        .unwrap();
    let tower = tower(case);
    let source = gross(case, 400);
    for face in [Face::Walk, Face::PeelTopDown, Face::Consolidated] {
        let l = book()
            .panel(panel(case))
            .ledger(&source, Some(&tower), face)
            .unwrap();
        let without = book().ledger(&source, Some(&tower), face).unwrap();
        let debt = mean(&bad_debt(&l), l.probs());
        let (with_r, without_r) = (l.ratios(), without.ratios());
        let (a, b) = (with_r.last().unwrap(), without_r.last().unwrap());
        let what = face.name();
        close(a.l - b.l, debt, b.l.abs(), &format!("{what}: L"));
        close(a.m - b.m, -debt, b.m.abs(), &format!("{what}: M"));
        close(a.p, b.p, b.p.abs(), &format!("{what}: P"));
        assert!(with_r.iter().all(|r| r.l.is_finite() && r.m.is_finite()));
        let card = l.card().unwrap();
        assert!(!card.is_empty());
        if face == Face::PeelTopDown {
            let span = |l: &Ledger| -> Vec<Vec<f64>> {
                l.rows()
                    .iter()
                    .filter(|r| matches!(r.kind, RowKind::SpanResult(_)))
                    .map(|r| r.values().to_vec())
                    .collect()
            };
            // The span holds every cover, and with them their bad debt.
            let (with_span, without_span) = (span(&l), span(&without));
            assert_eq!(with_span.len(), 1);
            let debt = bad_debt(&l);
            for k in 0..debt.len() {
                let want = without_span[0][k] - debt[k];
                close(with_span[0][k], want, want.abs(), &format!("span at {k}"));
            }
        }
    }
}

/// A ledger built by hand from simulated credit losses: `Panel::apply`'s
/// `credit_loss` by layer as a contra-recovery leg in each cover's group
/// foots everywhere, and the cover's net recovery is its `recovered`.
#[test]
fn a_hand_built_ledger_of_simulated_credit_losses() {
    let cases = reference("reinsurer_default.csv");
    let case = cases
        .iter()
        .find(|c| c.get("distribution") == "c_two_reinsurers")
        .unwrap();
    let source = gross(case, 2_000);
    let tower = tower(case);
    let years = tower.apply_annual(source.values()).unwrap();
    let after = panel(case).apply(&years, 7).unwrap();
    let column = |kind: &str, layer: &str| -> Vec<f64> {
        let j = after
            .component_index(&vec![KeyValue::from(kind), KeyValue::from(layer)])
            .unwrap();
        (0..after.n_sims()).map(|i| after.row(i).unwrap()[j]).collect()
    };
    let mut groups = vec![
        Group::sell("Book")
            .consideration(Leg::constant("Premium", 40.0).kind(LegKind::Premium))
            .obligation(Leg::of("Loss", |x| x).kind(LegKind::Loss)),
    ];
    for l in LAYERS {
        let credit = column("credit_loss", l);
        assert!(credit.iter().any(|&c| c > 0.0), "{l}: no default drawn");
        groups.push(
            Group::buy(l)
                .consideration(Leg::constant(format!("{l} premium"), 2.0).kind(LegKind::Premium))
                .obligation(Leg::values(format!("{l} recovery"), column("ceded", l)).kind(LegKind::Recovery))
                .obligation(
                    Leg::values(format!("{l} bad debt"), credit.iter().map(|c| -c).collect())
                        .kind(LegKind::Loss),
                ),
        );
    }
    let ledger = Ledger::new(&source, groups, Layout::new("simulated")).unwrap();
    foots_everywhere(&ledger, "simulated");
    for l in LAYERS {
        let recovered = column("recovered", l);
        let (rec, debt) = (
            ledger.row(&format!("{l} recovery")).unwrap().values(),
            ledger.row(&format!("{l} bad debt")).unwrap().values(),
        );
        for k in 0..recovered.len() {
            close(rec[k] + debt[k], recovered[k], recovered[k], &format!("{l} at {k}"));
        }
    }
}
