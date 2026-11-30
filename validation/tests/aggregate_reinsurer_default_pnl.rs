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
//! On a walk or a peel the bad debt is split by cover (#1221), each cover's
//! `<cover> bad debt` leg its share by `reinsurer-default.md` decision (f);
//! the occurrence ledger books it over a joint source, checked by hand and
//! against an event set simulated through the towers and `Panel::apply`,
//! and the stitched peel where it is a fixed multiple of each recovery.

use prospicio_aggregate::pnl::{Group, Layout, Leg, Book, Expense, Face, LADDER, Ledger, LegKind, RowKind, Side, Source};
use prospicio_aggregate::pnl::occurrence_source;
use prospicio_aggregate::{Layer, Panel, Reinsurer, Tower, simulate_events};
use prospicio_math::special::norm_quantile;
use prospicio_prob::{Grid, KeyValue, Lognormal, Poisson, PredictiveDistribution, Provenance};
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

/// One cover's bad debt at each atom (positive).
fn leg_debt(l: &Ledger, cover: &str) -> Vec<f64> {
    let row = l
        .row(&format!("{cover} bad debt"))
        .unwrap_or_else(|| panic!("no bad debt leg for {cover}"));
    row.values().iter().map(|v| -v).collect()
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
            // On a walk or a peel each cover the panel places has its own
            // leg, in its own group.
            if face != Face::Consolidated {
                let legs = debt_legs(&l);
                assert!(legs.iter().all(|(label, _)| label != BAD_DEBT), "{what}");
                assert!(!legs.is_empty(), "{what}");
            }
        }
        // A layer's share does not depend on the order of the peel.
        let (down, up) = (
            with.ledger(&source, Some(&tower), Face::PeelTopDown).unwrap(),
            with.ledger(&source, Some(&tower), Face::PeelBottomUp).unwrap(),
        );
        let (mut down, mut up) = (debt_legs(&down), debt_legs(&up));
        down.sort_by(|a, b| a.0.cmp(&b.0));
        up.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(down, up, "{name}");
    }
}

/// Decision (f) of `reinsurer-default.md` on every atom: a reinsurer's
/// credit loss goes to each layer in proportion to its exposure there, the
/// collateral netted once across the tower, as `Panel::apply` splits a
/// year's; at a certain default the ledger's legs are `Panel::apply`'s
/// credit losses by layer, year by year.
#[test]
fn the_bad_debt_by_layer() {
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
    let panel = |p: f64, collateral: f64, rho: f64| {
        let r = Reinsurer::new("R", p, 0.4)
            .unwrap()
            .collateral(collateral)
            .unwrap()
            .correlation(rho)
            .unwrap();
        let t = Reinsurer::new("T", p, 0.1).unwrap();
        Panel::new(vec![r, t])
            .unwrap()
            .line("R", "A", 0.6)
            .unwrap()
            .line("R", "B", 0.3)
            .unwrap()
            .line("T", "A", 0.4)
            .unwrap()
            .line("T", "B", 0.7)
            .unwrap()
    };
    for (p, collateral) in [(1.0, 4.0), (0.25, 4.0), (0.25, 0.0)] {
        let with = book().panel(panel(p, collateral, 0.0));
        let walk = with.ledger(&source, Some(&tower), Face::Walk).unwrap();
        let down = with.ledger(&source, Some(&tower), Face::PeelTopDown).unwrap();
        let consolidated = with.ledger(&source, Some(&tower), Face::Consolidated).unwrap();
        let (a, b) = (leg_debt(&down, "A"), leg_debt(&down, "B"));
        let total = bad_debt(&consolidated);
        for (k, &x) in source.values().iter().enumerate() {
            let (xa, xb) = ceded(x);
            let (er, et) = (0.6 * xa + 0.3 * xb, 0.4 * xa + 0.7 * xb);
            let (cr, ct) = (
                p * 0.6 * (er - collateral).max(0.0),
                p * 0.9 * et,
            );
            let share = |c: f64, e: f64, s: f64, x: f64| if e > 0.0 { c * s * x / e } else { 0.0 };
            let want_a = share(cr, er, 0.6, xa) + share(ct, et, 0.4, xa);
            let want_b = share(cr, er, 0.3, xb) + share(ct, et, 0.7, xb);
            let what = format!("p = {p}, C = {collateral}, at {x}");
            close(a[k], want_a, want_a, &format!("{what}, A"));
            close(b[k], want_b, want_b, &format!("{what}, B"));
            close(a[k] + b[k], total[k], total[k], &format!("{what}, total"));
            // The walk's one stage holds both layers: its leg is their sum.
            close(bad_debt(&walk)[k], total[k], total[k], &format!("{what}, walk"));
        }
        foots_everywhere(&down, &format!("p = {p}"));
    }
    // At a certain default the expectation is the draw: Panel::apply on the
    // same years books the same credit loss on each layer.
    let p = panel(1.0, 4.0, 0.7);
    let years = tower.apply_annual(source.values()).unwrap();
    let after = p.apply(&years, 11).unwrap();
    let l = book()
        .panel(p)
        .ledger(&source, Some(&tower), Face::PeelBottomUp)
        .unwrap();
    for layer in LAYERS {
        let j = after
            .component_index(&vec![KeyValue::from("credit_loss"), KeyValue::from(layer)])
            .unwrap();
        let legs = leg_debt(&l, layer);
        for (k, leg) in legs.iter().enumerate() {
            let simulated = after.row(k).unwrap()[j];
            close(*leg, simulated, simulated, &format!("{layer} at {k}"));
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
    // The occurrence ledger takes it now; the joint carries the tier's
    // total, so a reinsurer's lines must agree across the tier's layers.
    let joint = Source::joint(vec![10.0, 40.0], vec![0.0, 20.0], vec![0.5, 0.5]).unwrap();
    assert!(with.occurrence_ledger(&joint, &tower, None, Face::Walk).is_ok());
    let two = Tower::new(vec![
        Layer::xol("O1", 5.0, 5.0).unwrap(),
        Layer::xol("O2", 10.0, 10.0).unwrap(),
    ])
    .unwrap();
    let lines = |s1: f64, s2: f64| {
        Panel::new(vec![
            Reinsurer::new("R", 0.1, 0.4).unwrap(),
            Reinsurer::new("S", 0.0, 0.0).unwrap(),
        ])
        .unwrap()
        .line("R", "O1", s1)
        .unwrap()
        .line("R", "O2", s2)
        .unwrap()
        .line("S", "O1", 1.0 - s1)
        .unwrap()
        .line("S", "O2", 1.0 - s2)
        .unwrap()
    };
    let even = book().panel(lines(0.5, 0.5));
    assert!(even.occurrence_ledger(&joint, &two, None, Face::Walk).is_ok());
    let uneven = book().panel(lines(0.5, 0.3));
    assert!(uneven.occurrence_ledger(&joint, &two, None, Face::Walk).is_err());
    // A name both towers use is ambiguous for a line.
    assert!(
        with.occurrence_ledger(&joint, &tower, Some(&tower), Face::Walk)
            .is_err()
    );
}

/// The row counts in the ratios' `L` and leaves the card whole, and the
/// `All aggregate` span of a peel is the covers' alone.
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

/// A two-reinsurer panel on an occurrence tier (`O1`, `O2` at the same
/// line, as the joint source needs) and an aggregate layer `A`; `S` never
/// defaults.
fn tiered_panel(p: f64, collateral: f64, rho: f64) -> Panel {
    let r = Reinsurer::new("R", p, 0.3)
        .unwrap()
        .collateral(collateral)
        .unwrap()
        .correlation(rho)
        .unwrap();
    let s = Reinsurer::new("S", 0.0, 0.0).unwrap();
    Panel::new(vec![r, s])
        .unwrap()
        .line("R", "O1", 0.5)
        .unwrap()
        .line("R", "O2", 0.5)
        .unwrap()
        .line("R", "A", 0.4)
        .unwrap()
        .line("S", "O1", 0.5)
        .unwrap()
        .line("S", "O2", 0.5)
        .unwrap()
        .line("S", "A", 0.6)
        .unwrap()
}

/// Two occurrence layers, each bought for a premium.
fn occurrence_tier() -> Tower {
    Tower::new(vec![
        Layer::xol("O1", 5.0, 5.0).unwrap().deposit_premium(1.0).unwrap(),
        Layer::xol("O2", 10.0, 10.0).unwrap().deposit_premium(0.5).unwrap(),
    ])
    .unwrap()
}

/// The occurrence ledger by hand: at each atom of a joint source the
/// occurrence tier's group carries `c s_O T / E` and the aggregate cover
/// `c s_A A / E`, where `E = s_O T + s_A A` and `c = p (1 - R)(E - C)^+`,
/// on the walk, the peel and (in total) the consolidated face.
#[test]
fn the_occurrence_ledger_by_hand() {
    let gross = vec![0.0, 8.0, 15.0, 25.0, 40.0, 60.0];
    let tier = vec![0.0, 3.0, 8.0, 10.0, 18.0, 10.0];
    let probs = vec![0.3, 0.2, 0.2, 0.15, 0.1, 0.05];
    let joint = Source::joint(gross.clone(), tier.clone(), probs).unwrap();
    let occurrence = Tower::new(vec![Layer::xol("O1", 15.0, 5.0).unwrap()]).unwrap();
    let panel = |p: f64, collateral: f64| {
        Panel::new(vec![
            Reinsurer::new("R", p, 0.4)
                .unwrap()
                .collateral(collateral)
                .unwrap(),
            Reinsurer::new("S", 0.0, 0.0).unwrap(),
        ])
        .unwrap()
        .line("R", "O1", 0.5)
        .unwrap()
        .line("R", "A", 0.6)
        .unwrap()
        .line("S", "O1", 0.5)
        .unwrap()
        .line("S", "A", 0.4)
        .unwrap()
    };
    let aggregate = Tower::new(vec![
        Layer::xol("A", 20.0, 10.0).unwrap().deposit_premium(1.0).unwrap(),
    ])
    .unwrap();
    for (p, collateral) in [(1.0, 3.0), (0.25, 0.0), (0.25, 3.0)] {
        let with = book().panel(panel(p, collateral));
        let ledger = |face: Face| {
            with.occurrence_ledger(&joint, &occurrence, Some(&aggregate), face)
                .unwrap()
        };
        let (walk, peel, consolidated) = (
            ledger(Face::Walk),
            ledger(Face::PeelBottomUp),
            ledger(Face::Consolidated),
        );
        let without = book()
            .occurrence_ledger(&joint, &occurrence, Some(&aggregate), Face::Walk)
            .unwrap();
        let total = bad_debt(&consolidated);
        for (k, (&x, &t)) in gross.iter().zip(&tier).enumerate() {
            let a = ((x - t).max(0.0) - 10.0).clamp(0.0, 20.0);
            let e = 0.5 * t + 0.6 * a;
            let c = p * 0.6 * (e - collateral).max(0.0);
            let (want_o, want_a) = if e > 0.0 {
                (c * 0.5 * t / e, c * 0.6 * a / e)
            } else {
                (0.0, 0.0)
            };
            let what = format!("p = {p}, C = {collateral}, at {x}");
            for l in [&walk, &peel] {
                close(leg_debt(l, "O1")[k], want_o, want_o, &format!("{what}, O1"));
                close(leg_debt(l, "A")[k], want_a, want_a, &format!("{what}, A"));
            }
            let sum = want_o + want_a;
            close(total[k], sum, sum, &format!("{what}, consolidated"));
            close(
                walk.result().values()[k],
                without.result().values()[k] - sum,
                without.result().values()[k].abs(),
                &format!("{what}, margin"),
            );
            close(
                consolidated.result().values()[k],
                walk.result().values()[k],
                walk.result().values()[k].abs(),
                &format!("{what}, consolidated margin"),
            );
        }
        foots_everywhere(&walk, &format!("walk, p = {p}"));
        foots_everywhere(&peel, &format!("peel, p = {p}"));
    }
}

/// The sum over every component of `kind` (and `layer`, if given) of a
/// result, year by year.
fn column(result: &PredictiveDistribution, kind: &str, layer: Option<&str>) -> Vec<f64> {
    let idx: Vec<usize> = result
        .components()
        .iter()
        .enumerate()
        .filter(|(_, key)| {
            key[0] == KeyValue::from(kind) && layer.is_none_or(|l| key[1] == KeyValue::from(l))
        })
        .map(|(j, _)| j)
        .collect();
    assert!(!idx.is_empty(), "no {kind} {layer:?} component");
    (0..result.n_sims())
        .map(|i| {
            let row = result.row(i).unwrap();
            idx.iter().map(|&j| row[j]).sum()
        })
        .collect()
}

/// The occurrence ledger against a simulated event set: the occurrence
/// tier applied to each event, the aggregate cover to each year's net, and
/// `Panel::apply` on the result. The ledger over the simulated years as
/// its joint source books, at a certain default, each year's credit loss
/// on each cover exactly; with a correlated probability of default, its
/// mean is the simulated mean within the simulation's standard error.
#[test]
fn the_occurrence_ledger_against_a_simulated_event_set() {
    let n = 20_000;
    let events = simulate_events(
        &Poisson::new(2.0).unwrap(),
        &Lognormal::from_mean_cv(10.0, 1.0).unwrap(),
        n,
        3,
    )
    .unwrap();
    let occurrence = occurrence_tier();
    let aggregate = Tower::new(vec![
        Layer::xol("A", 15.0, 10.0).unwrap().deposit_premium(1.0).unwrap(),
    ])
    .unwrap();
    let by_event = occurrence.apply(&events).unwrap();
    let gross = column(&by_event, "gross", None);
    let (o1, o2) = (
        column(&by_event, "ceded", Some("O1")),
        column(&by_event, "ceded", Some("O2")),
    );
    let tier: Vec<f64> = o1.iter().zip(&o2).map(|(a, b)| a + b).collect();
    let net: Vec<f64> = gross.iter().zip(&tier).map(|(g, t)| g - t).collect();
    let a = column(&aggregate.apply_annual(&net).unwrap(), "ceded", Some("A"));
    let mut draws = Vec::with_capacity(5 * n);
    for i in 0..n {
        draws.extend([o1[i], o2[i], a[i], net[i] - a[i], gross[i]]);
    }
    let key = |kind: &str, layer: &str| vec![KeyValue::from(kind), KeyValue::from(layer)];
    let years = PredictiveDistribution::from_draws(
        vec!["kind".into(), "layer".into()],
        vec![
            key("ceded", "O1"),
            key("ceded", "O2"),
            key("ceded", "A"),
            key("net", "retained"),
            key("gross", "gross"),
        ],
        draws,
        Provenance::new("event set"),
    )
    .unwrap();
    let joint = Source::joint(gross, tier, vec![1.0 / n as f64; n]).unwrap();
    assert_eq!(joint.probs().len(), n);

    // A certain default: the ledger's legs are the simulated credit losses.
    let panel = tiered_panel(1.0, 2.0, 0.4);
    let after = panel.apply(&years, 5).unwrap();
    let credit = |layer: &str| column(&after, "credit_loss", Some(layer));
    let (c1, c2, ca) = (credit("O1"), credit("O2"), credit("A"));
    assert!(ca.iter().any(|&c| c > 0.0));
    let l = book()
        .panel(panel)
        .occurrence_ledger(&joint, &occurrence, Some(&aggregate), Face::Walk)
        .unwrap();
    let (tier_debt, a_debt) = (leg_debt(&l, "O1"), leg_debt(&l, "A"));
    for i in 0..n {
        let want = c1[i] + c2[i];
        close(tier_debt[i], want, want, &format!("the tier at {i}"));
        close(a_debt[i], ca[i], ca[i], &format!("A at {i}"));
    }

    // A correlated default: the expectation against the simulation.
    let panel = tiered_panel(0.1, 2.0, 0.4);
    let after = panel.apply(&years, 5).unwrap();
    let credit = |layer: &str| column(&after, "credit_loss", Some(layer));
    let l = book()
        .panel(panel)
        .occurrence_ledger(&joint, &occurrence, Some(&aggregate), Face::Walk)
        .unwrap();
    let tier_sim: Vec<f64> = credit("O1")
        .iter()
        .zip(credit("O2"))
        .map(|(a, b)| a + b)
        .collect();
    for (cover, sim) in [("O1", tier_sim), ("A", credit("A"))] {
        let ledger_mean = mean(&leg_debt(&l, cover), l.probs());
        let sim_mean = sim.iter().sum::<f64>() / n as f64;
        let var = sim.iter().map(|c| (c - sim_mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        let se = (var / n as f64).sqrt();
        assert!(sim_mean > 0.0, "{cover}: no simulated credit loss");
        assert!(
            (ledger_mean - sim_mean).abs() < 4.0 * se,
            "{cover}: ledger {ledger_mean} against simulated {sim_mean} (se {se})"
        );
    }
}

/// The stitched peel books a panel's bad debt where it is a fixed multiple
/// of each layer's recovery (no collateral, no correlation): each layer's
/// leg is `beta_l` times its recovery row, the mean column foots, the
/// total agrees with the occurrence ledger over the joint source, and the
/// rest is refused.
#[test]
fn the_stitched_peel_books_a_linear_bad_debt() {
    let frequency = Poisson::new(2.0).unwrap();
    let probs: Vec<f64> = (0..=30)
        .map(|k| if k == 0 { 0.0 } else { 0.85_f64.powi(k) })
        .collect();
    let total: f64 = probs.iter().sum();
    let severity = Grid::new(1.0, probs.iter().map(|p| p / total).collect()).unwrap();
    let occurrence = occurrence_tier();
    let points = 512;
    let linear = |s1: f64, s2: f64| {
        Panel::new(vec![
            Reinsurer::new("R", 0.2, 0.4).unwrap(),
            Reinsurer::new("S", 0.0, 0.0).unwrap(),
        ])
        .unwrap()
        .line("R", "O1", s1)
        .unwrap()
        .line("R", "O2", s2)
        .unwrap()
        .line("S", "O1", 1.0 - s1)
        .unwrap()
        .line("S", "O2", 1.0 - s2)
        .unwrap()
    };
    let peel = |b: Book, aggregate: Option<&Tower>, face: Face| {
        b.occurrence_peel(&frequency, &severity, &occurrence, aggregate, face, points)
    };
    let without = peel(book(), None, Face::PeelTopDown).unwrap();
    for face in [Face::PeelTopDown, Face::PeelBottomUp] {
        let l = peel(book().panel(linear(0.6, 0.3)), None, face).unwrap();
        let mut debt = 0.0;
        for (layer, s) in [("O1", 0.6), ("O2", 0.3)] {
            let beta = 0.6 * 0.2 * s;
            let rec = l.row(&format!("{layer} recovery")).unwrap().mean();
            let leg = l.row(&format!("{layer} bad debt")).unwrap().mean();
            close(leg, -beta * rec, rec, &format!("{layer}: leg"));
            debt -= leg;
        }
        let (with_m, without_m) = (l.result().mean(), without.result().mean());
        assert!(
            (with_m - (without_m - debt)).abs() < 1e-9 * without_m.abs(),
            "{}: {with_m} against {without_m} less {debt}",
            face.name()
        );
    }
    // A flat commission on a layer: its bad debt leg follows the
    // commission, each row its own, and the group and span results carry
    // the bad debt.
    let commissioned = Tower::new(vec![
        Layer::xol("O1", 5.0, 5.0)
            .unwrap()
            .deposit_premium(1.0)
            .unwrap()
            .ceding_commission(0.1)
            .unwrap(),
        Layer::xol("O2", 10.0, 10.0).unwrap().deposit_premium(0.5).unwrap(),
    ])
    .unwrap();
    let stitched = |b: Book| {
        b.occurrence_peel(&frequency, &severity, &commissioned, None, Face::PeelBottomUp, points)
            .unwrap()
    };
    let (l, plain) = (stitched(book().panel(linear(0.6, 0.3))), stitched(book()));
    close(l.row("O1 commission").unwrap().mean(), 0.1, 0.1, "the commission");
    let rec = l.row("O1 recovery").unwrap().mean();
    let leg = l.row("O1 bad debt").unwrap().mean();
    close(leg, -0.6 * 0.2 * 0.6 * rec, rec, "O1: leg after the commission");
    let results = |l: &Ledger, kind: fn(&RowKind) -> bool| -> Vec<f64> {
        l.rows().iter().filter(|r| kind(&r.kind)).map(|r| r.mean()).collect()
    };
    let debt: f64 = ["O1", "O2"]
        .iter()
        .map(|c| -l.row(&format!("{c} bad debt")).unwrap().mean())
        .sum();
    let (with_g, plain_g) = (
        results(&l, |k| matches!(k, RowKind::GroupResult(g) if *g > 0)),
        results(&plain, |k| matches!(k, RowKind::GroupResult(g) if *g > 0)),
    );
    assert_eq!(with_g.len(), 2);
    let group_debt = with_g.iter().sum::<f64>() - plain_g.iter().sum::<f64>();
    close(group_debt, -debt, debt, "the group results");
    let (with_s, plain_s) = (
        results(&l, |k| matches!(k, RowKind::SpanResult(_))),
        results(&plain, |k| matches!(k, RowKind::SpanResult(_))),
    );
    assert_eq!(with_s.len(), 1);
    assert!(
        (with_s[0] - (plain_s[0] - debt)).abs() < 1e-9 * plain_s[0].abs().max(1.0),
        "the span: {} against {} less {debt}",
        with_s[0],
        plain_s[0]
    );

    // Even lines: the joint source's occurrence ledger books the same mean.
    let l = peel(book().panel(linear(0.5, 0.5)), None, Face::PeelTopDown).unwrap();
    let stitched: f64 = ["O1", "O2"]
        .iter()
        .map(|c| -l.row(&format!("{c} bad debt")).unwrap().mean())
        .sum();
    let (joint, _) =
        occurrence_source(&frequency, &severity, &occurrence, [points, points]).unwrap();
    let walk = book()
        .panel(linear(0.5, 0.5))
        .occurrence_ledger(&joint, &occurrence, None, Face::Walk)
        .unwrap();
    let per_atom = mean(&leg_debt(&walk, "O1"), walk.probs());
    assert!(
        (stitched - per_atom).abs() < 1e-6 * per_atom,
        "{stitched} against {per_atom}"
    );

    // Collateral, a correlation, or occurrence lines in front of an
    // aggregate tower are refused.
    let on_o1 = |c: f64, rho: f64| {
        Panel::new(vec![
            Reinsurer::new("R", 0.2, 0.4)
                .unwrap()
                .collateral(c)
                .unwrap()
                .correlation(rho)
                .unwrap(),
        ])
        .unwrap()
        .line("R", "O1", 1.0)
        .unwrap()
    };
    assert!(peel(book().panel(on_o1(1.0, 0.0)), None, Face::PeelTopDown).is_err());
    assert!(peel(book().panel(on_o1(0.0, 0.3)), None, Face::PeelTopDown).is_err());
    assert!(peel(book().panel(on_o1(0.0, 0.0)), None, Face::PeelTopDown).is_ok());
    let aggregate = Tower::new(vec![
        Layer::xol("A", 15.0, 10.0).unwrap().deposit_premium(1.0).unwrap(),
    ])
    .unwrap();
    assert!(peel(book().panel(on_o1(0.0, 0.0)), Some(&aggregate), Face::PeelTopDown).is_err());
    // A line on the aggregate layer alone: its leg is beta times its
    // recovery.
    let on_a = Panel::new(vec![Reinsurer::new("R", 0.2, 0.4).unwrap()])
        .unwrap()
        .line("R", "A", 1.0)
        .unwrap();
    let l = peel(book().panel(on_a), Some(&aggregate), Face::PeelTopDown).unwrap();
    let rec = l.row("A recovery").unwrap().mean();
    let leg = l.row("A bad debt").unwrap().mean();
    assert!(rec > 0.0);
    close(leg, -0.6 * 0.2 * rec, rec, "A: leg");
}
