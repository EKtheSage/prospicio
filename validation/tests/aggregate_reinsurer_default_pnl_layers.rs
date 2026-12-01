//! The reinsurance bad debt split by cover (#1221, `docs/design/pnl.md`
//! decision 9): on a walk or a peel each cover a [`Panel`] places gets a
//! `<cover> bad debt` leg, its share of each reinsurer's credit loss by
//! `reinsurer-default.md` decision (f), checked against `Panel::apply`;
//! the occurrence ledger books it over a joint source, by hand and against
//! an event set simulated through the towers; and the stitched peel books
//! it where each row stays exact. The refusals and the regressions of the
//! review of #1226 close the file.

use prospicio_aggregate::pnl::{Book, Expense, Face, LADDER, Ledger, LegKind, RowKind, Side, Source, occurrence_source};
use prospicio_aggregate::{Layer, Panel, Reinsurer, Tower, simulate_events};
use prospicio_prob::count_families::EmpiricalCount;
use prospicio_prob::{Grid, KeyValue, Lognormal, Poisson, PredictiveDistribution, Provenance};

/// The tower's layers.
const LAYERS: [&str; 2] = ["A", "B"];
/// The consolidated face's bad debt row.
const BAD_DEBT: &str = "reinsurance bad debt";
/// Every face the builders lay a tower out in.
const FACES: [Face; 4] = [
    Face::Consolidated,
    Face::Walk,
    Face::PeelTopDown,
    Face::PeelBottomUp,
];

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

/// A tower of two layers and a source of six years, as `the_bad_debt_by_layer`.
fn two_layers() -> (Source, Tower) {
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
    (source, tower)
}

/// On a walk or a peel each cover the panel places has its own leg, never
/// the consolidated row, and a layer's share does not depend on the order
/// of the peel.
#[test]
fn each_cover_has_its_own_leg() {
    let (source, tower) = two_layers();
    let r = Reinsurer::new("R", 0.3, 0.4)
        .unwrap()
        .collateral(3.0)
        .unwrap()
        .correlation(0.4)
        .unwrap();
    let panel = Panel::new(vec![r])
        .unwrap()
        .line("R", "A", 1.0)
        .unwrap()
        .line("R", "B", 1.0)
        .unwrap();
    let with = book().panel(panel);
    for face in FACES {
        let l = with.ledger(&source, Some(&tower), face).unwrap();
        let legs = debt_legs(&l);
        assert!(!legs.is_empty(), "{}", face.name());
        if face == Face::Consolidated {
            assert!(legs.iter().all(|(label, _)| label == BAD_DEBT));
        } else {
            assert!(legs.iter().all(|(label, _)| label != BAD_DEBT), "{}", face.name());
        }
        foots_everywhere(&l, face.name());
    }
    let (down, up) = (
        with.ledger(&source, Some(&tower), Face::PeelTopDown).unwrap(),
        with.ledger(&source, Some(&tower), Face::PeelBottomUp).unwrap(),
    );
    let (mut down, mut up) = (debt_legs(&down), debt_legs(&up));
    down.sort_by(|a, b| a.0.cmp(&b.0));
    up.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(down, up);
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

/// The occurrence ledger takes a panel whose lines are the same, exactly,
/// on every occurrence layer with a share: the joint carries the tier's
/// total. Astra's counterexample on #1226: a certain defaulter with no line
/// on the lower layer and `1e-10` on the upper, on a cession of `1e12` to
/// the upper, loses 100 under `Panel::apply`; collapsing the lines within
/// a tolerance would have booked 0, so the ledger refuses it.
#[test]
fn the_occurrence_lines_must_agree_exactly() {
    let joint = Source::joint(vec![10.0, 40.0], vec![0.0, 20.0], vec![0.5, 0.5]).unwrap();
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

    // The counterexample.
    let tiny = 1e-10;
    let panel = Panel::new(vec![
        Reinsurer::new("R", 1.0, 0.0).unwrap(),
        Reinsurer::new("S", 0.0, 0.0).unwrap(),
    ])
    .unwrap()
    .line("R", "O2", tiny)
    .unwrap()
    .line("S", "O1", 1.0)
    .unwrap()
    .line("S", "O2", 1.0 - tiny)
    .unwrap();
    let cession = 1e12;
    let key = |kind: &str, layer: &str| vec![KeyValue::from(kind), KeyValue::from(layer)];
    let years = PredictiveDistribution::from_draws(
        vec!["kind".into(), "layer".into()],
        vec![
            key("ceded", "O1"),
            key("ceded", "O2"),
            key("net", "retained"),
            key("gross", "gross"),
        ],
        vec![0.0, cession, 0.0, cession],
        Provenance::new("one year"),
    )
    .unwrap();
    let after = panel.apply(&years, 1).unwrap();
    let credit = column(&after, "credit_loss", None);
    assert!((credit[0] - 100.0).abs() < 1e-6, "Panel::apply: {}", credit[0]);
    let joint = Source::joint(vec![cession], vec![cession], vec![1.0]).unwrap();
    for face in FACES {
        let refused = book()
            .panel(panel.clone())
            .occurrence_ledger(&joint, &two, None, face)
            .unwrap_err()
            .to_string();
        assert!(refused.contains("same on every occurrence layer"), "{refused}");
    }
}

/// The occurrence ledger refuses a negative or non-finite annual cession:
/// Astra's counterexample on #1226, a gross loss of 10 with a cession of
/// `-10` and a full aggregate cover at a certain default, booked bad debt
/// legs of `+10` and `-20`.
#[test]
fn a_negative_cession_is_refused() {
    let joint = Source::joint(vec![10.0], vec![-10.0], vec![1.0]).unwrap();
    let occurrence = Tower::new(vec![Layer::xol("O1", 50.0, 0.0).unwrap()]).unwrap();
    let aggregate = Tower::new(vec![Layer::xol("A", 100.0, 0.0).unwrap()]).unwrap();
    let panel = Panel::new(vec![Reinsurer::new("R", 1.0, 0.0).unwrap()])
        .unwrap()
        .line("R", "O1", 1.0)
        .unwrap()
        .line("R", "A", 1.0)
        .unwrap();
    for with in [book().panel(panel), book()] {
        for face in FACES {
            let refused = with
                .occurrence_ledger(&joint, &occurrence, Some(&aggregate), face)
                .unwrap_err()
                .to_string();
            assert!(refused.contains("non-negative"), "{refused}");
        }
    }
    // A cession of 0 is a cession.
    let joint = Source::joint(vec![10.0], vec![0.0], vec![1.0]).unwrap();
    assert!(
        book()
            .occurrence_ledger(&joint, &occurrence, Some(&aggregate), Face::Walk)
            .is_ok()
    );
}

/// The bad debt rows' labels are the panel's: a book that labels its
/// premium, loss or an expense `<layer> bad debt` or `reinsurance bad
/// debt` is refused on every face alike, the consolidated face (which
/// books only the latter) included, and on the stitched peel.
#[test]
fn a_bad_debt_label_is_the_panels() {
    let (source, tower) = two_layers();
    let panel = Panel::new(vec![Reinsurer::new("R", 0.1, 0.4).unwrap()])
        .unwrap()
        .line("R", "A", 1.0)
        .unwrap();
    let books = [
        book().premium_label("A bad debt"),
        book().loss_label("B bad debt"),
        book().expense(Expense::fixed(1.0).label("reinsurance bad debt")),
    ];
    for b in books {
        for face in FACES {
            assert!(b.ledger(&source, Some(&tower), face).is_ok(), "{}", face.name());
            let refused = b
                .clone()
                .panel(panel.clone())
                .ledger(&source, Some(&tower), face)
                .unwrap_err()
                .to_string();
            assert!(refused.contains("bad debt"), "{refused}");
        }
    }
    let severity = Grid::new(1.0, vec![0.0, 0.5, 0.5]).unwrap();
    let occurrence = Tower::new(vec![Layer::quota_share("O1", 0.5).unwrap()]).unwrap();
    let on_o1 = Panel::new(vec![Reinsurer::new("R", 0.1, 0.4).unwrap()])
        .unwrap()
        .line("R", "O1", 1.0)
        .unwrap();
    let peel = |b: Book| {
        b.occurrence_peel(
            &Poisson::new(1.0).unwrap(),
            &severity,
            &occurrence,
            None,
            Face::PeelTopDown,
            64,
        )
    };
    assert!(peel(book().premium_label("O1 bad debt")).is_ok());
    assert!(peel(book().premium_label("O1 bad debt").panel(on_o1)).is_err());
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

/// The means of the stitched ledger `l` foot: each running net is the sum
/// of the group results up to it, and the result is the sum of them all.
fn stitched_foots(l: &Ledger, what: &str) {
    let results: Vec<(usize, f64)> = l
        .rows()
        .iter()
        .filter_map(|r| match r.kind {
            RowKind::GroupResult(g) => Some((g, r.mean())),
            _ => None,
        })
        .collect();
    let scale: f64 = results.iter().map(|(_, m)| m.abs()).sum();
    for r in l.rows() {
        if let RowKind::RunningNet(g) = r.kind {
            let want: f64 = results.iter().filter(|(h, _)| *h <= g).map(|(_, m)| m).sum();
            close(r.mean(), want, scale, &format!("{what}, {}", r.label));
        }
    }
    let want: f64 = results.iter().map(|(_, m)| m).sum();
    close(l.result().mean(), want, scale, &format!("{what}, the result"));
}

/// The running net through the layer `group`.
fn running_net(l: &Ledger, group: usize) -> &prospicio_aggregate::pnl::Row {
    l.rows()
        .iter()
        .find(|r| r.kind == RowKind::RunningNet(group))
        .expect("a running net")
}

/// The stitched peel books a panel's bad debt where it is a fixed multiple
/// of each layer's recovery (no collateral, no correlation) and each row
/// stays exact: occurrence layers that each cede a fixed share of every
/// claim. Each layer's leg is `beta_l` times its recovery row, the mean
/// column foots, the total agrees with the occurrence ledger over the
/// joint source, and the rest is refused.
#[test]
fn the_stitched_peel_books_a_linear_bad_debt() {
    let frequency = Poisson::new(2.0).unwrap();
    let probs: Vec<f64> = (0..=30)
        .map(|k| if k == 0 { 0.0 } else { 0.85_f64.powi(k) })
        .collect();
    let total: f64 = probs.iter().sum();
    let severity = Grid::new(1.0, probs.iter().map(|p| p / total).collect()).unwrap();
    let shares = Tower::new(vec![
        Layer::quota_share("O1", 0.3).unwrap().deposit_premium(1.0).unwrap(),
        Layer::quota_share("O2", 0.2).unwrap().deposit_premium(0.5).unwrap(),
    ])
    .unwrap();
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
    let peel = |b: Book, tier: &Tower, aggregate: Option<&Tower>, face: Face| {
        b.occurrence_peel(&frequency, &severity, tier, aggregate, face, points)
    };
    let without = peel(book(), &shares, None, Face::PeelTopDown).unwrap();
    for face in [Face::PeelTopDown, Face::PeelBottomUp] {
        let l = peel(book().panel(linear(0.6, 0.3)), &shares, None, face).unwrap();
        let mut debt = 0.0;
        for (layer, s) in [("O1", 0.6), ("O2", 0.3)] {
            let beta = 0.6 * 0.2 * s;
            let rec = l.row(&format!("{layer} recovery")).unwrap();
            let leg = l.row(&format!("{layer} bad debt")).unwrap();
            close(leg.mean(), -beta * rec.mean(), rec.mean(), &format!("{layer}: leg"));
            close(leg.sd(), beta * rec.sd(), rec.sd(), &format!("{layer}: its sd"));
            debt -= leg.mean();
        }
        let (with_m, without_m) = (l.result().mean(), without.result().mean());
        assert!(
            (with_m - (without_m - debt)).abs() < 1e-9 * without_m.abs(),
            "{}: {with_m} against {without_m} less {debt}",
            face.name()
        );
        stitched_foots(&l, face.name());
    }

    // A flat commission on a layer: its bad debt leg follows the
    // commission, each row its own, and the group and span results carry
    // the bad debt.
    let commissioned = Tower::new(vec![
        Layer::quota_share("O1", 0.3)
            .unwrap()
            .deposit_premium(1.0)
            .unwrap()
            .ceding_commission(0.1)
            .unwrap(),
        Layer::quota_share("O2", 0.2).unwrap().deposit_premium(0.5).unwrap(),
    ])
    .unwrap();
    let stitched = |b: Book| peel(b, &commissioned, None, Face::PeelBottomUp).unwrap();
    let (l, plain) = (stitched(book().panel(linear(0.6, 0.3))), stitched(book()));
    let commission = plain.row("O1 commission").unwrap().mean();
    assert!(commission > 0.0);
    close(l.row("O1 commission").unwrap().mean(), commission, commission, "the commission");
    let rec = l.row("O1 recovery").unwrap().mean();
    let leg = l.row("O1 bad debt").unwrap().mean();
    close(leg, -0.6 * 0.2 * 0.6 * rec, rec, "O1: leg after the commission");
    stitched_foots(&l, "commissioned");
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
    assert!(
        (group_debt + debt).abs() < 1e-9 * debt,
        "the group results: {group_debt} against {debt}"
    );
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
    let l = peel(book().panel(linear(0.5, 0.5)), &shares, None, Face::PeelTopDown).unwrap();
    let stitched: f64 = ["O1", "O2"]
        .iter()
        .map(|c| -l.row(&format!("{c} bad debt")).unwrap().mean())
        .sum();
    let (joint, _) = occurrence_source(&frequency, &severity, &shares, [points, points]).unwrap();
    let walk = book()
        .panel(linear(0.5, 0.5))
        .occurrence_ledger(&joint, &shares, None, Face::Walk)
        .unwrap();
    let per_atom = mean(&leg_debt(&walk, "O1"), walk.probs());
    assert!(
        (stitched - per_atom).abs() < 1e-6 * per_atom,
        "{stitched} against {per_atom}"
    );

    // Collateral, a correlation, or occurrence lines in front of an
    // aggregate tower are refused; so is bad debt on an excess occurrence
    // tier, whose running nets would need the joint of the plain net and
    // the bad debt.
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
    let on = |panel: Panel, tier: &Tower, aggregate: Option<&Tower>| {
        peel(book().panel(panel), tier, aggregate, Face::PeelTopDown)
    };
    assert!(on(on_o1(1.0, 0.0), &shares, None).is_err());
    assert!(on(on_o1(0.0, 0.3), &shares, None).is_err());
    assert!(on(on_o1(0.0, 0.0), &shares, None).is_ok());
    let excess = occurrence_tier();
    let refused = on(on_o1(0.0, 0.0), &excess, None).unwrap_err().to_string();
    assert!(refused.contains("fixed share of each claim"), "{refused}");
    let aggregate = Tower::new(vec![
        Layer::xol("A", 15.0, 10.0).unwrap().deposit_premium(1.0).unwrap(),
    ])
    .unwrap();
    assert!(on(on_o1(0.0, 0.0), &shares, Some(&aggregate)).is_err());
    // A line on the aggregate layer alone, behind an excess tier: its leg
    // is beta times its recovery, and the means foot.
    let on_a = Panel::new(vec![Reinsurer::new("R", 0.2, 0.4).unwrap()])
        .unwrap()
        .line("R", "A", 1.0)
        .unwrap();
    let l = on(on_a, &excess, Some(&aggregate)).unwrap();
    let rec = l.row("A recovery").unwrap().mean();
    let leg = l.row("A bad debt").unwrap().mean();
    assert!(rec > 0.0);
    close(leg, -0.6 * 0.2 * rec, rec, "A: leg");
    stitched_foots(&l, "aggregate");
}

/// A reinsurer whose credit loss is 0 everywhere adds no bad debt on the
/// stitched peel, whatever its collateral or correlation: it recovers
/// everything, or cannot default.
#[test]
fn a_reinsurer_that_loses_nothing_is_not_refused() {
    let severity = Grid::new(1.0, vec![0.0, 0.5, 0.5]).unwrap();
    let excess = occurrence_tier();
    let peel = |r: Reinsurer| {
        let panel = Panel::new(vec![r]).unwrap().line("R", "O1", 1.0).unwrap();
        book().panel(panel).occurrence_peel(
            &Poisson::new(1.0).unwrap(),
            &severity,
            &excess,
            None,
            Face::PeelTopDown,
            64,
        )
    };
    let lossless = [
        Reinsurer::new("R", 0.3, 1.0).unwrap().collateral(2.0).unwrap(),
        Reinsurer::new("R", 0.3, 1.0).unwrap().correlation(0.4).unwrap(),
        Reinsurer::new("R", 0.0, 0.4).unwrap().collateral(2.0).unwrap(),
    ];
    for r in lossless {
        let l = peel(r).unwrap();
        assert_eq!(l.row("O1 bad debt").unwrap().mean(), 0.0);
    }
    let lossy = Reinsurer::new("R", 0.3, 0.9).unwrap().collateral(2.0).unwrap();
    assert!(peel(lossy).is_err());
}

/// Astra's counterexamples on #1226 to the stitched peel's grid: the rows
/// of a recovery less its bad debt are exact, not split between grid
/// points, and every row loses the same tail mass on a short grid, so the
/// running net foots against the plain margin and the bad debt.
#[test]
fn the_stitched_bad_debt_is_exact_on_the_grid() {
    let unit = Grid::new(1.0, vec![0.0, 1.0]).unwrap();
    let full = Tower::new(vec![Layer::quota_share("O1", 1.0).unwrap()]).unwrap();
    // Half of a certain default's credit loss is recovered: beta = 0.5.
    let half = Panel::new(vec![Reinsurer::new("R", 1.0, 0.5).unwrap()])
        .unwrap()
        .line("R", "O1", 1.0)
        .unwrap();
    let plain = Book::new("Book", 10.0);

    // One claim of 1, fully ceded: the margin is 10 less the bad debt of
    // 0.5 in every year, 9.5 with no spread.
    let one = EmpiricalCount::fixed(1);
    let l = plain
        .clone()
        .panel(half.clone())
        .occurrence_peel(&one, &unit, &full, None, Face::PeelTopDown, 4)
        .unwrap();
    for row in [l.result(), running_net(&l, 1)] {
        close(row.mean(), 9.5, 9.5, &format!("{}: mean", row.label));
        assert_eq!(row.sd(), 0.0, "{}", row.label);
        assert_eq!(row.quantile(0.1).unwrap(), 9.5, "{}", row.label);
    }
    let leg = l.row("O1 bad debt").unwrap();
    close(leg.mean(), -0.5, 0.5, "the leg");
    assert_eq!(leg.sd(), 0.0);

    // Poisson(2) claims of 1 on a grid of 4 points, which loses tail mass:
    // the running net is the plain margin plus the bad debt leg's mean.
    let two = Poisson::new(2.0).unwrap();
    let peel = |b: Book| {
        b.occurrence_peel(&two, &unit, &full, None, Face::PeelTopDown, 4)
            .unwrap()
    };
    let (without, with) = (peel(plain.clone()), peel(plain.clone().panel(half.clone())));
    let margin = running_net(&without, 1).mean();
    close(margin, 10.0, 10.0, "the plain margin");
    let debt = with.row("O1 bad debt").unwrap().mean();
    assert!((debt + 0.788634).abs() < 1e-6, "the bad debt: {debt}");
    let net = running_net(&with, 1).mean();
    close(net, margin + debt, margin, "the running net");
    close(with.result().mean(), margin + debt, margin, "the result");
    stitched_foots(&with, "Poisson(2) on 4 points");

    // An excess layer cedes no fixed share of each claim: one claim of 1
    // or 2 under 1 xs 1 nets to 1 or 1.5, which no row of the stitched
    // peel can carry exactly beside the bad debt, so it is refused.
    let one_or_two = Grid::new(1.0, vec![0.0, 0.5, 0.5]).unwrap();
    let excess = Tower::new(vec![Layer::xol("O1", 1.0, 1.0).unwrap()]).unwrap();
    let refused = plain
        .panel(half)
        .occurrence_peel(&one, &one_or_two, &excess, None, Face::PeelTopDown, 4)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("fixed share of each claim"), "{refused}");
}

/// Bad debt on an aggregate layer behind the occurrence tier: its rows
/// are their values at each atom of the occurrence net, not moved onto
/// the grid. One claim of 3, 1 xs 2 ceded per occurrence, leaves 2; an
/// aggregate layer from 0.5 cedes 1.5 of it, half of which is lost: the
/// margin is 8.75 in every year.
#[test]
fn the_stitched_aggregate_bad_debt_is_exact() {
    let severity = Grid::new(1.0, vec![0.0, 0.0, 0.0, 1.0]).unwrap();
    let occurrence = Tower::new(vec![Layer::xol("O1", 1.0, 2.0).unwrap()]).unwrap();
    let aggregate = Tower::new(vec![Layer::xol("A", 10.0, 0.5).unwrap()]).unwrap();
    let panel = Panel::new(vec![Reinsurer::new("R", 1.0, 0.5).unwrap()])
        .unwrap()
        .line("R", "A", 1.0)
        .unwrap();
    let l = Book::new("Book", 10.0)
        .panel(panel)
        .occurrence_peel(
            &EmpiricalCount::fixed(1),
            &severity,
            &occurrence,
            Some(&aggregate),
            Face::PeelTopDown,
            8,
        )
        .unwrap();
    // The occurrence net's masses carry the FFT's round-off (about 1e-16
    // off its one atom), so the spreads are 0 to that, not exactly; moved
    // onto the grid, 1.5 would split between 1 and 2 (an sd of 0.5).
    let recovery = l.row("A recovery").unwrap();
    close(recovery.mean(), 1.5, 1.5, "the recovery");
    assert!(recovery.sd() < 1e-6, "the recovery's sd: {}", recovery.sd());
    let leg = l.row("A bad debt").unwrap();
    close(leg.mean(), -0.75, 0.75, "the leg");
    assert!(leg.sd() < 1e-6, "the leg's sd: {}", leg.sd());
    // 10 less the gross 3, plus the occurrence recovery 1, the aggregate
    // recovery 1.5 and its bad debt -0.75.
    close(l.result().mean(), 8.75, 8.75, "the result");
    assert!(l.result().sd() < 1e-6, "the result's sd: {}", l.result().sd());
    close(l.result().quantile(0.1).unwrap(), 8.75, 8.75, "the result's P10");
    stitched_foots(&l, "aggregate");
}
