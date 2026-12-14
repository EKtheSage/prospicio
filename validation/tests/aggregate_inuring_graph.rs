//! A graph deducts only the predecessors of each layer (#1401).
use prospicio_aggregate::{EventSet, Layer, Panel, Reinsurer, Tower};
use prospicio_prob::{Binomial, Distribution, Empirical, Grid};
use serde_json::{Value, json};

fn share(name: &str, rate: f64) -> Layer {
    Layer::quota_share(name, rate).unwrap()
}

fn pairs(edges: &[(&str, &str)]) -> Vec<(String, String)> {
    edges
        .iter()
        .map(|&(x, y)| (x.to_owned(), y.to_owned()))
        .collect()
}

fn branches() -> Tower {
    // Reversed dependencies and an interleaved layer list.
    Tower::inuring_graph(
        vec![
            share("A", 0.125),
            share("X", 0.25),
            share("B", 0.25),
            share("Y", 0.125),
        ],
        pairs(&[("Y", "B"), ("X", "A")]),
    )
    .unwrap()
}

#[test]
fn two_pairs_share_one_gross_and_each_get_their_own_net_loss() {
    let t = branches();
    assert_eq!(t.stages, [0, 0, 1, 1]);
    assert_eq!(t.inures_to().unwrap(), [("X", "A"), ("Y", "B")]);
    assert_eq!(t.ceded(&[16.]), [4., 2., 1.5, 3.5]);
    assert_eq!(t.occurrence_ceded(16.).unwrap(), 11.);
    let e = EventSet::from_years(vec![vec![8., 8.], vec![], vec![16.]], 99).unwrap();
    let applied = t.apply(&e).unwrap();
    for (kind, l, value) in [
        ("net", "retained", 5.),
        ("ceded", "A", 1.5),
        ("ceded", "B", 3.5),
    ] {
        let c = applied.marginal(&vec![kind.into(), l.into()]).unwrap();
        assert_eq!(c.draws(), &[value, 0., value]);
    }
}

#[test]
fn a_diamond_deducts_a_shared_predecessor_once_even_with_a_direct_edge() {
    let t = Tower::inuring_graph(
        vec![
            share("X", 0.25),
            share("Y", 0.125),
            share("A", 0.125),
            share("B", 0.25),
            share("C", 0.25),
        ],
        pairs(&[("X", "A"), ("X", "B"), ("B", "C"), ("A", "C"), ("X", "C")]),
    )
    .unwrap();
    // C sees 128 - 32 - 12 - 24. Y is unrelated.
    assert_eq!(t.ceded(&[128.]), [32., 16., 12., 24., 15.]);
    assert_eq!(t.occurrence_ceded(128.).unwrap(), 99.);
}

#[test]
fn annual_exhaustion_flows_down_just_one_branch() {
    let t = Tower::inuring_graph(
        vec![
            Layer::xol("X", 4., 0.)
                .unwrap()
                .aggregate_limit(3.)
                .unwrap(),
            share("Y", 0.25),
            Layer::xol("A", 5., 2.).unwrap(),
            share("B", 0.25),
        ],
        pairs(&[("X", "A"), ("Y", "B")]),
    )
    .unwrap();
    // X pays 3 then 0, so A sees 1 then 4. B sees 3 then 3.
    assert_eq!(t.ceded(&[4., 4.]), [3., 2., 2., 1.5]);
    let events = EventSet::from_years(vec![vec![4., 4.]], 123).unwrap();
    let paid = t.ceded_events(&events, &["A", "B"]).unwrap();
    assert_eq!(paid.losses(), &[0.75, 2.75]);
}

#[test]
fn a_scoped_cession_is_deducted_before_grouping_the_next_occurrence() {
    let x = share("X", 0.5).scope("peril", &["wind"]).unwrap();
    let y = share("Y", 0.25);
    let a = Layer::xol("A", 8., 5.).unwrap();
    let t = Tower::inuring_graph(vec![x, y, a], pairs(&[("X", "A")])).unwrap();
    let e = EventSet::from_years(vec![vec![8., 4.], vec![]], 42)
        .unwrap()
        .with_labels(vec![("peril".into(), vec!["wind".into(), "rain".into()])])
        .unwrap()
        .with_occurrence_ids(vec![Some(7), Some(7)])
        .unwrap();
    // X cedes 4 on wind alone. The next layer sees a single occurrence
    // of 8, with half its cession attributed to each entry.
    let a = t.ceded_events(&e, &["A"]).unwrap();
    assert_eq!(a.events(0), &[1.5, 1.5]);
    assert!(a.events(1).is_empty());
}

#[test]
fn complete_stages_and_a_chain_keep_the_original_arithmetic() {
    let x = share("X", 0.123);
    let y = share("Y", 0.017);
    let a = Layer::xol("A", 6.1, 2.7).unwrap().share(0.6).unwrap();
    let b = share("B", 0.01);
    let inputs = vec![vec![9.01, 108.12, 0.05], vec![], vec![0.999, 2.0001, 21.]];
    let e = EventSet::from_years(inputs.clone(), 99).unwrap();
    for (stages, edges) in [
        (
            vec![
                vec![x.clone()],
                vec![y.clone()],
                vec![a.clone()],
                vec![b.clone()],
            ],
            vec![("X", "Y"), ("Y", "A"), ("A", "B")],
        ),
        (
            vec![vec![x.clone(), y.clone()], vec![a.clone()], vec![b.clone()]],
            vec![("X", "A"), ("Y", "A"), ("A", "B"), ("X", "B")],
        ),
        (vec![vec![x, y, a, b]], vec![]),
    ] {
        let g = Tower::inuring_graph(stages.iter().flatten().cloned().collect(), pairs(&edges))
            .unwrap();
        let t = Tower::inuring(stages).unwrap();
        assert_eq!(
            g.apply(&e).unwrap().to_json(),
            t.apply(&e).unwrap().to_json()
        );
        for row in &inputs {
            assert_eq!(
                g.ceded(row).iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                t.ceded(row).iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            for &loss in row {
                assert_eq!(
                    g.occurrence_ceded(loss).unwrap().to_bits(),
                    t.occurrence_ceded(loss).unwrap().to_bits()
                );
            }
        }
    }
}

#[test]
fn grids_apply_each_branch_before_adding_ceded_amounts() {
    let t = branches();
    let n = Binomial::new(2, 0.5).unwrap();
    let mut p = vec![0.; 33];
    p[32] = 1.;
    let x = Grid::new(0.5, p).unwrap();
    let close = |x: f64, y: f64| assert!((x - y).abs() < 1e-10, "{x} vs {y}");
    let one = t.on_grid(&n, &x, 128).unwrap();
    for (c, expected) in one.ceded.iter().zip([4., 2., 1.5, 3.5]) {
        close(c.mean(), expected);
    }
    close(one.stage_ceded[1].as_ref().unwrap().mean(), 5.);
    close(one.net.unwrap().mean(), 5.);
    close(one.total_ceded.unwrap().mean(), 11.);
    let joint = t.joint_on_grid(&n, &x, 128).unwrap();
    close(joint.gross_net.prob(32, 10), 0.5);
    close(joint.ceded_net.prob(44, 20), 0.25);
    let annual = t.on_annual_grid(&x).unwrap();
    close(annual.net.mean(), 5.);
}

#[test]
fn a_graph_round_trips_with_and_without_a_panel_and_legacy_towers_stay_legacy() {
    let t = branches();
    let doc: Value = serde_json::from_str(&t.to_json()).unwrap();
    assert_eq!(doc["format_version"], 15);
    assert_eq!(doc["inures_to"], json!([["X", "A"], ["Y", "B"]]));
    assert_eq!(Tower::from_json(&doc.to_string()).unwrap(), t);
    let panel = Panel::new(vec![Reinsurer::new("R", 0.05, 0.3).unwrap()])
        .unwrap()
        .line("R", "A", 1.0)
        .unwrap();
    let saved = t.to_json_with_panel(&panel);
    assert_eq!(
        Tower::from_json_with_panel(&saved).unwrap(),
        (t, Some(panel))
    );
    let legacy = Tower::new(vec![share("plain", 0.2)]).unwrap();
    let doc: Value = serde_json::from_str(&legacy.to_json()).unwrap();
    assert_eq!(doc["format_version"], 1);
    assert!(doc.get("inures_to").is_none());
    assert_eq!(
        Tower::from_json(&legacy.to_json()).unwrap().inures_to(),
        None
    );
}

#[test]
fn reject_cycles_unknown_repeated_and_malformed_dependencies() {
    for edge in [
        vec![("X", "X")],
        vec![("X", "A"), ("A", "X")],
        vec![("X", "Z")],
        vec![("Y", "A")],
        vec![("X", "A"), ("X", "A")],
    ] {
        assert!(
            Tower::inuring_graph(vec![share("X", 0.1), share("A", 0.2)], pairs(&edge)).is_err()
        );
    }
    assert!(Tower::inuring_graph(vec![], vec![]).is_err());
    assert!(Tower::inuring_graph(vec![share("X", 0.1), share("X", 0.2)], vec![]).is_err());
    let original: Value = serde_json::from_str(&branches().to_json()).unwrap();
    for bad in [
        json!(null),
        json!([]),
        json!([["X"]]),
        json!([["X", "A", "Y"]]),
        json!([["X", "A"], ["A", "X"]]),
    ] {
        let mut doc = original.clone();
        doc["inures_to"] = bad;
        assert!(Tower::from_json(&doc.to_string()).is_err());
    }
    let mut doc = original.clone();
    doc["format_version"] = json!(14);
    assert!(Tower::from_json(&doc.to_string()).is_err());
    let mut doc = original;
    doc.as_object_mut().unwrap().remove("inures_to");
    assert!(Tower::from_json(&doc.to_string()).is_err());
}
