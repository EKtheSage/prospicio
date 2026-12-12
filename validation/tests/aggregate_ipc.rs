//! Arrow IPC runs shared with the Python and R tests (#1389).
//! The frozen files are written by Rust. The older
//! `predictive_distribution_v1.arrow` is an independent pyarrow fixture.

use std::fs::File;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use prospicio_aggregate::{EventSet, Layer, Tower, simulate_events};
use prospicio_core::{Grain, Month, Period};
use prospicio_prob::{Lognormal, Poisson, PredictiveDistribution, Provenance};
use serde_json::{Value, json};

fn file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join(name)
}

const EVENTS: &str = "rust_event_set_v1.arrow";
const PREDICTIVE: &str = "rust_predictive_distribution_v1.arrow";

fn events() -> EventSet {
    let part = PredictiveDistribution::from_draws(
        vec!["class".into()],
        vec![vec!["property".into()], vec!["liability".into()]],
        vec![1., 2., 3., 4., 5., 6., 7., -0., 9., 10.],
        Provenance::new("attritional"),
    )
    .unwrap();
    let set = EventSet::from_years(
        vec![
            vec![],
            vec![60., 40., 0.1 + 0.2],
            vec![],
            vec![-0., 5e-324],
            vec![],
        ],
        (1 << 53) + 1,
    )
    .unwrap()
    .with_times(vec![0.125, 0.125, 0.9, -0., 1.])
    .unwrap()
    .with_sums_insured(vec![70., 80., 1., 2., 1.])
    .unwrap()
    .with_occurrence_ids(vec![Some(17), Some(17), None, None, Some((1 << 53) - 1)])
    .unwrap()
    .with_labels(vec![
        (
            "class".into(),
            ["property", "marine", "property", "marine", "property"]
                .map(String::from)
                .to_vec(),
        ),
        (
            "peril".into(),
            ["wind", "wind", "flood", "flood", "wind"]
                .map(String::from)
                .to_vec(),
        ),
    ])
    .unwrap()
    .with_aggregate_part(&part)
    .unwrap()
    .with_input_hash(Some("blake3:ab".into()));
    // A saved run must still carry its original versions after an upgrade.
    let mut doc: Value = serde_json::from_str(&set.to_json()).unwrap();
    doc["versions"] = json!([
        ["prospicio-prob", "0.6.0"],
        ["prospicio-aggregate", "0.6.0"]
    ]);
    doc["samplers"] = json!([["gamma", "marsaglia-tsang/2026-10"]]);
    doc["stream_scheme"] = json!("chacha20/sim-index/v1");
    EventSet::from_json(&doc.to_string()).unwrap()
}

fn predictive() -> PredictiveDistribution {
    let mut p =
        Provenance::from_json(include_str!("../reference/artifacts/provenance_v1.json")).unwrap();
    p.build = Some(format!("git:{}", "a".repeat(40)));
    let quarter = Period::containing(Month::new(2020, 4).unwrap(), Grain::Quarter);
    PredictiveDistribution::from_draws(
        vec!["line".into(), "origin".into(), "term".into()],
        vec![
            vec!["motor".into(), Period::year(2019).into(), (-1).into()],
            vec!["home".into(), quarter.into(), 3.into()],
        ],
        vec![-0., 0.1 + 0.2, 5e-324, -2.5, 1e300, -3.],
        p,
    )
    .unwrap()
}

fn round_trip(set: &EventSet) -> EventSet {
    let mut bytes = Vec::new();
    set.write_ipc(&mut bytes).unwrap();
    let back = EventSet::read_ipc(Cursor::new(bytes)).unwrap();
    assert_eq!(&back, set);
    // Equality alone misses a change of sign on zero.
    for i in 0..set.n_sims() {
        let bits = |xs: &[f64]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(back.events(i)), bits(set.events(i)));
        assert_eq!(back.times(i).map(bits), set.times(i).map(bits));
        assert_eq!(
            back.sums_insured(i).map(bits),
            set.sums_insured(i).map(bits)
        );
        assert_eq!(
            back.aggregate_part(i).map(bits),
            set.aggregate_part(i).map(bits)
        );
    }
    back
}

#[test]
fn rust_files_keep_all_fields_and_restore_the_tower_input() {
    let original = events();
    let back = round_trip(&original);
    let frozen = EventSet::read_ipc(File::open(file(EVENTS)).unwrap()).unwrap();
    assert_eq!(frozen.to_json(), original.to_json());
    assert_eq!(back.counts(), [0, 3, 0, 2, 0]);
    assert_eq!(back.occurrence_losses(1).as_ref(), [100., 0.1 + 0.2]);
    assert_eq!(back.aggregate_part(2).unwrap(), [5., 6.]);
    let tower = Tower::new(vec![
        Layer::xol("storm", 50., 50.).unwrap(),
        Layer::quota_share("share", 0.15).unwrap(),
    ])
    .unwrap();
    assert_eq!(
        tower.apply(&back).unwrap().to_json(),
        tower.apply(&original).unwrap().to_json()
    );

    let pd = predictive();
    let mut bytes = Vec::new();
    pd.write_ipc(&mut bytes).unwrap();
    for restored in [
        PredictiveDistribution::read_ipc(Cursor::new(bytes)).unwrap(),
        PredictiveDistribution::read_ipc(File::open(file(PREDICTIVE)).unwrap()).unwrap(),
    ] {
        assert_eq!(restored.to_json(), pd.to_json());
        assert_eq!(restored.provenance().build, pd.provenance().build);
        assert!(
            restored
                .draw_matrix()
                .iter()
                .zip(pd.draw_matrix())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
fn empty_years_optional_columns_and_unlabelled_aggregate() {
    let empty = EventSet::from_years(vec![vec![], vec![], vec![]], u64::MAX).unwrap();
    round_trip(&empty);
    let labelled = empty
        .clone()
        .with_labels(vec![("class".into(), vec![])])
        .unwrap()
        .with_sums_insured(vec![])
        .unwrap()
        .with_times(vec![])
        .unwrap()
        .with_occurrence_ids(vec![])
        .unwrap();
    round_trip(&labelled);
    let part = PredictiveDistribution::from_draws(
        vec![],
        vec![vec![]],
        vec![2., -0., 5e-324],
        Provenance::new("attritional"),
    )
    .unwrap();
    // A dimension name from a predictive distribution can be empty.
    let unnamed = PredictiveDistribution::from_draws(
        vec![String::new()],
        vec![vec!["A".into()]],
        vec![1., 2., 3.],
        Provenance::new("attritional"),
    )
    .unwrap();
    round_trip(&empty.clone().with_aggregate_part(&unnamed).unwrap());
    round_trip(&empty.with_aggregate_part(&part).unwrap());
    round_trip(&labelled.with_aggregate_part(&part).unwrap());
    let ids = EventSet::from_years(vec![vec![1., 2.]], 3)
        .unwrap()
        .with_occurrence_ids(vec![None, None])
        .unwrap();
    assert!(round_trip(&ids).has_occurrence_ids());
}

#[test]
fn ten_thousand_simulations_keep_streams_and_years() {
    let n = Poisson::new(1.3).unwrap();
    let s = Lognormal::from_mean_cv(5000., 1.2).unwrap();
    let sample = simulate_events(&n, &s, 10_000, u64::MAX)
        .unwrap()
        .with_uniform_times();
    let back = round_trip(&sample);
    assert_eq!(
        back.totals().unwrap().to_json(),
        sample.totals().unwrap().to_json()
    );
}

#[test]
fn rejects_wrong_type_truncation_and_false_lengths() {
    assert!(EventSet::read_ipc(File::open(file(PREDICTIVE)).unwrap()).is_err());
    assert!(PredictiveDistribution::read_ipc(File::open(file(EVENTS)).unwrap()).is_err());
    let mut bytes = std::fs::read(file(EVENTS)).unwrap();
    for len in [0, 1, 6, 10, 64, bytes.len() / 2, bytes.len() - 1] {
        assert!(EventSet::read_ipc(Cursor::new(&bytes[..len])).is_err());
    }
    let n = bytes.len();
    bytes[n - 10..n - 6].copy_from_slice(&i32::MAX.to_le_bytes());
    assert!(EventSet::read_ipc(Cursor::new(&bytes)).is_err());
    assert!(PredictiveDistribution::read_ipc(Cursor::new(&bytes)).is_err());
    let mut doc: Value = serde_json::from_str(&predictive().to_json()).unwrap();
    doc["n_sims"] = json!(u64::MAX);
    assert!(PredictiveDistribution::from_json(&doc.to_string()).is_err());
}

/// Create only missing fixtures, as in artifacts.rs. The metadata maps
/// have no fixed key order, so the tests compare the decoded objects.
#[test]
#[ignore = "run by hand when adding a new Arrow file format"]
fn write_missing_ipc_files() {
    if !file(EVENTS).exists() {
        events()
            .write_ipc(File::create_new(file(EVENTS)).unwrap())
            .unwrap();
    }
    if !file(PREDICTIVE).exists() {
        predictive()
            .write_ipc(File::create_new(file(PREDICTIVE)).unwrap())
            .unwrap();
    }
}

#[test]
fn json_import_cannot_create_an_unreadable_ipc_file() {
    let events = EventSet::from_years(vec![vec![1., 2.]], 7).unwrap();
    let mut doc: Value = serde_json::from_str(&events.to_json()).unwrap();
    for version in 1..=3 {
        doc["format_version"] = json!(version);
        if version == 3 {
            doc["occurrence_ids"] = json!([null, null]);
        }
        let valid = EventSet::from_json(&doc.to_string()).unwrap();
        round_trip(&valid);
        for (k, v) in [
            ("times", json!([0.7, 0.6])),
            ("times", json!([0., 1.1])),
            ("sums_insured", json!([1., 1.])),
            ("aggregate", json!({"of_column":[], "amounts":[]})),
            (
                "labels",
                json!({"dims":[], "combinations":[[]], "of_loss":[0,0]}),
            ),
            (
                "labels",
                json!({"dims":["layer"], "combinations":[["L"]], "of_loss":[0,0]}),
            ),
            (
                "labels",
                json!({"dims":["a","a"], "combinations":[["L","R"]], "of_loss":[0,0]}),
            ),
            (
                "labels",
                json!({"dims":["a"], "combinations":[["B"],["A"]], "of_loss":[0,1]}),
            ),
            (
                "labels",
                json!({"dims":["a"], "combinations":[["A"],["A"]], "of_loss":[0,1]}),
            ),
        ] {
            let mut bad = doc.clone();
            bad[k] = v;
            assert!(
                EventSet::from_json(&bad.to_string()).is_err(),
                "accepted {bad}"
            );
        }
        let mut empty = doc.clone();
        empty["offsets"] = json!([0]);
        empty["losses"] = json!([]);
        if version == 3 {
            empty["occurrence_ids"] = json!([]);
        }
        assert!(EventSet::from_json(&empty.to_string()).is_err());
    }
}
