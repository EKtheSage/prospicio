//! One catastrophe occurrence across several classes (#1383): losses of a
//! year with the same occurrence id are one occurrence to every layer on
//! the loss basis, whose recovery is split back to the losses pro rata.

use prospicio_aggregate::per_risk::{per_risk_inuring, per_risk_inuring_events};
use prospicio_aggregate::timeline::{CoverBasis, Exposure, Timeline};
use prospicio_aggregate::ylt::{Expansion, YearLossTable};
use prospicio_aggregate::{
    EventSet, GroupLabels, Layer, PartialYears, Tower, UnitEventLossTables, simulate_events,
};
use prospicio_pricing::frontier::{CededPrice, LayerKind, RetainedRisk, frontier_events};
use prospicio_pricing::ils::{CatBond, Tranche, TrancheBasis, Trigger};
use prospicio_prob::{Empirical, KeyValue, Lognormal, Poisson, PredictiveDistribution};

fn key(parts: &[&str]) -> Vec<KeyValue> {
    parts.iter().map(|&p| KeyValue::from(p)).collect()
}

fn draws(pd: &PredictiveDistribution, parts: &[&str]) -> Vec<f64> {
    Empirical::draws(&pd.marginal(&key(parts)).unwrap()).to_vec()
}

fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

fn class(values: &[&str]) -> Vec<(String, Vec<String>)> {
    vec![(
        "class".into(),
        values.iter().map(|v| v.to_string()).collect(),
    )]
}

/// Two years: a storm of property 60 and marine 40, then a property 20 of
/// its own; then two storms, 80 + 70 and 90 + 30.
fn two_classes() -> EventSet {
    EventSet::from_years(
        vec![vec![60.0, 40.0, 20.0], vec![80.0, 70.0, 90.0, 30.0]],
        3,
    )
    .unwrap()
    .with_times(vec![0.3, 0.3, 0.5, 0.2, 0.2, 0.6, 0.6])
    .unwrap()
    .with_occurrence_ids(vec![Some(1), Some(1), None, Some(5), Some(5), Some(6), Some(6)])
    .unwrap()
}

/// The same years with each occurrence one loss, its parts added in order.
fn rolled_up() -> EventSet {
    EventSet::from_years(vec![vec![60.0 + 40.0, 20.0], vec![80.0 + 70.0, 90.0 + 30.0]], 3)
        .unwrap()
        .with_times(vec![0.3, 0.5, 0.2, 0.6])
        .unwrap()
}

/// A 50 xs 50 cat excess of loss with one paid reinstatement pro rata as to
/// time and an annual limit of 80.
fn cat() -> Layer {
    Layer::xol("cat", 50.0, 50.0)
        .unwrap()
        .paid_reinstatements(10.0, vec![1.0])
        .unwrap()
        .pro_rata_as_to_time()
        .unwrap()
        .aggregate_limit(80.0)
        .unwrap()
}

#[test]
fn two_classes_hit_by_one_event_cede_as_the_rolled_up_total() {
    let tower = Tower::new(vec![cat()]).unwrap();
    let with_ids = tower.apply(&two_classes()).unwrap();
    let rolled = tower.apply(&rolled_up()).unwrap();
    // One stage, unlabelled: the same maths on the same occurrence totals.
    for kind in ["ceded", "reinstatement_premium"] {
        assert_eq!(
            bits(&draws(&with_ids, &[kind, "cat"])),
            bits(&draws(&rolled, &[kind, "cat"])),
            "{kind}"
        );
    }
    assert_eq!(draws(&with_ids, &["ceded", "cat"]), [50.0, 80.0]);
    // A set whose losses are their own occurrences sees 10 and 0 in year 1.
    let apart = tower
        .apply(&two_classes().without_occurrence_ids())
        .unwrap();
    // Year 2: 30 + 20 + 40 + 0, cut to the annual limit of 80.
    assert_eq!(draws(&apart, &["ceded", "cat"]), [10.0, 80.0]);
}

#[test]
fn the_recovery_is_split_back_to_each_class_pro_rata() {
    let events = two_classes()
        .with_labels(class(&[
            "property", "marine", "property", "property", "marine", "property", "marine",
        ]))
        .unwrap();
    let tower = Tower::new(vec![cat()]).unwrap();
    let result = tower.apply(&events).unwrap();
    let property = draws(&result, &["ceded", "cat", "property"]);
    let marine = draws(&result, &["ceded", "cat", "marine"]);
    // Year 1: 50 of the storm's 100, 30 and 20.
    assert!(close(property[0], 30.0, 1e-15) && close(marine[0], 20.0, 1e-15));
    // Year 2: 50 of the first storm (80 and 70 of 150), then the annual
    // limit leaves 30 of the second, split 90 to 30.
    assert!(close(property[1], 50.0 * 80.0 / 150.0 + 30.0 * 90.0 / 120.0, 1e-15));
    assert!(close(marine[1], 50.0 * 70.0 / 150.0 + 30.0 * 30.0 / 120.0, 1e-15));
    // Ceded and net by class add up to the totals.
    let total = draws(&tower.apply(&two_classes()).unwrap(), &["ceded", "cat"]);
    for y in 0..2 {
        assert!(close(property[y] + marine[y], total[y], 1e-15));
        let gross = draws(&result, &["gross", "ground_up", "property"])[y]
            + draws(&result, &["gross", "ground_up", "marine"])[y];
        let net = draws(&result, &["net", "retained", "property"])[y]
            + draws(&result, &["net", "retained", "marine"])[y];
        assert!(close(gross - total[y], net, 1e-15));
    }
    // The event set of the cessions keeps each class's part, and the ids.
    let ceded = tower.ceded_events(&events, &["cat"]).unwrap();
    assert!(close(ceded.events(0)[0], 30.0, 1e-15) && close(ceded.events(0)[1], 20.0, 1e-15));
    assert_eq!(ceded.occurrence_ids(0).unwrap(), [Some(1), Some(1)]);
}

/// Each loss of `base` split into a property 60% and a marine 40% part with
/// one id, the loss's index.
fn split_classes(base: &EventSet) -> EventSet {
    let mut years = Vec::new();
    let (mut ids, mut labels, mut times) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..base.n_sims() {
        let mut year = Vec::new();
        for (k, (&x, &t)) in base.events(i).iter().zip(base.times(i).unwrap()).enumerate() {
            year.extend([0.6 * x, 0.4 * x]);
            ids.extend([Some(k as u64), Some(k as u64)]);
            labels.extend(["property".to_string(), "marine".into()]);
            times.extend([t, t]);
        }
        years.push(year);
    }
    EventSet::from_years(years, base.seed())
        .unwrap()
        .with_times(times)
        .unwrap()
        .with_labels(vec![("class".into(), labels)])
        .unwrap()
        .with_occurrence_ids(ids)
        .unwrap()
}

fn simulated() -> EventSet {
    let freq = Poisson::new(3.0).unwrap();
    let sev = Lognormal::from_mean_cv(40.0, 1.2).unwrap();
    simulate_events(&freq, &sev, 3_000, 11)
        .unwrap()
        .with_uniform_times()
}

#[test]
fn ceded_and_net_by_class_add_up_over_many_years() {
    let base = simulated();
    let events = split_classes(&base);
    let tower = Tower::inuring(vec![
        vec![Layer::quota_share("QS", 0.3).unwrap()],
        vec![
            cat(),
            Layer::xol("top", 100.0, 100.0)
                .unwrap()
                .aggregate_deductible(20.0)
                .unwrap(),
        ],
    ])
    .unwrap();
    let labelled = tower.apply(&events).unwrap();
    let total = tower.apply(&events.clone().without_labels_for_test()).unwrap();
    let rolled = tower.apply(&base).unwrap();
    for layer in ["QS", "cat", "top"] {
        let p = draws(&labelled, &["ceded", layer, "property"]);
        let m = draws(&labelled, &["ceded", layer, "marine"]);
        let t = draws(&total, &["ceded", layer]);
        let r = draws(&rolled, &["ceded", layer]);
        for y in 0..base.n_sims() {
            assert!(close(p[y] + m[y], t[y], 1e-12), "{layer} year {y}");
            // The inuring stage reads each occurrence net of the quota share.
            assert!(close(t[y], r[y], 1e-12), "{layer} year {y}: {} {}", t[y], r[y]);
        }
    }
    let gross = |c| draws(&labelled, &["gross", "ground_up", c]);
    let net = |c| draws(&labelled, &["net", "retained", c]);
    let (gp, gm, np, nm) = (
        gross("property"),
        gross("marine"),
        net("property"),
        net("marine"),
    );
    let layers: Vec<Vec<f64>> = ["QS", "cat", "top"]
        .iter()
        .map(|l| draws(&total, &["ceded", l]))
        .collect();
    for (y, (((gp, gm), np), nm)) in gp.iter().zip(&gm).zip(&np).zip(&nm).enumerate() {
        let ceded: f64 = layers.iter().map(|l| l[y]).sum();
        assert!(close(gp + gm - ceded, np + nm, 1e-12), "year {y}");
    }
}

/// The same events without labels, for the unlabelled totals.
trait WithoutLabels {
    fn without_labels_for_test(self) -> EventSet;
}

impl WithoutLabels for EventSet {
    fn without_labels_for_test(self) -> EventSet {
        let mut years = Vec::new();
        let (mut ids, mut times) = (Vec::new(), Vec::new());
        for i in 0..self.n_sims() {
            years.push(self.events(i).to_vec());
            ids.extend(self.occurrence_ids(i).unwrap());
            times.extend_from_slice(self.times(i).unwrap());
        }
        EventSet::from_years(years, self.seed())
            .unwrap()
            .with_times(times)
            .unwrap()
            .with_occurrence_ids(ids)
            .unwrap()
    }
}

#[test]
fn without_a_shared_id_the_result_is_as_before_bit_for_bit() {
    let base = simulated()
        .with_labels(vec![(
            "class".into(),
            (0..simulated().losses().len())
                .map(|k| if k % 3 == 0 { "marine" } else { "property" }.to_string())
                .collect(),
        )])
        .unwrap();
    let n = base.losses().len();
    let unique = base
        .clone()
        .with_occurrence_ids((0..n as u64).map(Some).collect())
        .unwrap();
    let none = base.clone().with_occurrence_ids(vec![None; n]).unwrap();
    let tower = Tower::inuring(vec![
        vec![Layer::quota_share("QS", 0.25).unwrap()],
        vec![
            cat(),
            Layer::stop_loss("SL", 200.0, 150.0).unwrap(),
            Layer::xol("2nd", 40.0, 30.0)
                .unwrap()
                .nth_event(2, 30.0)
                .unwrap(),
        ],
    ])
    .unwrap();
    let plain = tower.apply(&base).unwrap();
    for other in [&unique, &none] {
        assert_eq!(bits(plain.draw_matrix()), bits(tower.apply(other).unwrap().draw_matrix()));
        let a = tower.ceded_events(&base, &["cat", "SL"]).unwrap();
        let b = tower.ceded_events(other, &["cat", "SL"]).unwrap();
        assert_eq!(bits(a.losses()), bits(b.losses()));
        let years = base.term_years(3).unwrap();
        let other_years = other.term_years(3).unwrap();
        assert_eq!(
            bits(tower.apply_term(&years).unwrap().draw_matrix()),
            bits(tower.apply_term(&other_years).unwrap().draw_matrix())
        );
    }
    // Unlabelled too.
    let bare = simulated();
    let ids = bare
        .clone()
        .with_occurrence_ids((0..bare.losses().len() as u64).map(Some).collect())
        .unwrap();
    assert_eq!(
        bits(tower.apply(&bare).unwrap().draw_matrix()),
        bits(tower.apply(&ids).unwrap().draw_matrix())
    );
    // Only a set with ids records them in the provenance.
    assert!(
        !tower
            .apply(&bare)
            .unwrap()
            .provenance()
            .parameters
            .iter()
            .any(|(k, _)| k == "occurrence_ids")
    );
    assert!(
        tower
            .apply(&ids)
            .unwrap()
            .provenance()
            .parameters
            .iter()
            .any(|(k, v)| k == "occurrence_ids" && v.starts_with("0 shared of"))
    );
}

#[test]
fn a_scoped_layer_reads_its_classes_part_of_the_occurrence() {
    let events = two_classes()
        .with_labels(class(&[
            "property", "marine", "property", "property", "marine", "property", "marine",
        ]))
        .unwrap();
    let scoped = Layer::xol("P", 50.0, 50.0)
        .unwrap()
        .aggregate_limit(60.0)
        .unwrap()
        .scope("class", &["property"])
        .unwrap();
    let plain = Layer::xol("P", 50.0, 50.0)
        .unwrap()
        .aggregate_limit(60.0)
        .unwrap();
    let a = Tower::new(vec![scoped])
        .unwrap()
        .apply(&events)
        .unwrap()
        .aggregate(&["kind", "layer"])
        .unwrap();
    let property = events.filter("class", &["property"]).unwrap();
    assert!(property.has_occurrence_ids());
    let b = Tower::new(vec![plain])
        .unwrap()
        .apply(&property)
        .unwrap()
        .aggregate(&["kind", "layer"])
        .unwrap();
    // Property's parts: 60 (10 over), 20; 80 (30 over), 90 (40, cut to 30).
    assert_eq!(draws(&a, &["ceded", "P"]), draws(&b, &["ceded", "P"]));
    assert_eq!(draws(&a, &["ceded", "P"]), [10.0, 60.0]);
}

#[test]
fn top_and_drop_and_nth_event_read_occurrences() {
    let under = Layer::xol("U", 50.0, 50.0)
        .unwrap()
        .aggregate_limit(50.0)
        .unwrap();
    let drop = Layer::xol("D", 50.0, 100.0)
        .unwrap()
        .top_and_drop("U", 50.0)
        .unwrap();
    let second = Layer::xol("N", 30.0, 60.0)
        .unwrap()
        .nth_event(2, 60.0)
        .unwrap();
    let tower = Tower::new(vec![under, drop, second]).unwrap();
    let a = tower.apply(&two_classes()).unwrap();
    let b = tower.apply(&rolled_up()).unwrap();
    assert_eq!(bits(a.draw_matrix()), bits(b.draw_matrix()));
    // Year 2: the first storm (150) cedes 50 to D and uses up U; the second
    // (120) drops D to 50: 50 more. N covers the second storm above 60: 30.
    assert_eq!(draws(&a, &["ceded", "D"]), [0.0, 100.0]);
    assert_eq!(draws(&a, &["ceded", "N"]), [0.0, 30.0]);
}

#[test]
fn a_surplus_reads_each_risk_and_cannot_drop_with_shared_ids() {
    let events = two_classes()
        .with_sums_insured(vec![200.0, 100.0, 50.0, 100.0, 100.0, 300.0, 60.0])
        .unwrap();
    let surplus = Tower::new(vec![Layer::surplus("S", 40.0, 3.0).unwrap()]).unwrap();
    let with_ids = surplus.apply(&events).unwrap();
    let without = surplus
        .apply(&events.clone().without_occurrence_ids())
        .unwrap();
    assert_eq!(bits(&draws(&with_ids, &["ceded", "S"])), bits(&draws(&without, &["ceded", "S"])));
    let under = Layer::surplus("U", 40.0, 3.0).unwrap().aggregate_limit(100.0).unwrap();
    let drop = Layer::xol("D", 50.0, 100.0)
        .unwrap()
        .top_and_drop("U", 50.0)
        .unwrap();
    let tower = Tower::new(vec![under, drop]).unwrap();
    let err = tower.apply(&events).unwrap_err().to_string();
    assert!(err.contains("surplus") && err.contains("occurrence ids"), "{err}");
    assert!(tower.apply(&events.without_occurrence_ids()).is_ok());
}

#[test]
fn interlocking_takes_one_limit_for_an_occurrence_across_classes() {
    // An event of 100 in month 13, written 25/75 by two underwriting years:
    // as one loss, or as property 60 and marine 40 with one id.
    let at = 13.5 / 24.0;
    let one = EventSet::from_years(vec![vec![100.0]], 0)
        .unwrap()
        .with_times(vec![at])
        .unwrap();
    let two = EventSet::from_years(vec![vec![60.0, 40.0]], 0)
        .unwrap()
        .with_times(vec![at, at])
        .unwrap()
        .with_occurrence_ids(vec![Some(9), Some(9)])
        .unwrap();
    let mut shares = vec![vec![0.0; 24]; 2];
    shares[0][13] = 0.25;
    shares[1][13] = 0.75;
    let exposure = Exposure::new(shares).unwrap();
    let tower = Tower::new(vec![Layer::xol("XL", 50.0, 20.0).unwrap()])
        .unwrap()
        .cover_basis(CoverBasis::RisksAttaching)
        .interlocking(true);
    let ceded = |events: EventSet| {
        let r = tower
            .apply_timeline(&Timeline::new(events, 24).unwrap(), &exposure)
            .unwrap();
        [1, 2].map(|y| {
            let k = vec![KeyValue::from("ceded"), KeyValue::from("XL"), KeyValue::Int(y)];
            Empirical::draws(&r.marginal(&k).unwrap())[0]
        })
    };
    let (a, b) = (ceded(one), ceded(two));
    assert_eq!(a, [5.0, 37.5]);
    assert!(close(a[0], b[0], 1e-14) && close(a[1], b[1], 1e-14), "{a:?} {b:?}");
}

#[test]
fn transforms_keep_or_renumber_the_ids() {
    let e = two_classes()
        .with_labels(class(&[
            "property", "marine", "property", "property", "marine", "property", "marine",
        ]))
        .unwrap();
    let p = e.permute(&[1, 0, 1]).unwrap();
    assert_eq!(p.occurrence_ids(0), e.occurrence_ids(1));
    assert_eq!(p.occurrence_counts(), [2, 2, 2]);
    let years = e.term_years(1).unwrap();
    assert_eq!(years[0].occurrence_ids(1), e.occurrence_ids(1));
    let marine = e.filter("class", &["marine"]).unwrap();
    assert_eq!(marine.occurrence_ids(1).unwrap(), [Some(5), Some(6)]);
    // Merging two classes' sets keyed by one catalogue joins equal ids.
    let a = EventSet::from_years(vec![vec![60.0, 5.0]], 0)
        .unwrap()
        .with_occurrence_ids(vec![Some(1), Some(2)])
        .unwrap();
    let b = EventSet::from_years(vec![vec![40.0, 7.0]], 0)
        .unwrap()
        .with_occurrence_ids(vec![Some(1), None])
        .unwrap();
    let merged = a.merge(&b).unwrap();
    assert_eq!(merged.occurrence_losses(0).as_ref(), [100.0, 5.0, 7.0]);
    let plain = EventSet::from_years(vec![vec![3.0]], 0).unwrap();
    assert_eq!(a.merge(&plain).unwrap().occurrence_ids(0).unwrap(), [Some(1), Some(2), None]);
    assert!(!plain.merge(&plain).unwrap().has_occurrence_ids());
    // Contract years renumber: two simulated years' ids may repeat.
    let timed = EventSet::from_years(vec![vec![1.0, 2.0], vec![3.0, 4.0]], 0)
        .unwrap()
        .with_times(vec![0.6, 0.7, 0.2, 0.3])
        .unwrap()
        .with_occurrence_ids(vec![Some(4), Some(4), Some(4), None])
        .unwrap();
    let july = timed.contract_years(0.5, PartialYears::Drop).unwrap();
    assert_eq!(july.occurrence_ids(0).unwrap(), [Some(0), Some(0), Some(1), None]);
    assert_eq!(july.occurrence_losses(0).as_ref(), [3.0, 3.0, 4.0]);
    // An hours clause makes its own occurrences.
    assert!(!e.grouped(72.0).unwrap().has_occurrence_ids());
    assert!(
        !e.grouped_with(72.0, GroupLabels::Largest)
            .unwrap()
            .has_occurrence_ids()
    );
    // The occurrence exceedance reads the totals; counts stay losses.
    let maxima = e.maxima().unwrap();
    assert_eq!(Empirical::draws(maxima.total()), [100.0, 150.0]);
    assert_eq!(e.counts(), [3, 4]);
    assert_eq!(e.occurrence_counts(), [2, 2]);
}

#[test]
fn a_term_reads_occurrences_and_a_timeline_keeps_accident_years_apart() {
    // A two-year term of the same years: with ids it cedes what the rolled
    // up years cede, bit for bit (one stage, unlabelled).
    let tower = Tower::new(vec![cat()]).unwrap();
    let with_ids = [two_classes(), two_classes()];
    let rolled = [rolled_up(), rolled_up()];
    assert_eq!(
        bits(tower.apply_term(&with_ids).unwrap().draw_matrix()),
        bits(tower.apply_term(&rolled).unwrap().draw_matrix())
    );
    // Accident years whose ids repeat stay apart on the timeline's path:
    // id 1 in year 1 and id 1 in year 2 are two occurrences.
    let year = || {
        EventSet::from_years(vec![vec![60.0, 40.0]], 0)
            .unwrap()
            .with_times(vec![0.5, 0.5])
            .unwrap()
            .with_occurrence_ids(vec![Some(1), Some(1)])
            .unwrap()
    };
    let timeline = Timeline::from_years(&[year(), year()]).unwrap();
    assert_eq!(timeline.events().occurrence_losses(0).as_ref(), [100.0, 100.0]);
    assert_eq!(timeline.events().occurrence_counts(), [2]);
}

#[test]
fn trial_statistics_read_occurrences() {
    let layer = Layer::xol("cat", 50.0, 50.0).unwrap();
    let a = layer.trial_statistics(&two_classes()).unwrap();
    let b = layer.trial_statistics(&rolled_up()).unwrap();
    assert_eq!(a, b);
}

#[test]
fn a_cat_bond_and_the_frontier_read_occurrences() {
    let tranche = Tranche {
        attachment: 50.0,
        exhaustion: 150.0,
        basis: TrancheBasis::PerOccurrence,
    };
    let bond = CatBond::new(Trigger::Indemnity, tranche)
        .unwrap()
        .principal(100.0)
        .unwrap();
    let a = bond.apply_events(&two_classes()).unwrap();
    let b = bond.apply_events(&rolled_up()).unwrap();
    assert_eq!(a.annual(), b.annual());
    // Year 1's storm of 100 takes half the principal; apart it takes none.
    assert_eq!(a.annual()[0], 0.5);
    let apart = bond
        .apply_events(&two_classes().without_occurrence_ids())
        .unwrap();
    assert_eq!(apart.annual()[0], 0.1);
    let price = CededPrice::ExpectedValue { loading: 0.25 };
    let frontier = |e: &EventSet| {
        frontier_events(
            e,
            LayerKind::PerOccurrence,
            &[20.0, 50.0],
            &[50.0, f64::INFINITY],
            &price,
            RetainedRisk::Tvar(0.5),
        )
        .unwrap()
    };
    let (a, b) = (frontier(&two_classes()), frontier(&rolled_up()));
    for (p, q) in a.points.iter().zip(&b.points) {
        assert_eq!(p.expected_ceded, q.expected_ceded);
    }
}

#[test]
fn year_loss_table_ids_reach_the_events_tiled_or_resampled() {
    let ylt = YearLossTable::new(&[1, 1, 1, 2], &[60.0, 5.0, 40.0, 9.0])
        .unwrap()
        .with_slots(vec![1, 2, 1, 4])
        .unwrap()
        .with_occurrence_ids(vec![Some(11), None, Some(11), Some(11)])
        .unwrap();
    // Rows in slot order: 60 and 40 (slot 1), then 5.
    let tiled = ylt.events(Some(4), Expansion::Tile).unwrap();
    assert_eq!(tiled.occurrence_ids(0).unwrap(), [Some(11), Some(11), None]);
    assert_eq!(tiled.occurrence_losses(2).as_ref(), [100.0, 5.0]);
    assert_eq!(tiled.occurrence_losses(1).as_ref(), [9.0]);
    let resampled = ylt
        .events(Some(50), Expansion::Resample { seed: 4 })
        .unwrap();
    for i in 0..50 {
        let want: &[f64] = if resampled.events(i).len() == 3 {
            &[100.0, 5.0]
        } else {
            &[9.0]
        };
        assert_eq!(resampled.occurrence_losses(i).as_ref(), want);
    }
    // Without ids each row stays a loss of its own, as before.
    let plain = YearLossTable::new(&[1, 1, 1, 2], &[60.0, 5.0, 40.0, 9.0]).unwrap();
    assert!(!plain.events(None, Expansion::Tile).unwrap().has_occurrence_ids());
    assert!(ylt.clone().with_occurrence_ids(vec![None]).is_err());
    let err = ylt
        .with_occurrence_ids(vec![None, None, None, Some(1 << 53)])
        .unwrap_err()
        .to_string();
    assert!(err.contains("row 4") && err.contains("2^53"), "{err}");
}

#[test]
fn the_documents_hold_the_ids_and_keep_their_old_versions_without() {
    let version = |text: &str| -> u64 {
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        v["format_version"].as_u64().unwrap()
    };
    // Event sets: version 2 without ids, byte for byte; 3 with them.
    let plain = two_classes().without_occurrence_ids();
    assert_eq!(version(&plain.to_json()), 2);
    assert!(!plain.to_json().contains("occurrence_ids"));
    let e = two_classes();
    assert_eq!(version(&e.to_json()), 3);
    let back = EventSet::from_json(&e.to_json()).unwrap();
    assert_eq!(back, e);
    assert_eq!(back.occurrence_ids(0).unwrap(), [Some(1), Some(1), None]);
    // Year loss tables: version 1 without ids, 2 with them.
    let ylt = YearLossTable::new(&[1, 1, 2], &[60.0, 40.0, 9.0]).unwrap();
    assert_eq!(version(&ylt.to_json()), 1);
    let with = ylt
        .clone()
        .with_occurrence_ids(vec![Some(3), Some(3), None])
        .unwrap();
    let text = with.to_json();
    assert_eq!(version(&text), 2);
    assert_eq!(YearLossTable::from_json(&text).unwrap(), with);
    // A 0.7.0 reader ignored extension fields. Only the new versions
    // interpret this field, and those versions require it.
    let old_table = text.replace("\"format_version\":2", "\"format_version\":1");
    assert_eq!(YearLossTable::from_json(&old_table).unwrap(), ylt);
    let old_events = e
        .to_json()
        .replace("\"format_version\":3", "\"format_version\":2");
    assert_eq!(EventSet::from_json(&old_events).unwrap(), plain);
    let missing_ids = plain
        .to_json()
        .replace("\"format_version\":2", "\"format_version\":3");
    assert!(EventSet::from_json(&missing_ids).is_err());
    assert!(
        YearLossTable::from_json(&ylt.to_json().replace("\"format_version\":1", "\"format_version\":2"))
            .is_err()
    );
    assert!(YearLossTable::from_json(&text.replace("[3,3,null]", "[3,3.5,null]")).is_err());
}

fn units() -> UnitEventLossTables {
    UnitEventLossTables::new(
        &["1", "2", "1", "3"],
        &["A", "A", "B", "B"],
        &[0.4, 0.5, 0.4, 0.3],
        &[800.0, 200.0, 300.0, 100.0],
        &[200.0, 0.0, 50.0, 30.0],
        &[100.0, 0.0, 40.0, 0.0],
        &[2000.0, 500.0, 1000.0, 400.0],
    )
    .unwrap()
}

#[test]
fn unit_tables_simulate_the_rolled_draws_split_by_unit() {
    let t = units();
    let n = 20_000;
    let (events, rows) = t.simulate(n, 5).unwrap();
    let (rolled, rolled_rows) = t.rolled().unwrap().simulate(n, 5).unwrap();
    assert_eq!(rows, rolled_rows);
    assert_eq!(events.occurrence_counts(), rolled.counts());
    for i in 0..n {
        for (a, b) in events.occurrence_losses(i).iter().zip(rolled.events(i)) {
            assert!(close(*a, *b, 1e-14), "year {i}: {a} {b}");
        }
    }
    // Each unit's mean is near its expected annual loss under the rolled
    // events' rates: A 0.4 * 800 + 0.5 * 200, B 0.4 * 300 + 0.3 * 100.
    let by_unit = Tower::new(vec![Layer::quota_share("all", 1.0).unwrap()])
        .unwrap()
        .apply(&events)
        .unwrap();
    for (unit, want) in [("A", 420.0), ("B", 150.0)] {
        let d = draws(&by_unit, &["gross", "ground_up", unit]);
        let mean = d.iter().sum::<f64>() / n as f64;
        let sd = (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
        assert!((mean - want).abs() < 5.0 * sd / (n as f64).sqrt(), "{unit}: {mean}");
    }
    // A cat layer cedes what it cedes on the rolled simulation, to rounding.
    let cat = Tower::new(vec![Layer::xol("cat", 500.0, 600.0).unwrap()]).unwrap();
    let a = draws(&cat.apply(&events).unwrap().aggregate(&["kind", "layer"]).unwrap(), &["ceded", "cat"]);
    let b = draws(&cat.apply(&rolled).unwrap(), &["ceded", "cat"]);
    for (x, y) in a.iter().zip(&b) {
        assert!(close(*x, *y, 1e-12), "{x} {y}");
    }
}

#[test]
fn a_per_risk_layer_on_events_caps_each_occurrence_across_classes() {
    // Year 1: one event hits property risks of 12 and 15 and a marine risk
    // of 8; year 2: two events, 20 and 11 (marine, own id), then 30.
    let events = EventSet::from_years(vec![vec![12.0, 8.0, 15.0], vec![20.0, 11.0, 30.0]], 0)
        .unwrap()
        .with_labels(class(&["property", "marine", "property", "property", "marine", "property"]))
        .unwrap()
        .with_occurrence_ids(vec![Some(1), Some(1), Some(1), Some(2), Some(2), None])
        .unwrap();
    let per_risk = Layer::xol("PR", 5.0, 5.0)
        .unwrap()
        .aggregate_limit(16.0)
        .unwrap();
    let r = per_risk_inuring_events(&per_risk, Some(10.0), &events).unwrap();
    // As `per_risk_inuring` on the same events.
    let years = vec![
        vec![vec![12.0, 8.0, 15.0]],
        vec![vec![20.0, 11.0], vec![30.0]],
    ];
    let old = per_risk_inuring(&per_risk, Some(10.0), &years, None, 0).unwrap();
    assert_eq!(r.ceded, old.ceded);
    assert_eq!(r.ceded, [10.0, 15.0]);
    // Recoveries 5, 3, 5 capped at 10 and split 5:3:5; the marine risk
    // cedes 30/13.
    assert!(close(r.ceded_events.events(0)[1], 30.0 / 13.0, 1e-15));
    assert_eq!(r.net.labels(0).unwrap()[1], ["marine"]);
    assert_eq!(r.net.occurrence_ids(1).unwrap(), [Some(2), Some(2), None]);
    for i in 0..2 {
        let net = r.net.occurrence_losses(i);
        for (a, b) in net.iter().zip(old.net.events(i)) {
            assert!(close(*a, *b, 1e-15), "{a} {b}");
        }
    }
    // A risk below the retention cedes nothing.
    let small = EventSet::from_years(vec![vec![3.0, 20.0]], 0)
        .unwrap()
        .with_occurrence_ids(vec![Some(1), Some(1)])
        .unwrap();
    let s = per_risk_inuring_events(&per_risk, None, &small).unwrap();
    assert_eq!(s.net.events(0), [3.0, 15.0]);
    // Refusals as `per_risk_inuring`'s.
    assert!(per_risk_inuring_events(&per_risk, Some(-1.0), &events).is_err());
    let surplus = Layer::surplus("S", 1.0, 2.0).unwrap();
    assert!(per_risk_inuring_events(&surplus, None, &events).is_err());
}
