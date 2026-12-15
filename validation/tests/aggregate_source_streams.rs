//! Merged runs record all the original input streams (#1395).

use prospicio_aggregate::EventSet;
use prospicio_prob::{
    PredictiveDistribution, Provenance, portfolio::Pairing, provenance::SIM_INDEX_SCHEME,
};
use serde_json::{Value, json};

fn years(number: u64) -> EventSet {
    EventSet::from_years(vec![vec![1.0], vec![2.0]], number)
        .unwrap()
        .drawn_by_this_build()
        .with_input_hash(Some(format!("input-{number}")))
}

#[test]
fn merged_sources_are_flat_ordered_and_exact_through_all_documents() {
    let a = years(u64::MAX);
    let b = years((1u64 << 53) + 1);
    let joined = a.merge(&b).unwrap().merge(&a).unwrap();
    assert_eq!(joined.seed(), u64::MAX);
    let expected = joined.sources();
    assert_eq!(expected.len(), 3);
    for (record, input) in expected.iter().zip([&a, &b, &a]) {
        assert_eq!(record.seed, Some(input.seed()));
        assert_eq!(record.stream_scheme.as_deref(), Some(SIM_INDEX_SCHEME));
        assert_eq!(record.samplers.as_deref(), input.samplers());
        assert_eq!(record.versions.as_slice(), input.versions().unwrap());
        assert_eq!(record.input_hash.as_deref(), input.input_hash());
        assert!(record.source_records().is_empty());
    }
    assert_eq!(a.merge(&b.merge(&a).unwrap()).unwrap().sources(), expected);
    let text = joined.to_json();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(doc["sources"][0]["seed"], u64::MAX.to_string());
    let restored = EventSet::from_json(&text).unwrap();
    assert_eq!(restored, joined);
    assert_eq!(
        restored
            .with_uniform_times()
            .grouped(72.)
            .unwrap()
            .sources(),
        expected
    );
    let totals = joined.totals().unwrap();
    assert_eq!(totals.provenance().seed, None);
    for p in [
        Provenance::from_json(&totals.provenance().to_json()).unwrap(),
        PredictiveDistribution::from_json(&totals.to_json())
            .unwrap()
            .provenance()
            .clone(),
        Provenance::new("applied").draws_from(totals.provenance()),
    ] {
        assert_eq!(p.source_records(), expected);
        assert!(p.replays_same_draws(totals.provenance()));
    }
    #[cfg(feature = "arrow")]
    {
        let mut bytes = vec![];
        totals.write_ipc(&mut bytes).unwrap();
        let read = PredictiveDistribution::read_ipc(std::io::Cursor::new(bytes)).unwrap();
        assert_eq!(read.provenance().source_records(), expected);
    }
}

#[test]
fn sharing_even_a_later_stream_prevents_independent_pairing() {
    let a = years(17);
    let b = years(55);
    let both = a.merge(&b).unwrap().totals().unwrap();
    let swapped = b.merge(&a).unwrap().totals().unwrap();
    let other = years(19).totals().unwrap();
    let b = b.totals().unwrap();
    assert!(both.provenance().shares_streams(b.provenance()));
    assert!(b.provenance().shares_streams(both.provenance()));
    assert!(!both.provenance().replays_same_draws(b.provenance()));
    assert!(!both.provenance().replays_same_draws(swapped.provenance()));
    assert!(!both.provenance().shares_streams(other.provenance()));
    for parts in [[("both", &both), ("b", &b)], [("b", &b), ("both", &both)]] {
        let error = PredictiveDistribution::join(&parts, "part", Pairing::Independent).unwrap_err();
        assert!(error.to_string().contains("reuses seed 55"), "{error}");
    }
    let combined = PredictiveDistribution::join(
        &[("both", &both), ("other", &other)],
        "part",
        Pairing::Independent,
    )
    .unwrap();
    assert_eq!(
        combined
            .provenance()
            .source_records()
            .iter()
            .map(|p| p.seed.unwrap())
            .collect::<Vec<_>>(),
        [17, 55, 19]
    );
}

#[test]
fn imported_sets_keep_unknown_metadata_and_malformed_sources_are_rejected() {
    let imported = EventSet::from_years(vec![vec![], vec![1.0]], 99).unwrap();
    assert!(!imported.to_json().contains("\"sources\""));
    assert_eq!(EventSet::from_json(&imported.to_json()).unwrap(), imported);
    let mixed = imported.merge(&years(13)).unwrap();
    let src = &mixed.sources()[0];
    assert_eq!(src.seed, Some(99));
    assert_eq!(src.stream_scheme, None);
    assert!(src.versions.is_empty() && src.samplers.is_none());
    let totals = mixed.totals().unwrap();
    assert!(!totals.provenance().replays_same_draws(totals.provenance()));
    let mut doc: Value = serde_json::from_str(&mixed.to_json()).unwrap();
    let original = doc["sources"].clone();
    for malformed in [
        json!("bad"),
        json!([]),
        json!([original[0]]),
        json!([{}, {}]),
        json!([original[1], original[0]]),
    ] {
        doc["sources"] = malformed;
        assert!(EventSet::from_json(&doc.to_string()).is_err());
    }
}

#[test]
fn component_numbers_match_an_independent_blake3_implementation() {
    // Python blake3 with little-endian type and length framing (docs/design/rng.md).
    for (run, labels, expected) in [
        (
            1395,
            &["attritional", "property"][..],
            8_578_253_984_056_555_508,
        ),
        (1395, &["cat"][..], 18_287_528_724_739_682_162),
        (u64::MAX, &["ab", "c"][..], 1_573_094_448_897_504_790),
        (u64::MAX, &["a", "bc"][..], 15_204_397_813_043_134_964),
    ] {
        assert_eq!(Provenance::derive_seed(run, labels), expected);
    }
}

#[test]
fn sources_keep_build_ids_but_ignore_them_in_equality_and_reject_bad_documents() {
    let mut a = Provenance::new("cat").seed(55, SIM_INDEX_SCHEME);
    a.build = Some("build-a".into());
    let mut b = a.clone();
    b.build = Some("build-b".into());
    let bundle = |source| Provenance::new("combined").sources(vec![source]);
    let (x, y) = (bundle(a), bundle(b));
    assert_eq!(x, y);
    let restored = Provenance::from_json(&x.to_json()).unwrap();
    assert_eq!(
        restored.source_records()[0].build.as_deref(),
        Some("build-a")
    );
    let mut doc: Value = serde_json::from_str(&x.to_json()).unwrap();
    for bad in [json!("{"), json!([]), json!([{}]), json!([doc.clone()])] {
        doc["sources"] = bad;
        assert!(Provenance::from_json(&doc.to_string()).is_err());
    }
}

fn keys(p: &Provenance) -> Vec<u64> {
    p.source_records()
        .iter()
        .filter_map(|part| part.seed)
        .collect()
}

fn assert_dependent(both: &PredictiveDistribution, other: &PredictiveDistribution) {
    assert!(both.provenance().shares_streams(other.provenance()));
    assert!(
        PredictiveDistribution::join(
            &[("both", both), ("single", other)],
            "group",
            Pairing::Independent
        )
        .is_err()
    );
}

#[test]
fn an_additional_draw_remains_distinct_from_the_streams_it_uses() {
    let a = years(17);
    let b = years(55);
    let input = a.merge(&b).unwrap().totals().unwrap();
    let simulate = |number| {
        PredictiveDistribution::simulate(
            vec![],
            vec![vec![]],
            2,
            number,
            input.provenance().clone(),
            |rng, row| row[0] = rng.next_open01(),
        )
        .unwrap()
    };
    let result = simulate(99);
    assert_dependent(&result, &years(99).totals().unwrap());
    assert_dependent(&result, &b.totals().unwrap());
    assert!(
        !result
            .provenance()
            .replays_same_draws(simulate(100).provenance())
    );
    assert!(
        result
            .provenance()
            .replays_same_draws(simulate(99).provenance())
    );
    let nested = Provenance::new("next").sources(vec![result.provenance().clone()]);
    assert_eq!(keys(&nested), [99, 17, 55]);
    assert!(nested.shares_streams(years(99).totals().unwrap().provenance()));
}

#[test]
fn blends_report_the_selection_and_the_contributing_models() {
    let first = years(17).merge(&years(55)).unwrap().totals().unwrap();
    let second = years(42).totals().unwrap();
    let models = [&first, &second];
    for mixture in [
        PredictiveDistribution::blend(&models, &[0.25, 0.75], 99).unwrap(),
        PredictiveDistribution::blend_by_component(&models, &[vec![0.25, 0.75]], 99).unwrap(),
    ] {
        assert_eq!(mixture.provenance().seed, Some(99));
        assert_eq!(keys(mixture.provenance()), [17, 55, 42]);
        for key in [99, 17, 55, 42] {
            assert_dependent(&mixture, &years(key).totals().unwrap());
        }
    }
    let omitted = PredictiveDistribution::blend(&models, &[0., 1.], 99).unwrap();
    assert!(!omitted.provenance().shares_streams(first.provenance()));
}

#[test]
fn multi_year_terms_keep_merged_sources_even_in_later_years() {
    use prospicio_aggregate::{Layer, Tower};
    let tower = Tower::new(vec![Layer::xol("Layer", 5.0, 1.0).unwrap()]).unwrap();
    let inputs = [years(17), years(33).merge(&years(55)).unwrap()];
    let totals = inputs.each_ref().map(|s| s.totals().unwrap());
    for term in [
        tower.apply_term(&inputs).unwrap(),
        tower.apply_aggregate_term(&totals).unwrap(),
    ] {
        assert_eq!(keys(term.provenance()), [17, 33, 55]);
        assert_dependent(&term, &years(55).totals().unwrap());
    }
}

#[test]
fn ordinary_parameter_names_are_never_source_records() {
    let unrelated = years(55).totals().unwrap().provenance().to_json();
    let mut legacy: Value = serde_json::from_str(&Provenance::new("legacy").to_json()).unwrap();
    legacy["parameters"] = json!([
        ["prospicio.source.v1", "old"],
        ["prospicio.source.v1", unrelated],
        ["\0prospicio.source.v1", unrelated]
    ]);
    let input = Provenance::from_json(&legacy.to_string()).unwrap();
    assert_eq!(
        input,
        Provenance::new("legacy")
            .param("prospicio.source.v1", "old")
            .param("prospicio.source.v1", &unrelated)
            .param("\0prospicio.source.v1", &unrelated)
    );
    assert!(input.source_records().is_empty());
    let result = input.sources(vec![years(17).totals().unwrap().provenance().clone()]);
    let doc: Value = serde_json::from_str(&result.to_json()).unwrap();
    assert_eq!(doc["parameters"], legacy["parameters"]);
    assert_eq!(
        keys(&Provenance::from_json(&doc.to_string()).unwrap()),
        [17]
    );
    assert_eq!(result, Provenance::from_json(&result.to_json()).unwrap());
}

#[test]
fn catastrophe_and_hawkes_sets_identify_their_streams() {
    use prospicio_aggregate::{EventLossTable, Hawkes, UnitEventLossTables};
    let cat = EventLossTable::new(&[2.], &[3.], &[0.], &[0.], &[9.]).unwrap();
    let units =
        UnitEventLossTables::new(&["storm"], &["A"], &[2.], &[3.], &[0.], &[0.], &[9.]).unwrap();
    let severity = prospicio_prob::Exponential::new(1.).unwrap();
    let hawkes = Hawkes::new(1., 0.5, 2.).unwrap();
    for set in [
        cat.simulate(2, 55).unwrap().0,
        units.simulate(2, 55).unwrap().0,
        hawkes.event_set(&severity, 2, 0., 55).unwrap(),
    ] {
        assert_eq!(set.stream_scheme(), Some(SIM_INDEX_SCHEME));
        let source = set.totals().unwrap();
        let joined = set.merge(&set).unwrap();
        assert_dependent(&joined.totals().unwrap(), &source);
        assert_eq!(joined.sources()[0].samplers.as_deref(), set.samplers());
        assert_eq!(joined.sources()[0].versions, set.versions().unwrap());
    }
}

#[test]
fn an_aggregate_part_keeps_its_own_streams_until_replaced() {
    let part = years(55).merge(&years(65)).unwrap().totals().unwrap();
    let mix = years(17).with_aggregate_part(&part).unwrap();
    let with_both = mix
        .merge(
            &years(19)
                .with_aggregate_part(&years(70).totals().unwrap())
                .unwrap(),
        )
        .unwrap();
    let saved = EventSet::from_json(&with_both.to_json()).unwrap();
    let totals = saved.totals().unwrap();
    for key in [17, 19, 55, 65, 70] {
        assert_dependent(&totals, &years(key).totals().unwrap());
    }
    let replacement = saved
        .with_aggregate_part(&years(77).totals().unwrap())
        .unwrap();
    let new = replacement.totals().unwrap();
    assert_eq!(keys(new.provenance()), [17, 19, 77]);
    assert!(!new.provenance().shares_streams(part.provenance()));
    assert_eq!(
        replacement,
        EventSet::from_json(&replacement.to_json()).unwrap()
    );
}

#[test]
fn repeated_inputs_only_conflict_across_independent_parts() {
    let a = years(17);
    let twice = a.merge(&a).unwrap().totals().unwrap();
    let separate = years(55).totals().unwrap();
    let joined = PredictiveDistribution::join(
        &[("twice", &twice), ("other", &separate)],
        "group",
        Pairing::Independent,
    )
    .unwrap();
    assert_eq!(keys(joined.provenance()), [17, 17, 55]);
    let single = a.totals().unwrap();
    let error = PredictiveDistribution::join(
        &[("joined", &joined), ("single", &single)],
        "outer",
        Pairing::Independent,
    )
    .unwrap_err();
    assert!(error.to_string().contains("reuses seed 17"), "{error}");
}

#[test]
fn invalid_counts_cannot_hide_an_event_stream_on_reload() {
    let attached = years(17)
        .with_aggregate_part(&years(55).totals().unwrap())
        .unwrap();
    let mut doc: Value = serde_json::from_str(&attached.to_json()).unwrap();
    for count in [json!(-1), json!(2), json!(3), json!("1"), json!(u64::MAX)] {
        doc["aggregate_sources"] = count;
        assert!(EventSet::from_json(&doc.to_string()).is_err());
    }
}

#[cfg(feature = "arrow")]
#[test]
fn event_ipc_keeps_the_sources_of_shared_occurrences_and_aggregate_amounts() {
    let left = years(u64::MAX)
        .with_occurrence_ids(vec![Some(42), None])
        .unwrap();
    let right = years(55).with_occurrence_ids(vec![Some(42), None]).unwrap();
    let both = left
        .merge(&right)
        .unwrap()
        .with_aggregate_part(&years(71).totals().unwrap())
        .unwrap();
    let mut bytes = Vec::new();
    both.write_ipc(&mut bytes).unwrap();
    let read = EventSet::read_ipc(std::io::Cursor::new(bytes)).unwrap();
    assert_eq!(read, both);
    assert_eq!(read.to_json(), both.to_json());
    let totals = read.totals().unwrap();
    assert_eq!(keys(totals.provenance()), [u64::MAX, 55, 71]);
    assert_dependent(&totals, &years(71).totals().unwrap());
    let replaced = read
        .with_aggregate_part(&years(80).totals().unwrap())
        .unwrap();
    assert_eq!(
        keys(replaced.totals().unwrap().provenance()),
        [u64::MAX, 55, 80]
    );
}

fn many_years(run: u64) -> EventSet {
    EventSet::from_years((1..=32).map(|i| vec![i as f64]).collect(), run)
        .unwrap()
        .drawn_by_this_build()
}

#[test]
fn reorderings_preserve_the_input_streams_and_add_the_random_ranks() {
    use prospicio_prob::copula::{Archimedean, ArchimedeanCopula, iman_conover};
    let left = many_years(17).totals().unwrap();
    let right = many_years(55).totals().unwrap();
    let ranks = many_years(99).totals().unwrap();
    let portfolio =
        PredictiveDistribution::join(&[("a", &left), ("b", &right)], "line", Pairing::Independent)
            .unwrap();
    let copula = ArchimedeanCopula::new(Archimedean::Clayton, 2.0, 2).unwrap();
    for run in [
        iman_conover(&portfolio, &[1., 0.4, 0.4, 1.], 99).unwrap(),
        portfolio
            .reorder_groups("line", &[1., 0.4, 0.4, 1.], 99)
            .unwrap(),
        portfolio
            .reorder_groups_by_copula("line", &copula, 99)
            .unwrap(),
    ] {
        let saved = PredictiveDistribution::from_json(&run.to_json()).unwrap();
        let err = PredictiveDistribution::join(
            &[("portfolio", &saved), ("other", &ranks)],
            "outer",
            Pairing::Independent,
        )
        .unwrap_err();
        assert!(err.to_string().contains("reuses seed 99"), "{err}");
        assert_eq!(keys(saved.provenance()), [17, 55, 99]);
        assert_dependent(&saved, &right);
        assert!(saved.provenance().replays_same_draws(run.provenance()));
        let again = run.reorder_groups_by_copula("line", &copula, 101).unwrap();
        assert_eq!(keys(again.provenance()), [17, 55, 99, 101]);
        assert!(!run.provenance().replays_same_draws(again.provenance()));
    }
    // The first column of the normal scores is always left in order.
    let single =
        PredictiveDistribution::join(&[("a", &left)], "line", Pairing::Independent).unwrap();
    let ordered = single.reorder_groups("line", &[1.], 99).unwrap();
    assert!(!ordered.provenance().shares_streams(ranks.provenance()));
}

#[test]
fn a_correlated_term_remembers_the_shuffles_of_its_later_years() {
    use prospicio_aggregate::{Layer, Tower, term::YearDraws};
    use prospicio_prob::portfolio::CorrelationKind;
    // The amounts reverse the order of the event rows, also in the
    // unshuffled first year. Replacing them later cannot undo that.
    let amounts = EventSet::from_years((1..=32).rev().map(|i| vec![10. * i as f64]).collect(), 55)
        .unwrap()
        .drawn_by_this_build()
        .totals()
        .unwrap();
    let base = many_years(17).with_aggregate_part(&amounts).unwrap();
    let term = base
        .correlated_years(2, &[0.4], CorrelationKind::Pearson, YearDraws::Same, 99)
        .unwrap();
    let ranks = many_years(99).totals().unwrap();
    let tower = Tower::new(vec![Layer::xol("Layer", 5., 1.).unwrap()]).unwrap();
    assert_dependent(&tower.apply_term(&term).unwrap(), &ranks);
    let second = EventSet::from_json(&term[1].to_json()).unwrap();
    assert_dependent(&second.totals().unwrap(), &ranks);
    let replacement = second
        .with_aggregate_part(&many_years(72).totals().unwrap())
        .unwrap();
    let totals = replacement.totals().unwrap();
    assert_dependent(&totals, &ranks);
    assert_dependent(&totals, &many_years(72).totals().unwrap());
    assert_eq!(term[0].events(0), &[32.]);
    assert_dependent(&totals, &amounts);
    let first = term[0]
        .clone()
        .with_aggregate_part(&many_years(72).totals().unwrap())
        .unwrap();
    let fixed = EventSet::from_json(&first.to_json())
        .unwrap()
        .totals()
        .unwrap();
    assert_dependent(&fixed, &amounts);
    assert!(!fixed.provenance().shares_streams(ranks.provenance()));
}

#[test]
fn ranked_years_with_deterministic_and_simulated_amounts_can_be_saved() {
    use prospicio_aggregate::term::YearDraws;
    use prospicio_prob::portfolio::CorrelationKind;
    let fixed = PredictiveDistribution::from_draws(
        vec![],
        vec![vec![]],
        vec![5.; 32],
        Provenance::new("fixed"),
    )
    .unwrap();
    let simulated = many_years(55).totals().unwrap();
    let part = PredictiveDistribution::join(
        &[("fixed", &fixed), ("sample", &simulated)],
        "input",
        Pairing::Independent,
    )
    .unwrap();
    let base = many_years(17).with_aggregate_part(&part).unwrap();
    let term = base
        .correlated_years(2, &[0.4], CorrelationKind::Pearson, YearDraws::Same, 99)
        .unwrap();
    for year in term {
        let restored = EventSet::from_json(&year.to_json()).unwrap();
        assert_eq!(restored, year);
        let replaced = restored.with_aggregate_part(&fixed).unwrap();
        assert_dependent(&replaced.totals().unwrap(), &simulated);
    }
}

#[test]
fn resampling_an_import_records_its_stream_without_claiming_to_draw_the_losses() {
    use prospicio_aggregate::{YearLossTable, ylt::Expansion};
    let table = YearLossTable::new(&[1, 2], &[3., 4.]).unwrap();
    let tiled = table.events(None, Expansion::Tile).unwrap();
    let sampled = table
        .events(None, Expansion::Resample { seed: 55 })
        .unwrap();
    assert!(tiled.stream_scheme().is_none());
    let merged = years(17).merge(&sampled).unwrap();
    let totals = EventSet::from_json(&merged.to_json())
        .unwrap()
        .totals()
        .unwrap();
    assert_dependent(&totals, &years(55).totals().unwrap());
    let p = &totals.provenance().source_records()[1];
    assert_eq!(p.stream_scheme.as_deref(), Some(SIM_INDEX_SCHEME));
    assert!(p.samplers.is_none());
    assert!(!p.replays_same_draws(p));
}

#[test]
fn a_single_column_only_draws_ranks_for_a_row_shuffle() {
    use prospicio_prob::copula::{ImanConover, iman_conover, iman_conover_with};
    let one = many_years(17).totals().unwrap();
    let ranks = many_years(99).totals().unwrap();
    let sorted = iman_conover(&one, &[1.], 99).unwrap();
    assert_eq!(sorted.provenance().seed, Some(17));
    assert!(!sorted.provenance().shares_streams(ranks.provenance()));
    let shuffled = iman_conover_with(
        &one,
        &[1.],
        99,
        &ImanConover {
            shuffle_rows: true,
            ..Default::default()
        },
    )
    .unwrap();
    let saved = PredictiveDistribution::from_json(&shuffled.to_json()).unwrap();
    assert_eq!(keys(saved.provenance()), [17, 99]);
    assert_eq!(saved.provenance().seed, None);
    assert!(
        saved
            .provenance()
            .model_parameters()
            .iter()
            .any(|(key, value)| key == "iman_conover_seed" && value == "99")
    );
    assert_dependent(&saved, &one);
    assert_dependent(&saved, &ranks);
}
