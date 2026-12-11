//! Saved documents of event loss tables and year loss tables:
//! `risk_rs.event_loss_table`, `risk_rs.unit_event_loss_tables` and
//! `risk_rs.year_loss_table`, each version 1, the year loss table version 2
//! when it holds occurrence ids (#1383) (`docs/design/cat-inputs.md`,
//! "Saved loss tables"). A table reloads equal to the one saved, every
//! number bit for bit; a document whose table the constructor refuses is
//! refused with the constructor's message; a newer version is refused.

use prospicio_aggregate::UnitEventLossTables;
use prospicio_aggregate::cat::EventLossTable;
use prospicio_aggregate::ylt::YearLossTable;
use prospicio_core::StreamRng;

fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}

/// A table whose numbers need every digit: `0.1 + 0.2`, a mean of `-0.0`
/// (which the constructor takes as 0) and deviations split unevenly.
fn elt() -> EventLossTable {
    EventLossTable::new(
        &[0.1 + 0.2, 0.05, 1e-7],
        &[800.0 / 3.0, -0.0, 5000.0],
        &[200.0 / 7.0, 0.0, 1500.0],
        &[100.0, -0.0, 500.0],
        &[2000.0, 500.0, 20_000.0],
    )
    .unwrap()
}

fn units() -> UnitEventLossTables {
    UnitEventLossTables::new(
        &["e1", "e2", "e1", "e3"],
        &["A", "A", "B", "B"],
        &[0.01, 0.05, 0.01, 0.1 + 0.2],
        &[800.0, 200.0, 300.0, 100.0 / 3.0],
        &[200.0, 0.0, 50.0, 30.0],
        &[100.0, 0.0, 40.0, 0.0],
        &[2000.0, 500.0, 1000.0, 400.0],
    )
    .unwrap()
}

/// A year loss table with every optional part: slots above 2^53, times,
/// two label dimensions, more years than the largest year with a loss and
/// a source hash.
fn ylt_full() -> YearLossTable {
    YearLossTable::new(&[2, 1, 2, 5], &[5.0, 0.1 + 0.2, 1e-310, 7.0])
        .unwrap()
        .with_slots(vec![9, 1, (1 << 53) + 1, u64::MAX])
        .unwrap()
        .with_times(vec![0.5, 0.0, 1.0 / 3.0, 1.0])
        .unwrap()
        .with_labels(vec![
            (
                "peril".into(),
                vec!["wind".into(), "quake".into(), "wind".into(), "flood".into()],
            ),
            (
                "class".into(),
                vec!["a".into(), "b".into(), "a".into(), "\"quoted\"".into()],
            ),
        ])
        .unwrap()
        .with_n_years(10_000)
        .unwrap()
        .with_source_hash("blake3:0123abcd")
}

fn ylt_bare() -> YearLossTable {
    YearLossTable::new(&[3, 1], &[2.5, 4.0]).unwrap()
}

#[test]
fn an_event_loss_table_round_trips_bit_for_bit() {
    let t = elt();
    let back = EventLossTable::from_json(&t.to_json()).unwrap();
    assert_eq!(back, t);
    assert_eq!(bits(back.rates()), bits(t.rates()));
    assert_eq!(bits(back.means()), bits(t.means()));
    assert_eq!(bits(back.sd_independent()), bits(t.sd_independent()));
    assert_eq!(bits(back.sd_correlated()), bits(t.sd_correlated()));
    assert_eq!(bits(back.exposures()), bits(t.exposures()));
    assert_eq!(back.to_json(), t.to_json());
}

#[test]
fn unit_tables_round_trip_with_their_events_and_order() {
    let t = units();
    let back = UnitEventLossTables::from_json(&t.to_json()).unwrap();
    assert_eq!(back, t);
    assert_eq!(back.units(), t.units());
    assert_eq!(back.events(), t.events());
    assert_eq!(back.shared_events(), 1);
    let (a, b) = (back.long_columns(), t.long_columns());
    assert_eq!((&a.0, &a.1), (&b.0, &b.1));
    for (x, y) in a.2.iter().zip(&b.2) {
        assert_eq!(bits(x), bits(y));
    }
    assert_eq!(back.rolled().unwrap(), t.rolled().unwrap());
}

#[test]
fn a_year_loss_table_round_trips_with_every_part_and_with_none() {
    for t in [ylt_full(), ylt_bare()] {
        let text = t.to_json();
        let back = YearLossTable::from_json(&text).unwrap();
        assert_eq!(back, t, "{text}");
        assert_eq!(bits(back.losses()), bits(t.losses()));
        assert_eq!(
            back.times().map(bits),
            t.times().map(bits),
            "times bit for bit"
        );
        assert_eq!(back.to_json(), text);
    }
    let bare = ylt_bare().to_json();
    for key in ["slots", "times", "labels", "source_hash"] {
        assert!(!bare.contains(key), "{key} is absent when not set: {bare}");
    }
    let full = YearLossTable::from_json(&ylt_full().to_json()).unwrap();
    assert_eq!(full.n_years(), 10_000);
    assert_eq!(full.slots().unwrap()[3], u64::MAX);
    assert_eq!(full.labels()[1].0, "class", "label dimensions keep their order");
}

#[test]
fn a_source_hash_is_kept() {
    let t = ylt_bare().with_source_hash("blake3:feed");
    let back = YearLossTable::from_json(&t.to_json()).unwrap();
    assert_eq!(back.source_hash(), Some("blake3:feed"));
    // The events simulated from the reloaded table carry it as before.
    let events = |y: &YearLossTable| {
        y.events(None, prospicio_aggregate::ylt::Expansion::Tile)
            .unwrap()
    };
    assert_eq!(events(&back), events(&t));
}

#[test]
fn a_table_of_negative_losses_reloads_as_built() {
    let t = YearLossTable::from_negative_losses(&[1, 2], &[-5.0, -0.0]).unwrap();
    let back = YearLossTable::from_json(&t.to_json()).unwrap();
    assert_eq!(back, t);
    assert_eq!(bits(back.losses()), bits(&[5.0, 0.0]));
}

/// The reader's error is the constructor's, word for word.
#[test]
fn a_table_the_constructor_refuses_is_refused_with_its_message() {
    // An event loss table: no beta on [0, 2000] has mean 800/3 and sd 1600.
    let doc = elt().to_json();
    let mut v: serde_json::Value = serde_json::from_str(&doc).unwrap();
    v["sd_independent"][0] = 1500.0.into();
    let want = EventLossTable::new(
        &[0.1 + 0.2, 0.05, 1e-7],
        &[800.0 / 3.0, -0.0, 5000.0],
        &[1500.0, 0.0, 1500.0],
        &[100.0, -0.0, 500.0],
        &[2000.0, 500.0, 20_000.0],
    )
    .unwrap_err()
    .to_string();
    let got = EventLossTable::from_json(&v.to_string())
        .unwrap_err()
        .to_string();
    assert_eq!(got, want);
    assert!(got.contains("event row 0"), "{got}");

    // Unit tables: one event with two rates.
    let mut v: serde_json::Value = serde_json::from_str(&units().to_json()).unwrap();
    v["rates"][2] = 0.02.into();
    let got = UnitEventLossTables::from_json(&v.to_string())
        .unwrap_err()
        .to_string();
    assert!(got.contains("one event has one rate"), "{got}");

    // A year loss table: a time outside the year, a year 0, n_years below
    // the largest year, a label without one value per row.
    let full: serde_json::Value = serde_json::from_str(&ylt_full().to_json()).unwrap();
    let refused = |edit: &dyn Fn(&mut serde_json::Value), want: &str| {
        let mut v = full.clone();
        edit(&mut v);
        let got = YearLossTable::from_json(&v.to_string())
            .unwrap_err()
            .to_string();
        assert_eq!(got, want);
    };
    let base = || YearLossTable::new(&[2, 1, 2, 5], &[5.0, 0.1 + 0.2, 1e-310, 7.0]).unwrap();
    refused(
        &|v| v["times"][0] = 1.5.into(),
        &base()
            .with_times(vec![1.5, 0.0, 1.0 / 3.0, 1.0])
            .unwrap_err()
            .to_string(),
    );
    refused(
        &|v| v["years"][1] = 0.into(),
        &YearLossTable::new(&[2, 0, 2, 5], &[5.0, 0.3, 1e-310, 7.0])
            .unwrap_err()
            .to_string(),
    );
    refused(
        &|v| v["n_years"] = 4.into(),
        &base().with_n_years(4).unwrap_err().to_string(),
    );
    refused(
        &|v| {
            v["labels"][0]["values"]
                .as_array_mut()
                .unwrap()
                .pop()
                .unwrap();
        },
        &base()
            .with_labels(vec![(
                "peril".into(),
                vec!["wind".into(), "quake".into(), "wind".into()],
            )])
            .unwrap_err()
            .to_string(),
    );
}

#[test]
fn a_newer_version_and_another_format_are_refused() {
    let newer = |text: String| text.replace("\"format_version\":1", "\"format_version\":2");
    let msg = EventLossTable::from_json(&newer(elt().to_json()))
        .unwrap_err()
        .to_string();
    assert!(msg.contains("format_version 2"), "{msg}");
    assert!(UnitEventLossTables::from_json(&newer(units().to_json())).is_err());
    // The year loss table's version 2 holds occurrence ids (#1383), so its
    // newer version is one this build will never read.
    let ylt_newer = ylt_full()
        .to_json()
        .replace("\"format_version\":1", "\"format_version\":99");
    let msg = YearLossTable::from_json(&ylt_newer)
        .unwrap_err()
        .to_string();
    assert!(msg.contains("format_version 99"), "{msg}");
    // Each reader takes only its own format.
    assert!(EventLossTable::from_json(&units().to_json()).is_err());
    assert!(YearLossTable::from_json(&elt().to_json()).is_err());
    assert!(EventLossTable::from_json(&ylt_bare().to_json()).is_err());
}

/// 100,000 rows of full-precision numbers, the size a vendor's table
/// reaches: each document reloads bit for bit, and its size per row is the
/// one `docs/design/cat-inputs.md` states (an event loss table under 110
/// bytes a row, a year loss table with slots under 40).
#[test]
fn a_table_of_100000_rows_round_trips_at_the_stated_size() {
    let n = 100_000;
    let mut rng = StreamRng::new(1319, 0);
    let mut cols: [Vec<f64>; 5] = Default::default();
    for _ in 0..n {
        let e = 1e6 * (1.0 + 9.0 * rng.next_open01());
        let m = e * rng.next_open01();
        let room = (m * (e - m)).sqrt();
        cols[0].push(1e-3 * rng.next_open01());
        cols[1].push(m);
        cols[2].push(0.4 * room * rng.next_open01());
        cols[3].push(0.4 * room * rng.next_open01());
        cols[4].push(e);
    }
    let t = EventLossTable::new(&cols[0], &cols[1], &cols[2], &cols[3], &cols[4]).unwrap();
    let text = t.to_json();
    let back = EventLossTable::from_json(&text).unwrap();
    assert_eq!(back, t);
    assert_eq!(bits(back.means()), bits(&cols[1]));
    let per_row = text.len() as f64 / n as f64;
    println!("event loss table: {} bytes, {per_row:.1} a row", text.len());
    assert!(per_row < 110.0, "{per_row} bytes a row");

    let years: Vec<usize> = (0..n).map(|i| 1 + i / 10).collect();
    let losses: Vec<f64> = (0..n).map(|_| 1e7 * rng.next_open01()).collect();
    let slots: Vec<u64> = (0..n).map(|_| rng.next_u64() % 1_000_000).collect();
    let y = YearLossTable::new(&years, &losses)
        .unwrap()
        .with_slots(slots)
        .unwrap();
    let text = y.to_json();
    let back = YearLossTable::from_json(&text).unwrap();
    assert_eq!(back, y);
    let per_row = text.len() as f64 / n as f64;
    println!("year loss table: {} bytes, {per_row:.1} a row", text.len());
    assert!(per_row < 40.0, "{per_row} bytes a row");
}
