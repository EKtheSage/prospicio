//! Physical layout and malformed but otherwise readable Arrow files.

use std::io::Cursor;

use super::*;

fn sample() -> EventSet {
    EventSet::from_years(
        vec![vec![], vec![5., 2.], vec![], vec![7.], vec![]],
        u64::MAX,
    )
    .unwrap()
    .with_labels(vec![
        ("class".into(), vec!["B".into(), "A".into(), "A".into()]),
        (
            "peril".into(),
            vec!["wind".into(), "wind".into(), "rain".into()],
        ),
    ])
    .unwrap()
    .with_occurrence_ids(vec![Some(42), Some(42), None])
    .unwrap()
    .drawn_by_this_build()
}

fn read(batches: &[RecordBatch]) -> Result<EventSet, ArrowError> {
    let mut buf = Vec::new();
    let mut writer = FileWriter::try_new(&mut buf, batches[0].schema_ref()).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }
    writer.finish().unwrap();
    drop(writer);
    EventSet::read_ipc(Cursor::new(buf))
}

#[test]
fn arrow_lists_are_years_and_dictionaries_index_whole_combinations() {
    let set = sample();
    let mut bytes = Vec::new();
    set.write_ipc(&mut bytes).unwrap();
    let mut reader = arrow_ipc::reader::FileReader::try_new(Cursor::new(bytes), None).unwrap();
    let batch = reader.next().unwrap().unwrap();
    assert!(reader.next().is_none());
    let meta = batch.schema_ref().metadata();
    assert_eq!(meta[FORMAT_KEY], "event_set");
    assert_eq!(meta[FORMAT_VERSION_KEY], "1");
    let p: serde_json::Value = serde_json::from_str(&meta[PROVENANCE_KEY]).unwrap();
    assert_eq!(p["seed"], u64::MAX.to_string());
    assert_eq!(p["versions"][1][0], "prospicio-aggregate");
    let years = required::<LargeListArray>(batch.column(0), "events").unwrap();
    assert_eq!(years.value_offsets(), [0, 0, 2, 2, 3, 3]);
    let losses = required::<StructArray>(years.values(), "item").unwrap();
    let labels = |name| {
        required::<DictionaryArray<Int32Type>>(losses.column_by_name(name).unwrap(), name).unwrap()
    };
    for (name, values) in [
        ("label.class", ["A", "A", "B"]),
        ("label.peril", ["rain", "wind", "wind"]),
    ] {
        let d = labels(name);
        assert_eq!(d.keys().values().as_ref(), &[2, 1, 0]);
        let strings = required::<StringArray>(d.values(), name).unwrap();
        assert!(strings.iter().eq(values.map(Some)));
    }
    let ids = losses.column_by_name("occurrence_ids").unwrap();
    assert_eq!(ids.data_type(), &DataType::UInt64);
    assert!(ids.is_null(2));
}

#[test]
fn refuses_missing_or_foreign_metadata_and_extra_batches() {
    let batch = sample().ipc_batch().unwrap();
    for (key, value) in [
        (FORMAT_KEY, None),
        (FORMAT_KEY, Some("triangle")),
        (FORMAT_VERSION_KEY, Some("2")),
        (PROVENANCE_KEY, None),
        (PROVENANCE_KEY, Some("not json")),
        (PROVENANCE_KEY, Some("{}")),
    ] {
        let mut meta = batch.schema().metadata().clone();
        meta.remove(key);
        if let Some(value) = value {
            meta.insert(key, value);
        }
        let schema = Schema::new_with_metadata(batch.schema().fields().clone(), meta);
        let bad = RecordBatch::try_new(Arc::new(schema), batch.columns().to_vec()).unwrap();
        assert!(read(&[bad]).is_err(), "{key} = {value:?}");
    }
    assert!(read(&[batch.clone(), batch]).is_err());
}

// A two-year file with the given fields inside its event struct.
fn table(fields: Vec<(&str, ArrayRef)>) -> RecordBatch {
    let (fields, columns): (Vec<_>, Vec<_>) = fields
        .into_iter()
        .map(|(name, a)| (Field::new(name, a.data_type().clone(), true), a))
        .unzip();
    let items = StructArray::try_new(fields.into(), columns, None).unwrap();
    let events = LargeListArray::new(
        Arc::new(Field::new("item", items.data_type().clone(), true)),
        OffsetBuffer::new(vec![0, 2, 2].into()),
        Arc::new(items),
        None,
    );
    let schema = Schema::new_with_metadata(
        vec![Field::new("events", events.data_type().clone(), false)],
        sample().ipc_batch().unwrap().schema().metadata().clone(),
    );
    RecordBatch::try_new(Arc::new(schema), vec![Arc::new(events)]).unwrap()
}

#[test]
fn refuses_bad_loss_columns_and_mismatched_label_dictionaries() {
    let losses: ArrayRef = Arc::new(Float64Array::from(vec![1., 2.]));
    let wrong: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
    let nulls: ArrayRef = Arc::new(Float64Array::from(vec![Some(1.), None]));
    let ids: ArrayRef = Arc::new(UInt64Array::from(vec![1, 1 << 53]));
    let dict = |keys: Vec<i32>, values: Vec<Option<&str>>| -> ArrayRef {
        Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(keys),
                Arc::new(StringArray::from(values)),
            )
            .unwrap(),
        )
    };
    let class = dict(vec![0, 1], vec![Some("A"), Some("B")]);
    let peril = dict(vec![1, 0], vec![Some("wind"), Some("rain")]);
    let null_label = dict(vec![0, 1], vec![Some("wind"), None]);
    let decreasing: ArrayRef = Arc::new(Float64Array::from(vec![0.7, 0.6]));
    let outside_year: ArrayRef = Arc::new(Float64Array::from(vec![0.7, 1.1]));
    let uninsured: ArrayRef = Arc::new(Float64Array::from(vec![1., 1.]));
    let l = ("losses", losses);
    for fields in [
        vec![("times", wrong.clone())],
        vec![("losses", wrong.clone())],
        vec![("losses", nulls.clone())],
        vec![l.clone(), l.clone()],
        vec![l.clone(), ("times", nulls)],
        vec![l.clone(), ("times", decreasing)],
        vec![l.clone(), ("times", outside_year)],
        vec![l.clone(), ("sums_insured", uninsured)],
        vec![l.clone(), ("sums_insured", wrong.clone())],
        vec![l.clone(), ("occurrence_ids", wrong.clone())],
        vec![l.clone(), ("occurrence_ids", ids)],
        vec![l.clone(), ("label.class", wrong)],
        vec![l.clone(), ("label.class", null_label)],
        vec![l.clone(), ("label.class", class), ("label.peril", peril)],
        vec![l, ("unknown", Arc::new(Float64Array::from(vec![0., 0.])))],
    ] {
        assert!(read(&[table(fields)]).is_err());
    }
}

#[test]
fn refuses_aggregate_shape_and_combination_mismatches() {
    let events = table(vec![("losses", Arc::new(Float64Array::from(vec![1., 2.])))]);
    let amounts = FixedSizeListArray::new(
        Arc::new(Field::new("item", DataType::Float64, false)),
        1,
        Arc::new(Float64Array::from(vec![10., 20.])),
        None,
    );
    let with = |of_column: &str| {
        let field = Field::new("aggregate", amounts.data_type().clone(), false)
            .with_metadata(HashMap::from([(OF_COLUMN.into(), of_column.into())]));
        let schema = Schema::new_with_metadata(
            vec![events.schema().field(0).clone(), field],
            events.schema().metadata().clone(),
        );
        RecordBatch::try_new(
            Arc::new(schema),
            vec![events.column(0).clone(), Arc::new(amounts.clone())],
        )
        .unwrap()
    };
    assert_eq!(
        read(&[with("[0]")]).unwrap().aggregate_part(1),
        Some(&[20.][..])
    );
    for invalid in ["[]", "[0,0]", "[1]", "[-1]", "null"] {
        assert!(read(&[with(invalid)]).is_err(), "{invalid}");
    }
}

// Arrow's file reader converts the signed lengths in a Block to usize.
// Feed it a structurally valid footer with a corrupt body length through
// both readers. They must return an error before the allocation.
#[test]
fn negative_and_overlapping_block_lengths_are_errors() {
    let mut bytes = Vec::new();
    sample().write_ipc(&mut bytes).unwrap();
    let end = bytes.len() - 10;
    let len = arrow_ipc::reader::read_footer_length(bytes[end..].try_into().unwrap()).unwrap();
    let footer = arrow_ipc::root_as_footer(&bytes[end - len..end]).unwrap();
    let mut block = *footer.recordBatches().unwrap().get(0);
    let pos = bytes
        .windows(block.0.len())
        .rposition(|w| w == block.0)
        .unwrap();
    for bad in [-1, i64::MAX] {
        block.set_bodyLength(bad);
        bytes[pos..pos + block.0.len()].copy_from_slice(&block.0);
        assert!(EventSet::read_ipc(Cursor::new(&bytes)).is_err());
        assert!(prospicio_prob::PredictiveDistribution::read_ipc(Cursor::new(&bytes)).is_err());
    }
}

#[test]
fn refuses_offsets_that_skip_duplicate_or_overrun_a_loss() {
    let mut bytes = Vec::new();
    sample().write_ipc(&mut bytes).unwrap();
    // The six signed little-endian offsets are the LargeList's own
    // buffer. Change only that buffer, leaving the file and schema intact.
    let offsets: Vec<_> = [0_i64, 0, 2, 2, 3, 3]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let pos = bytes
        .windows(offsets.len())
        .position(|w| w == offsets)
        .unwrap();
    for (i, bad) in [(1, -1_i64), (3, 1), (5, 4)] {
        let mut file = bytes.clone();
        let start = pos + 8 * i;
        file[start..start + 8].copy_from_slice(&bad.to_le_bytes());
        assert!(EventSet::read_ipc(Cursor::new(file)).is_err());
    }
}

#[test]
fn a_label_dictionary_is_limited_by_total_utf8_bytes() {
    let limit = i32::MAX as usize;
    assert!(super::check_dictionary_bytes([limit - 3, 3].into_iter()).is_ok());
    assert!(super::check_dictionary_bytes([limit - 3, 4].into_iter()).is_err());
    assert!(super::check_dictionary_bytes([limit + 1].into_iter()).is_err());
}
