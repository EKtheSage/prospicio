//! Arrow IPC files for [`EventSet`] (the `arrow` feature), version 1.
//!
//! One record batch, one row per year. `events` is a `LargeList` of
//! structs, so all loss columns share the same 64-bit offsets, including
//! repeated offsets for empty years. `losses`, `times` and `sums_insured`
//! are Float64. `occurrence_ids` is UInt64 with a null for a loss without
//! an id. Only `losses` is required. No other field may contain nulls.
//!
//! Each `label.<dimension>` in dimension order is a Dictionary(Int32,
//! Utf8). The dictionaries are the columns of the label combinations
//! table, including unused and aggregate-only combinations. Keys are the
//! same in every dimension and index whole combinations, so e.g. the
//! same peril can appear in two dictionary slots for different classes.
//!
//! When present, `aggregate` is a FixedSizeList of Float64 amounts per
//! year. Its field metadata `risk_rs.of_column` is a JSON array of the
//! columns' combination indices (zero without labels).
//!
//! Schema metadata: `risk_rs.format` = `event_set`, `risk_rs.format_version`
//! = `1` and `risk_rs.provenance` = the JSON document's run record.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, Write};
use std::sync::Arc;

use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, FixedSizeListArray, Float64Array, Int32Array, LargeListArray,
    RecordBatch, StringArray, StructArray, UInt64Array,
};
use arrow_buffer::OffsetBuffer;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{ArrowError, DataType, Field, Schema};
use prospicio_prob::ipc::{FORMAT_KEY, FORMAT_VERSION_KEY, PROVENANCE_KEY, read_ipc_file};

use super::{AggregatePart, EventSet, Labels, NO_ID, json::from_saved_losses};

#[cfg(test)]
mod tests;

const FORMAT: &str = "event_set";
const VERSION: &str = "1";
const OF_COLUMN: &str = "risk_rs.of_column";
const LABEL: &str = "label.";

fn invalid(message: impl std::fmt::Display) -> ArrowError {
    ArrowError::ParseError(format!("event set IPC: {message}"))
}

// Arrow Utf8 uses signed 32-bit byte offsets. Its infallible constructor
// panics on overflow, even when the dictionary keys themselves fit i32.
fn check_dictionary_bytes(mut lengths: impl Iterator<Item = usize>) -> Result<(), ArrowError> {
    lengths
        .try_fold(0_i32, |n, len| n.checked_add(i32::try_from(len).ok()?))
        .ok_or_else(|| invalid("label dictionary exceeds the Arrow Utf8 size limit"))?;
    Ok(())
}

impl EventSet {
    /// Writes the simulated years as an Arrow IPC file. The loss columns
    /// share a list's offsets, so years without losses have empty lists.
    /// The optional aggregate part is a separate fixed-width list per year.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    /// use std::io::Cursor;
    ///
    /// let years = EventSet::from_years(vec![vec![], vec![5.0, 2.0], vec![]], 7)?;
    /// let mut bytes = Vec::new();
    /// years.write_ipc(&mut bytes)?;
    /// assert_eq!(EventSet::read_ipc(Cursor::new(bytes))?, years);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write_ipc<W: Write>(&self, w: W) -> Result<(), ArrowError> {
        let batch = self.ipc_batch()?;
        let mut writer = FileWriter::try_new(w, batch.schema_ref())?;
        writer.write(&batch)?;
        writer.finish()
    }

    /// Reads a file written by [`write_ipc`](Self::write_ipc), including
    /// the originating run's samplers, stream scheme, versions and hash.
    pub fn read_ipc<R: Read + Seek>(r: R) -> Result<Self, ArrowError> {
        let (_, batches) = read_ipc_file(r)?;
        let [batch] = batches.as_slice() else {
            return Err(invalid("expected one record batch"));
        };
        Self::from_ipc_batch(batch)
    }

    fn ipc_batch(&self) -> Result<RecordBatch, ArrowError> {
        let mut fields = Vec::new();
        let mut columns = Vec::new();
        let mut push = |name: &str, array: ArrayRef, nullable| {
            fields.push(Field::new(name, array.data_type().clone(), nullable));
            columns.push(array);
        };
        push(
            "losses",
            Arc::new(Float64Array::from(self.losses.clone())),
            false,
        );
        for (name, values) in [("times", &self.times), ("sums_insured", &self.sums_insured)] {
            if let Some(values) = values {
                push(name, Arc::new(Float64Array::from(values.clone())), false);
            }
        }
        if let Some(o) = &self.occurrences {
            let ids: UInt64Array = o
                .ids
                .iter()
                .map(|&id| (id != NO_ID).then_some(id))
                .collect();
            push("occurrence_ids", Arc::new(ids), true);
        }
        if let Some(labels) = &self.labels {
            let indices = labels
                .of_loss
                .iter()
                .map(|&i| i32::try_from(i))
                .collect::<Result<Vec<_>, _>>()
                .map_err(invalid)?;
            let keys = Int32Array::from(indices);
            for (d, dim) in labels.dims.iter().enumerate() {
                check_dictionary_bytes(labels.combinations.iter().map(|c| c[d].len()))?;
                let values = StringArray::from_iter_values(
                    labels.combinations.iter().map(|c| c[d].as_str()),
                );
                let dict = DictionaryArray::<Int32Type>::try_new(keys.clone(), Arc::new(values))?;
                push(&format!("{LABEL}{dim}"), Arc::new(dict), false);
            }
        }
        let losses = StructArray::try_new(fields.into(), columns, None)?;
        let offsets =
            OffsetBuffer::<i64>::try_from_lengths(self.offsets.windows(2).map(|w| w[1] - w[0]))
                .map_err(invalid)?;
        let events = LargeListArray::try_new(
            Arc::new(Field::new("item", losses.data_type().clone(), false)),
            offsets,
            Arc::new(losses),
            None,
        )?;
        let mut fields = vec![Field::new("events", events.data_type().clone(), false)];
        let mut columns: Vec<ArrayRef> = vec![Arc::new(events)];
        if let Some(part) = &self.aggregate {
            let amounts = FixedSizeListArray::try_new_with_length(
                Arc::new(Field::new("item", DataType::Float64, false)),
                i32::try_from(part.of_column.len()).map_err(invalid)?,
                Arc::new(Float64Array::from(part.amounts.clone())),
                None,
                self.n_sims(),
            )?;
            let metadata = HashMap::from([(
                OF_COLUMN.into(),
                serde_json::to_string(&part.of_column).map_err(invalid)?,
            )]);
            fields.push(
                Field::new("aggregate", amounts.data_type().clone(), false).with_metadata(metadata),
            );
            columns.push(Arc::new(amounts));
        }
        let schema = Schema::new_with_metadata(
            fields,
            HashMap::from([
                (FORMAT_KEY.into(), FORMAT.into()),
                (FORMAT_VERSION_KEY.into(), VERSION.into()),
                (PROVENANCE_KEY.into(), self.provenance_json().to_string()),
            ]),
        );
        RecordBatch::try_new(Arc::new(schema), columns)
    }

    fn from_ipc_batch(batch: &RecordBatch) -> Result<Self, ArrowError> {
        let schema = batch.schema_ref();
        let metadata = schema.metadata();
        let get = |key: &str| {
            metadata
                .get(key)
                .map(String::as_str)
                .ok_or_else(|| invalid(format!("missing {key}")))
        };
        if get(FORMAT_KEY)? != FORMAT {
            return Err(invalid("expected format event_set"));
        }
        if get(FORMAT_VERSION_KEY)? != VERSION {
            return Err(invalid("unsupported format version"));
        }
        let record = serde_json::from_str(get(PROVENANCE_KEY)?).map_err(invalid)?;
        if !(1..=2).contains(&batch.num_columns())
            || schema.field(0).name() != "events"
            || (batch.num_columns() == 2 && schema.field(1).name() != "aggregate")
        {
            return Err(invalid("expected events and an optional aggregate column"));
        }
        let years = required::<LargeListArray>(batch.column(0), "events")?;
        let losses = required::<StructArray>(years.values(), "events item")?;
        let offsets = years
            .value_offsets()
            .iter()
            .map(|&n| usize::try_from(n))
            .collect::<Result<Vec<_>, _>>()
            .map_err(invalid)?;
        if offsets.len() < 2
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&losses.len())
            || offsets.windows(2).any(|p| p[0] > p[1])
        {
            return Err(invalid("year offsets do not cover the losses"));
        }
        let mut seen = HashSet::new();
        let mut labels = Vec::new();
        for (field, column) in losses.fields().iter().zip(losses.columns()) {
            let name = field.name().as_str();
            if !seen.insert(name) || column.len() != losses.len() {
                return Err(invalid(format!("duplicate or misaligned {name}")));
            }
            match name {
                "losses" | "times" | "sums_insured" | "occurrence_ids" => {}
                _ => {
                    let dim = name
                        .strip_prefix(LABEL)
                        .filter(|d| !matches!(*d, "kind" | "layer"))
                        .ok_or_else(|| invalid(format!("unexpected event field {name:?}")))?;
                    labels.push((dim, column));
                }
            }
        }
        let floats = |name: &str| -> Result<Vec<f64>, ArrowError> {
            let a = losses
                .column_by_name(name)
                .ok_or_else(|| invalid(format!("missing {name}")))?;
            Ok(required::<Float64Array>(a, name)?.values().to_vec())
        };
        let mut set = from_saved_losses(offsets, floats("losses")?, &record, 2).map_err(invalid)?;
        if seen.contains("times") {
            set = set.with_times(floats("times")?).map_err(invalid)?;
        }
        if seen.contains("sums_insured") {
            set = set
                .with_sums_insured(floats("sums_insured")?)
                .map_err(invalid)?;
        }
        if let Some(column) = losses.column_by_name("occurrence_ids") {
            let ids = column
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| invalid("occurrence_ids must be UInt64"))?;
            set = set
                .with_occurrence_ids(ids.iter().collect())
                .map_err(invalid)?;
        }
        if !labels.is_empty() {
            set.labels = Some(read_labels(&labels)?);
        }
        if batch.num_columns() == 2 {
            let n = set.labels.as_ref().map_or(1, |l| l.combinations.len());
            let aggregate = required::<FixedSizeListArray>(batch.column(1), "aggregate")?;
            let raw = schema
                .field(1)
                .metadata()
                .get(OF_COLUMN)
                .ok_or_else(|| invalid(format!("missing {OF_COLUMN}")))?;
            let of_column: Vec<usize> = serde_json::from_str(raw).map_err(invalid)?;
            let amounts = required::<Float64Array>(aggregate.values(), "aggregate item")?;
            if of_column.is_empty()
                || of_column.iter().any(|&c| c >= n)
                || usize::try_from(aggregate.value_length()).ok() != Some(of_column.len())
                || years.len().checked_mul(of_column.len()) != Some(amounts.len())
            {
                return Err(invalid("aggregate amounts do not fit the years and labels"));
            }
            set.aggregate = Some(AggregatePart {
                of_column,
                amounts: amounts.values().to_vec(),
            });
        }
        Ok(set)
    }
}

fn required<'a, T: Array + 'static>(a: &'a ArrayRef, name: &str) -> Result<&'a T, ArrowError> {
    if a.null_count() != 0 {
        return Err(invalid(format!("{name} contains nulls")));
    }
    a.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| invalid(format!("wrong type for {name}")))
}

fn read_labels(columns: &[(&str, &ArrayRef)]) -> Result<Labels, ArrowError> {
    let mut combinations = Vec::new();
    let mut of_loss = Vec::new();
    let mut dims = Vec::new();
    for &(dim, column) in columns {
        let dict = required::<DictionaryArray<Int32Type>>(column, dim)?;
        let values = required::<StringArray>(dict.values(), dim)?;
        if dims.is_empty() {
            combinations.resize_with(values.len(), Vec::new);
            for &key in dict.keys().values() {
                let i = usize::try_from(key).map_err(invalid)?;
                if i >= values.len() {
                    return Err(invalid("label key outside its dictionary"));
                }
                of_loss.push(i);
            }
        } else if values.len() != combinations.len()
            || !dict
                .keys()
                .values()
                .iter()
                .map(|&i| i as usize)
                .eq(of_loss.iter().copied())
        {
            return Err(invalid(
                "label dictionaries do not index the same combinations",
            ));
        }
        for (i, combination) in combinations.iter_mut().enumerate() {
            combination.push(values.value(i).to_owned());
        }
        dims.push(dim.to_owned());
    }
    if combinations.windows(2).any(|p| p[0] >= p[1]) {
        return Err(invalid("label combinations must be distinct and sorted"));
    }
    Ok(Labels {
        dims,
        combinations,
        of_loss,
    })
}
