//! [`PredictiveDistribution`] to and from Arrow IPC files (the `arrow`
//! feature).
//!
//! # Format, version 1
//!
//! One `Float64` column per component, in component order, with no nulls:
//! column `j` is component `j`'s draws and row `i` is simulation `i`. Any
//! Arrow reader (pyarrow, R `arrow`, Polars) therefore sees a table whose
//! columns are the marginals and whose rows are joint draws.
//!
//! Schema metadata:
//!
//! | Key | Value |
//! |---|---|
//! | `risk_rs.format` | `"predictive_distribution"` |
//! | `risk_rs.format_version` | `"1"` |
//! | `risk_rs.dims` | JSON array of dimension names |
//! | `risk_rs.provenance` | JSON object, see below |
//!
//! Each field has `risk_rs.key`: a JSON array with one tagged value per
//! dimension, `{"int": 2019}`, `{"text": "Auto"}` or
//! `{"period": {"start": "2019-01", "grain": "Y"}}` (grain `M`, `Q`, `S` or
//! `Y`). The field name is the key's values joined by `/` (`"Auto/2019"`,
//! or `"total"` for an empty key); it is for people, and readers use
//! `risk_rs.key`.
//!
//! The provenance object has `model`, `parameters` and `versions` (arrays
//! of `[name, value]` pairs), `seed`, `stream_scheme` and `input_hash`
//! (strings or `null`), and `samplers` (an array of `[family, sampler id]`
//! pairs strictly sorted by family, so one per family, e.g.
//! `[["gamma", "marsaglia-tsang/2026-10"]]`, or `null`; see
//! [`Provenance::samplers`]; readers reject any other order). The seed is
//! a decimal string because JSON numbers lose precision above 2^53.
//! The optional `sources` array contains one flat provenance object per
//! input, preserving order, repeated inputs and full precision (#1395).
//!
//! A change to any of this is a new `format_version`, except a new
//! optional provenance key: readers look keys up by name and ignore the
//! others, and read a missing key as `null`, so files with and without it
//! are both version 1. `samplers` was added that way on 2026-10-08; a file
//! without it was written by an earlier build, and reads with `samplers`
//! `None` (not recorded). Readers reject versions they do not know.

use std::collections::HashMap;
use std::fmt;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Float64Array, RecordBatch};
use arrow_ipc::reader::{FileReader, read_footer_length};
use arrow_ipc::writer::FileWriter;
use arrow_schema::{ArrowError, DataType, Field, Schema};
use serde_json::{Value, json};

use crate::predictive::{ComponentKey, PredictiveDistribution};
use crate::predictive_json::{
    component_key_from_json, key_value_to_json, provenance_from_json, provenance_to_json,
};

/// Schema metadata key naming the format.
pub const FORMAT_KEY: &str = "risk_rs.format";
/// Value of [`FORMAT_KEY`] for a `PredictiveDistribution`.
pub const FORMAT: &str = "predictive_distribution";
/// Schema metadata key holding the format version.
pub const FORMAT_VERSION_KEY: &str = "risk_rs.format_version";
/// The format version this module writes and reads.
pub const FORMAT_VERSION: &str = "1";
/// Schema metadata key holding the dimension names.
pub const DIMS_KEY: &str = "risk_rs.dims";
/// Schema metadata key holding the provenance.
pub const PROVENANCE_KEY: &str = "risk_rs.provenance";
/// Field metadata key holding a component's key.
pub const COMPONENT_KEY: &str = "risk_rs.key";

/// Why a distribution could not be written or read.
#[derive(Debug)]
pub enum IpcError {
    /// Arrow could not write or read the file.
    Arrow(ArrowError),
    /// The data is not a version-1 `PredictiveDistribution`.
    Format(String),
    /// The data is well formed but fails `PredictiveDistribution`'s checks
    /// (for example, a repeated key or a non-finite draw).
    Invalid(prospicio_core::Error),
}

impl fmt::Display for IpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arrow(e) => write!(f, "arrow: {e}"),
            Self::Format(msg) => write!(f, "not a predictive distribution: {msg}"),
            Self::Invalid(e) => write!(f, "invalid predictive distribution: {e}"),
        }
    }
}

impl std::error::Error for IpcError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Arrow(e) => Some(e),
            Self::Format(_) => None,
            Self::Invalid(e) => Some(e),
        }
    }
}

impl From<ArrowError> for IpcError {
    fn from(e: ArrowError) -> Self {
        Self::Arrow(e)
    }
}

impl From<prospicio_core::Error> for IpcError {
    fn from(e: prospicio_core::Error) -> Self {
        Self::Invalid(e)
    }
}

fn format_error(msg: impl Into<String>) -> IpcError {
    IpcError::Format(msg.into())
}

impl PredictiveDistribution {
    /// This distribution as one Arrow record batch, in the format described
    /// in the [module docs](crate::ipc).
    pub fn to_record_batch(&self) -> Result<RecordBatch, IpcError> {
        let n = self.n_components();
        let mut fields = Vec::with_capacity(n);
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(n);
        for (j, key) in self.components().iter().enumerate() {
            let key_json = Value::Array(key.iter().map(key_value_to_json).collect());
            let field = Field::new(field_name(key), DataType::Float64, false).with_metadata(
                HashMap::from([(COMPONENT_KEY.to_string(), key_json.to_string())]),
            );
            let column: Float64Array = self
                .draw_matrix()
                .iter()
                .skip(j)
                .step_by(n)
                .copied()
                .collect();
            fields.push(field);
            columns.push(Arc::new(column));
        }
        let metadata = HashMap::from([
            (FORMAT_KEY.to_string(), FORMAT.to_string()),
            (FORMAT_VERSION_KEY.to_string(), FORMAT_VERSION.to_string()),
            (DIMS_KEY.to_string(), json!(self.dims()).to_string()),
            (
                PROVENANCE_KEY.to_string(),
                provenance_to_json(self.provenance()).to_string(),
            ),
        ]);
        let schema = Schema::new_with_metadata(fields, metadata);
        Ok(RecordBatch::try_new(Arc::new(schema), columns)?)
    }

    /// The distribution in `batch`, as written by
    /// [`to_record_batch`](Self::to_record_batch).
    pub fn from_record_batch(batch: &RecordBatch) -> Result<Self, IpcError> {
        from_batches(batch.schema_ref(), std::slice::from_ref(batch))
    }

    /// Writes this distribution to `w` as an Arrow IPC file (Feather v2),
    /// readable by `pyarrow.feather.read_table` or R's
    /// `arrow::read_feather`.
    pub fn write_ipc<W: Write>(&self, w: W) -> Result<(), IpcError> {
        let batch = self.to_record_batch()?;
        let mut writer = FileWriter::try_new(w, batch.schema_ref())?;
        writer.write(&batch)?;
        writer.finish()?;
        Ok(())
    }

    /// Reads a distribution written by [`write_ipc`](Self::write_ipc). The
    /// file may hold several record batches; their rows are the simulations
    /// in order.
    pub fn read_ipc<R: Read + Seek>(r: R) -> Result<Self, IpcError> {
        let (schema, batches) = read_ipc_file(r)?;
        from_batches(&schema, &batches)
    }
}

/// Check the physical ranges before Arrow allocates the footer and
/// blocks. Arrow 60 assumes signed block lengths fit usize. R also uses
/// the format tag here to dispatch without loading the table twice.
#[doc(hidden)]
pub fn ipc_file_format<R: Read + Seek>(mut r: R) -> Result<Option<String>, ArrowError> {
    let invalid = || ArrowError::ParseError("invalid Arrow IPC file or block length".into());
    let trailer = r.seek(SeekFrom::End(-10))?;
    let mut buf = [0; 10];
    r.read_exact(&mut buf)?;
    let len = read_footer_length(buf)?;
    let start = trailer.checked_sub(len as u64).ok_or_else(invalid)?;
    r.rewind()?;
    let mut magic = [0; 6];
    r.read_exact(&mut magic)?;
    if &magic != b"ARROW1" {
        return Err(invalid());
    }
    r.seek(SeekFrom::Start(start))?;
    let mut bytes = vec![0; len];
    r.read_exact(&mut bytes)?;
    let footer = arrow_ipc::root_as_footer(&bytes)
        .map_err(|e| ArrowError::ParseError(format!("invalid Arrow IPC footer: {e}")))?;
    for blocks in [footer.dictionaries(), footer.recordBatches()]
        .into_iter()
        .flatten()
    {
        for block in blocks {
            let offset = u64::try_from(block.offset()).map_err(|_| invalid())?;
            let body = u64::try_from(block.bodyLength()).map_err(|_| invalid())?;
            let meta = u64::try_from(block.metaDataLength()).map_err(|_| invalid())?;
            if meta < 8
                || offset
                    .checked_add(meta)
                    .and_then(|n| n.checked_add(body))
                    .is_none_or(|end| end > start)
            {
                return Err(invalid());
            }
        }
    }
    Ok(footer
        .schema()
        .and_then(|s| s.custom_metadata())
        .and_then(|kv| {
            kv.iter()
                .find(|pair| pair.key() == Some(FORMAT_KEY))
                .and_then(|pair| pair.value())
                .map(str::to_owned)
        }))
}

/// Shared by the predictive and event set readers. Keep a decoder panic
/// on corrupt nested buffers inside the Rust boundary.
#[doc(hidden)]
pub fn read_ipc_file<R: Read + Seek>(
    mut r: R,
) -> Result<(Arc<Schema>, Vec<RecordBatch>), ArrowError> {
    ipc_file_format(&mut r)?;
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let reader = FileReader::try_new(r, None)?;
        let schema = reader.schema();
        Ok((schema, reader.collect::<Result<_, _>>()?))
    }))
    .map_err(|_| ArrowError::ParseError("malformed Arrow IPC data".into()))?
}

fn from_batches(
    schema: &Schema,
    batches: &[RecordBatch],
) -> Result<PredictiveDistribution, IpcError> {
    let meta = schema.metadata();
    let get = |k: &str| {
        meta.get(k)
            .ok_or_else(|| format_error(format!("schema metadata has no {k}")))
    };
    if get(FORMAT_KEY)? != FORMAT {
        return Err(format_error(format!("{FORMAT_KEY} is not {FORMAT:?}")));
    }
    let version = get(FORMAT_VERSION_KEY)?;
    if version != FORMAT_VERSION {
        return Err(format_error(format!(
            "format version {version:?} is not supported (expected {FORMAT_VERSION:?})"
        )));
    }
    let dims: Vec<String> = parse_json(get(DIMS_KEY)?, DIMS_KEY)?
        .as_array()
        .and_then(|a| a.iter().map(|d| d.as_str().map(String::from)).collect())
        .ok_or_else(|| format_error(format!("{DIMS_KEY} is not an array of strings")))?;
    let provenance = provenance_from_json(&parse_json(get(PROVENANCE_KEY)?, PROVENANCE_KEY)?)
        .map_err(format_error)?;

    let mut components = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        if field.data_type() != &DataType::Float64 {
            return Err(format_error(format!(
                "column {:?} is {}, not Float64",
                field.name(),
                field.data_type()
            )));
        }
        let raw = field.metadata().get(COMPONENT_KEY).ok_or_else(|| {
            format_error(format!("column {:?} has no {COMPONENT_KEY}", field.name()))
        })?;
        components
            .push(component_key_from_json(&parse_json(raw, COMPONENT_KEY)?).map_err(format_error)?);
    }

    let n_components = components.len();
    let len = batches
        .iter()
        .try_fold(0usize, |n, batch| n.checked_add(batch.num_rows()))
        .and_then(|n| n.checked_mul(n_components))
        .ok_or_else(|| format_error("draw matrix is too large"))?;
    let mut draws = vec![0.0; len];
    let mut first_row = 0;
    for batch in batches {
        for (j, column) in batch.columns().iter().enumerate() {
            let column = column
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| format_error("a column is not Float64"))?;
            if column.null_count() > 0 {
                return Err(format_error(format!(
                    "column {:?} has nulls",
                    schema.field(j).name()
                )));
            }
            for (i, &x) in column.values().iter().enumerate() {
                draws[(first_row + i) * n_components + j] = x;
            }
        }
        first_row += batch.num_rows();
    }
    Ok(PredictiveDistribution::from_draws(
        dims, components, draws, provenance,
    )?)
}

fn parse_json(raw: &str, what: &str) -> Result<Value, IpcError> {
    serde_json::from_str(raw).map_err(|e| format_error(format!("{what} is not JSON: {e}")))
}

fn field_name(key: &ComponentKey) -> String {
    if key.is_empty() {
        return "total".into();
    }
    key.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::provenance::Provenance;
    use crate::provenance::{
        GAMMA_SAMPLER, HAWKES_EVENT_SET_SAMPLER, InputHasher, SIM_INDEX_SCHEME,
    };
    use prospicio_core::{Grain, Month, Period};

    fn sample() -> PredictiveDistribution {
        let q = |y, m| Period::containing(Month::new(y, m).unwrap(), Grain::Quarter);
        PredictiveDistribution::from_draws(
            vec!["lob".into(), "origin".into(), "layer".into()],
            vec![
                vec!["Auto".into(), q(2020, 1).into(), 1.into()],
                vec!["Auto".into(), q(2020, 4).into(), 1.into()],
                vec!["Home".into(), Period::year(2019).into(), 2.into()],
            ],
            vec![
                1.0, 2.0, 3.0, -0.5, 5.5, 6.25, 7.0, 8.0, 9.0e12, 10.0, 11.0, 12.0,
            ],
            Provenance::new("test")
                .param("n_sims", 4)
                .param("note", "a \"quoted\" value")
                .seed(u64::MAX, SIM_INDEX_SCHEME)
                .input_hash(InputHasher::new().str("tri").finish()),
        )
        .unwrap()
    }

    fn assert_same(a: &PredictiveDistribution, b: &PredictiveDistribution) {
        assert_eq!(a.dims(), b.dims());
        assert_eq!(a.components(), b.components());
        assert_eq!(a.n_sims(), b.n_sims());
        assert_eq!(a.draw_matrix(), b.draw_matrix());
        assert_eq!(a.provenance(), b.provenance());
    }

    #[test]
    fn ipc_round_trip() {
        let pd = sample();
        let mut buf = Vec::new();
        pd.write_ipc(&mut buf).unwrap();
        let back = PredictiveDistribution::read_ipc(Cursor::new(buf)).unwrap();
        assert_same(&pd, &back);
    }

    /// The build rides in the provenance metadata, and only when known
    /// (#1323).
    #[test]
    fn ipc_round_trips_the_build() {
        for build in [None, Some(format!("git:{}", "a".repeat(40)))] {
            let base = sample();
            let mut p = base.provenance().clone();
            p.build = build.clone();
            let pd = PredictiveDistribution::from_draws(
                base.dims().to_vec(),
                base.components().to_vec(),
                base.draw_matrix().to_vec(),
                p,
            )
            .unwrap();
            let batch = pd.to_record_batch().unwrap();
            let prov: Value =
                serde_json::from_str(&batch.schema().metadata()[PROVENANCE_KEY]).unwrap();
            assert_eq!(prov.get("build").is_some(), build.is_some());
            let mut buf = Vec::new();
            pd.write_ipc(&mut buf).unwrap();
            let back = PredictiveDistribution::read_ipc(Cursor::new(buf)).unwrap();
            assert_eq!(back.provenance().build, build);
        }
    }

    #[test]
    fn record_batch_layout() {
        let batch = sample().to_record_batch().unwrap();
        assert_eq!(batch.num_rows(), 4);
        assert_eq!(batch.num_columns(), 3);
        let names: Vec<_> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(names, ["Auto/2020Q1/1", "Auto/2020Q2/1", "Home/2019/2"]);
        let col1 = batch
            .column(1)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(col1.values(), &[2.0, 5.5, 8.0, 11.0]);
        let schema = batch.schema();
        assert_eq!(
            schema.field(1).metadata()[COMPONENT_KEY],
            r#"[{"text":"Auto"},{"period":{"grain":"Q","start":"2020-04"}},{"int":1}]"#
        );
        let prov: Value = serde_json::from_str(&batch.schema().metadata()[PROVENANCE_KEY]).unwrap();
        assert_eq!(prov["seed"], json!(u64::MAX.to_string()));
        assert_eq!(prov["parameters"][0], json!(["n_sims", "4"]));
        assert_eq!(prov["stream_scheme"], json!(SIM_INDEX_SCHEME));
        assert_eq!(
            prov["samplers"],
            json!([
                ["gamma", GAMMA_SAMPLER],
                ["hawkes_event_set", HAWKES_EVENT_SET_SAMPLER]
            ])
        );
    }

    #[test]
    fn provenance_without_samplers_reads_as_not_recorded() {
        let pd = sample();
        let batch = pd.to_record_batch().unwrap();
        let mut prov: Value =
            serde_json::from_str(&batch.schema().metadata()[PROVENANCE_KEY]).unwrap();
        let mut want = pd.provenance().clone();
        want.samplers = None;

        // Files written before samplers were recorded have no key at all.
        prov.as_object_mut().unwrap().remove("samplers");
        let old = with_schema_meta(&batch, PROVENANCE_KEY, Some(&prov.to_string()));
        let back = PredictiveDistribution::from_record_batch(&old).unwrap();
        assert_eq!(back.provenance(), &want);
        // Same streams as a file written now, but not the same draws.
        assert!(back.provenance().shares_streams(pd.provenance()));
        assert!(!back.provenance().replays_same_draws(pd.provenance()));

        prov["samplers"] = Value::Null;
        let null = with_schema_meta(&batch, PROVENANCE_KEY, Some(&prov.to_string()));
        assert_eq!(
            PredictiveDistribution::from_record_batch(&null)
                .unwrap()
                .provenance(),
            &want
        );

        // A result without draws writes null and reads back None.
        let unseeded = PredictiveDistribution::from_draws(
            vec![],
            vec![vec![]],
            vec![1.0, 2.0],
            Provenance::new("fit"),
        )
        .unwrap();
        let mut buf = Vec::new();
        unseeded.write_ipc(&mut buf).unwrap();
        let back = PredictiveDistribution::read_ipc(Cursor::new(buf)).unwrap();
        assert_eq!(back.provenance().samplers, None);

        prov["samplers"] = json!([["gamma"]]);
        let bad = with_schema_meta(&batch, PROVENANCE_KEY, Some(&prov.to_string()));
        assert!(format_err(&bad).contains("samplers"));

        // Out of order or a family twice: a writer that breaks the spec
        // would otherwise never replay a record this build makes.
        for pairs in [
            json!([["gamma", GAMMA_SAMPLER], ["beta", "x/2026-11"]]),
            json!([["gamma", GAMMA_SAMPLER], ["gamma", GAMMA_SAMPLER]]),
        ] {
            prov["samplers"] = pairs;
            let bad = with_schema_meta(&batch, PROVENANCE_KEY, Some(&prov.to_string()));
            assert!(format_err(&bad).contains("not sorted by family"));
        }
    }

    #[test]
    fn several_batches_are_concatenated() {
        let pd = sample();
        let batch = pd.to_record_batch().unwrap();
        let mut buf = Vec::new();
        let mut writer = FileWriter::try_new(&mut buf, batch.schema_ref()).unwrap();
        writer.write(&batch.slice(0, 1)).unwrap();
        writer.write(&batch.slice(1, 3)).unwrap();
        writer.finish().unwrap();
        drop(writer);
        let back = PredictiveDistribution::read_ipc(Cursor::new(buf)).unwrap();
        assert_same(&pd, &back);
    }

    #[test]
    fn empty_key_is_named_total() {
        let total = sample().aggregate(&[]).unwrap();
        let batch = total.to_record_batch().unwrap();
        assert_eq!(batch.schema().field(0).name(), "total");
        assert_same(
            &total,
            &PredictiveDistribution::from_record_batch(&batch).unwrap(),
        );
    }

    fn with_schema_meta(batch: &RecordBatch, k: &str, v: Option<&str>) -> RecordBatch {
        let mut meta = batch.schema().metadata().clone();
        match v {
            Some(v) => meta.insert(k, v),
            None => meta.remove(k),
        };
        let schema = Schema::new_with_metadata(batch.schema().fields().clone(), meta);
        RecordBatch::try_new(Arc::new(schema), batch.columns().to_vec()).unwrap()
    }

    fn with_key(batch: &RecordBatch, j: usize, key: &str) -> RecordBatch {
        let schema = batch.schema();
        let fields: Vec<Field> = schema
            .fields()
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let f = f.as_ref().clone();
                if i == j {
                    f.with_metadata(HashMap::from([(COMPONENT_KEY.into(), key.into())]))
                } else {
                    f
                }
            })
            .collect();
        let schema = Schema::new_with_metadata(fields, schema.metadata().clone());
        RecordBatch::try_new(Arc::new(schema), batch.columns().to_vec()).unwrap()
    }

    fn format_err(batch: &RecordBatch) -> String {
        match PredictiveDistribution::from_record_batch(batch) {
            Err(IpcError::Format(msg)) => msg,
            other => panic!("expected a format error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_other_formats_and_versions() {
        let batch = sample().to_record_batch().unwrap();
        assert!(format_err(&with_schema_meta(&batch, FORMAT_KEY, None)).contains(FORMAT_KEY));
        assert!(
            format_err(&with_schema_meta(&batch, FORMAT_KEY, Some("triangle"))).contains(FORMAT)
        );
        assert!(
            format_err(&with_schema_meta(&batch, FORMAT_VERSION_KEY, Some("2"))).contains("\"2\"")
        );
        assert!(format_err(&with_schema_meta(&batch, DIMS_KEY, Some("[1]"))).contains(DIMS_KEY));
        assert!(
            format_err(&with_schema_meta(&batch, PROVENANCE_KEY, Some("{}"))).contains("model")
        );
        assert!(
            format_err(&with_schema_meta(
                &batch,
                PROVENANCE_KEY,
                Some(r#"{"model":"m","parameters":[],"versions":[],"seed":"-1"}"#)
            ))
            .contains("seed")
        );
    }

    #[test]
    fn rejects_bad_keys() {
        let batch = sample().to_record_batch().unwrap();
        for bad in [
            "{}",
            "[{}]",
            r#"[{"int":"1"},{"int":1},{"int":1}]"#,
            r#"[{"int":1,"text":"a"},{"int":1},{"int":1}]"#,
            r#"[{"date":"x"},{"int":1},{"int":1}]"#,
            r#"[{"text":"a"},{"period":{"start":"2020-13","grain":"Q"}},{"int":1}]"#,
            r#"[{"text":"a"},{"period":{"start":"2020-04","grain":"W"}},{"int":1}]"#,
        ] {
            format_err(&with_key(&batch, 0, bad));
        }
        let msg = format_err(&with_key(
            &batch,
            0,
            r#"[{"text":"a"},{"period":{"start":"2020-05","grain":"Q"}},{"int":1}]"#,
        ));
        assert!(msg.contains("first month"), "{msg}");
    }

    #[test]
    fn rejects_non_float_and_null_columns() {
        let batch = sample().to_record_batch().unwrap();
        let schema = batch.schema();

        let nulls: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(1.0),
            None,
            Some(1.0),
            Some(1.0),
        ]));
        let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
        fields[0] = fields[0].clone().with_nullable(true);
        let mut cols = batch.columns().to_vec();
        cols[0] = nulls;
        let b = RecordBatch::try_new(
            Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
            cols,
        )
        .unwrap();
        assert!(format_err(&b).contains("nulls"));

        let ints: ArrayRef = Arc::new(arrow_array::Int64Array::from(vec![1, 2, 3, 4]));
        let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
        fields[0] = fields[0].clone().with_data_type(DataType::Int64);
        let mut cols = batch.columns().to_vec();
        cols[0] = ints;
        let b = RecordBatch::try_new(
            Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
            cols,
        )
        .unwrap();
        assert!(format_err(&b).contains("not Float64"));
    }

    #[test]
    fn invalid_contents_are_reported_as_invalid() {
        let batch = sample().to_record_batch().unwrap();
        // Two columns with the same key.
        let key = batch.schema().field(0).metadata()[COMPONENT_KEY].clone();
        let dup = with_key(&batch, 1, &key);
        assert!(matches!(
            PredictiveDistribution::from_record_batch(&dup),
            Err(IpcError::Invalid(_))
        ));
    }

    #[test]
    fn not_an_arrow_file() {
        assert!(matches!(
            PredictiveDistribution::read_ipc(Cursor::new(b"not arrow".to_vec())),
            Err(IpcError::Arrow(_))
        ));
    }
}
