//! Aggregate losses and reinsurance: claim counts, the compound
//! distribution by FFT, simulated events, towers and the occurrence
//! exceedance curve.

use crate::convert::{Fields, Obj, err, options as read_options, strings, value_of};
use crate::predictive::Predictive;
use crate::prob::Dist;
use js_sys::{Array, Float64Array};
use prospicio_aggregate as core;
use prospicio_aggregate::Sizing;
use prospicio_prob::{Counting, Distribution, SeverityDist};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

/// A claim count distribution.
#[wasm_bindgen]
pub struct Count {
    inner: Box<dyn Counting + Send + Sync>,
}

#[wasm_bindgen]
impl Count {
    /// Poisson with mean `lambda`.
    pub fn poisson(lambda: f64) -> Result<Count, JsError> {
        let n = prospicio_prob::Poisson::new(lambda).map_err(err)?;
        Ok(Self { inner: Box::new(n) })
    }

    /// Negative binomial with size `r` and scale `beta`: mean `r beta`,
    /// variance `r beta (1 + beta)`.
    #[wasm_bindgen(js_name = negativeBinomial)]
    pub fn negative_binomial(r: f64, beta: f64) -> Result<Count, JsError> {
        let n = prospicio_prob::NegativeBinomial::new(r, beta).map_err(err)?;
        Ok(Self { inner: Box::new(n) })
    }

    /// Binomial with `n` trials of probability `p`.
    pub fn binomial(n: u32, p: f64) -> Result<Count, JsError> {
        let n = prospicio_prob::Binomial::new(u64::from(n), p).map_err(err)?;
        Ok(Self { inner: Box::new(n) })
    }

    pub fn mean(&self) -> f64 {
        self.inner.mean()
    }

    pub fn variance(&self) -> f64 {
        self.inner.variance()
    }

    /// `P(N = k)`.
    pub fn pmf(&self, k: u32) -> f64 {
        self.inner.pmf(u64::from(k))
    }
}

/// A distribution on the grid `0, step, 2 step, ...`: a compound
/// distribution from `fft`.
#[wasm_bindgen]
pub struct Grid {
    inner: prospicio_prob::Grid,
    report: Option<core::CompoundReport>,
}

#[wasm_bindgen]
impl Grid {
    /// The grid's bucket.
    #[wasm_bindgen(getter)]
    pub fn step(&self) -> f64 {
        self.inner.step()
    }

    /// The probability at each grid point.
    pub fn probs(&self) -> Float64Array {
        Float64Array::from(self.inner.probs())
    }

    /// The probability mass the grid's extent leaves out, from `fft`.
    #[wasm_bindgen(getter, js_name = tailMass)]
    pub fn tail_mass(&self) -> Option<f64> {
        self.report.as_ref().map(|r| r.tail_mass)
    }

    /// The estimated wrap-around error of the FFT, from `fft`.
    #[wasm_bindgen(getter, js_name = aliasingError)]
    pub fn aliasing_error(&self) -> Option<f64> {
        self.report.as_ref().map(|r| r.aliasing_error)
    }

    /// Whether every available moment and tail check passed.
    #[wasm_bindgen(getter, js_name = validationPasses)]
    pub fn validation_passes(&self) -> Option<bool> {
        self.report.as_ref().map(|r| r.validation.passes())
    }

    /// Failed checks by name, in order. An empty array means no flags.
    #[wasm_bindgen(getter, js_name = validationFlags)]
    pub fn validation_flags(&self) -> Option<Vec<String>> {
        self.report.as_ref().map(|r| {
            r.validation
                .flags
                .iter()
                .map(|f| f.name().to_owned())
                .collect()
        })
    }

    /// One-line verdict on this FFT result.
    #[wasm_bindgen(getter, js_name = validationDescription)]
    pub fn validation_description(&self) -> Option<String> {
        self.report.as_ref().map(|r| r.validation.description())
    }

    pub fn mean(&self) -> f64 {
        self.inner.mean()
    }

    pub fn variance(&self) -> f64 {
        self.inner.variance()
    }

    #[wasm_bindgen(js_name = standardDeviation)]
    pub fn standard_deviation(&self) -> f64 {
        self.inner.std_dev()
    }

    /// `P(S <= x)`.
    pub fn cdf(&self, x: f64) -> f64 {
        self.inner.cdf(x)
    }

    /// The lower quantile at level `p`.
    pub fn quantile(&self, p: f64) -> Result<f64, JsError> {
        self.inner.quantile(p).map_err(err)
    }

    /// The tail value at risk at level `p`.
    pub fn tvar(&self, p: f64) -> Result<f64, JsError> {
        self.inner.tvar(p).map_err(err)
    }
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct FftOptions {
    /// The grid has `2^log2` points when the step is chosen for you.
    #[serde(default)]
    log2: Option<u32>,
    /// The bucket; give it together with `points`.
    #[serde(default)]
    step: Option<f64>,
    #[serde(default)]
    points: Option<usize>,
}

impl Fields for FftOptions {
    const FIELDS: &'static [&'static str] = &["log2", "step", "points"];
}

/// The compound distribution of `count` claims of `severity` by FFT,
/// the severity discretized by rounding.
///
/// `options`: `{ log2 }` to let the grid be sized from the tails (16 by
/// default, 65,536 points), or `{ step, points }` to give the grid. The
/// claim count is independent of the severities and the severities are
/// independent and identically distributed.
#[wasm_bindgen]
pub fn fft(count: &Count, severity: &Dist, options: JsValue) -> Result<Grid, JsError> {
    let o: FftOptions = read_options(options, "fft options")?;
    let sev = SeverityDist::try_from(severity.inner.clone())
        .map_err(|_| JsError::new("fft needs a severity with exact layer moments"))?;
    let (inner, report) = match (o.step, o.points) {
        (Some(step), Some(points)) => {
            let (grid, _) = prospicio_prob::Grid::rounding(&sev, step, points).map_err(err)?;
            core::fft_with_source(count.inner.as_ref(), &grid, points, &sev).map_err(err)?
        }
        (None, None) => {
            let sizing = Sizing {
                log2: o.log2.unwrap_or(Sizing::default().log2),
                ..Sizing::default()
            };
            let (grid, report, _) =
                core::fft_auto(count.inner.as_ref(), &sev, &sizing).map_err(err)?;
            (grid, report)
        }
        _ => {
            return Err(JsError::new(
                "fft options: give both step and points, or neither",
            ));
        }
    };
    Ok(Grid {
        inner,
        report: Some(report),
    })
}

/// Simulated years of events: each year's losses in the order they occur.
#[wasm_bindgen]
pub struct EventSet {
    inner: core::EventSet,
}

#[wasm_bindgen]
impl EventSet {
    /// An event set from each year's losses: an array of arrays.
    /// `seed` (0 if omitted) is read as for `Panel.apply`.
    #[wasm_bindgen(js_name = fromYears)]
    pub fn from_years(
        years: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] seed: JsValue,
    ) -> Result<EventSet, JsValue> {
        let years: Vec<Vec<f64>> = value_of(years, "EventSet.fromYears")?;
        let inner = core::EventSet::from_years(years, seed_of(&seed)?).map_err(err)?;
        Ok(Self { inner })
    }

    /// The event set with each loss labelled (`EventSet::with_labels`), so
    /// that applying a tower keeps one component per label combination:
    /// `labels` is an object from each label dimension's name to one string
    /// per loss, in the order of `losses` (year by year, each year's losses
    /// in order), the dimensions in the object's key order, as
    /// `{ peril: ["wind", "flood", "wind"] }`. A label that is not a string
    /// throws a `TypeError` rather than being converted.
    #[wasm_bindgen(js_name = withLabels)]
    pub fn with_labels(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Record<string, string[]>")] labels: JsValue,
    ) -> Result<EventSet, JsValue> {
        if !labels.is_object() || Array::is_array(&labels) || labels.is_function() {
            return Err(js_sys::TypeError::new(
                "labels must be an object from each label dimension to an array of strings",
            )
            .into());
        }
        let mut dims = Vec::new();
        for entry in js_sys::Object::entries(labels.unchecked_ref()).iter() {
            let entry = Array::from(&entry);
            let dim = entry.get(0).as_string().unwrap_or_default();
            let values = entry.get(1);
            if !Array::is_array(&values) {
                return Err(js_sys::TypeError::new(&format!(
                    "labels.{dim} must be an array of strings"
                ))
                .into());
            }
            let values = Array::from(&values)
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    v.as_string().ok_or_else(|| {
                        JsValue::from(js_sys::TypeError::new(&format!(
                            "labels.{dim}[{i}] must be a string, got {}",
                            kind_of(&v)
                        )))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            dims.push((dim, values));
        }
        let inner = self.inner.clone().with_labels(dims).map_err(err)?;
        Ok(Self { inner })
    }

    /// The event set with occurrence ids (`EventSet::with_occurrence_ids`,
    /// #1383): one per loss, in the order of `losses` (year by year, each
    /// year's losses in order), `null` or `undefined` for a loss that is an
    /// occurrence of its own. Losses of one year with the same id are one
    /// occurrence, a storm that hit two classes, say: a layer on the loss
    /// basis reads the occurrence's total and splits its recovery back to
    /// the losses pro rata. The ids are local to a year. Replaces any ids
    /// the set had and keeps its labels.
    ///
    /// `ids` is an array or a `Float64Array`. An id is read as a random
    /// number seed is (decision 7 of `wasm.md`): a number primitive that is
    /// a whole number from 0 to `Number.MAX_SAFE_INTEGER` (2^53 - 1), a
    /// fraction, a negative number, `NaN` or an infinity throwing an
    /// `Error`, and anything else (text, a boolean, a `BigInt`, an object)
    /// a `TypeError`, each naming its index. A number of ids other than the
    /// number of losses is the core's error.
    #[wasm_bindgen(js_name = withOccurrenceIds)]
    pub fn with_occurrence_ids(
        &self,
        #[wasm_bindgen(unchecked_param_type = "(number | null | undefined)[] | Float64Array")]
        ids: JsValue,
    ) -> Result<EventSet, JsValue> {
        let ids = occurrence_ids_of(&ids)?;
        let inner = self.inner.clone().with_occurrence_ids(ids).map_err(err)?;
        Ok(Self { inner })
    }

    /// Whether the losses carry occurrence ids.
    #[wasm_bindgen(getter, js_name = hasOccurrenceIds)]
    pub fn has_occurrence_ids(&self) -> bool {
        self.inner.has_occurrence_ids()
    }

    /// Year `year`'s occurrence ids (from 0), one per loss, `null` for a
    /// loss that is an occurrence of its own; `undefined` when the losses
    /// carry no ids. Each id is a number, never a `BigInt`.
    #[wasm_bindgen(
        js_name = occurrenceIds,
        unchecked_return_type = "(number | null)[] | undefined"
    )]
    pub fn occurrence_ids(&self, year: usize) -> Result<JsValue, JsError> {
        self.check_year(year)?;
        Ok(match self.inner.occurrence_ids(year) {
            None => JsValue::UNDEFINED,
            Some(ids) => ids
                .into_iter()
                .map(|id| id.map_or(JsValue::NULL, |i| JsValue::from_f64(i as f64)))
                .collect::<Array>()
                .into(),
        })
    }

    /// The number of occurrences in each year: `counts()` without ids,
    /// fewer where losses share an id.
    #[wasm_bindgen(js_name = occurrenceCounts)]
    pub fn occurrence_counts(&self) -> Vec<u32> {
        self.inner
            .occurrence_counts()
            .iter()
            .map(|&c| c as u32)
            .collect()
    }

    /// The number of simulated years.
    #[wasm_bindgen(getter, js_name = nSims)]
    pub fn n_sims(&self) -> usize {
        self.inner.n_sims()
    }

    /// The number of events in each year.
    pub fn counts(&self) -> Vec<u32> {
        self.inner.counts().iter().map(|&c| c as u32).collect()
    }

    /// The losses of year `year` (from 0).
    pub fn events(&self, year: usize) -> Result<Float64Array, JsError> {
        self.check_year(year)?;
        Ok(Float64Array::from(self.inner.events(year)))
    }

    /// Each year's total loss.
    pub fn totals(&self) -> Result<Predictive, JsError> {
        self.inner.totals().map(Into::into).map_err(err)
    }
}

impl EventSet {
    /// An error unless `year` (from 0) is one of the set's years: the core
    /// indexes by year and would panic past the last.
    fn check_year(&self, year: usize) -> Result<(), JsError> {
        let n = self.inner.n_sims();
        if year >= n {
            return Err(JsError::new(&format!(
                "year {year} is past the last: the set has {n} years, numbered from 0"
            )));
        }
        Ok(())
    }
}

/// Occurrence ids given as a `Float64Array` or a plain array, read before
/// any conversion: `null` and `undefined` are a loss of its own, a number
/// primitive must be a safe integer from 0 ([`whole`], an `Error`
/// otherwise), and anything else, or a value that is neither kind of
/// array, throws a `TypeError`. Each error names the index.
fn occurrence_ids_of(value: &JsValue) -> Result<Vec<Option<u64>>, JsValue> {
    let id = |i: usize, v: &JsValue| -> Result<Option<u64>, JsValue> {
        if v.is_null() || v.is_undefined() {
            return Ok(None);
        }
        let name = format!("ids[{i}]");
        let x = v.as_f64().ok_or_else(|| {
            JsValue::from(js_sys::TypeError::new(&format!(
                "{name} must be a number, a whole number from 0 to Number.MAX_SAFE_INTEGER \
                 (2^53 - 1), or null, got {}",
                kind_of(v)
            )))
        })?;
        Ok(Some(whole(x, &name)?))
    };
    if let Some(typed) = value.dyn_ref::<Float64Array>() {
        return typed
            .to_vec()
            .into_iter()
            .enumerate()
            .map(|(i, x)| Ok(Some(whole(x, &format!("ids[{i}]"))?)))
            .collect();
    }
    let Some(array) = value.dyn_ref::<Array>() else {
        return Err(js_sys::TypeError::new(&format!(
            "ids must be an array of whole numbers or null, or a Float64Array, got {}",
            kind_of(value)
        ))
        .into());
    };
    array.iter().enumerate().map(|(i, v)| id(i, &v)).collect()
}

/// `Number.MAX_SAFE_INTEGER`, 2^53 - 1: the largest whole number that a
/// JavaScript number holds apart from its neighbours, so that a seed above
/// it could not be told from the next one.
const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// A seed or count given as a JavaScript number: a safe integer from 0,
/// what `Number.isSafeInteger` accepts and is not negative (0 to
/// `Number.MAX_SAFE_INTEGER`, 2^53 - 1). A fraction, a negative number,
/// `NaN` and the infinities are refused. A value that is not a number
/// never reaches here: [`number_of`] refuses it first.
fn whole(x: f64, name: &str) -> Result<u64, JsError> {
    if x.is_finite() && x >= 0.0 && x.fract() == 0.0 && x <= MAX_SAFE_INTEGER {
        Ok(x as u64)
    } else {
        Err(JsError::new(&format!(
            "{name} must be a whole number from 0 to Number.MAX_SAFE_INTEGER (2^53 - 1), got {x}"
        )))
    }
}

/// A count of years given as a JavaScript number, checked as [`whole`].
fn count(x: f64, name: &str) -> Result<usize, JsError> {
    let n = whole(x, name)?;
    usize::try_from(n).map_err(|_| JsError::new(&format!("{name} is too large, got {x}")))
}

/// The number in a JavaScript value, read before any conversion. A seed or
/// count argument is taken as a `JsValue`, not as an `f64`, since the glue
/// of an `f64` argument converts what it is given as `Number(x)` does, so
/// that `"2"`, `true` and `null` would arrive as 2, 1 and 0. Anything that
/// is not a number primitive (text, a boolean, `null`, a `BigInt`, an
/// object or an array) throws a `TypeError`, as the glue of a number
/// argument does for a `BigInt`.
fn number_of(value: &JsValue, name: &str) -> Result<f64, JsValue> {
    value.as_f64().ok_or_else(|| {
        js_sys::TypeError::new(&format!(
            "{name} must be a number, a whole number from 0 to Number.MAX_SAFE_INTEGER (2^53 - 1), got {}",
            kind_of(value)
        ))
        .into()
    })
}

/// What a value is, for an argument's `TypeError`: `null`, `an array`, or
/// its `typeof`.
fn kind_of(value: &JsValue) -> String {
    if value.is_null() {
        "null".to_string()
    } else if Array::is_array(value) {
        "an array".to_string()
    } else {
        value.js_typeof().as_string().unwrap_or_default()
    }
}

/// A name argument: a string primitive. The glue of a `&str` argument
/// encodes what it is given as `String(x)` does, so that `1` and `null`
/// would arrive as `"1"` and `"null"`; anything that is not a string
/// throws a `TypeError` instead.
fn string_of(value: &JsValue, name: &str) -> Result<String, JsValue> {
    value.as_string().ok_or_else(|| {
        js_sys::TypeError::new(&format!("{name} must be a string, got {}", kind_of(value))).into()
    })
}

/// A continuous number argument (an amount, `df`, `theta`): a number
/// primitive, whole or not; anything else throws a `TypeError`. The value
/// itself is checked by the core.
fn real_of(value: &JsValue, name: &str) -> Result<f64, JsValue> {
    value.as_f64().ok_or_else(|| {
        js_sys::TypeError::new(&format!("{name} must be a number, got {}", kind_of(value))).into()
    })
}

/// A share of a layer (`line`): a number primitive from above 0 to 1.
/// Anything that is not a number throws a `TypeError`, a number outside
/// the range (or NaN) a `RangeError`.
fn fraction_of(value: &JsValue, name: &str) -> Result<f64, JsValue> {
    let x = value.as_f64().ok_or_else(|| {
        JsValue::from(js_sys::TypeError::new(&format!(
            "{name} must be a number above 0 and at most 1, got {}",
            kind_of(value)
        )))
    })?;
    if !(x > 0.0 && x <= 1.0) {
        return Err(js_sys::RangeError::new(&format!(
            "{name} must be above 0 and at most 1, got {x}"
        ))
        .into());
    }
    Ok(x)
}

/// A seed argument: 0 when omitted (`undefined`), otherwise a number
/// ([`number_of`]) that is a safe integer from 0 ([`whole`]).
fn seed_of(value: &JsValue) -> Result<u64, JsValue> {
    if value.is_undefined() {
        return Ok(0);
    }
    Ok(whole(number_of(value, "seed")?, "seed")?)
}

/// A count of years (`nYears`): a number ([`number_of`]) that is a safe
/// integer ([`count`]) from 1.
fn years_of(value: &JsValue) -> Result<usize, JsValue> {
    let n = count(number_of(value, "nYears")?, "nYears")?;
    if n == 0 {
        return Err(JsError::new("nYears must be at least 1, got 0").into());
    }
    Ok(n)
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SimulateOptions {
    #[serde(default)]
    n_sims: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
}

impl Fields for SimulateOptions {
    const FIELDS: &'static [&'static str] = &["nSims", "seed"];
}

/// Simulated years of `count` events of `severity`.
///
/// `options`: `{ nSims, seed }`, by default 10,000 years and seed 0. One
/// random stream per year, so the same seed gives the same years as in
/// Rust, Python and R.
#[wasm_bindgen(js_name = simulateEvents)]
pub fn simulate_events(
    count: &Count,
    severity: &Dist,
    options: JsValue,
) -> Result<EventSet, JsError> {
    let o: SimulateOptions = read_options(options, "simulateEvents options")?;
    let inner = core::simulate_events(
        count.inner.as_ref(),
        &severity.inner,
        o.n_sims.unwrap_or(10_000),
        o.seed.unwrap_or(0),
    )
    .map_err(err)?;
    Ok(EventSet { inner })
}

/// A reinsurance tower: layers in inuring stages, with their terms, and
/// the reinsurer panel its document carries, if any.
#[wasm_bindgen]
pub struct Tower {
    inner: core::Tower,
    panel: Option<core::Panel>,
}

#[wasm_bindgen]
impl Tower {
    /// A tower from the versioned JSON document that Rust, Python and R
    /// save (`Tower.to_json`, or `Tower.to_json_with_panel` with a
    /// reinsurer panel beside the stages), as text or as an object.
    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(document: JsValue) -> Result<Tower, JsError> {
        let text = crate::convert::json_text(&document, "Tower.fromJson")?;
        let (inner, panel) = core::Tower::from_json_with_panel(&text).map_err(err)?;
        Ok(Self { inner, panel })
    }

    /// The tower's JSON document, as text, with its panel when it has one.
    #[wasm_bindgen(js_name = toJson)]
    pub fn to_json(&self) -> String {
        match &self.panel {
            Some(panel) => self.inner.to_json_with_panel(panel),
            None => self.inner.to_json(),
        }
    }

    /// The reinsurer panel the tower's document carries, or `undefined`.
    #[wasm_bindgen(getter)]
    pub fn panel(&self) -> Option<Panel> {
        self.panel.clone().map(|inner| Panel { inner })
    }

    /// The same tower carrying `panel`, which its document then saves.
    /// Whether the panel's lines name the tower's layers and sum to 1 is
    /// checked when the panel is applied.
    #[wasm_bindgen(js_name = withPanel)]
    pub fn with_panel(&self, panel: &Panel) -> Tower {
        Self {
            inner: self.inner.clone(),
            panel: Some(panel.inner.clone()),
        }
    }

    /// The same tower without a panel.
    #[wasm_bindgen(js_name = withoutPanel)]
    pub fn without_panel(&self) -> Tower {
        Self {
            inner: self.inner.clone(),
            panel: None,
        }
    }

    /// The tower applied to simulated events: the gross, each layer's
    /// ceded loss and the net, by simulation.
    pub fn apply(&self, events: &EventSet) -> Result<Predictive, JsError> {
        self.inner.apply(&events.inner).map(Into::into).map_err(err)
    }

    /// The tower applied to plain annual losses, one per simulation, for
    /// layers with annual terms only (quota shares, stop losses).
    #[wasm_bindgen(js_name = applyAnnual)]
    pub fn apply_annual(&self, losses: Vec<f64>) -> Result<Predictive, JsError> {
        self.inner
            .apply_annual(&losses)
            .map(Into::into)
            .map_err(err)
    }

    /// The tower applied over a contract term of `nYears` years, the
    /// simulations of `events` split into `nYears` consecutive blocks of
    /// `nPaths = events.nSims / nYears` (which must be whole): year `t`
    /// (from 0) of path `j` is simulation `t * nPaths + j`. Profit
    /// commissions and sliding scales that carry deficits forward read the
    /// path's earlier years. The result has dims `["kind", "layer",
    /// "year"]` with years 1 to `nYears`, the input of `Panel.applyTerm`
    /// and `Panel.byReinsurerTerm`. `nYears` is a whole number from 1 to
    /// `Number.MAX_SAFE_INTEGER`; a value that is not a number throws a
    /// `TypeError` rather than being converted. The same as Rust's
    /// `Tower::apply_term(&events.term_years(n_years)?)`.
    #[wasm_bindgen(js_name = applyTerm)]
    pub fn apply_term(
        &self,
        events: &EventSet,
        #[wasm_bindgen(js_name = "nYears", unchecked_param_type = "number")] n_years: JsValue,
    ) -> Result<Predictive, JsValue> {
        let years = events.inner.term_years(years_of(&n_years)?).map_err(err)?;
        Ok(self.inner.apply_term(&years).map_err(err)?.into())
    }
}

/// The reinsurers on a tower and their signed lines, applied to the
/// tower's simulated years to draw which reinsurers default (Vasicek's
/// one-factor model, the worst years the likeliest to default).
#[wasm_bindgen]
pub struct Panel {
    inner: core::Panel,
}

#[wasm_bindgen]
impl Panel {
    /// A panel from the versioned JSON document that Rust saves
    /// (`Panel.to_json`, `"format": "risk_rs.panel"`), as text or as an
    /// object. A tower's document can carry one too (`Tower.panel`).
    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(document: JsValue) -> Result<Panel, JsError> {
        let text = crate::convert::json_text(&document, "Panel.fromJson")?;
        let inner = core::Panel::from_json(&text).map_err(err)?;
        Ok(Self { inner })
    }

    /// The panel's JSON document, as text.
    #[wasm_bindgen(js_name = toJson)]
    pub fn to_json(&self) -> String {
        self.inner.to_json()
    }

    /// The reinsurers' names, in panel order (the order they draw in).
    #[wasm_bindgen(getter)]
    pub fn reinsurers(&self) -> Array {
        strings(self.inner.reinsurers().iter().map(|r| r.name.as_str()))
    }

    /// The same panel ranking the years by `byYear` instead of the gross
    /// loss (an industry loss, say): one finite value per simulated year,
    /// in the order of the tower's result, as a plain array or a
    /// `Float64Array`. Over a term (`applyTerm`), one value per path-year,
    /// path-major: year `t` (from 0) of path `j` at `j * nYears + t`,
    /// which is not the year-major order in which `Tower.applyTerm` reads
    /// its events. Refuses an empty or non-finite driver; its length is
    /// checked when the panel is applied. `toJson` saves it. The same as
    /// Rust's `Panel::driver`.
    #[wasm_bindgen(js_name = withDriver)]
    pub fn with_driver(
        &self,
        #[wasm_bindgen(js_name = "byYear", unchecked_param_type = "Float64Array | number[]")]
        by_year: Vec<f64>,
    ) -> Result<Panel, JsError> {
        self.inner
            .clone()
            .driver(by_year)
            .map(|inner| Panel { inner })
            .map_err(err)
    }

    /// A tower's result (`Tower.apply`, `Tower.applyAnnual`) after
    /// reinsurer default, with `seed` for the default draws (0 if
    /// omitted): the input's components, then each layer's `credit_loss`
    /// and `recovered`, and `net_after_default`. The same seed gives the
    /// same draws as in Rust. A seed is a whole number from 0 to
    /// `Number.MAX_SAFE_INTEGER`; a fraction, a negative number, `NaN`, an
    /// infinity or a larger number throws an `Error`, and a value that is
    /// not a number (text such as `"2"`, a boolean, `null`, a `BigInt`, an
    /// object) throws a `TypeError` rather than being converted.
    pub fn apply(
        &self,
        tower: &Predictive,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] seed: JsValue,
    ) -> Result<Predictive, JsValue> {
        let seed = seed_of(&seed)?;
        Ok(self.inner.apply(&tower.inner, seed).map_err(err)?.into())
    }

    /// The credit loss by reinsurer of a tower's result, with the same
    /// draws as `apply` for the same seed.
    #[wasm_bindgen(js_name = byReinsurer)]
    pub fn by_reinsurer(
        &self,
        tower: &Predictive,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] seed: JsValue,
    ) -> Result<Predictive, JsValue> {
        let seed = seed_of(&seed)?;
        Ok(self
            .inner
            .by_reinsurer(&tower.inner, seed)
            .map_err(err)?
            .into())
    }

    /// A term's paths (`Tower.applyTerm`) of `nYears` years after
    /// reinsurer default, with `seed` for the default draws (0 if
    /// omitted, checked as for `apply`): a default is final, so a
    /// reinsurer that fails in year `t` of a path recovers nothing in its
    /// later years, and collateral is held once per reinsurer and path.
    /// The result has dims `["kind", "layer", "year"]`. Throws as `apply`
    /// does, and on a result whose years are not exactly 1 to `nYears` or
    /// a driver without one value per path-year. The same draws as Rust's
    /// `Panel::apply_term` for the same seed.
    #[wasm_bindgen(js_name = applyTerm)]
    pub fn apply_term(
        &self,
        tower: &Predictive,
        #[wasm_bindgen(js_name = "nYears", unchecked_param_type = "number")] n_years: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] seed: JsValue,
    ) -> Result<Predictive, JsValue> {
        let n_years = years_of(&n_years)?;
        let seed = seed_of(&seed)?;
        Ok(self
            .inner
            .apply_term(&tower.inner, n_years, seed)
            .map_err(err)?
            .into())
    }

    /// The credit loss by reinsurer over a term's paths, with dims
    /// `["kind", "reinsurer", "year"]`, from the same draws as `applyTerm`
    /// for the same seed (Rust's `Panel::by_reinsurer_term`).
    #[wasm_bindgen(js_name = byReinsurerTerm)]
    pub fn by_reinsurer_term(
        &self,
        tower: &Predictive,
        #[wasm_bindgen(js_name = "nYears", unchecked_param_type = "number")] n_years: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] seed: JsValue,
    ) -> Result<Predictive, JsValue> {
        let n_years = years_of(&n_years)?;
        let seed = seed_of(&seed)?;
        Ok(self
            .inner
            .by_reinsurer_term(&tower.inner, n_years, seed)
            .map_err(err)?
            .into())
    }
}

/// A list of numbers given as a `Float64Array` or a plain array of number
/// primitives, read before any conversion: an array holding text, a
/// boolean, `null` or anything else that is not a number, and a value that
/// is neither kind of array, throw a `TypeError` rather than being
/// converted as `Number(x)` would (`"1"` to 1, `null` to 0).
fn numbers_of(value: &JsValue, name: &str) -> Result<Vec<f64>, JsValue> {
    if let Some(typed) = value.dyn_ref::<Float64Array>() {
        return Ok(typed.to_vec());
    }
    let type_error = |what: String| -> JsValue {
        js_sys::TypeError::new(&format!(
            "{name} must be a Float64Array or an array of numbers, {what}"
        ))
        .into()
    };
    let Some(array) = value.dyn_ref::<Array>() else {
        let kind = if value.is_null() {
            "null".to_string()
        } else {
            value.js_typeof().as_string().unwrap_or_default()
        };
        return Err(type_error(format!("got {kind}")));
    };
    array
        .iter()
        .enumerate()
        .map(|(i, v)| {
            v.as_f64().ok_or_else(|| {
                let kind = if v.is_null() {
                    "null".to_string()
                } else {
                    v.js_typeof().as_string().unwrap_or_default()
                };
                type_error(format!("got {kind} at index {i}"))
            })
        })
        .collect()
}

/// One reinsurer of a `StructuralPanel`, as JavaScript gives it.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct StructuralReinsurerSpec {
    name: String,
    market_share: f64,
    capital: f64,
    recovery: f64,
    #[serde(default)]
    collateral: f64,
    #[serde(default)]
    pro_rata_estate: bool,
}

impl Fields for StructuralReinsurerSpec {
    const FIELDS: &'static [&'static str] = &[
        "name",
        "marketShare",
        "capital",
        "recovery",
        "collateral",
        "proRataEstate",
    ];
}

/// Reinsurers that fail when their share of an industry loss exceeds their
/// capital, with their signed lines on a tower, applied to the tower's
/// simulated years with the industry's loss in each
/// (`docs/design/reinsurer-default-structural.md`). Reinsurer `r` defaults
/// in a year exactly when `marketShare * L > capital`, so no seed is drawn;
/// the lines, collateral and credit loss are a `Panel`'s.
///
/// ```js
/// const tower = Tower.fromJson(towerDocument); // one layer, "10 xs 10"
/// const panel = new StructuralPanel([
///   { name: "Re A", marketShare: 0.1, capital: 50, recovery: 0.25 },
/// ]).withLine("Re A", "10 xs 10", 1);
/// const years = tower.applyAnnual([5, 25, 25]);
/// // Re A fails in the third year only, where it owes 0.1 * 800 > 50.
/// panel.apply(years, [100, 100, 800]); // credit_loss 0, 0, 7.5
/// ```
#[wasm_bindgen]
pub struct StructuralPanel {
    inner: core::StructuralPanel,
}

#[wasm_bindgen]
impl StructuralPanel {
    /// A panel of `reinsurers`, with no lines yet: an array of objects
    /// `{ name, marketShare, capital, recovery, collateral, proRataEstate }`,
    /// `collateral` 0 and `proRataEstate` false when omitted. Throws on an
    /// unknown or mistyped field (a number given as text, say), an empty
    /// array, two reinsurers with one name, a market share or recovery
    /// outside `[0, 1]`, or capital or collateral that is negative or not
    /// finite. The same as Rust's `StructuralPanel::new`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(
            unchecked_param_type = "Array<{ name: string, marketShare: number, capital: number, recovery: number, collateral?: number, proRataEstate?: boolean }>"
        )]
        reinsurers: JsValue,
    ) -> Result<StructuralPanel, JsError> {
        let Some(array) = reinsurers.dyn_ref::<Array>() else {
            return Err(JsError::new(
                "StructuralPanel: reinsurers must be an array of objects",
            ));
        };
        let rs = array
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let s: StructuralReinsurerSpec =
                    crate::convert::read(r, &format!("StructuralPanel reinsurer {i}"))?;
                core::StructuralReinsurer::new(&s.name, s.market_share, s.capital, s.recovery)
                    .and_then(|r| r.collateral(s.collateral))
                    .map(|r| r.pro_rata_estate(s.pro_rata_estate))
                    .map_err(err)
            })
            .collect::<Result<Vec<_>, JsError>>()?;
        let inner = core::StructuralPanel::new(rs).map_err(err)?;
        Ok(Self { inner })
    }

    /// The same panel with reinsurer `reinsurer` writing `line` (in
    /// `(0, 1]`, a number) of layer `layer`'s ceded loss. Throws on an
    /// unknown reinsurer, an empty layer name or a second line of the same
    /// reinsurer on the layer; a `TypeError` on a name that is not a string
    /// or a line that is not a number, and a `RangeError` on a line that is
    /// not above 0 and at most 1. Whether the layer is in the tower, and
    /// whether its lines sum to 1, is checked when the panel is applied.
    #[wasm_bindgen(js_name = withLine)]
    pub fn with_line(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] reinsurer: JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] layer: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] line: JsValue,
    ) -> Result<StructuralPanel, JsValue> {
        let reinsurer = string_of(&reinsurer, "reinsurer")?;
        let layer = string_of(&layer, "layer")?;
        let line = fraction_of(&line, "line")?;
        Ok(self
            .inner
            .clone()
            .line(&reinsurer, &layer, line)
            .map(|inner| StructuralPanel { inner })
            .map_err(err)?)
    }

    /// The reinsurers, in the order given, as objects `{ name, marketShare,
    /// capital, recovery, collateral, proRataEstate }`.
    #[wasm_bindgen(
        getter,
        unchecked_return_type = "Array<{ name: string, marketShare: number, capital: number, recovery: number, collateral: number, proRataEstate: boolean }>"
    )]
    pub fn reinsurers(&self) -> Array {
        self.inner
            .reinsurers()
            .iter()
            .map(|r| {
                Obj::new()
                    .set("name", r.name.as_str())
                    .set("marketShare", r.market_share)
                    .set("capital", r.capital)
                    .set("recovery", r.recovery)
                    .set("collateral", r.collateral)
                    .set("proRataEstate", r.pro_rata_estate)
                    .done()
            })
            .collect()
    }

    /// A tower's one-year result (`Tower.apply`, `Tower.applyAnnual`)
    /// after its reinsurers' defaults, given the industry's loss in each
    /// simulated year (`industryLoss`, finite and non-negative, one per
    /// year in the result's order): the input's components, then each
    /// layer's `credit_loss` and `recovered`, and `net_after_default`, as
    /// `Panel.apply` gives, with `""` in any label dimension. Throws on a
    /// term's paths (use `applyTerm`), an industry loss of the wrong
    /// length or with a negative or non-finite value, and lines that do
    /// not match the result; a `TypeError` on an `industryLoss` that is
    /// not a `Float64Array` or an array of numbers. Rust's
    /// `StructuralPanel::apply`.
    pub fn apply(
        &self,
        tower: &Predictive,
        #[wasm_bindgen(
            js_name = "industryLoss",
            unchecked_param_type = "Float64Array | number[]"
        )]
        industry_loss: JsValue,
    ) -> Result<Predictive, JsValue> {
        let industry = numbers_of(&industry_loss, "industryLoss")?;
        Ok(self
            .inner
            .apply(&tower.inner, &industry)
            .map_err(err)?
            .into())
    }

    /// Each reinsurer's credit loss, exposure after collateral and default
    /// (1 or 0) in each simulated year, with dims `["kind",
    /// "reinsurer"]`; checked as `apply`. Rust's
    /// `StructuralPanel::by_reinsurer`.
    #[wasm_bindgen(js_name = byReinsurer)]
    pub fn by_reinsurer(
        &self,
        tower: &Predictive,
        #[wasm_bindgen(
            js_name = "industryLoss",
            unchecked_param_type = "Float64Array | number[]"
        )]
        industry_loss: JsValue,
    ) -> Result<Predictive, JsValue> {
        let industry = numbers_of(&industry_loss, "industryLoss")?;
        Ok(self
            .inner
            .by_reinsurer(&tower.inner, &industry)
            .map_err(err)?
            .into())
    }

    /// A term's paths (`Tower.applyTerm`) of `nYears` years after the
    /// reinsurers' defaults, given the industry's loss in each path-year,
    /// path-major: year `t` (from 0) of path `j` at `j * nYears + t`. A
    /// reinsurer that fails stays in default for the rest of the path,
    /// with the recovery of the year it failed in, and its collateral is
    /// used up across its years in default. The result has dims `["kind",
    /// "layer", "year"]`. `nYears` is checked as for `Panel.applyTerm`.
    /// Rust's `StructuralPanel::apply_term`.
    #[wasm_bindgen(js_name = applyTerm)]
    pub fn apply_term(
        &self,
        tower: &Predictive,
        #[wasm_bindgen(js_name = "nYears", unchecked_param_type = "number")] n_years: JsValue,
        #[wasm_bindgen(
            js_name = "industryLoss",
            unchecked_param_type = "Float64Array | number[]"
        )]
        industry_loss: JsValue,
    ) -> Result<Predictive, JsValue> {
        let n_years = years_of(&n_years)?;
        let industry = numbers_of(&industry_loss, "industryLoss")?;
        Ok(self
            .inner
            .apply_term(&tower.inner, n_years, &industry)
            .map_err(err)?
            .into())
    }

    /// `byReinsurer` over a term's paths, with dims `["kind",
    /// "reinsurer", "year"]`; checked as `applyTerm`. Rust's
    /// `StructuralPanel::by_reinsurer_term`.
    #[wasm_bindgen(js_name = byReinsurerTerm)]
    pub fn by_reinsurer_term(
        &self,
        tower: &Predictive,
        #[wasm_bindgen(js_name = "nYears", unchecked_param_type = "number")] n_years: JsValue,
        #[wasm_bindgen(
            js_name = "industryLoss",
            unchecked_param_type = "Float64Array | number[]"
        )]
        industry_loss: JsValue,
    ) -> Result<Predictive, JsValue> {
        let n_years = years_of(&n_years)?;
        let industry = numbers_of(&industry_loss, "industryLoss")?;
        Ok(self
            .inner
            .by_reinsurer_term(&tower.inner, n_years, &industry)
            .map_err(err)?
            .into())
    }
}

/// How each layer's ceded loss from a year is paid out over settlement
/// periods, for `Panel.applyPayout` and `Panel.byReinsurerPayout`
/// (`reinsurer-default.md` decision (e)). Period 1 is the year of the
/// losses; a pattern is one or more finite, non-negative shares that sum to
/// 1 (to 1e-9). `new Payout(shares)` gives every layer the same pattern and
/// `withLayer` one layer its own; patterns of different lengths are padded
/// with zeros to the longest. `new Payout([1])` pays everything in period 1,
/// `Panel.apply`'s model. Rust's `Payout`.
#[wasm_bindgen]
pub struct Payout {
    inner: core::Payout,
    /// The patterns as given, since `Payout` does not expose them.
    shares: Vec<f64>,
    layers: Vec<(String, Vec<f64>)>,
}

#[wasm_bindgen]
impl Payout {
    /// Every layer's pattern, one share per period, as a `Float64Array`
    /// or an array of numbers. Throws on an empty pattern, a share that is
    /// negative or not finite, or shares that do not sum to 1, and a
    /// `TypeError` on a share that is not a number.
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "Float64Array | number[]")] shares: JsValue,
    ) -> Result<Payout, JsValue> {
        let shares = numbers_of(&shares, "shares")?;
        let inner = core::Payout::new(shares.clone()).map_err(err)?;
        Ok(Self {
            inner,
            shares,
            layers: Vec::new(),
        })
    }

    /// The same payout with layer `layer` paid out by its own `shares`,
    /// checked as the constructor's. Throws on an empty layer name or a
    /// layer given twice; whether the layer is in the tower is checked
    /// when the payout is applied.
    #[wasm_bindgen(js_name = withLayer)]
    pub fn with_layer(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] layer: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array | number[]")] shares: JsValue,
    ) -> Result<Payout, JsValue> {
        let layer = string_of(&layer, "layer")?;
        let layer = layer.as_str();
        let shares = numbers_of(&shares, "shares")?;
        let inner = self
            .inner
            .clone()
            .layer(layer, shares.clone())
            .map_err(err)?;
        let mut layers = self.layers.clone();
        layers.push((layer.to_string(), shares));
        Ok(Self {
            inner,
            shares: self.shares.clone(),
            layers,
        })
    }

    /// Every layer's pattern, for a layer with no pattern of its own.
    #[wasm_bindgen(getter)]
    pub fn shares(&self) -> Float64Array {
        Float64Array::from(self.shares.as_slice())
    }

    /// The layers' own patterns, in the order given, as objects
    /// `{ layer, shares }`.
    #[wasm_bindgen(
        getter,
        unchecked_return_type = "Array<{ layer: string, shares: Float64Array }>"
    )]
    pub fn layers(&self) -> Array {
        self.layers
            .iter()
            .map(|(layer, shares)| {
                Obj::new()
                    .set("layer", layer.as_str())
                    .numbers("shares", shares)
                    .done()
            })
            .collect()
    }

    /// The number of settlement periods: the longest pattern's length.
    #[wasm_bindgen(getter)]
    pub fn periods(&self) -> usize {
        self.inner.periods()
    }
}

/// What the cedant owes a reinsurer that defaults, set off against what
/// the reinsurer owes it, for `Panel.withSetoff` (`reinsurer-default.md`
/// decision (c)). `Setoff.perLayer()` sets each layer's debt off against
/// that layer's recovery alone, `Setoff.counterparty()` all of a
/// reinsurer's debts against all its recoveries; each counts nothing until
/// asked. Every method returns a new set-off. Rust's `Setoff`.
#[wasm_bindgen]
pub struct Setoff {
    inner: core::Setoff,
}

impl Setoff {
    fn with(&self, f: impl FnOnce(core::Setoff) -> core::Setoff) -> Setoff {
        Setoff {
            inner: f(self.inner.clone()),
        }
    }
}

#[wasm_bindgen]
impl Setoff {
    /// Each layer's debts against that layer's recoveries alone.
    #[wasm_bindgen(js_name = perLayer)]
    pub fn per_layer() -> Setoff {
        Setoff {
            inner: core::Setoff::per_layer(),
        }
    }

    /// A reinsurer's debts on all its layers against all its recoveries.
    pub fn counterparty() -> Setoff {
        Setoff {
            inner: core::Setoff::counterparty(),
        }
    }

    /// Counts each layer's `("reinstatement_premium", l)`.
    #[wasm_bindgen(js_name = withReinstatementPremiums)]
    pub fn with_reinstatement_premiums(&self) -> Setoff {
        self.with(core::Setoff::reinstatement_premiums)
    }

    /// Counts each layer's `("swing_premium", l)`, less what
    /// `withSwingPaid` says is paid.
    #[wasm_bindgen(js_name = withSwingPremiums)]
    pub fn with_swing_premiums(&self) -> Setoff {
        self.with(core::Setoff::swing_premiums)
    }

    /// Deducts each layer's `("ceding_commission", l)`.
    #[wasm_bindgen(js_name = withCedingCommissions)]
    pub fn with_ceding_commissions(&self) -> Setoff {
        self.with(core::Setoff::ceding_commissions)
    }

    /// Deducts each layer's `("brokerage", l)`.
    #[wasm_bindgen(js_name = withBrokerage)]
    pub fn with_brokerage(&self) -> Setoff {
        self.with(core::Setoff::brokerage)
    }

    /// Deducts each layer's `("profit_commission", l)`.
    #[wasm_bindgen(js_name = withProfitCommissions)]
    pub fn with_profit_commissions(&self) -> Setoff {
        self.with(core::Setoff::profit_commissions)
    }

    /// Deducts each layer's `("no_claims_bonus", l)`.
    #[wasm_bindgen(js_name = withNoClaimsBonuses)]
    pub fn with_no_claims_bonuses(&self) -> Setoff {
        self.with(core::Setoff::no_claims_bonuses)
    }

    /// Layer `layer`'s premium for its placed share still unpaid when a
    /// reinsurer defaults (`amount`, a finite, non-negative number). Throws
    /// on an empty layer name, a bad amount or a layer given twice, and a
    /// `TypeError` on an amount that is not a number.
    #[wasm_bindgen(js_name = withUnpaidPremium)]
    pub fn with_unpaid_premium(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] layer: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] amount: JsValue,
    ) -> Result<Setoff, JsValue> {
        let layer = string_of(&layer, "layer")?;
        let layer = layer.as_str();
        let amount = real_of(&amount, "amount")?;
        let inner = self
            .inner
            .clone()
            .unpaid_premium(layer, amount)
            .map_err(err)?;
        Ok(Setoff { inner })
    }

    /// Swing-rated layer `layer`'s premium already paid, checked as
    /// `withUnpaidPremium`.
    #[wasm_bindgen(js_name = withSwingPaid)]
    pub fn with_swing_paid(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] layer: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] amount: JsValue,
    ) -> Result<Setoff, JsValue> {
        let layer = string_of(&layer, "layer")?;
        let layer = layer.as_str();
        let amount = real_of(&amount, "amount")?;
        let inner = self.inner.clone().swing_paid(layer, amount).map_err(err)?;
        Ok(Setoff { inner })
    }

    /// `"per_layer"` or `"counterparty"`.
    #[wasm_bindgen(getter)]
    pub fn scope(&self) -> String {
        if self.inner.is_counterparty() {
            "counterparty".into()
        } else {
            "per_layer".into()
        }
    }

    /// The kinds counted, in the fixed order `reinstatement_premium`,
    /// `swing_premium`, `ceding_commission`, `brokerage`,
    /// `profit_commission`, `no_claims_bonus`.
    #[wasm_bindgen(getter, unchecked_return_type = "string[]")]
    pub fn counts(&self) -> Array {
        strings(self.inner.counted_kinds())
    }

    /// The unpaid premiums, in the order given, as objects
    /// `{ layer, amount }`.
    #[wasm_bindgen(
        getter,
        js_name = unpaidPremiums,
        unchecked_return_type = "Array<{ layer: string, amount: number }>"
    )]
    pub fn unpaid_premiums(&self) -> Array {
        amounts(self.inner.unpaid_premiums())
    }

    /// The swing premiums already paid, in the order given, as objects
    /// `{ layer, amount }`.
    #[wasm_bindgen(
        getter,
        js_name = swingPaid,
        unchecked_return_type = "Array<{ layer: string, amount: number }>"
    )]
    pub fn swing_paid(&self) -> Array {
        amounts(self.inner.paid_swing_premiums())
    }

    /// Whether `other` has the same scope, counts and amounts.
    pub fn equals(&self, other: &Setoff) -> bool {
        self.inner == other.inner
    }
}

/// Layers and amounts as objects `{ layer, amount }`.
fn amounts(pairs: &[(String, f64)]) -> Array {
    pairs
        .iter()
        .map(|(layer, amount)| {
            Obj::new()
                .set("layer", layer.as_str())
                .set("amount", *amount)
                .done()
        })
        .collect()
}

/// The systematic factor behind a panel's defaults, for
/// `Panel.withFactor` (`reinsurer-default.md` decisions (g) and (n)):
/// `DefaultFactor.gaussian()` (Vasicek's model, the default),
/// `DefaultFactor.studentT(df)` (a Student t copula, `df` finite and at
/// least 0.25) or `DefaultFactor.clayton(theta)` (a Clayton copula across
/// the panel, `theta` finite and at least `2.2250738585072014e-308`; the
/// reinsurers' correlations are not used). A parameter that is not a
/// number is a `TypeError`. Rust's `DefaultFactor`.
#[wasm_bindgen]
pub struct DefaultFactor {
    inner: core::DefaultFactor,
}

#[wasm_bindgen]
impl DefaultFactor {
    /// Vasicek's one-factor Gaussian model.
    pub fn gaussian() -> DefaultFactor {
        DefaultFactor {
            inner: core::DefaultFactor::Gaussian,
        }
    }

    /// A Student t factor with `df` degrees of freedom.
    #[wasm_bindgen(js_name = studentT)]
    pub fn student_t(
        #[wasm_bindgen(unchecked_param_type = "number")] df: JsValue,
    ) -> Result<DefaultFactor, JsValue> {
        let df = real_of(&df, "df")?;
        let inner = core::DefaultFactor::student_t(df).map_err(err)?;
        Ok(DefaultFactor { inner })
    }

    /// A Clayton factor with parameter `theta`.
    pub fn clayton(
        #[wasm_bindgen(unchecked_param_type = "number")] theta: JsValue,
    ) -> Result<DefaultFactor, JsValue> {
        let theta = real_of(&theta, "theta")?;
        let inner = core::DefaultFactor::clayton(theta).map_err(err)?;
        Ok(DefaultFactor { inner })
    }

    /// `"gaussian"`, `"student_t"` or `"clayton"`.
    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            core::DefaultFactor::StudentT { .. } => "student_t",
            core::DefaultFactor::Clayton { .. } => "clayton",
            _ => "gaussian",
        }
        .into()
    }

    /// The Student t factor's degrees of freedom, or `undefined`.
    #[wasm_bindgen(getter)]
    pub fn df(&self) -> Option<f64> {
        match self.inner {
            core::DefaultFactor::StudentT { df, .. } => Some(df),
            _ => None,
        }
    }

    /// The Clayton factor's parameter, or `undefined`.
    #[wasm_bindgen(getter)]
    pub fn theta(&self) -> Option<f64> {
        match self.inner {
            core::DefaultFactor::Clayton { theta, .. } => Some(theta),
            _ => None,
        }
    }

    /// Whether `other` is the same factor with the same parameter.
    pub fn equals(&self, other: &DefaultFactor) -> bool {
        self.inner == other.inner
    }
}

#[wasm_bindgen]
impl Panel {
    /// The same panel with `setoff`: every method that applies it then
    /// sets off what the cedant owes a reinsurer that defaults, and
    /// `toJson` saves it (`format_version` 2, or 3 with a factor). Whether
    /// its layers are in the tower is checked when the panel is applied.
    /// Rust's `Panel::setoff`.
    #[wasm_bindgen(js_name = withSetoff)]
    pub fn with_setoff(&self, setoff: &Setoff) -> Panel {
        Panel {
            inner: self.inner.clone().setoff(setoff.inner.clone()),
        }
    }

    /// The panel's set-off, or `undefined`.
    #[wasm_bindgen(getter)]
    pub fn setoff(&self) -> Option<Setoff> {
        self.inner
            .setoff_model()
            .map(|s| Setoff { inner: s.clone() })
    }

    /// The same panel with `factor` behind its defaults:
    /// `DefaultFactor.gaussian()` draws exactly as a panel without a
    /// factor, and `toJson` saves a Student t or Clayton factor
    /// (`format_version` 3). Rust's `Panel::factor`.
    #[wasm_bindgen(js_name = withFactor)]
    pub fn with_factor(&self, factor: &DefaultFactor) -> Result<Panel, JsError> {
        let inner = self.inner.clone().factor(factor.inner).map_err(err)?;
        Ok(Panel { inner })
    }

    /// The panel's systematic factor, the Gaussian unless `withFactor`
    /// set another.
    #[wasm_bindgen(getter)]
    pub fn factor(&self) -> DefaultFactor {
        DefaultFactor {
            inner: self.inner.factor_model(),
        }
    }

    /// A tower's one-year result after reinsurer default part way through
    /// `payout`'s settlement periods, with `seed` for the default draws (0
    /// if omitted, checked as for `apply`): `apply`'s components, the credit
    /// loss over all periods. Period 1 draws exactly as `apply` does; each
    /// later period draws its own systematic factor and one uniform per
    /// reinsurer. A one-period payout gives `apply`'s values. Rust's
    /// `Panel::apply_payout`.
    #[wasm_bindgen(js_name = applyPayout)]
    pub fn apply_payout(
        &self,
        tower: &Predictive,
        payout: &Payout,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] seed: JsValue,
    ) -> Result<Predictive, JsValue> {
        let seed = seed_of(&seed)?;
        Ok(self
            .inner
            .apply_payout(&tower.inner, &payout.inner, seed)
            .map_err(err)?
            .into())
    }

    /// Each reinsurer's credit loss over all periods, exposure and default
    /// in each year, from the same draws as `applyPayout` with the same
    /// seed, with dims `["kind", "reinsurer"]`. Rust's
    /// `Panel::by_reinsurer_payout`.
    #[wasm_bindgen(js_name = byReinsurerPayout)]
    pub fn by_reinsurer_payout(
        &self,
        tower: &Predictive,
        payout: &Payout,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] seed: JsValue,
    ) -> Result<Predictive, JsValue> {
        let seed = seed_of(&seed)?;
        Ok(self
            .inner
            .by_reinsurer_payout(&tower.inner, &payout.inner, seed)
            .map_err(err)?
            .into())
    }
}

/// The occurrence exceedance (OEP) curve: the probability that the
/// largest event of a year exceeds each of `losses`.
#[wasm_bindgen]
pub fn oep(count: &Count, severity: &Dist, losses: Vec<f64>) -> Float64Array {
    let p: Vec<f64> = losses
        .iter()
        .map(|&x| core::pml::occurrence_exceedance(count.inner.as_ref(), &severity.inner, x))
        .collect();
    Float64Array::from(p.as_slice())
}

/// The occurrence PML: the loss that the largest event of a year exceeds
/// with each of the annual `probabilities` (0.01 is the 100-year loss).
#[wasm_bindgen(js_name = occurrencePml)]
pub fn occurrence_pml(
    count: &Count,
    severity: &Dist,
    probabilities: Vec<f64>,
) -> Result<Float64Array, JsError> {
    let losses: Vec<f64> = probabilities
        .iter()
        .map(|&p| {
            core::pml::occurrence_pml(count.inner.as_ref(), &severity.inner, p).map(|pml| pml.loss)
        })
        .collect::<Result<_, _>>()
        .map_err(err)?;
    Ok(Float64Array::from(losses.as_slice()))
}
