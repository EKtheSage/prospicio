//! Monte Carlo frequency-severity: simulated years of individual losses.

use prospicio_core::{Error, Result, StreamRng};
use prospicio_core::{RunObserver, observe::run_blocks};
use prospicio_prob::provenance::{SIM_INDEX_SCHEME, current_samplers};
use prospicio_prob::{Counting, Distribution, PredictiveDistribution, Provenance};
use rayon::prelude::*;

#[cfg(feature = "arrow")]
mod ipc;
mod json;
mod occurrences;

pub use occurrences::OCCURRENCE_ID_BOUND;
pub(crate) use occurrences::{NO_ID, OccurrenceView, Occurrences};

/// `p` with this crate's version after `prospicio-prob`'s, as every result
/// on an event set records them.
fn with_aggregate_version(p: Provenance) -> Provenance {
    p.version("prospicio-aggregate", env!("CARGO_PKG_VERSION"))
}

/// The crate versions a set drawn by this build records: those its
/// results' provenance records.
fn drawn_versions() -> Vec<(String, String)> {
    with_aggregate_version(Provenance::new("events")).versions
}

/// The years a parallel task of [`flat_years`] simulates at least: enough
/// that a year of one or two draws is not swamped by the scheduling, and
/// one buffer of losses serves them all instead of a vector per year.
pub(crate) const MIN_YEARS_PER_TASK: usize = 256;

/// Simulated years flattened in year order: year `i`'s losses are
/// `losses[offsets[i]..offsets[i + 1]]`, its times (when the years write
/// them) at the same positions of `times`, and `per_year[i]` is what the
/// year returned.
pub(crate) struct FlatYears<T> {
    pub(crate) offsets: Vec<usize>,
    pub(crate) losses: Vec<f64>,
    pub(crate) times: Vec<f64>,
    pub(crate) per_year: Vec<T>,
}

/// Runs `n` years, year `i` appending its losses (and times) to the two
/// buffers it is given and returning a value of its own. The years run in
/// blocks of [`MIN_YEARS_PER_TASK`], in parallel when `parallel` is set,
/// each block into buffers of its own, and the blocks are joined in year
/// order. Each year must depend only on its index (its draws from
/// `StreamRng::new(seed, i)`), so the result is the same bits whatever the
/// number of threads; on `wasm32` Rayon runs the blocks on the calling
/// thread. The error is the first failing year's, as in a serial loop.
pub(crate) fn flat_years<T: Send>(
    n: usize,
    parallel: bool,
    year: impl Fn(u64, &mut Vec<f64>, &mut Vec<f64>) -> Result<T> + Sync,
) -> Result<FlatYears<T>> {
    flat_years_observed(n, parallel, None, year)
}

fn flat_years_observed<T: Send>(
    n: usize,
    parallel: bool,
    observer: Option<&dyn RunObserver>,
    year: impl Fn(u64, &mut Vec<f64>, &mut Vec<f64>) -> Result<T> + Sync,
) -> Result<FlatYears<T>> {
    struct Block<T> {
        lens: Vec<usize>,
        losses: Vec<f64>,
        times: Vec<f64>,
        per_year: Vec<T>,
    }
    let block = |first: usize| -> Result<Block<T>> {
        let end = (first + MIN_YEARS_PER_TASK).min(n);
        let mut b = Block {
            lens: Vec::with_capacity(end - first),
            losses: Vec::new(),
            times: Vec::new(),
            per_year: Vec::with_capacity(end - first),
        };
        for i in first..end {
            let before = b.losses.len();
            b.per_year
                .push(year(i as u64, &mut b.losses, &mut b.times)?);
            b.lens.push(b.losses.len() - before);
        }
        Ok(b)
    };
    let mut blocks = Vec::with_capacity(n.div_ceil(MIN_YEARS_PER_TASK));
    // Each progress block contains whole parallel tasks. The absolute
    // year and the order of the results do not depend on the block size.
    run_blocks(n, 16 * MIN_YEARS_PER_TASK, observer, |years| {
        if parallel {
            let results: Vec<_> = years
                .into_par_iter()
                .step_by(MIN_YEARS_PER_TASK)
                .map(block)
                .collect();
            for result in results {
                blocks.push(result?);
            }
        } else {
            for first in years.step_by(MIN_YEARS_PER_TASK) {
                blocks.push(block(first)?);
            }
        }
        Ok(())
    })?;
    let total: usize = blocks.iter().map(|b| b.losses.len()).sum();
    let timed: usize = blocks.iter().map(|b| b.times.len()).sum();
    let mut out = FlatYears {
        offsets: Vec::with_capacity(n + 1),
        losses: Vec::with_capacity(total),
        times: Vec::with_capacity(timed),
        per_year: Vec::with_capacity(n),
    };
    let mut end = 0;
    out.offsets.push(end);
    for b in blocks {
        for len in b.lens {
            end += len;
            out.offsets.push(end);
        }
        out.losses.extend(b.losses);
        out.times.extend(b.times);
        out.per_year.extend(b.per_year);
    }
    Ok(out)
}

/// What [`EventSet::contract_years`] does with the partial contract years
/// at the two ends of the simulated timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PartialYears {
    /// Keep them: the first holds the losses of the first simulated year
    /// before the contract start, the last those of the last simulated
    /// year from it.
    Keep,
    /// Leave them out, with their losses: only whole contract years.
    #[default]
    Drop,
}

/// Simulated years of individual losses (events), kept so that per-event
/// terms such as excess-of-loss layers can be applied to them.
///
/// Year `i` was drawn from `StreamRng::new(seed, i)` in a fixed order:
/// first the claim count, then each claim's severity, both by inverse
/// transform. So results are identical for any number of threads, and any
/// year can be replayed alone.
///
/// Each loss may carry the sum insured of the risk it hit
/// ([`EventSet::with_sums_insured`], or a risk profile), which a surplus
/// treaty needs, and the time in the year it happened
/// ([`EventSet::with_times`], [`EventSet::with_uniform_times`],
/// [`EventSet::with_seasonal_times`]), which reinstatement premiums pro
/// rata as to time need. Losses may carry labels too, a peril or a class
/// ([`EventSet::with_labels`]), by which [`crate::Tower::apply`] splits
/// its result, and occurrence ids ([`EventSet::with_occurrence_ids`]):
/// losses of one year with the same id are one occurrence, a catastrophe
/// event across several classes, whose total a per-occurrence layer reads
/// (#1383).
#[derive(Debug, Clone, PartialEq)]
pub struct EventSet {
    /// `offsets[i]..offsets[i + 1]` indexes year `i`'s losses.
    offsets: Vec<usize>,
    losses: Vec<f64>,
    /// One per loss when known.
    sums_insured: Option<Vec<f64>>,
    /// One per loss when known: the fraction of the year elapsed, in
    /// `[0, 1]`, non-decreasing within each year.
    times: Option<Vec<f64>>,
    /// Each loss's labels, when given.
    labels: Option<Labels>,
    /// Each year's aggregate part, when given: amounts with no event or
    /// time (attritional losses, say), which only covers without
    /// per-occurrence terms see.
    aggregate: Option<AggregatePart>,
    seed: u64,
    /// Original event sets in merge order, then aggregate inputs in merge order.
    /// Empty on a set from a single source.
    sources: Vec<Provenance>,
    /// Number of trailing records to remove if the aggregate part is replaced.
    aggregate_sources: usize,
    /// The samplers the losses were drawn with, for results' provenance:
    /// this build's when it drew them, `None` for years from elsewhere.
    samplers: Option<Vec<(String, String)>>,
    /// The rule from the random number seed to each year's stream
    /// ([`Provenance::stream_scheme`]), recorded with the samplers: this
    /// build's when it drew the years, `None` for years from elsewhere and
    /// for a version 1 document.
    stream_scheme: Option<String>,
    /// The crate versions that drew the years, as results' provenance
    /// records them ([`Provenance::versions`]); `None` as for
    /// `stream_scheme`.
    versions: Option<Vec<(String, String)>>,
    /// A hash of the years' source, a year loss table's file say, kept as
    /// results' input hash.
    input_hash: Option<String>,
    /// Each loss's occurrence id, when given (#1383): losses of one year
    /// with the same id are one occurrence.
    occurrences: Option<Occurrences>,
}

/// Each loss's value in every label dimension, stored as an index into the
/// distinct combinations of values.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Labels {
    pub(crate) dims: Vec<String>,
    /// The distinct combinations, one value per dimension, sorted.
    pub(crate) combinations: Vec<Vec<String>>,
    /// Each loss's combination.
    pub(crate) of_loss: Vec<usize>,
}

/// Amounts in each year with no event or time: one row a year, one
/// column per combination of labels.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AggregatePart {
    /// Each column's combination, an index into the labels'
    /// combinations (0 without labels).
    pub(crate) of_column: Vec<usize>,
    /// Row-major, `of_column.len()` amounts a year.
    pub(crate) amounts: Vec<f64>,
}

impl AggregatePart {
    fn row(&self, sim: usize) -> &[f64] {
        let m = self.of_column.len();
        &self.amounts[sim * m..(sim + 1) * m]
    }
}

impl Labels {
    /// From each loss's values, one per dimension.
    fn new(dims: Vec<String>, per_loss: Vec<Vec<String>>) -> Self {
        Self::with_columns(dims, per_loss, &[]).0
    }

    /// From each loss's values and each aggregate column's, whose
    /// combinations are listed too; with each column's combination.
    fn with_columns(
        dims: Vec<String>,
        per_loss: Vec<Vec<String>>,
        columns: &[Vec<String>],
    ) -> (Self, Vec<usize>) {
        let mut combinations: Vec<Vec<String>> = per_loss.iter().chain(columns).cloned().collect();
        combinations.sort();
        combinations.dedup();
        let index = |c: &Vec<String>| {
            combinations
                .binary_search(c)
                .expect("every combination is listed")
        };
        let of_loss = per_loss.iter().map(index).collect();
        let of_column = columns.iter().map(index).collect();
        (
            Self {
                dims,
                combinations,
                of_loss,
            },
            of_column,
        )
    }

    /// The labels of some of these losses, `of_loss[k]` the combination
    /// of each in turn, with columns of combinations `columns`: only the
    /// combinations used, still sorted, so the same labels as
    /// [`with_columns`](Self::with_columns) on their values, without
    /// copying or sorting a string per loss (#970).
    fn subset(&self, of_loss: &[usize], columns: &[usize]) -> (Self, Vec<usize>) {
        let mut used = vec![false; self.combinations.len()];
        for &c in of_loss.iter().chain(columns) {
            used[c] = true;
        }
        let mut new_index = vec![usize::MAX; self.combinations.len()];
        let mut combinations = Vec::new();
        for (c, combination) in self.combinations.iter().enumerate() {
            if used[c] {
                new_index[c] = combinations.len();
                combinations.push(combination.clone());
            }
        }
        (
            Self {
                dims: self.dims.clone(),
                combinations,
                of_loss: of_loss.iter().map(|&c| new_index[c]).collect(),
            },
            columns.iter().map(|&c| new_index[c]).collect(),
        )
    }

    /// Loss `k`'s values, one per dimension.
    fn values(&self, k: usize) -> &[String] {
        &self.combinations[self.of_loss[k]]
    }
}

/// What an hours clause does with the labels of the losses it groups
/// ([`EventSet::grouped_with`], [`EventSet::grouped_by`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupLabels {
    /// The occurrences carry no labels, as [`EventSet::grouped`] gives
    /// them.
    Drop,
    /// An occurrence takes its losses' labels, which must agree: an
    /// occurrence of losses with different labels is an error.
    Agree,
    /// An occurrence takes its largest loss's labels (the earliest of
    /// equal largest losses).
    Largest,
}

/// The hash of two merged sets' sources: either's alone, or one hash of
/// both in order.
fn merged_hash(a: &Option<String>, b: &Option<String>) -> Option<String> {
    match (a, b) {
        (None, None) => None,
        (Some(h), None) | (None, Some(h)) => Some(h.clone()),
        (Some(a), Some(b)) => Some(
            prospicio_prob::provenance::InputHasher::new()
                .str("merge")
                .str(a)
                .str(b)
                .finish(),
        ),
    }
}

/// Year `i`'s event times come from stream `TIME_STREAM + i`, apart from
/// the streams the years' losses were drawn from.
const TIME_STREAM: u64 = 1 << 63;

/// The rows of a long table in the order `from_long` lists them: by year,
/// in their own order within each year. Checks the lengths and years.
fn long_order(years: &[usize], n_losses: usize, n_years: usize) -> Result<Vec<usize>> {
    if years.len() != n_losses {
        return Err(Error::Data(format!(
            "{} years for {n_losses} losses",
            years.len()
        )));
    }
    if let Some(&y) = years.iter().find(|&&y| y >= n_years) {
        return Err(Error::Data(format!(
            "year {y} is not below n_years = {n_years}"
        )));
    }
    let mut order: Vec<usize> = (0..n_losses).collect();
    order.sort_by_key(|&k| years[k]);
    Ok(order)
}

/// Simulates `n_sims` years of claims: a count from `frequency`, then that
/// many independent losses from `severity`.
///
/// # Example
///
/// ```
/// use prospicio_aggregate::simulate_events;
/// use prospicio_prob::{Distribution, Lognormal, Poisson};
///
/// let freq = Poisson::new(5.0).unwrap();
/// let sev = Lognormal::from_mean_cv(1_000.0, 1.0).unwrap();
/// let events = simulate_events(&freq, &sev, 20_000, 42).unwrap();
/// let totals = events.totals().unwrap();
/// // E[S] = 5 × 1,000; the standard error is about 15.
/// assert!((totals.mean() - 5_000.0).abs() < 75.0);
/// ```
pub fn simulate_events<N, X>(
    frequency: &N,
    severity: &X,
    n_sims: usize,
    seed: u64,
) -> Result<EventSet>
where
    N: Counting + Sync + ?Sized,
    X: Distribution + Sync + ?Sized,
{
    simulate_events_observed(frequency, severity, n_sims, seed, None)
}

/// [`simulate_events`] with progress before drawing and after each block
/// of at most 4,096 years. Cancellation discards the incomplete event set.
pub fn simulate_events_observed<N, X>(
    frequency: &N,
    severity: &X,
    n_sims: usize,
    seed: u64,
    observer: Option<&dyn RunObserver>,
) -> Result<EventSet>
where
    N: Counting + Sync + ?Sized,
    X: Distribution + Sync + ?Sized,
{
    if n_sims == 0 {
        return Err(Error::InvalidParameter {
            name: "n_sims",
            value: 0.0,
            reason: "must be positive",
        });
    }
    // A severity whose callbacks must stay on this thread (an R function)
    // runs the years in order; the draws are the same either way.
    let years = flat_years_observed(
        n_sims,
        severity.is_parallel_safe(),
        observer,
        |i, losses, _| {
            let mut rng = StreamRng::new(seed, i);
            let count = frequency
                .quantile(rng.next_open01())
                .expect("next_open01 is always in (0, 1)");
            losses.extend((0..count).map(|_| {
                severity
                    .quantile(rng.next_open01())
                    .expect("next_open01 is always in (0, 1)")
            }));
            Ok(())
        },
    )?;
    let FlatYears {
        offsets, losses, ..
    } = years;
    Ok(EventSet {
        offsets,
        losses,
        sums_insured: None,
        times: None,
        labels: None,
        aggregate: None,
        seed,
        sources: Vec::new(),
        aggregate_sources: 0,
        samplers: Some(current_samplers()),
        stream_scheme: Some(SIM_INDEX_SCHEME.into()),
        versions: Some(drawn_versions()),
        input_hash: None,
        occurrences: None,
    })
}

/// A defensive tail mixture for the losses of an importance sample
/// ([`simulate_events_weighted`]): each loss comes, with chance `share`,
/// from the severity conditioned above `threshold`, and otherwise from the
/// severity itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TailMixture {
    /// The threshold above which the tail component draws.
    pub threshold: f64,
    /// The chance of the tail component, in `(0, 1)`.
    pub share: f64,
}

/// Simulated years drawn from a proposal, each with its likelihood ratio,
/// for importance sampling of the tail (#566).
///
/// Year `i` draws from stream `i` of `seed` as [`simulate_events`] does,
/// with two optional changes of measure:
///
/// - `count`, a proposal for the claim count (any family, a Poisson with a
///   higher mean say): the count is drawn from it, and the year's weight
///   carries `p(n) / q(n)` with `p` the count's pmf;
/// - `tail`, a [`TailMixture`]: each loss comes from the severity above the
///   threshold with chance `share`, and its weight is
///   `1 / ((1 − share) + share 1{x > u} / S(u))`.
///
/// The year's weight is the product. Every statistic of the years (a
/// tower's ceded loss, the net, the total) is then estimated by
/// [`WeightedSample`](prospicio_prob::weighted::WeightedSample) with these
/// weights. Without either change the years are [`simulate_events`]'s, and
/// every weight is 1. Weights average 1 in expectation; a proposal that
/// puts too little mass where the year matters shows as a small effective
/// sample size.
///
/// ```
/// use prospicio_aggregate::monte_carlo::{TailMixture, simulate_events_weighted};
/// use prospicio_prob::weighted::WeightedSample;
/// use prospicio_prob::{Empirical, Lognormal, Poisson};
///
/// let freq = Poisson::new(2.0).unwrap();
/// let sev = Lognormal::from_mean_cv(10.0, 2.0).unwrap();
/// let proposal = Poisson::new(4.0).unwrap();
/// let tail = TailMixture { threshold: 40.0, share: 0.3 };
/// let (events, w) =
///     simulate_events_weighted(&freq, &sev, 20_000, Some(&proposal), Some(tail), 7).unwrap();
/// let totals = Empirical::draws(&events.totals().unwrap()).to_vec();
/// let s = WeightedSample::new(totals, w).unwrap();
/// // The weighted mean estimates E[S] = 20.
/// assert!((s.mean() - 20.0).abs() < 4.0 * s.standard_error_mean(20).unwrap());
/// ```
pub fn simulate_events_weighted<N, X>(
    frequency: &N,
    severity: &X,
    n_sims: usize,
    count: Option<&(dyn Counting + Sync)>,
    tail: Option<TailMixture>,
    seed: u64,
) -> Result<(EventSet, Vec<f64>)>
where
    N: Counting + Sync + ?Sized,
    X: Distribution + Sync + ?Sized,
{
    if n_sims == 0 {
        return Err(Error::InvalidParameter {
            name: "n_sims",
            value: 0.0,
            reason: "must be positive",
        });
    }
    let tail_at = match tail {
        Some(t) => {
            if !(t.share > 0.0 && t.share < 1.0) {
                return Err(Error::InvalidParameter {
                    name: "share",
                    value: t.share,
                    reason: "must be in (0, 1)",
                });
            }
            let s = severity.survival(t.threshold);
            if !(t.threshold.is_finite() && s > 0.0) {
                return Err(Error::InvalidParameter {
                    name: "threshold",
                    value: t.threshold,
                    reason: "must be finite with the severity above it",
                });
            }
            Some((t, severity.cdf(t.threshold), s))
        }
        None => None,
    };
    let years = flat_years(n_sims, severity.is_parallel_safe(), |i, losses, _| {
        let mut rng = StreamRng::new(seed, i);
        let u = rng.next_open01();
        let (n, mut w) = match count {
            Some(q) => {
                let n = q.quantile(u).expect("next_open01 is always in (0, 1)");
                let (pn, qn) = (frequency.pmf(n), q.pmf(n));
                (n, if qn > 0.0 { pn / qn } else { 0.0 })
            }
            None => (
                frequency
                    .quantile(u)
                    .expect("next_open01 is always in (0, 1)"),
                1.0,
            ),
        };
        losses.extend((0..n).map(|_| {
            match tail_at {
                None => severity
                    .quantile(rng.next_open01())
                    .expect("next_open01 is always in (0, 1)"),
                Some((t, f, s)) => {
                    let pick = rng.next_open01();
                    let v = rng.next_open01();
                    let x = if pick < t.share {
                        severity
                            .quantile((f + v * s).min(1.0 - f64::EPSILON / 2.0))
                            .expect("a probability below 1")
                    } else {
                        severity
                            .quantile(v)
                            .expect("next_open01 is always in (0, 1)")
                    };
                    let above = if x > t.threshold { 1.0 / s } else { 0.0 };
                    w /= (1.0 - t.share) + t.share * above;
                    x
                }
            }
        }));
        Ok(w)
    })?;
    let FlatYears {
        offsets,
        losses,
        per_year: weights,
        ..
    } = years;
    let events = EventSet {
        offsets,
        losses,
        sums_insured: None,
        times: None,
        labels: None,
        aggregate: None,
        seed,
        sources: Vec::new(),
        aggregate_sources: 0,
        samplers: Some(current_samplers()),
        stream_scheme: Some(SIM_INDEX_SCHEME.into()),
        versions: Some(drawn_versions()),
        input_hash: None,
        occurrences: None,
    };
    Ok((events, weights))
}

impl EventSet {
    /// Years of losses from elsewhere (your own simulation, or a
    /// catastrophe model's event loss table by year), in order within each
    /// year. `seed` is recorded in results' provenance, and keys the draws
    /// of [`EventSet::with_uniform_times`]; give the one your simulation
    /// used, or 0. The samplers are not recorded (`None` in results'
    /// provenance), since the losses were not drawn here; a simulation in
    /// this build that builds its years by hand records them, with its
    /// stream scheme and crate versions, by
    /// [`EventSet::drawn_by_this_build`].
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_years(vec![vec![5.0, 2.0], vec![], vec![9.0]], 0).unwrap();
    /// assert_eq!(events.counts(), [2, 0, 1]);
    /// assert_eq!(events.events(2), [9.0]);
    /// ```
    pub fn from_years(years: Vec<Vec<f64>>, seed: u64) -> Result<Self> {
        if years.is_empty() {
            return Err(Error::Data("needs at least one year".into()));
        }
        let mut offsets = Vec::with_capacity(years.len() + 1);
        offsets.push(0);
        let mut losses = Vec::with_capacity(years.iter().map(Vec::len).sum());
        for year in years {
            losses.extend(year);
            offsets.push(losses.len());
        }
        Self::from_flat(offsets, losses, seed)
    }

    /// [`from_years`](Self::from_years) on years already flattened: year
    /// `i`'s losses are `losses[offsets[i]..offsets[i + 1]]`.
    pub(crate) fn from_flat(offsets: Vec<usize>, losses: Vec<f64>, seed: u64) -> Result<Self> {
        if offsets.len() < 2 {
            return Err(Error::Data("needs at least one year".into()));
        }
        if let Some(&bad) = losses.iter().find(|x| !(x.is_finite() && **x >= 0.0)) {
            return Err(Error::InvalidParameter {
                name: "losses",
                value: bad,
                reason: "must be finite and non-negative",
            });
        }
        Ok(Self {
            offsets,
            losses,
            sums_insured: None,
            times: None,
            labels: None,
            aggregate: None,
            seed,
            sources: Vec::new(),
            aggregate_sources: 0,
            samplers: None,
            stream_scheme: None,
            versions: None,
            input_hash: None,
            occurrences: None,
        })
    }

    /// Years of losses in long form, as a year loss table lists them: one
    /// row per loss with its year, an index in `0..n_years`. Within a year
    /// the losses keep their order; years with no row are empty.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_long(&[2, 0, 2], &[5.0, 1.0, 7.0], 4, 0).unwrap();
    /// assert_eq!(events.events(0), &[1.0]);
    /// assert!(events.events(1).is_empty());
    /// assert_eq!(events.events(2), &[5.0, 7.0]);
    /// ```
    pub fn from_long(years: &[usize], losses: &[f64], n_years: usize, seed: u64) -> Result<Self> {
        let order = long_order(years, losses.len(), n_years)?;
        let mut grouped = vec![Vec::new(); n_years];
        for &k in &order {
            grouped[years[k]].push(losses[k]);
        }
        Self::from_years(grouped, seed)
    }

    /// [`EventSet::from_long`] with each row's labels: `labels` holds one
    /// `(dimension, values)` pair per label dimension, a value per row, as
    /// [`EventSet::with_labels`] takes them.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let peril = vec!["wind".to_string(), "quake".into(), "wind".into()];
    /// let events =
    ///     EventSet::from_long_labeled(&[2, 0, 2], &[5.0, 1.0, 7.0], vec![("peril".into(), peril)], 3, 0)
    ///         .unwrap();
    /// assert_eq!(events.events(2), &[5.0, 7.0]);
    /// assert_eq!(events.labels(0).unwrap(), [["quake".to_string()]]);
    /// ```
    pub fn from_long_labeled(
        years: &[usize],
        losses: &[f64],
        labels: Vec<(String, Vec<String>)>,
        n_years: usize,
        seed: u64,
    ) -> Result<Self> {
        let none = labels.is_empty();
        let events = Self::from_long_with(years, losses, n_years, seed, labels, None)?;
        if none {
            // Refused with `with_labels`'s message, as before.
            return events.with_labels(Vec::new());
        }
        Ok(events)
    }

    /// [`EventSet::from_long`] with each row's labels (none when `labels`
    /// is empty) and, when given, each row's occurrence id (`None` for a
    /// row that is an occurrence of its own), kept in the order the rows
    /// take in their years, as [`EventSet::with_occurrence_ids`] takes
    /// them.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let class = vec!["property".to_string(), "marine".into(), "property".into()];
    /// let events = EventSet::from_long_with(
    ///     &[1, 0, 1],
    ///     &[60.0, 5.0, 40.0],
    ///     2,
    ///     0,
    ///     vec![("class".into(), class)],
    ///     Some(vec![Some(3), None, Some(3)]),
    /// )
    /// .unwrap();
    /// assert_eq!(events.occurrence_losses(1).as_ref(), [100.0]);
    /// ```
    pub fn from_long_with(
        years: &[usize],
        losses: &[f64],
        n_years: usize,
        seed: u64,
        labels: Vec<(String, Vec<String>)>,
        occurrence_ids: Option<Vec<Option<u64>>>,
    ) -> Result<Self> {
        let order = long_order(years, losses.len(), n_years)?;
        for (dim, values) in &labels {
            if values.len() != losses.len() {
                return Err(Error::Data(format!(
                    "{} values of label {dim:?} for {} losses",
                    values.len(),
                    losses.len()
                )));
            }
        }
        if let Some(ids) = &occurrence_ids
            && ids.len() != losses.len()
        {
            return Err(Error::Data(format!(
                "{} occurrence ids for {} losses",
                ids.len(),
                losses.len()
            )));
        }
        if let Some(ids) = &occurrence_ids
            && let Some(k) = ids
                .iter()
                .position(|id| id.is_some_and(|i| i >= OCCURRENCE_ID_BOUND))
        {
            return Err(Error::Data(format!(
                "row {}: the occurrence id {} is not below 2^53, so it would not stay exact in R \
                 and JavaScript numbers and in JSON",
                k + 1,
                ids[k].expect("an id")
            )));
        }
        let mut events = Self::from_long(years, losses, n_years, seed)?;
        if !labels.is_empty() {
            let labels = labels
                .into_iter()
                .map(|(dim, values)| (dim, order.iter().map(|&k| values[k].clone()).collect()))
                .collect();
            events = events.with_labels(labels)?;
        }
        if let Some(ids) = occurrence_ids {
            events = events.with_occurrence_ids(order.iter().map(|&k| ids[k]).collect())?;
        }
        Ok(events)
    }

    /// The same events with labels, a peril or a class say: one
    /// `(dimension, values)` pair per label dimension, a value per loss,
    /// years in order as [`EventSet::events`] lists them. Replaces any
    /// labels the set had. [`crate::Tower::apply`] then gives each of its
    /// gross, ceded and net components by label; `merge` keeps them.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_years(vec![vec![5.0, 2.0], vec![9.0]], 0)
    ///     .unwrap()
    ///     .with_labels(vec![("peril".into(), vec!["wind".into(), "flood".into(), "wind".into()])])
    ///     .unwrap();
    /// assert_eq!(events.label_dims(), ["peril"]);
    /// assert_eq!(events.label_combinations(), [["flood"], ["wind"]]);
    /// ```
    pub fn with_labels(mut self, labels: Vec<(String, Vec<String>)>) -> Result<Self> {
        if self.aggregate.is_some() {
            return Err(Error::Data(
                "label the events before giving the aggregate part".into(),
            ));
        }
        if labels.is_empty() {
            return Err(Error::Data("give at least one label dimension".into()));
        }
        let n = self.losses.len();
        for (i, (dim, values)) in labels.iter().enumerate() {
            if dim.is_empty() || dim == "kind" || dim == "layer" {
                return Err(Error::Data(format!(
                    "label dimension {dim:?}: names must be non-empty and not \"kind\" or \"layer\""
                )));
            }
            if labels[..i].iter().any(|(d, _)| d == dim) {
                return Err(Error::Data(format!("label dimension {dim:?} is repeated")));
            }
            if values.len() != n {
                return Err(Error::Data(format!(
                    "{} values of label {dim:?} for {n} losses",
                    values.len()
                )));
            }
        }
        let per_loss = (0..n)
            .map(|k| labels.iter().map(|(_, v)| v[k].clone()).collect())
            .collect();
        let dims = labels.into_iter().map(|(d, _)| d).collect();
        self.labels = Some(Labels::new(dims, per_loss));
        Ok(self)
    }

    /// Whether the losses carry labels.
    pub fn has_labels(&self) -> bool {
        self.labels.is_some()
    }

    /// The label dimensions, empty without labels.
    pub fn label_dims(&self) -> &[String] {
        self.labels.as_ref().map_or(&[], |l| &l.dims)
    }

    /// The distinct combinations of label values among the losses, one
    /// value per dimension, sorted: the labels of [`crate::Tower::apply`]'s
    /// components. Empty without labels.
    pub fn label_combinations(&self) -> &[Vec<String>] {
        self.labels.as_ref().map_or(&[], |l| &l.combinations)
    }

    /// Year `sim`'s labels, when known: one value per dimension for each
    /// loss.
    pub fn labels(&self, sim: usize) -> Option<Vec<&[String]>> {
        self.labels.as_ref().map(|l| {
            (self.offsets[sim]..self.offsets[sim + 1])
                .map(|k| l.values(k))
                .collect()
        })
    }

    /// The labels, for the tower.
    pub(crate) fn label_set(&self) -> Option<&Labels> {
        self.labels.as_ref()
    }

    /// Year `sim`'s losses' label combinations, as indices into
    /// [`EventSet::label_combinations`].
    pub(crate) fn label_indices(&self, sim: usize) -> Option<&[usize]> {
        self.labels
            .as_ref()
            .map(|l| &l.of_loss[self.offsets[sim]..self.offsets[sim + 1]])
    }

    /// The same events with an aggregate part: amounts in each year that
    /// are no event and have no time, attritional losses say, one column
    /// for each component of `part`, which needs as many simulations as
    /// the set has years. Simulation `i` of `part` goes with year `i`.
    /// Replaces any aggregate part the set had.
    ///
    /// The part's dimensions are label dimensions, so it can be given by
    /// peril or class: the set's labels get the part's dimensions not
    /// among them, with `""` for every loss, and each component's values
    /// (`""` in the set's dimensions it lacks) join
    /// [`label_combinations`](Self::label_combinations). A part with no
    /// dimensions is one unlabelled amount a year.
    ///
    /// [`crate::Tower::apply`] counts the part in gross and net, and only
    /// a layer that [sees the aggregate part](crate::Layer::sees_aggregate_part)
    /// (a quota share or a stop loss: no per-occurrence attachment or
    /// limit, on the loss) cedes from it; per-occurrence layers see the
    /// events alone. In each year the part comes before the events, so a
    /// binding annual deductible is used up on it first and a binding
    /// annual limit stops the last events (`LimitAllocation::EventOrder`),
    /// unless the layer shares them pro rata. [`totals`](Self::totals)
    /// includes it; [`maxima`](Self::maxima) and
    /// [`counts`](Self::counts), which count occurrences, do not.
    ///
    /// ```
    /// use prospicio_aggregate::{EventSet, Layer, Tower};
    /// use prospicio_prob::{Empirical, KeyValue, PredictiveDistribution, Provenance};
    ///
    /// // Attritional 10, 40, 30 beside large losses; a 30 xs 25 per risk
    /// // sees the large ones alone, a quota share sees everything.
    /// let attritional = PredictiveDistribution::from_draws(
    ///     vec![], vec![vec![]], vec![10.0, 40.0, 30.0], Provenance::new("attritional"),
    /// )
    /// .unwrap();
    /// let events = EventSet::from_years(vec![vec![], vec![50.0], vec![5.0, 60.0]], 0)
    ///     .unwrap()
    ///     .with_aggregate_part(&attritional)
    ///     .unwrap();
    /// let tower = Tower::new(vec![
    ///     Layer::xol("30x25", 30.0, 25.0).unwrap(),
    ///     Layer::quota_share("QS", 0.5).unwrap(),
    /// ])
    /// .unwrap();
    /// let result = tower.apply(&events).unwrap();
    /// let at = |kind: &str, layer: &str| {
    ///     let key: Vec<KeyValue> = vec![kind.into(), layer.into()];
    ///     Empirical::draws(&result.marginal(&key).unwrap()).to_vec()
    /// };
    /// assert_eq!(at("gross", "ground_up"), [10.0, 90.0, 95.0]);
    /// assert_eq!(at("ceded", "30x25"), [0.0, 25.0, 30.0]);
    /// assert_eq!(at("ceded", "QS"), [5.0, 45.0, 47.5]);
    /// ```
    pub fn with_aggregate_part(mut self, part: &PredictiveDistribution) -> Result<Self> {
        let n = self.n_sims();
        if part.n_sims() != n {
            return Err(Error::Data(format!(
                "an aggregate part of {} simulations for {n} years",
                part.n_sims()
            )));
        }
        if let Some(&bad) = part
            .draw_matrix()
            .iter()
            .find(|x| !(x.is_finite() && **x >= 0.0))
        {
            return Err(Error::InvalidParameter {
                name: "part",
                value: bad,
                reason: "must be finite and non-negative",
            });
        }
        if let Some(dim) = part.dims().iter().find(|d| *d == "kind" || *d == "layer") {
            return Err(Error::Data(format!(
                "label dimension {dim:?}: names must not be \"kind\" or \"layer\""
            )));
        }
        // The replacement supersedes all prior aggregate amounts, including
        // those attached before an event merge. A table without a recorded
        // stream contributes no random number key.
        if self.aggregate_sources > 0 {
            self.sources
                .truncate(self.sources.len() - self.aggregate_sources);
            self.aggregate_sources = 0;
            if self.sources.len() == 1 {
                self.sources.clear();
            }
        }
        let extra = part.provenance().clone().into_source_records();
        if extra.iter().any(|p| p.seed.is_some()) {
            if self.sources.is_empty() {
                self.sources = self.merge_inputs();
            }
            self.aggregate_sources = extra.len();
            self.sources.extend(extra);
        }
        let mut dims = self.label_dims().to_vec();
        dims.extend(
            part.dims()
                .iter()
                .filter(|d| !self.label_dims().contains(d))
                .cloned(),
        );
        if dims.is_empty() {
            // No labels anywhere: one amount a year.
            self.aggregate = Some(AggregatePart {
                of_column: vec![0],
                amounts: (0..n)
                    .map(|i| part.row(i).expect("a row a year").iter().sum())
                    .collect(),
            });
            return Ok(self);
        }
        let per_loss: Vec<Vec<String>> = (0..self.losses.len())
            .map(|k| {
                let values = self.labels.as_ref().map(|l| l.values(k));
                dims.iter()
                    .enumerate()
                    .map(|(i, _)| values.and_then(|v| v.get(i)).cloned().unwrap_or_default())
                    .collect()
            })
            .collect();
        let columns: Vec<Vec<String>> = part
            .components()
            .iter()
            .map(|key| {
                dims.iter()
                    .map(|d| {
                        part.dims()
                            .iter()
                            .position(|x| x == d)
                            .map_or_else(String::new, |i| key[i].to_string())
                    })
                    .collect()
            })
            .collect();
        let (labels, of_column) = Labels::with_columns(dims, per_loss, &columns);
        self.labels = Some(labels);
        self.aggregate = Some(AggregatePart {
            of_column,
            amounts: part.draw_matrix().to_vec(),
        });
        Ok(self)
    }

    /// Whether the years carry an aggregate part.
    pub fn has_aggregate_part(&self) -> bool {
        self.aggregate.is_some()
    }

    /// Year `sim`'s aggregate part, when given: one amount per column, in
    /// the order of [`aggregate_part_labels`](Self::aggregate_part_labels).
    pub fn aggregate_part(&self, sim: usize) -> Option<&[f64]> {
        self.aggregate.as_ref().map(|a| a.row(sim))
    }

    /// Each column of the aggregate part's labels, one value per label
    /// dimension (none without labels), when the part is given.
    pub fn aggregate_part_labels(&self) -> Option<Vec<&[String]>> {
        self.aggregate.as_ref().map(|a| {
            a.of_column
                .iter()
                .map(|&c| self.labels.as_ref().map_or(&[][..], |l| &l.combinations[c]))
                .collect()
        })
    }

    /// Each column of the aggregate part's combination, as an index into
    /// [`EventSet::label_combinations`].
    pub(crate) fn aggregate_part_indices(&self) -> Option<&[usize]> {
        self.aggregate.as_ref().map(|a| &a.of_column[..])
    }

    /// The same events without their aggregate part, and the part. The labels keep every combination, the
    /// part's too, so [`with_aggregate_columns`](Self::with_aggregate_columns)
    /// can put amounts back on the same columns.
    pub(crate) fn without_aggregate_part(mut self) -> (Self, Option<AggregatePart>) {
        let part = self.aggregate.take();
        (self, part)
    }

    /// The same events with an aggregate part of `amounts` (row-major, one
    /// row a simulation) on the columns `of_column`, indices into the
    /// set's label combinations.
    pub(crate) fn with_aggregate_columns(
        mut self,
        of_column: Vec<usize>,
        amounts: Vec<f64>,
    ) -> Self {
        debug_assert_eq!(amounts.len(), self.n_sims() * of_column.len());
        self.aggregate = Some(AggregatePart { of_column, amounts });
        self
    }

    /// The same events, recorded as drawn with `samplers`
    /// ([`Provenance::samplers`]): [`current_samplers`] for years this
    /// build simulated, as a risk profile's simulation does, or `None` when
    /// unknown.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    /// use prospicio_prob::provenance::current_samplers;
    ///
    /// let events = EventSet::from_years(vec![vec![5.0]], 4).unwrap();
    /// assert_eq!(events.totals().unwrap().provenance().samplers, None);
    /// let drawn = events.with_samplers(Some(current_samplers()));
    /// assert_eq!(drawn.totals().unwrap().provenance().samplers, Some(current_samplers()));
    /// ```
    pub fn with_samplers(mut self, samplers: Option<Vec<(String, String)>>) -> Self {
        self.samplers = samplers;
        self
    }

    /// The same events, recorded as drawn by this build with the stream
    /// scheme [`SIM_INDEX_SCHEME`] (year `i` from stream `i` of the
    /// random number seed): this build's samplers, stream scheme and crate
    /// versions, as [`simulate_events`] records them. For a simulation in
    /// this build that builds its years by hand, as a risk profile's
    /// simulation does.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    /// use prospicio_prob::provenance::{SIM_INDEX_SCHEME, current_samplers};
    ///
    /// let events = EventSet::from_years(vec![vec![5.0]], 4).unwrap().drawn_by_this_build();
    /// assert_eq!(events.samplers(), Some(&current_samplers()[..]));
    /// assert_eq!(events.stream_scheme(), Some(SIM_INDEX_SCHEME));
    /// assert_eq!(events.versions().unwrap()[0].0, "prospicio-prob");
    /// ```
    pub fn drawn_by_this_build(mut self) -> Self {
        self.samplers = Some(current_samplers());
        self.stream_scheme = Some(SIM_INDEX_SCHEME.into());
        self.versions = Some(drawn_versions());
        self
    }

    /// The samplers the losses were drawn with, if recorded.
    pub fn samplers(&self) -> Option<&[(String, String)]> {
        self.samplers.as_deref()
    }

    /// The rule from the random number seed to each year's stream
    /// ([`Provenance::stream_scheme`]), recorded when this build drew the
    /// years (`simulate_events`, `simulate_events_weighted`,
    /// [`drawn_by_this_build`](Self::drawn_by_this_build)) and kept
    /// through the event set document from its version 2. `None` for
    /// years from elsewhere and for a version 1 document.
    ///
    /// ```
    /// use prospicio_aggregate::{EventSet, simulate_events};
    /// use prospicio_prob::provenance::SIM_INDEX_SCHEME;
    /// use prospicio_prob::{Lognormal, Poisson};
    ///
    /// let freq = Poisson::new(2.0).unwrap();
    /// let sev = Lognormal::from_mean_cv(10.0, 1.0).unwrap();
    /// let events = simulate_events(&freq, &sev, 100, 7).unwrap();
    /// assert_eq!(events.stream_scheme(), Some(SIM_INDEX_SCHEME));
    /// assert_eq!(events.versions().unwrap()[1].0, "prospicio-aggregate");
    /// assert_eq!(EventSet::from_years(vec![vec![5.0]], 0).unwrap().stream_scheme(), None);
    /// ```
    pub fn stream_scheme(&self) -> Option<&str> {
        self.stream_scheme.as_deref()
    }

    /// The crate versions that drew the years, as `(crate, version)` pairs
    /// starting with `prospicio-prob` ([`Provenance::versions`]), recorded
    /// and kept as [`stream_scheme`](Self::stream_scheme) is.
    pub fn versions(&self) -> Option<&[(String, String)]> {
        self.versions.as_deref()
    }

    /// The same events with a hash of their source, which results record
    /// as their provenance's `input_hash`: a year loss table's file hashed
    /// by [`crate::ylt::hash_bytes`], say. `merge` combines the two sets'
    /// hashes.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_years(vec![vec![5.0]], 0)
    ///     .unwrap()
    ///     .with_input_hash(Some("blake3:ab".into()));
    /// assert_eq!(events.totals().unwrap().provenance().input_hash.as_deref(), Some("blake3:ab"));
    /// ```
    pub fn with_input_hash(mut self, hash: Option<String>) -> Self {
        self.input_hash = hash;
        self
    }

    /// The hash of the years' source, if recorded.
    pub fn input_hash(&self) -> Option<&str> {
        self.input_hash.as_deref()
    }

    /// Provenance for `model` on these years: the set's seed, its stream
    /// scheme (this build's, [`SIM_INDEX_SCHEME`], when the set records
    /// none) and its samplers. The versions are this build's, which
    /// computed the result; the set's own [`versions`](Self::versions)
    /// name the build that drew the years. Merged years record every
    /// source instead of claiming a single stream for the combined losses.
    pub(crate) fn provenance(&self, model: &str) -> Provenance {
        let mut p = with_aggregate_version(Provenance::new(model));
        if self.sources.is_empty() {
            let scheme = self.stream_scheme.as_deref().unwrap_or(SIM_INDEX_SCHEME);
            p = p.seed(self.seed, scheme);
            p.samplers = self.samplers.clone();
        } else {
            p = p.sources(self.sources.clone());
        }
        p.input_hash = self.input_hash.clone();
        if let Some(a) = &self.aggregate {
            p = p.param("aggregate_part", format!("{} columns", a.of_column.len()));
        }
        // Only a set with ids records them, so results without keep their
        // provenance as before #1383.
        if let Some(shared) = self.shared_losses() {
            p = p.param(
                "occurrence_ids",
                format!("{shared} shared of {} losses", self.losses.len()),
            );
        }
        p
    }

    /// The same events, each on a risk with the given sum insured: one
    /// value per loss, years in order, as [`EventSet::events`] lists them.
    /// A loss may not exceed its risk's sum insured.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_years(vec![vec![5.0, 2.0], vec![9.0]], 0)
    ///     .unwrap()
    ///     .with_sums_insured(vec![10.0, 2.0, 50.0])
    ///     .unwrap();
    /// assert_eq!(events.sums_insured(1), Some(&[50.0][..]));
    /// ```
    pub fn with_sums_insured(mut self, sums_insured: Vec<f64>) -> Result<Self> {
        if sums_insured.len() != self.losses.len() {
            return Err(Error::Data(format!(
                "{} sums insured for {} losses",
                sums_insured.len(),
                self.losses.len()
            )));
        }
        for (&si, &x) in sums_insured.iter().zip(&self.losses) {
            if !(si.is_finite() && si > 0.0) {
                return Err(Error::InvalidParameter {
                    name: "sums_insured",
                    value: si,
                    reason: "must be positive and finite",
                });
            }
            if x > si * (1.0 + 1e-12) {
                return Err(Error::InvalidParameter {
                    name: "sums_insured",
                    value: si,
                    reason: "is below its loss",
                });
            }
        }
        self.sums_insured = Some(sums_insured);
        Ok(self)
    }

    /// The same events at the given times: one value per loss, years in
    /// order, each the fraction of the year elapsed when the loss happened
    /// (in `[0, 1]`, non-decreasing within a year, since the losses are
    /// taken as chronological).
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_years(vec![vec![5.0, 2.0], vec![9.0]], 0)
    ///     .unwrap()
    ///     .with_times(vec![0.1, 0.6, 0.25])
    ///     .unwrap();
    /// assert_eq!(events.times(0), Some(&[0.1, 0.6][..]));
    /// ```
    pub fn with_times(mut self, times: Vec<f64>) -> Result<Self> {
        if times.len() != self.losses.len() {
            return Err(Error::Data(format!(
                "{} times for {} losses",
                times.len(),
                self.losses.len()
            )));
        }
        if let Some(&t) = times.iter().find(|t| !(0.0..=1.0).contains(*t)) {
            return Err(Error::InvalidParameter {
                name: "times",
                value: t,
                reason: "must be in [0, 1]",
            });
        }
        for w in self.offsets.windows(2) {
            if let Some(pair) = times[w[0]..w[1]].windows(2).find(|p| p[1] < p[0]) {
                return Err(Error::InvalidParameter {
                    name: "times",
                    value: pair[1],
                    reason: "must not decrease within a year",
                });
            }
        }
        self.times = Some(times);
        Ok(self)
    }

    /// The same events at times spread uniformly over the year: year `i`'s
    /// `n` losses take `n` sorted uniform draws from stream `2^63 + i` of
    /// the generator keyed by the set's seed, in the losses' order. The
    /// losses of a year are independent and identically distributed, so
    /// giving them sorted times in their drawn order is the same as dating
    /// each at random and sorting.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_years(vec![vec![5.0, 2.0, 7.0]], 3)
    ///     .unwrap()
    ///     .with_uniform_times();
    /// let t = events.times(0).unwrap();
    /// assert!(t[0] <= t[1] && t[1] <= t[2]);
    /// ```
    pub fn with_uniform_times(self) -> Self {
        self.with_drawn_times(|u| u)
    }

    /// The same events at times drawn from a seasonal density: the year is
    /// cut into `weights.len()` equal periods (12 for months, 52 for weeks),
    /// starting at the contract's inception, and a loss falls in period `k`
    /// with probability `weights[k] / Σ weights`, uniformly within it. A
    /// zero weight means no losses in that period (a hurricane season).
    ///
    /// Year `i` takes the same sorted uniform draws as
    /// [`EventSet::with_uniform_times`] and maps each through the season's
    /// quantile, which is increasing, so the times stay sorted and equal
    /// weights give the uniform times (to rounding).
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// // Losses only in the second half of the year.
    /// let events = EventSet::from_years(vec![vec![5.0, 2.0, 7.0]], 3)
    ///     .unwrap()
    ///     .with_seasonal_times(&[0.0, 1.0])
    ///     .unwrap();
    /// let t = events.times(0).unwrap();
    /// assert!(t.iter().all(|&x| x >= 0.5) && t.windows(2).all(|w| w[0] <= w[1]));
    /// ```
    pub fn with_seasonal_times(self, weights: &[f64]) -> Result<Self> {
        if weights.is_empty() {
            return Err(Error::Data("needs at least one period's weight".into()));
        }
        if let Some(&w) = weights.iter().find(|w| !(w.is_finite() && **w >= 0.0)) {
            return Err(Error::InvalidParameter {
                name: "weights",
                value: w,
                reason: "must be finite and non-negative",
            });
        }
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return Err(Error::InvalidParameter {
                name: "weights",
                value: total,
                reason: "must not all be zero",
            });
        }
        // cum[k] is the probability of the first k periods.
        let m = weights.len();
        let mut cum = Vec::with_capacity(m + 1);
        cum.push(0.0);
        let mut acc = 0.0;
        for w in weights {
            acc += w / total;
            cum.push(acc);
        }
        cum[m] = 1.0;
        Ok(self.with_drawn_times(|u| {
            // The period whose probability interval holds u; it has a
            // positive weight, since cum[k] <= u < cum[k + 1].
            let k = (cum[1..].partition_point(|&c| c <= u)).min(m - 1);
            let within = (u - cum[k]) / (cum[k + 1] - cum[k]);
            ((k as f64 + within.clamp(0.0, 1.0)) / m as f64).clamp(0.0, 1.0)
        }))
    }

    /// Year `i`'s `n` sorted uniform draws from stream `2^63 + i`, each
    /// mapped through `quantile` (increasing on `(0, 1)`).
    fn with_drawn_times(mut self, quantile: impl Fn(f64) -> f64) -> Self {
        let mut times = Vec::with_capacity(self.losses.len());
        for (i, w) in self.offsets.windows(2).enumerate() {
            let mut rng = StreamRng::new(self.seed, TIME_STREAM + i as u64);
            let start = times.len();
            times.extend((w[0]..w[1]).map(|_| rng.next_open01()));
            times[start..].sort_by(f64::total_cmp);
            for t in &mut times[start..] {
                *t = quantile(*t);
            }
        }
        self.times = Some(times);
        self
    }

    /// The years in another order: year `i` of the result is year
    /// `index[i]` of this set, with its losses, sums insured, times,
    /// labels and occurrence ids. Pass the index a reorder returns
    /// ([`PredictiveDistribution::reorder_groups_indexed`] gives one per
    /// group) to keep a class's events with its reordered totals; any
    /// index into the years works, so a resample with repeats does too.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    /// use prospicio_prob::portfolio::CorrelationKind;
    /// use prospicio_prob::{KeyValue, PredictiveDistribution, Provenance};
    ///
    /// // A class's events and, from them, its totals beside another class.
    /// let large = EventSet::from_years(vec![vec![], vec![50.0], vec![5.0, 60.0]], 0).unwrap();
    /// let totals: Vec<f64> = (0..3).map(|i| large.events(i).iter().sum()).collect();
    /// let pd = PredictiveDistribution::from_draws(
    ///     vec!["class".into()],
    ///     vec![vec![KeyValue::from("large")], vec![KeyValue::from("other")]],
    ///     totals.iter().zip([3.0, 1.0, 2.0]).flat_map(|(&a, b)| [a, b]).collect(),
    ///     Provenance::new("example"),
    /// )
    /// .unwrap();
    /// let (r, index) = pd
    ///     .reorder_groups_indexed("class", &[1.0, 0.9, 0.9, 1.0], CorrelationKind::Pearson, 1)
    ///     .unwrap();
    /// let events = large.permute(&index[0]).unwrap();
    /// for i in 0..3 {
    ///     assert_eq!(events.events(i).iter().sum::<f64>(), r.row(i).unwrap()[0]);
    /// }
    /// ```
    ///
    /// [`PredictiveDistribution::reorder_groups_indexed`]: prospicio_prob::PredictiveDistribution::reorder_groups_indexed
    pub fn permute(&self, index: &[usize]) -> Result<Self> {
        if index.is_empty() {
            return Err(Error::Data("needs at least one year".into()));
        }
        let n = self.n_sims();
        if let Some(&bad) = index.iter().find(|&&i| i >= n) {
            return Err(Error::Data(format!(
                "year {bad} of an index into {n} years"
            )));
        }
        let mut offsets = Vec::with_capacity(index.len() + 1);
        offsets.push(0);
        let mut losses = Vec::new();
        let mut sums = Vec::new();
        let mut times = Vec::new();
        let mut of_loss = Vec::new();
        let mut aggregate = Vec::new();
        let mut occurrences = self.occurrences.as_ref().map(|_| Occurrences {
            ids: Vec::new(),
            of_loss: Vec::new(),
            per_year: Vec::with_capacity(index.len()),
        });
        for &y in index {
            if let Some(a) = &self.aggregate {
                aggregate.extend_from_slice(a.row(y));
            }
            let range = self.offsets[y]..self.offsets[y + 1];
            losses.extend_from_slice(&self.losses[range.clone()]);
            if let Some(s) = &self.sums_insured {
                sums.extend_from_slice(&s[range.clone()]);
            }
            if let Some(t) = &self.times {
                times.extend_from_slice(&t[range.clone()]);
            }
            // The occurrences are numbered within the year, so they copy.
            if let (Some(to), Some(from)) = (&mut occurrences, &self.occurrences) {
                to.ids.extend_from_slice(&from.ids[range.clone()]);
                to.of_loss.extend_from_slice(&from.of_loss[range.clone()]);
                to.per_year.push(from.per_year[y]);
            }
            if let Some(l) = &self.labels {
                of_loss.extend_from_slice(&l.of_loss[range]);
            }
            offsets.push(losses.len());
        }
        Ok(Self {
            offsets,
            losses,
            sums_insured: self.sums_insured.as_ref().map(|_| sums),
            times: self.times.as_ref().map(|_| times),
            labels: self.labels.as_ref().map(|l| Labels {
                dims: l.dims.clone(),
                combinations: l.combinations.clone(),
                of_loss,
            }),
            aggregate: self.aggregate.as_ref().map(|a| AggregatePart {
                of_column: a.of_column.clone(),
                amounts: aggregate,
            }),
            seed: self.seed,
            sources: self.sources.clone(),
            aggregate_sources: self.aggregate_sources,
            samplers: self.samplers.clone(),
            stream_scheme: self.stream_scheme.clone(),
            versions: self.versions.clone(),
            input_hash: self.input_hash.clone(),
            occurrences,
        })
    }

    /// The events regrouped into contract years that start at `start`, a
    /// fraction of the simulated year (1 July is about 0.4959 of a 365-day
    /// year), for a treaty whose year is not the simulation's (#586).
    ///
    /// The simulated years are read as consecutive years of one timeline:
    /// a loss of year `i` at time `t` happens at `i + t`, and contract year
    /// `j` runs from `j + start` to `j + 1 + start`. Each loss moves to its
    /// contract year with its time rebased to it, `i + t − start − j`, and
    /// keeps its sum insured and labels; within a contract year the losses
    /// of the earlier simulated year come first, in time order. Occurrence
    /// ids are renumbered: since a contract year holds two simulated years,
    /// whose ids may repeat, each (simulated year, id) gets a new id, 0, 1,
    /// ... by first appearance in the contract year, and the original ids
    /// are not kept. Years
    /// simulated independently (a year loss table's) are not a timeline:
    /// regrouping them joins the end of one year to the start of another.
    ///
    /// For `start > 0` the first contract year (from `start − 1`) and the
    /// last (to `n + start`) are partial, holding only the losses of year
    /// 0 before `start` and of year `n − 1` from it. [`PartialYears::Keep`]
    /// keeps them, so the set has `n + 1` years, the first and the last
    /// partial; [`PartialYears::Drop`] leaves them out, so the set has the
    /// `n − 1` whole contract years, and their losses are in no contract
    /// year. `start = 0` returns the set as it is.
    ///
    /// Fails without times (a set from [`with_times`](Self::with_times),
    /// [`with_uniform_times`](Self::with_uniform_times) or a timed year
    /// loss table), for `start` outside `[0, 1)`, with an aggregate part,
    /// which has no times to cut by, and when dropping the partial years
    /// leaves no year.
    ///
    /// ```
    /// use prospicio_aggregate::{EventSet, PartialYears};
    ///
    /// let calendar = EventSet::from_years(vec![vec![1.0, 2.0], vec![3.0]], 0)
    ///     .unwrap()
    ///     .with_times(vec![0.25, 0.75, 0.25])
    ///     .unwrap();
    /// // Contract years from mid-year: the loss at 0.75 and the next
    /// // year's at 0.25 fall in the one whole contract year.
    /// let july = calendar.contract_years(0.5, PartialYears::Drop).unwrap();
    /// assert_eq!(july.n_sims(), 1);
    /// assert_eq!(july.events(0), &[2.0, 3.0]);
    /// assert_eq!(july.times(0), Some(&[0.25, 0.75][..]));
    /// let kept = calendar.contract_years(0.5, PartialYears::Keep).unwrap();
    /// assert_eq!((kept.n_sims(), kept.events(0), kept.events(2)), (3, &[1.0][..], &[][..]));
    /// ```
    pub fn contract_years(&self, start: f64, partial: PartialYears) -> Result<Self> {
        if !(0.0..1.0).contains(&start) {
            return Err(Error::InvalidParameter {
                name: "start",
                value: start,
                reason: "must be a fraction of the year in [0, 1)",
            });
        }
        let Some(times) = &self.times else {
            return Err(Error::Data(
                "contract years cut the losses by their times of loss, which these events do \
                 not carry"
                    .into(),
            ));
        };
        if self.aggregate.is_some() {
            return Err(Error::Data(
                "an aggregate part has no times to cut into contract years; regroup the events \
                 before adding it"
                    .into(),
            ));
        }
        if start == 0.0 {
            return Ok(self.clone());
        }
        let n = self.n_sims();
        // Contract year j + 1 (so the first, partial one, is 0) of each loss.
        let mut years: Vec<Vec<(usize, f64, usize)>> = vec![Vec::new(); n + 1];
        for i in 0..n {
            let (from, to) = (self.offsets[i], self.offsets[i + 1]);
            for (k, &tk) in times.iter().enumerate().take(to).skip(from) {
                let (j, rebased) = if tk >= start {
                    (i + 1, tk - start)
                } else {
                    (i, tk + 1.0 - start)
                };
                years[j].push((k, rebased, i));
            }
        }
        let keep: Vec<usize> = match partial {
            PartialYears::Keep => (0..=n).collect(),
            PartialYears::Drop => (1..n).collect(),
        };
        if keep.is_empty() {
            return Err(Error::Data(
                "one simulated year holds no whole contract year; keep the partial years".into(),
            ));
        }
        let mut offsets = vec![0];
        let mut losses = Vec::new();
        let mut sums = Vec::new();
        let mut new_times = Vec::new();
        let mut of_loss = Vec::new();
        let mut ids = Vec::new();
        // A contract year spans two simulated years, whose ids may repeat:
        // each (simulated year, id) gets a new id, 0, 1, ... by first
        // appearance in the contract year.
        let mut renumbered = std::collections::HashMap::<(usize, u64), u64>::new();
        for &j in &keep {
            renumbered.clear();
            for &(k, rebased, i) in &years[j] {
                losses.push(self.losses[k]);
                new_times.push(rebased.min(1.0));
                if let Some(s) = &self.sums_insured {
                    sums.push(s[k]);
                }
                if let Some(l) = &self.labels {
                    of_loss.push(l.of_loss[k]);
                }
                if let Some(o) = &self.occurrences {
                    let id = o.ids[k];
                    ids.push(if id == NO_ID {
                        NO_ID
                    } else {
                        let next = renumbered.len() as u64;
                        *renumbered.entry((i, id)).or_insert(next)
                    });
                }
            }
            offsets.push(losses.len());
        }
        let occurrences = self
            .occurrences
            .as_ref()
            .map(|_| Occurrences::new(ids, &offsets));
        Ok(Self {
            offsets,
            losses,
            sums_insured: self.sums_insured.as_ref().map(|_| sums),
            times: Some(new_times),
            labels: self.labels.as_ref().map(|l| Labels {
                dims: l.dims.clone(),
                combinations: l.combinations.clone(),
                of_loss,
            }),
            aggregate: None,
            seed: self.seed,
            sources: self.sources.clone(),
            aggregate_sources: self.aggregate_sources,
            samplers: self.samplers.clone(),
            stream_scheme: self.stream_scheme.clone(),
            versions: self.versions.clone(),
            input_hash: self.input_hash.clone(),
            occurrences,
        })
    }

    /// The losses whose label `dim` takes one of `values`, with every year
    /// kept (a year with none of them is empty), each loss's sum insured,
    /// time, labels and occurrence id kept with it, and the aggregate
    /// part's columns with one of the values. The set a layer scoped to
    /// those values ([`crate::Layer::scope`]) sees: the scoped layer on the
    /// whole set cedes what the same layer unscoped cedes on this one.
    /// With occurrence ids that holds when each occurrence's losses are
    /// adjacent and at one time: the scoped layer on the whole set dates
    /// and orders an occurrence by its first loss of any label.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let events = EventSet::from_years(vec![vec![25.0, 30.0], vec![40.0]], 1)
    ///     .unwrap()
    ///     .with_labels(vec![(
    ///         "peril".into(),
    ///         vec!["ws".into(), "eq".into(), "eq".into()],
    ///     )])
    ///     .unwrap();
    /// let ws = events.filter("peril", &["ws"]).unwrap();
    /// assert_eq!(ws.n_sims(), 2);
    /// assert_eq!(ws.events(0), &[25.0]);
    /// assert!(ws.events(1).is_empty());
    /// ```
    pub fn filter(&self, dim: &str, values: &[&str]) -> Result<Self> {
        let labels = self
            .labels
            .as_ref()
            .ok_or_else(|| Error::Data("a filter needs labelled losses".into()))?;
        let d = labels.dims.iter().position(|x| x == dim).ok_or_else(|| {
            Error::Data(format!(
                "no label dimension {dim:?} among {:?}",
                labels.dims
            ))
        })?;
        if values.is_empty() {
            return Err(Error::Data("a filter needs at least one value".into()));
        }
        let keep_combination: Vec<bool> = labels
            .combinations
            .iter()
            .map(|c| values.contains(&c[d].as_str()))
            .collect();
        let mut offsets = Vec::with_capacity(self.offsets.len());
        offsets.push(0);
        let mut losses = Vec::new();
        let mut sums = Vec::new();
        let mut times = Vec::new();
        let mut per_loss = Vec::new();
        let mut kept = Vec::new();
        for y in 0..self.n_sims() {
            for k in self.offsets[y]..self.offsets[y + 1] {
                if !keep_combination[labels.of_loss[k]] {
                    continue;
                }
                kept.push(k);
                losses.push(self.losses[k]);
                if let Some(s) = &self.sums_insured {
                    sums.push(s[k]);
                }
                if let Some(t) = &self.times {
                    times.push(t[k]);
                }
                per_loss.push(labels.values(k).to_vec());
            }
            offsets.push(losses.len());
        }
        let kept_columns: Vec<usize> = self.aggregate.as_ref().map_or_else(Vec::new, |a| {
            (0..a.of_column.len())
                .filter(|&j| keep_combination[a.of_column[j]])
                .collect()
        });
        let columns: Vec<Vec<String>> = self.aggregate.as_ref().map_or_else(Vec::new, |a| {
            kept_columns
                .iter()
                .map(|&j| labels.combinations[a.of_column[j]].clone())
                .collect()
        });
        let (new_labels, of_column) = Labels::with_columns(labels.dims.clone(), per_loss, &columns);
        let aggregate = self.aggregate.as_ref().and_then(|a| {
            (!kept_columns.is_empty()).then(|| AggregatePart {
                of_column,
                amounts: (0..self.n_sims())
                    .flat_map(|y| {
                        let row = a.row(y);
                        kept_columns.iter().map(move |&j| row[j])
                    })
                    .collect(),
            })
        });
        let occurrences = self.occurrences_of(&kept, &offsets);
        Ok(Self {
            offsets,
            losses,
            sums_insured: self.sums_insured.as_ref().map(|_| sums),
            times: self.times.as_ref().map(|_| times),
            labels: Some(new_labels),
            aggregate,
            seed: self.seed,
            sources: self.sources.clone(),
            aggregate_sources: self.aggregate_sources,
            samplers: self.samplers.clone(),
            stream_scheme: self.stream_scheme.clone(),
            versions: self.versions.clone(),
            input_hash: self.input_hash.clone(),
            occurrences,
        })
    }

    /// This set with each loss replaced by `losses` (one per loss, in
    /// order), every loss kept with its sum insured, time, labels and
    /// occurrence id; the samplers, the stream scheme and the versions are
    /// cleared, since the losses are no longer drawn.
    pub(crate) fn with_losses(&self, losses: Vec<f64>) -> Self {
        debug_assert_eq!(losses.len(), self.losses.len());
        Self {
            losses,
            samplers: None,
            stream_scheme: None,
            versions: None,
            ..self.clone()
        }
    }

    /// This set with each entry's amount replaced: year `i`'s amounts are
    /// `amounts[start[i]..start[i + 1]]`, its aggregate part's columns
    /// (when `aggregate` is set and the set has one), then its events.
    /// Events whose new amount is 0 are dropped with their times and
    /// labels; sums insured are dropped, since they belong to the original
    /// losses; the samplers, the stream scheme and the versions are
    /// cleared.
    pub(crate) fn with_amounts(&self, amounts: &[f64], start: &[usize], aggregate: bool) -> Self {
        let m = self.aggregate.as_ref().map_or(0, |a| a.of_column.len());
        let keep_aggregate = aggregate && m > 0;
        let mut offsets = Vec::with_capacity(self.offsets.len());
        offsets.push(0);
        let mut losses = Vec::new();
        let mut times = Vec::new();
        // Each kept loss's combination, an index into this set's.
        let mut kept_of = Vec::new();
        let mut kept = Vec::new();
        let mut part = Vec::new();
        for (y, w) in start.windows(2).enumerate() {
            let row = &amounts[w[0]..w[1]];
            if keep_aggregate {
                part.extend_from_slice(&row[..m]);
            }
            for (j, k) in (self.offsets[y]..self.offsets[y + 1]).enumerate() {
                let x = row[m + j];
                if x == 0.0 {
                    continue;
                }
                kept.push(k);
                losses.push(x);
                if let Some(t) = &self.times {
                    times.push(t[k]);
                }
                if let Some(l) = &self.labels {
                    kept_of.push(l.of_loss[k]);
                }
            }
            offsets.push(losses.len());
        }
        let amounts = part;
        let (labels, aggregate) = match &self.labels {
            Some(l) => {
                let columns: &[usize] = if keep_aggregate {
                    &self
                        .aggregate
                        .as_ref()
                        .expect("an aggregate part")
                        .of_column
                } else {
                    &[]
                };
                let (labels, of_column) = l.subset(&kept_of, columns);
                (
                    Some(labels),
                    keep_aggregate.then_some(AggregatePart { of_column, amounts }),
                )
            }
            None => (
                None,
                keep_aggregate.then(|| AggregatePart {
                    of_column: vec![0],
                    amounts,
                }),
            ),
        };
        let occurrences = self.occurrences_of(&kept, &offsets);
        Self {
            offsets,
            losses,
            sums_insured: None,
            times: self.times.as_ref().map(|_| times),
            labels,
            aggregate,
            seed: self.seed,
            sources: self.sources.clone(),
            aggregate_sources: self.aggregate_sources,
            samplers: None,
            stream_scheme: None,
            versions: None,
            input_hash: self.input_hash.clone(),
            occurrences,
        }
    }

    /// Both sets' losses in each year: a catastrophe event set with a
    /// non-catastrophe one, say. The sets need the same number of years.
    /// With times on both, each year's losses are merged in time order
    /// (this set's first on a tie); with times on neither, this set's
    /// losses come first. Sums insured are kept when both sets carry them.
    /// Labels are kept when either set carries them: the dimensions are
    /// this set's, then the other's not among them, and a loss without a
    /// value in a dimension gets `""` (so a labelled catastrophe set merged
    /// with an unlabelled one leaves the other's losses labelled `""`).
    /// Either set's aggregate part is kept, and the two sets' columns
    /// with the same labels are added. [`sources`](Self::sources) keeps
    /// both inputs' original streams, samplers, versions and hashes. The
    /// samplers, scheme and versions of the combined set itself are each
    /// kept only when the two sets agree.
    ///
    /// Occurrence ids ([`with_occurrence_ids`](Self::with_occurrence_ids))
    /// are kept when either set carries them, a loss of a set without
    /// them being an occurrence of its own; within a year, equal ids from
    /// the two sets are one occurrence. That is the use: two classes'
    /// tables keyed by one vendor catalogue's events. Two sets whose ids
    /// number different things must be given ids that do not collide
    /// first.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let cat = EventSet::from_years(vec![vec![100.0], vec![]], 1)
    ///     .unwrap()
    ///     .with_times(vec![0.5])
    ///     .unwrap();
    /// let other = EventSet::from_years(vec![vec![3.0, 4.0], vec![5.0]], 2)
    ///     .unwrap()
    ///     .with_times(vec![0.2, 0.7, 0.1])
    ///     .unwrap();
    /// let all = cat.merge(&other).unwrap();
    /// assert_eq!(all.events(0), &[3.0, 100.0, 4.0]);
    /// assert_eq!(all.times(0), Some(&[0.2, 0.5, 0.7][..]));
    /// assert_eq!(all.events(1), &[5.0]);
    /// ```
    pub fn merge(&self, other: &EventSet) -> Result<Self> {
        if self.n_sims() != other.n_sims() {
            return Err(Error::Data(format!(
                "{} years and {} years: merged sets need the same number",
                self.n_sims(),
                other.n_sims()
            )));
        }
        if self.times.is_some() != other.times.is_some() {
            return Err(Error::Data("give both sets times, or neither".into()));
        }
        if self.sums_insured.is_some() != other.sums_insured.is_some() {
            return Err(Error::Data(
                "give both sets sums insured, or neither".into(),
            ));
        }
        let with_si = self.sums_insured.is_some();
        let with_times = self.times.is_some();
        let mut dims: Vec<String> = self.label_dims().to_vec();
        dims.extend(
            other
                .label_dims()
                .iter()
                .filter(|d| !self.label_dims().contains(d))
                .cloned(),
        );
        let with_labels = !dims.is_empty();
        // Each set's loss `k`'s values in the merged dimensions.
        let values_in = |src: &EventSet, k: usize| -> Vec<String> {
            let Some(l) = &src.labels else {
                return vec![String::new(); dims.len()];
            };
            let values = l.values(k);
            dims.iter()
                .map(|d| {
                    l.dims
                        .iter()
                        .position(|x| x == d)
                        .map_or_else(String::new, |i| values[i].clone())
                })
                .collect()
        };
        let mut per_loss = Vec::new();
        let mut offsets = Vec::with_capacity(self.offsets.len());
        offsets.push(0);
        let mut losses = Vec::with_capacity(self.losses.len() + other.losses.len());
        let mut sums = Vec::new();
        let mut times = Vec::new();
        let with_ids = self.occurrences.is_some() || other.occurrences.is_some();
        let mut ids = Vec::new();
        for y in 0..self.n_sims() {
            // (time, which set, index within the year)
            let mut order: Vec<(f64, usize, usize)> = (0..self.events(y).len())
                .map(|k| (self.times(y).map_or(0.0, |t| t[k]), 0, k))
                .chain(
                    (0..other.events(y).len())
                        .map(|k| (other.times(y).map_or(0.0, |t| t[k]), 1, k)),
                )
                .collect();
            if with_times {
                order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            }
            for (t, set, k) in order {
                let src = if set == 0 { self } else { other };
                losses.push(src.events(y)[k]);
                if with_si {
                    sums.push(src.sums_insured(y).expect("both carry sums insured")[k]);
                }
                if with_times {
                    times.push(t);
                }
                if with_labels {
                    per_loss.push(values_in(src, src.offsets[y] + k));
                }
                if with_ids {
                    ids.push(
                        src.occurrences
                            .as_ref()
                            .map_or(NO_ID, |o| o.ids[src.offsets[y] + k]),
                    );
                }
            }
            offsets.push(losses.len());
        }
        let occurrences = with_ids.then(|| Occurrences::new(ids, &offsets));
        // Either set's aggregate columns in the merged dimensions, one
        // column per combination, the amounts of a shared one added.
        let mut columns: Vec<Vec<String>> = Vec::new();
        let mut column_of: Vec<(usize, usize, usize)> = Vec::new(); // (set, column, merged column)
        for (set, src) in [self, other].into_iter().enumerate() {
            let Some(a) = &src.aggregate else { continue };
            for (j, &c) in a.of_column.iter().enumerate() {
                let values: Vec<String> = match &src.labels {
                    Some(l) => dims
                        .iter()
                        .map(|d| {
                            l.dims
                                .iter()
                                .position(|x| x == d)
                                .map_or_else(String::new, |i| l.combinations[c][i].clone())
                        })
                        .collect(),
                    None => vec![String::new(); dims.len()],
                };
                let at = columns
                    .iter()
                    .position(|v| *v == values)
                    .unwrap_or_else(|| {
                        columns.push(values);
                        columns.len() - 1
                    });
                column_of.push((set, j, at));
            }
        }
        let n = self.n_sims();
        let aggregate_amounts = (!column_of.is_empty()).then(|| {
            let m = columns.len();
            let mut amounts = vec![0.0; n * m];
            for &(set, j, at) in &column_of {
                let src = if set == 0 { self } else { other };
                for i in 0..n {
                    amounts[i * m + at] += src.aggregate_part(i).expect("the set has the part")[j];
                }
            }
            amounts
        });
        let (labels, of_column) = if with_labels {
            let (l, of) = Labels::with_columns(dims.clone(), per_loss, &columns);
            (Some(l), of)
        } else {
            (None, vec![0; columns.len()])
        };
        // Keep event and aggregate inputs separately replaceable. Within
        // each group, flatten in left-to-right order, including duplicates.
        let mut sources = self.merge_inputs();
        let mut right = other.merge_inputs();
        let left_part = sources.split_off(sources.len() - self.aggregate_sources);
        let right_part = right.split_off(right.len() - other.aggregate_sources);
        sources.extend(right);
        sources.extend(left_part);
        sources.extend(right_part);
        Ok(Self {
            offsets,
            losses,
            sums_insured: with_si.then_some(sums),
            times: with_times.then_some(times),
            labels,
            aggregate: aggregate_amounts.map(|amounts| AggregatePart { of_column, amounts }),
            seed: self.seed,
            sources,
            aggregate_sources: self.aggregate_sources + other.aggregate_sources,
            samplers: if self.samplers == other.samplers {
                self.samplers.clone()
            } else {
                None
            },
            stream_scheme: if self.stream_scheme == other.stream_scheme {
                self.stream_scheme.clone()
            } else {
                None
            },
            versions: if self.versions == other.versions {
                self.versions.clone()
            } else {
                None
            },
            input_hash: merged_hash(&self.input_hash, &other.input_hash),
            occurrences,
        })
    }

    /// Each year's losses grouped into occurrences by an hours clause:
    /// losses within `window_hours` of the first loss of a window are one
    /// occurrence, whose loss is their sum and whose time is the window's
    /// start; the next loss after the window opens the next one. A year is
    /// 8,760 hours (times are fractions of the year). Needs times; sums
    /// insured are not carried, since an occurrence spans risks, nor are
    /// occurrence ids, since the windows are the occurrences, and nor
    /// are labels ([`GroupLabels::Drop`]): [`EventSet::grouped_with`] keeps
    /// them, and [`EventSet::grouped_by`] applies the clause within each
    /// peril. An aggregate part stays, summed over its labels into one
    /// amount a year.
    ///
    /// Windows open at each first loss in turn, rather than where they
    /// would recover most, which a cedant may choose.
    ///
    /// ```
    /// use prospicio_aggregate::EventSet;
    ///
    /// let h = 1.0 / 8760.0; // an hour
    /// let per_risk = EventSet::from_years(vec![vec![10.0, 20.0, 5.0, 7.0]], 0)
    ///     .unwrap()
    ///     .with_times(vec![0.5, 0.5 + 30.0 * h, 0.5 + 80.0 * h, 0.9])
    ///     .unwrap();
    /// let occ = per_risk.grouped(72.0).unwrap();
    /// // 10 and 20 within 72 hours; 5 opens a new window, 7 another.
    /// assert_eq!(occ.events(0), &[30.0, 5.0, 7.0]);
    /// ```
    pub fn grouped(&self, window_hours: f64) -> Result<Self> {
        self.group(window_hours, None, GroupLabels::Drop)
    }

    /// [`EventSet::grouped`] keeping the labels by `rule`: an occurrence
    /// takes the labels of its losses when they agree, and `rule` says what
    /// it takes when they do not. An aggregate part keeps its labels too.
    ///
    /// ```
    /// use prospicio_aggregate::{EventSet, GroupLabels};
    ///
    /// let h = 1.0 / 8760.0;
    /// let peril = |v: &[&str]| vec![("peril".to_string(), v.iter().map(|s| s.to_string()).collect())];
    /// let e = EventSet::from_years(vec![vec![10.0, 20.0, 5.0]], 0)
    ///     .unwrap()
    ///     .with_times(vec![0.5, 0.5 + 30.0 * h, 0.9])
    ///     .unwrap()
    ///     .with_labels(peril(&["wind", "flood", "wind"]))
    ///     .unwrap();
    /// // 10 (wind) and 20 (flood) fall in one window: they disagree.
    /// assert!(e.grouped_with(72.0, GroupLabels::Agree).is_err());
    /// let g = e.grouped_with(72.0, GroupLabels::Largest).unwrap();
    /// assert_eq!(g.events(0), &[30.0, 5.0]);
    /// assert_eq!(g.labels(0).unwrap(), [["flood".to_string()], ["wind".to_string()]]);
    /// ```
    pub fn grouped_with(&self, window_hours: f64, rule: GroupLabels) -> Result<Self> {
        self.group(window_hours, None, rule)
    }

    /// The hours clause within each value of label dimension `dim`: a
    /// window holds only losses of its own peril, say, so a windstorm and
    /// a flood a day apart stay two occurrences. Occurrences keep the
    /// labels, `rule` deciding the other dimensions' values when a window's
    /// losses disagree on them, and are listed by the time each window
    /// opens. Needs times and labels.
    ///
    /// ```
    /// use prospicio_aggregate::{EventSet, GroupLabels};
    ///
    /// let h = 1.0 / 8760.0;
    /// let e = EventSet::from_years(vec![vec![10.0, 20.0, 5.0]], 0)
    ///     .unwrap()
    ///     .with_times(vec![0.5, 0.5 + 30.0 * h, 0.5 + 40.0 * h])
    ///     .unwrap()
    ///     .with_labels(vec![("peril".into(), vec!["wind".into(), "flood".into(), "wind".into()])])
    ///     .unwrap();
    /// let g = e.grouped_by("peril", 72.0, GroupLabels::Agree).unwrap();
    /// // Wind's 10 and 5 are one occurrence, flood's 20 another.
    /// assert_eq!(g.events(0), &[15.0, 20.0]);
    /// ```
    pub fn grouped_by(&self, dim: &str, window_hours: f64, rule: GroupLabels) -> Result<Self> {
        let Some(labels) = &self.labels else {
            return Err(Error::Data(format!(
                "an hours clause by label {dim:?} needs labels"
            )));
        };
        let Some(d) = labels.dims.iter().position(|x| x == dim) else {
            return Err(Error::Data(format!("no label dimension {dim:?}")));
        };
        self.group(window_hours, Some(d), rule)
    }

    /// The hours clause, windows kept apart by the value of label dimension
    /// `by` when given, labels kept by `rule`.
    fn group(&self, window_hours: f64, by: Option<usize>, rule: GroupLabels) -> Result<Self> {
        if !(window_hours.is_finite() && window_hours >= 0.0) {
            return Err(Error::InvalidParameter {
                name: "window_hours",
                value: window_hours,
                reason: "must be finite and non-negative",
            });
        }
        let Some(all_times) = self.times.as_deref() else {
            return Err(Error::Data("an hours clause needs each loss's time".into()));
        };
        const HOURS: f64 = 8760.0;
        let labels = self.labels.as_ref().filter(|_| rule != GroupLabels::Drop);
        let mut offsets = Vec::with_capacity(self.offsets.len());
        offsets.push(0);
        let mut losses = Vec::new();
        let mut times = Vec::new();
        // Each occurrence's combination, and its largest loss's.
        let mut of_loss: Vec<usize> = Vec::new();
        let mut largest: Vec<f64> = Vec::new();
        for (sim, w) in self.offsets.windows(2).enumerate() {
            // Each open window: its key, start and occurrence.
            let mut open: Vec<(usize, f64, usize)> = Vec::new();
            for (k, &t) in all_times.iter().enumerate().take(w[1]).skip(w[0]) {
                let x = self.losses[k];
                let key = match (by, &self.labels) {
                    (Some(d), Some(l)) => {
                        // The first combination with the value stands for it.
                        let v = &l.combinations[l.of_loss[k]][d];
                        l.combinations
                            .iter()
                            .position(|c| &c[d] == v)
                            .expect("listed")
                    }
                    _ => 0,
                };
                let found = open.iter_mut().find(|(g, _, _)| *g == key);
                match found {
                    Some((_, s, at)) if (t - *s) * HOURS <= window_hours => {
                        let at = *at;
                        losses[at] += x;
                        if let Some(l) = labels {
                            let c = l.of_loss[k];
                            if rule == GroupLabels::Agree && c != of_loss[at] {
                                return Err(Error::Data(format!(
                                    "year {}: the occurrence at time {} holds losses labelled \
                                     {:?} and {:?}; group by a label, or take the largest \
                                     loss's labels",
                                    sim + 1,
                                    times[at],
                                    l.combinations[of_loss[at]],
                                    l.combinations[c]
                                )));
                            }
                            // Ties keep the earlier loss's labels.
                            if x > largest[at] {
                                largest[at] = x;
                                of_loss[at] = c;
                            }
                        }
                    }
                    found => {
                        let at = losses.len();
                        match found {
                            Some(entry) => *entry = (key, t, at),
                            None => open.push((key, t, at)),
                        }
                        losses.push(x);
                        times.push(t);
                        if let Some(l) = labels {
                            of_loss.push(l.of_loss[k]);
                            largest.push(x);
                        }
                    }
                }
            }
            offsets.push(losses.len());
        }
        let (labels, aggregate) = match labels {
            Some(l) => {
                let per_loss = of_loss.iter().map(|&c| l.combinations[c].clone()).collect();
                let columns: Vec<Vec<String>> = self
                    .aggregate
                    .as_ref()
                    .map(|a| {
                        a.of_column
                            .iter()
                            .map(|&c| l.combinations[c].clone())
                            .collect()
                    })
                    .unwrap_or_default();
                let (labels, of_column) = Labels::with_columns(l.dims.clone(), per_loss, &columns);
                let aggregate = self.aggregate.as_ref().map(|a| AggregatePart {
                    of_column,
                    amounts: a.amounts.clone(),
                });
                (Some(labels), aggregate)
            }
            None => (
                None,
                self.aggregate.as_ref().map(|a| AggregatePart {
                    of_column: vec![0],
                    amounts: (0..self.n_sims()).map(|i| a.row(i).iter().sum()).collect(),
                }),
            ),
        };
        Ok(Self {
            offsets,
            losses,
            sums_insured: None,
            times: Some(times),
            labels,
            aggregate,
            seed: self.seed,
            sources: self.sources.clone(),
            aggregate_sources: self.aggregate_sources,
            samplers: self.samplers.clone(),
            stream_scheme: self.stream_scheme.clone(),
            versions: self.versions.clone(),
            input_hash: self.input_hash.clone(),
            // The windows are the occurrences.
            occurrences: None,
        })
    }

    /// Whether the losses carry times.
    pub fn has_times(&self) -> bool {
        self.times.is_some()
    }

    /// Year `sim`'s times, one per loss, when known.
    pub fn times(&self, sim: usize) -> Option<&[f64]> {
        self.times
            .as_deref()
            .map(|t| &t[self.offsets[sim]..self.offsets[sim + 1]])
    }

    /// The offset of simulation `sim`'s first loss among all the losses.
    pub(crate) fn offset(&self, sim: usize) -> usize {
        self.offsets[sim]
    }

    /// A set with one simulation per entry of `rows`, each a list of
    /// `(loss, scale, time)`: loss `loss` (an index among all this set's
    /// losses) times `scale`, with its sum insured scaled alike and its
    /// labels, at `time`. The times must lie in `[0, 1]` and not decrease
    /// within a simulation. The set must have no aggregate part.
    pub(crate) fn rebuilt(&self, rows: &[Vec<(usize, f64, f64)>]) -> EventSet {
        debug_assert!(self.aggregate.is_none());
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        offsets.push(0);
        let mut losses = Vec::new();
        let mut sums = Vec::new();
        let mut times = Vec::new();
        let mut of_loss = Vec::new();
        let mut kept = Vec::new();
        for row in rows {
            for &(i, scale, time) in row {
                kept.push(i);
                losses.push(self.losses[i] * scale);
                if let Some(s) = &self.sums_insured {
                    sums.push(s[i] * scale);
                }
                times.push(time);
                if let Some(l) = &self.labels {
                    of_loss.push(l.of_loss[i]);
                }
            }
            offsets.push(losses.len());
        }
        let occurrences = self.occurrences_of(&kept, &offsets);
        EventSet {
            offsets,
            losses,
            sums_insured: self.sums_insured.as_ref().map(|_| sums),
            times: Some(times),
            labels: self.labels.as_ref().map(|l| Labels {
                dims: l.dims.clone(),
                combinations: l.combinations.clone(),
                of_loss,
            }),
            aggregate: None,
            seed: self.seed,
            sources: self.sources.clone(),
            aggregate_sources: self.aggregate_sources,
            samplers: self.samplers.clone(),
            stream_scheme: self.stream_scheme.clone(),
            versions: self.versions.clone(),
            input_hash: self.input_hash.clone(),
            occurrences,
        }
    }

    /// Simulations `range` alone, with their sums insured, times and
    /// labels.
    pub(crate) fn slice(&self, range: std::ops::Range<usize>) -> EventSet {
        let (lo, hi) = (self.offsets[range.start], self.offsets[range.end]);
        EventSet {
            offsets: self.offsets[range.start..=range.end]
                .iter()
                .map(|o| o - lo)
                .collect(),
            losses: self.losses[lo..hi].to_vec(),
            sums_insured: self.sums_insured.as_ref().map(|s| s[lo..hi].to_vec()),
            times: self.times.as_ref().map(|t| t[lo..hi].to_vec()),
            // Every combination stays, so each slice's results have the
            // same components.
            labels: self.labels.as_ref().map(|l| Labels {
                dims: l.dims.clone(),
                combinations: l.combinations.clone(),
                of_loss: l.of_loss[lo..hi].to_vec(),
            }),
            aggregate: self.aggregate.as_ref().map(|a| {
                let m = a.of_column.len();
                AggregatePart {
                    of_column: a.of_column.clone(),
                    amounts: a.amounts[range.start * m..range.end * m].to_vec(),
                }
            }),
            seed: self.seed,
            sources: self.sources.clone(),
            aggregate_sources: self.aggregate_sources,
            samplers: self.samplers.clone(),
            stream_scheme: self.stream_scheme.clone(),
            versions: self.versions.clone(),
            input_hash: self.input_hash.clone(),
            // Numbered within each year, so they copy.
            occurrences: self.occurrences.as_ref().map(|o| Occurrences {
                ids: o.ids[lo..hi].to_vec(),
                of_loss: o.of_loss[lo..hi].to_vec(),
                per_year: o.per_year[range.start..range.end].to_vec(),
            }),
        }
    }

    /// Whether the losses carry sums insured.
    pub fn has_sums_insured(&self) -> bool {
        self.sums_insured.is_some()
    }

    /// Year `sim`'s sums insured, one per loss, when known.
    pub fn sums_insured(&self, sim: usize) -> Option<&[f64]> {
        self.sums_insured
            .as_deref()
            .map(|s| &s[self.offsets[sim]..self.offsets[sim + 1]])
    }

    /// Number of simulated years.
    pub fn n_sims(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Year `sim`'s individual losses, in the order they were drawn.
    pub fn events(&self, sim: usize) -> &[f64] {
        &self.losses[self.offsets[sim]..self.offsets[sim + 1]]
    }

    /// Every year's losses, year after year: year `sim`'s are
    /// `losses()[offsets()[sim]..offsets()[sim + 1]]`.
    pub fn losses(&self) -> &[f64] {
        &self.losses
    }

    /// Where each year's losses start in [`losses`](Self::losses), with
    /// the total number of losses last: `n_sims() + 1` values, from 0.
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Number of losses in each year; [`occurrence_counts`](Self::occurrence_counts)
    /// counts occurrences.
    pub fn counts(&self) -> Vec<usize> {
        self.offsets.windows(2).map(|w| w[1] - w[0]).collect()
    }

    /// Event streams followed by attached aggregate streams. Each group
    /// retains merge order. Empty for a single input.
    pub fn sources(&self) -> &[Provenance] {
        &self.sources
    }

    // Correlated years sort on each row's events plus aggregate amount.
    // The streams behind those amounts now determine the event order,
    // even after replacing the amounts. Only unkeyed aggregate records
    // still belong exclusively to the replaceable part.
    pub(crate) fn with_year_ranks(mut self, shuffle: Option<u64>) -> Self {
        if self.aggregate_sources > 0 {
            let first = self.sources.len() - self.aggregate_sources;
            let part = &mut self.sources[first..];
            part.sort_by_key(|p| p.seed.is_none());
            self.aggregate_sources = part.iter().filter(|p| p.seed.is_none()).count();
        }
        if let Some(seed) = shuffle {
            if self.sources.is_empty() {
                self.sources = self.merge_inputs();
            }
            self.sources.insert(
                self.sources.len() - self.aggregate_sources,
                Provenance::new("correlated_years").seed(seed, SIM_INDEX_SCHEME),
            );
        }
        self
    }

    pub(crate) fn merge_inputs(&self) -> Vec<Provenance> {
        if !self.sources.is_empty() {
            return self.sources.clone();
        }
        let mut p = self.provenance("event_set");
        // A source records the writer of the losses, when known. Never
        // attribute imported years to the build doing the merge.
        p.stream_scheme = self.stream_scheme.clone();
        p.versions = self.versions.clone().unwrap_or_default();
        p.build = None;
        vec![p]
    }

    /// The random number seed used for further operations such as assigning
    /// times. On a merged set this remains the first set's value. See
    /// [`sources`](Self::sources) for the inputs that produced the losses.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Each year's total loss, as a one-component [`PredictiveDistribution`]
    /// (no dimensions), with the seed, stream scheme and samplers in its
    /// provenance.
    pub fn totals(&self) -> Result<PredictiveDistribution> {
        let totals = (0..self.n_sims())
            .map(|i| {
                self.events(i).iter().sum::<f64>()
                    + self.aggregate_part(i).map_or(0.0, |a| a.iter().sum())
            })
            .collect();
        PredictiveDistribution::from_draws(
            vec![],
            vec![vec![]],
            totals,
            self.provenance("frequency_severity_monte_carlo"),
        )
    }

    /// Each year's largest loss (0 in a year with none), as a one-component
    /// [`PredictiveDistribution`]: its survival function is the simulated
    /// occurrence exceedance (OEP) curve, and its quantiles the occurrence
    /// PMLs ([`crate::pml`]). With occurrence ids it is each year's largest
    /// occurrence total ([`occurrence_losses`](Self::occurrence_losses)).
    pub fn maxima(&self) -> Result<PredictiveDistribution> {
        let maxima = (0..self.n_sims())
            .map(|i| {
                self.occurrence_losses(i)
                    .iter()
                    .copied()
                    .fold(0.0, f64::max)
            })
            .collect();
        PredictiveDistribution::from_draws(
            vec![],
            vec![vec![]],
            maxima,
            self.provenance("frequency_severity_monte_carlo_maxima"),
        )
    }
}

#[cfg(test)]
mod tests;
