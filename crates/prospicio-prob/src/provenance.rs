//! Where a result came from: model, parameters, seed, versions and a hash
//! of the input.
//!
//! Two fields say how a simulated result's random numbers were made, and
//! they answer different questions (`docs/design/rng.md`):
//!
//! - [`Provenance::stream_scheme`] names the rule mapping simulations to
//!   streams. Two results with the same seed and scheme draw the same
//!   uniforms in every simulation, so [`Provenance::shares_streams`], which
//!   [`crate::PredictiveDistribution::join`] uses to refuse "independent"
//!   parts that share random numbers, compares only these.
//! - [`Provenance::samplers`] names the samplers turning those uniforms
//!   into draws. [`Provenance::replays_same_draws`] compares it as well: a
//!   result replays only under the same samplers.
//!
//! A sampler change gives the sampler a new id in [`SAMPLERS`] and leaves
//! the stream scheme alone, so the seed-reuse check holds across it.
//!
//! [`Provenance::build`] names the build of the library that made the
//! record when the release number does not: the git commit a Python or R
//! library was built from, registered by that library with [`set_build`]
//! when it loads (`docs/design/predictive-distribution.md`, "Provenance").

use std::sync::OnceLock;

use prospicio_core::{Error, Result};

/// Name of the rule mapping simulations to RNG streams used by
/// [`crate::PredictiveDistribution::simulate`]: simulation `i` draws only
/// from `StreamRng::new(seed, i)`. See `docs/design/rng.md`. It covers the
/// mapping only (generator, key expansion, uniforms, stream allocation);
/// the samplers that turn uniforms into draws are versioned in
/// [`SAMPLERS`].
pub const SIM_INDEX_SCHEME: &str = "chacha20/sim-index/v1";

/// Id of the Gamma distribution's sampler ([`crate::Gamma`]'s `sample`,
/// and so `Dist::Gamma` and the reserving bootstraps' Gamma process):
/// Marsaglia and Tsang (2000), with the `U^(1/shape)` boost below shape 1,
/// since 2026-10-08 (`docs/design/rng.md`, stability log); inverse
/// transform before.
///
/// The Student t copula's chi-square and the Clayton copula's frailty run
/// the same code, but they belong to the copulas' documented method
/// ([`crate::copula`]), Marsaglia–Tsang since release, and this entry does
/// not describe them: in a record without it they are still drawn by
/// Marsaglia–Tsang.
pub const GAMMA_SAMPLER: &str = "marsaglia-tsang/2026-10";

/// Id of the draw order of `Hawkes::event_set` (`prospicio-aggregate`),
/// listed under the model's name `hawkes_event_set`: the year's times from
/// sub-stream 0 of its stream and its losses from sub-stream 1
/// (`StreamRng::substream`), since 2026-12-10 (`docs/design/rng.md`,
/// stability log); before, the losses followed the times on the same
/// stream.
pub const HAWKES_EVENT_SET_SAMPLER: &str = "substreams/2026-12";

/// The samplers this build draws with, as `(family, sampler id)` pairs
/// sorted by family, recorded by [`Provenance::seed`] (and
/// [`current_samplers`]).
///
/// A family is listed once its sampler differs from the one it was first
/// released with. A family missing from a recorded table uses that first
/// sampler: inverse transform for every [`crate::Distribution`] and
/// [`crate::Counting`] family (except the inverse gamma, which draws as
/// one over a Gamma variate and so follows the `gamma` entry), the method documented in [`crate::copula`]
/// for a copula's frailty (its Gamma variates included), and for a model
/// the draw order it was released with. Today the Gamma distribution is
/// listed (inverse transform until 2026-10-08), and one model's draw
/// order, `Hawkes::event_set`'s (its losses on the times' stream until
/// 2026-12-10).
///
/// A change to a sampler's draws on a given stream gives it a new id,
/// `<method>/<year>-<month>` of the change (a second change in one month
/// adds the day), with an entry in the stability log of
/// `docs/design/rng.md`. Ids are compared as text and never reused. A
/// change to a model's documented draw order is listed the same way under
/// the model's name.
pub const SAMPLERS: &[(&str, &str)] = &[
    ("gamma", GAMMA_SAMPLER),
    ("hawkes_event_set", HAWKES_EVENT_SET_SAMPLER),
];

/// Audit record carried by every [`crate::PredictiveDistribution`], so a
/// result can be traced to its model and replayed from its seed.
///
/// Two records are equal (`==`) when every field but
/// [`build`](Self::build) is equal: a rebuild of the same release makes
/// the same result, so records of it from two builds compare equal.
///
/// ```
/// use prospicio_prob::Provenance;
/// use prospicio_prob::provenance::{GAMMA_SAMPLER, HAWKES_EVENT_SET_SAMPLER, SIM_INDEX_SCHEME};
///
/// let p = Provenance::new("odp_bootstrap").param("n_sims", 10_000);
/// assert_eq!(p.model, "odp_bootstrap");
/// assert_eq!(p.parameters, [("n_sims".to_string(), "10000".to_string())]);
/// assert_eq!(p.versions[0].0, "prospicio-prob");
/// assert_eq!(p.samplers, None);
///
/// let p = p.seed(42, SIM_INDEX_SCHEME);
/// assert_eq!(
///     p.samplers,
///     Some(vec![
///         ("gamma".to_string(), GAMMA_SAMPLER.to_string()),
///         ("hawkes_event_set".to_string(), HAWKES_EVENT_SET_SAMPLER.to_string()),
///     ])
/// );
/// ```
#[derive(Debug, Clone)]
pub struct Provenance {
    /// Model that produced the result, e.g. `"odp_bootstrap"`.
    pub model: String,
    /// Model parameters and internal stream records. Read the original
    /// parameter names with [`model_parameters`](Self::model_parameters)
    /// and the individual sources with [`source_records`](Self::source_records).
    pub parameters: Vec<(String, String)>,
    /// Seed of the simulation, if the result is simulated.
    pub seed: Option<u64>,
    /// Rule mapping simulations to streams, e.g. [`SIM_INDEX_SCHEME`]: which
    /// uniforms a simulation draws, not how they become draws (that is
    /// [`samplers`](Self::samplers)).
    pub stream_scheme: Option<String>,
    /// Samplers the draws were made with, as `(family, sampler id)` pairs
    /// sorted by family: the [`SAMPLERS`] of the build that drew them, so
    /// every sampler the draws may have used, not only those they did use.
    /// A family missing from it draws by its first sampler (inverse
    /// transform for a distribution, the documented method for a copula's
    /// frailty). `None` when not recorded: a result without draws, one
    /// computed from draws this build did not make or cannot vouch for
    /// (years of losses from elsewhere, a blend of models with different
    /// records), or one made by a build from before this field was split
    /// from the stream scheme on 2026-10-08, whose Gamma draws (if any) may
    /// come from either Gamma sampler.
    pub samplers: Option<Vec<(String, String)>>,
    /// Crate versions involved, starting with `prospicio-prob`: release
    /// numbers only (see [`build`](Self::build) for the build).
    pub versions: Vec<(String, String)>,
    /// Hash of the model's canonical input, from [`InputHasher`].
    pub input_hash: Option<String>,
    /// The build of the library that made the record, when known:
    /// `git:<40 hex digits>` of the commit it was built from (the commit the
    /// build started from; uncommitted changes are not marked). `None` for
    /// a release build, a build without git, or a record from before the
    /// field (2026-12). [`Provenance::new`] copies it from [`build()`],
    /// which the Python and R libraries set when they load.
    ///
    /// It is left out of `==`, [`shares_streams`](Self::shares_streams)
    /// and [`replays_same_draws`](Self::replays_same_draws): a rebuild does
    /// not change the draws, which the stream scheme and the samplers
    /// version. The Python dict and the R list of a record carry it as a
    /// key, so they differ between builds.
    pub build: Option<String>,
}

impl PartialEq for Provenance {
    /// Every field but [`build`](Provenance::build).
    fn eq(&self, other: &Self) -> bool {
        // Destructured, so that a new field does not compile until it is
        // compared here or left out on purpose.
        let Provenance {
            model,
            parameters,
            seed,
            stream_scheme,
            samplers,
            versions,
            input_hash,
            build: _,
        } = self;
        *model == other.model
            && parameters.len() == other.parameters.len()
            && parameters.iter().zip(&other.parameters).all(|(a, b)| {
                if a == b {
                    return true;
                }
                // A source's build is diagnostic too. Preserve it on disk,
                // but do not make it part of equality.
                a.0 == SOURCE_RECORD
                    && b.0 == SOURCE_RECORD
                    && matches!((Self::read_record(&a.1, true), Self::read_record(&b.1, true)),
                        (Ok(x),Ok(y)) if x == y)
            })
            && *seed == other.seed
            && *stream_scheme == other.stream_scheme
            && *samplers == other.samplers
            && *versions == other.versions
            && *input_hash == other.input_hash
    }
}

impl Eq for Provenance {}

/// The build identity of this process, set once by [`set_build`].
static BUILD: OnceLock<String> = OnceLock::new();

/// Sets the build identity that [`Provenance::new`] records from now on in
/// this process, e.g. `git:` and the 40 hex digits of a commit. The Python
/// and R libraries call it when they load, with the commit they were built
/// from; a Rust program that knows its build may call it too. Nothing in
/// the Rust crates calls it, so without it records have no build.
///
/// The first call sets it; a later call with the same id does nothing.
///
/// # Errors
///
/// [`Error::Data`] for an empty id, or when another id is already set.
pub fn set_build(id: &str) -> Result<()> {
    if id.is_empty() {
        return Err(Error::Data("the build identity is empty".into()));
    }
    let set = BUILD.get_or_init(|| id.to_string());
    if set == id {
        Ok(())
    } else {
        Err(Error::Data(format!(
            "the build identity is already {set:?}, not {id:?}"
        )))
    }
}

/// The build identity set by [`set_build`], if any.
pub fn build() -> Option<&'static str> {
    BUILD.get().map(String::as_str)
}

const SOURCE_RECORD: &str = "\0prospicio.source.v1";

// Keep existing struct literals valid in a patch. A leading NUL denotes
// an internal key only in memory. Escape it on ordinary keys, including
// those loaded from older files. The wire format has a separate array.
pub(crate) fn stored_parameter(mut key: String, value: String) -> (String, String) {
    if key.starts_with('\0') {
        key.insert(0, '\0');
    }
    (key, value)
}

impl Provenance {
    /// Provenance for `model`, recording this crate's version and the
    /// process's [`build()`].
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            parameters: Vec::new(),
            seed: None,
            stream_scheme: None,
            samplers: None,
            versions: vec![("prospicio-prob".into(), env!("CARGO_PKG_VERSION").into())],
            input_hash: None,
            build: build().map(String::from),
        }
    }

    /// Adds a model parameter.
    pub fn param(mut self, name: impl Into<String>, value: impl ToString) -> Self {
        let pair = stored_parameter(name.into(), value.to_string());
        // Keep the source records last even when adding parameters later.
        if self.parameters.last().is_some_and(|p| p.0 == SOURCE_RECORD) {
            let i = self.parameters.partition_point(|p| p.0 != SOURCE_RECORD);
            self.parameters.insert(i, pair);
        } else {
            self.parameters.push(pair);
        }
        self
    }

    /// Records the version of another crate involved, e.g. the model's.
    pub fn version(mut self, krate: impl Into<String>, version: impl Into<String>) -> Self {
        self.versions.push((krate.into(), version.into()));
        self
    }

    /// Records the seed, the stream scheme it was used with, and this
    /// build's [`SAMPLERS`] as the samplers: call it when this build makes
    /// the draws. A result computed from another result's draws takes that
    /// result's record with [`draws_from`](Self::draws_from) instead.
    pub fn seed(mut self, seed: u64, stream_scheme: impl Into<String>) -> Self {
        self.seed = Some(seed);
        self.stream_scheme = Some(stream_scheme.into());
        self.samplers = Some(current_samplers());
        self
    }

    /// Copies the seed, stream scheme and samplers of `source`, for a result
    /// computed from `source`'s draws without drawing again (a reinsurance
    /// tower applied to a reserve bootstrap).
    pub fn draws_from(mut self, source: &Provenance) -> Self {
        self.seed = source.seed;
        self.stream_scheme = source.stream_scheme.clone();
        self.samplers = source.samplers.clone();
        self.sources(source.source_records())
    }

    /// Derives a random number seed for one component of a run.
    ///
    /// Use stable, case-sensitive path components such as
    /// `&["attritional", "property"]`. Each UTF-8 label has a length prefix.
    /// Reordering components or adding another component leaves the existing
    /// streams unchanged. See `docs/design/rng.md` for the byte convention.
    pub fn derive_seed(run: u64, path: &[&str]) -> u64 {
        let mut h = InputHasher::new();
        h.str("prospicio.component.v1").u64(run);
        for part in path {
            h.str(part);
        }
        let hash = h.inner.finalize();
        u64::from_le_bytes(hash.as_bytes()[..8].try_into().expect("eight digest bytes"))
    }

    /// Original model parameters in order, without internal stream records.
    pub fn model_parameters(&self) -> Vec<(String, String)> {
        self.parameters
            .iter()
            .filter(|(k, _)| k != SOURCE_RECORD)
            .map(|(k, v)| {
                let name = if k.starts_with("\0\0") { &k[1..] } else { k };
                (name.to_owned(), v.clone())
            })
            .collect()
    }

    /// Records input streams in order, including repetitions. A pure
    /// combination contributes its original inputs. A simulation that
    /// drew again, such as a blend, also contributes its own stream.
    pub fn sources(mut self, sources: Vec<Self>) -> Self {
        self.parameters.retain(|(k, _)| k != SOURCE_RECORD);
        for source in sources.into_iter().flat_map(Self::into_source_records) {
            self.parameters
                .push((SOURCE_RECORD.into(), source.to_json()));
        }
        self
    }

    /// Ranking keeps the model parameters and input hash, but both the
    /// original draws and the shuffle determine the new simulation order.
    pub(crate) fn with_rank_stream(&self, stream: Option<Self>) -> Self {
        let Some(stream) = stream else {
            return self.clone();
        };
        let mut ranked = self.clone().sources(vec![self.clone(), stream]);
        ranked.seed = None;
        ranked.stream_scheme = None;
        ranked.samplers = None;
        ranked
    }

    /// All records to carry when this result becomes another model's input.
    /// Keep a single unrecorded input as such, so it cannot claim a replay.
    pub fn into_source_records(mut self) -> Vec<Self> {
        let mut records = self.source_records();
        if self.seed.is_some() || records.is_empty() {
            self.parameters.retain(|(k, _)| k != SOURCE_RECORD);
            records.insert(0, self);
        }
        records
    }

    /// Input records, without the current model's own stream.
    pub fn source_records(&self) -> Vec<Self> {
        self.parameters
            .iter()
            .filter(|(name, _)| name == SOURCE_RECORD)
            .filter_map(|(_, text)| Self::read_record(text, true).ok())
            .collect()
    }

    /// Every recorded key and stream scheme, including any extra draws
    /// made by a model that consumed the sources.
    pub(crate) fn stream_keys(&self) -> impl Iterator<Item = (u64, String)> {
        self.seed.zip(self.stream_scheme.clone()).into_iter().chain(
            self.source_records()
                .into_iter()
                .filter_map(|p| p.seed.zip(p.stream_scheme)),
        )
    }

    /// Records the hash of the model's canonical input, normally
    /// [`InputHasher::finish`].
    pub fn input_hash(mut self, hash: impl Into<String>) -> Self {
        self.input_hash = Some(hash.into());
        self
    }

    /// Whether the simulations share any input or output stream.
    /// A match needs both the random number seed and the stream scheme.
    /// The samplers are not compared, since two results drawing the same
    /// uniforms are dependent whatever turns them into draws; this is the
    /// check [`crate::PredictiveDistribution::join`] makes for independent
    /// parts.
    ///
    /// ```
    /// use prospicio_prob::Provenance;
    /// use prospicio_prob::provenance::SIM_INDEX_SCHEME;
    ///
    /// let a = Provenance::new("odp_bootstrap").seed(1, SIM_INDEX_SCHEME);
    /// let mut b = Provenance::new("collective").seed(1, SIM_INDEX_SCHEME);
    /// b.samplers = None; // as read from a file saved before samplers were recorded
    /// assert!(a.shares_streams(&b));
    /// assert!(!a.shares_streams(&Provenance::new("collective").seed(2, SIM_INDEX_SCHEME)));
    /// assert!(!Provenance::new("fit").shares_streams(&Provenance::new("fit")));
    /// ```
    pub fn shares_streams(&self, other: &Provenance) -> bool {
        let mut streams = self.stream_keys();
        let Some(first) = streams.next() else {
            return false;
        };
        if let Some(second) = streams.next() {
            let mut keys = std::collections::HashSet::from([first, second]);
            keys.extend(streams);
            other.stream_keys().any(|key| keys.contains(&key))
        } else {
            other.stream_keys().any(|key| first == key)
        }
    }

    /// Whether `self` and `other` make the same draws simulation by
    /// simulation: they [share streams](Self::shares_streams) and record
    /// the same samplers. A record without samplers matches nothing, since
    /// its Gamma draws may come from either sampler. With the same model,
    /// parameters and input hash, the results are then the same.
    ///
    /// To ask whether this build replays a saved result, compare it with a
    /// record this build makes on the same seed:
    ///
    /// ```
    /// use prospicio_prob::Provenance;
    /// use prospicio_prob::provenance::SIM_INDEX_SCHEME;
    ///
    /// let saved = Provenance::new("odp_bootstrap").seed(7, SIM_INDEX_SCHEME);
    /// let now = Provenance::new("odp_bootstrap").seed(7, SIM_INDEX_SCHEME);
    /// assert!(saved.replays_same_draws(&now));
    ///
    /// // Drawn when `Gamma::sample` was by inverse transform: same
    /// // streams, other draws.
    /// let mut old = saved.clone();
    /// old.samplers = Some(vec![]);
    /// assert!(old.shares_streams(&now));
    /// assert!(!old.replays_same_draws(&now));
    /// ```
    pub fn replays_same_draws(&self, other: &Provenance) -> bool {
        let a = self.source_records();
        let b = other.source_records();
        let same = |x: &Self, y: &Self| {
            x.seed.is_some()
                && x.seed == y.seed
                && x.stream_scheme.is_some()
                && x.stream_scheme == y.stream_scheme
                && x.samplers.is_some()
                && x.samplers == y.samplers
        };
        if a.is_empty() && b.is_empty() {
            return same(self, other);
        }
        // Pure combinations have no stream of their own. A new simulation
        // on top of a combination must replay its extra draws as well.
        (self.seed.is_none() && other.seed.is_none() || same(self, other))
            && a.len() == b.len()
            && a.iter().zip(&b).all(|(x, y)| same(x, y))
    }
}

/// [`SAMPLERS`] as owned pairs: the samplers of draws this build makes,
/// for a record of draws made earlier in this build (years of losses
/// simulated and kept to apply terms to later).
pub fn current_samplers() -> Vec<(String, String)> {
    SAMPLERS
        .iter()
        .map(|&(family, id)| (family.into(), id.into()))
        .collect()
}

/// BLAKE3 key-derivation context for [`InputHasher`]. It separates input
/// hashes from any other use of BLAKE3, and changes (`v2`, …) whenever the
/// encoding below changes, so hashes from different encodings never match.
pub const INPUT_HASH_CONTEXT: &str = "risk-rs 2026-09-30 input-hash v1";

/// Hashes a model's input for [`Provenance::input_hash`], so an audit can
/// confirm that two results came from the same data.
///
/// Each field is written as a one-byte type tag, a little-endian `u64`
/// length, then the payload, so neither field boundaries nor types can be
/// confused: `str("ab").str("c")` differs from `str("a").str("bc")`, and
/// `u64(1)` from `i64(1)`. Floats are hashed by their bits, with `-0.0`
/// written as `0.0` and every NaN as one canonical NaN, so numerically
/// equal inputs hash equal.
///
/// ```
/// use prospicio_prob::provenance::InputHasher;
///
/// let a = InputHasher::new().str("origin").f64s(&[100.0, 150.0]).finish();
/// let b = InputHasher::new().str("origin").f64s(&[100.0, 150.0]).finish();
/// assert_eq!(a, b);
/// assert!(a.starts_with("blake3:"));
/// assert_ne!(a, InputHasher::new().str("origin").f64s(&[100.0, 151.0]).finish());
/// ```
#[derive(Debug, Clone)]
pub struct InputHasher {
    inner: blake3::Hasher,
}

impl Default for InputHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl InputHasher {
    const BYTES: u8 = 1;
    const STR: u8 = 2;
    const U64: u8 = 3;
    const I64: u8 = 4;
    const F64S: u8 = 5;

    /// An empty hasher keyed by [`INPUT_HASH_CONTEXT`].
    pub fn new() -> Self {
        Self {
            inner: blake3::Hasher::new_derive_key(INPUT_HASH_CONTEXT),
        }
    }

    fn header(&mut self, tag: u8, len: usize) {
        self.inner.update(&[tag]);
        self.inner.update(&(len as u64).to_le_bytes());
    }

    /// Adds raw bytes, e.g. an Arrow IPC buffer.
    pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.header(Self::BYTES, bytes.len());
        self.inner.update(bytes);
        self
    }

    /// Adds UTF-8 text, e.g. a column or dimension name.
    pub fn str(&mut self, text: &str) -> &mut Self {
        self.header(Self::STR, text.len());
        self.inner.update(text.as_bytes());
        self
    }

    /// Adds an unsigned integer.
    pub fn u64(&mut self, value: u64) -> &mut Self {
        self.header(Self::U64, 8);
        self.inner.update(&value.to_le_bytes());
        self
    }

    /// Adds a signed integer.
    pub fn i64(&mut self, value: i64) -> &mut Self {
        self.header(Self::I64, 8);
        self.inner.update(&value.to_le_bytes());
        self
    }

    /// Adds a sequence of floats; the length is the number of values.
    pub fn f64s(&mut self, values: &[f64]) -> &mut Self {
        self.header(Self::F64S, values.len());
        for &x in values {
            self.inner.update(&canonical_bits(x).to_le_bytes());
        }
        self
    }

    /// The hash of everything added so far, as `"blake3:"` followed by 64
    /// hex digits. The hasher can keep taking fields afterwards.
    pub fn finish(&self) -> String {
        format!("blake3:{}", self.inner.finalize().to_hex())
    }
}

/// Bits of `x` with `-0.0` mapped to `0.0` and every NaN to one NaN.
fn canonical_bits(x: f64) -> u64 {
    if x == 0.0 {
        0
    } else if x.is_nan() {
        f64::NAN.to_bits()
    } else {
        x.to_bits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_table_is_sorted_with_one_id_per_family() {
        assert!(SAMPLERS.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(
            SAMPLERS
                .iter()
                .all(|(f, id)| !f.is_empty() && !id.is_empty())
        );
        assert_eq!(
            SAMPLERS,
            [
                ("gamma", GAMMA_SAMPLER),
                ("hawkes_event_set", HAWKES_EVENT_SET_SAMPLER)
            ]
        );
    }

    #[test]
    fn seed_records_the_samplers_and_draws_from_copies_them() {
        let p = Provenance::new("m").seed(3, SIM_INDEX_SCHEME);
        assert_eq!(p.samplers, Some(current_samplers()));

        let mut old = Provenance::new("odp_bootstrap").seed(3, SIM_INDEX_SCHEME);
        old.samplers = None;
        let derived = Provenance::new("tower").draws_from(&old);
        assert_eq!(derived.seed, Some(3));
        assert_eq!(derived.stream_scheme.as_deref(), Some(SIM_INDEX_SCHEME));
        assert_eq!(derived.samplers, None);
        assert_eq!(Provenance::new("t").draws_from(&p).samplers, p.samplers);
        assert_eq!(
            Provenance::new("t").draws_from(&Provenance::new("fit")),
            Provenance::new("t")
        );
    }

    #[test]
    fn replay_needs_streams_and_samplers_but_stream_sharing_needs_streams_only() {
        let now = Provenance::new("m").seed(9, SIM_INDEX_SCHEME);
        let mut older_gamma = now.clone();
        older_gamma.samplers = Some(vec![("gamma".into(), "marsaglia-tsang/2026-09".into())]);
        let mut unrecorded = now.clone();
        unrecorded.samplers = None;
        let other_seed = Provenance::new("m").seed(10, SIM_INDEX_SCHEME);
        let other_scheme = Provenance::new("m").seed(9, "chacha20/sim-index/v2");

        assert!(now.replays_same_draws(&now.clone()));
        for p in [&older_gamma, &unrecorded] {
            assert!(now.shares_streams(p) && p.shares_streams(&now));
            assert!(!now.replays_same_draws(p) && !p.replays_same_draws(&now));
        }
        assert!(!unrecorded.replays_same_draws(&unrecorded.clone()));
        for p in [&other_seed, &other_scheme] {
            assert!(!now.shares_streams(p));
            assert!(!now.replays_same_draws(p));
        }
        let unseeded = Provenance::new("fit");
        assert!(!unseeded.shares_streams(&unseeded.clone()));
        assert!(!unseeded.replays_same_draws(&unseeded.clone()));
    }

    /// Two records that differ only in the build are equal and share
    /// streams and draws (#1323); nothing in this test binary sets the
    /// build, so `Provenance::new` records none.
    #[test]
    fn equality_and_the_stream_checks_ignore_the_build() {
        let none = Provenance::new("m").seed(4, SIM_INDEX_SCHEME);
        assert_eq!(none.build, None);
        let mut a = none.clone();
        a.build = Some(format!("git:{}", "0".repeat(40)));
        let mut b = none.clone();
        b.build = Some(format!("git:{}", "f".repeat(40)));
        for (x, y) in [(&none, &a), (&a, &b), (&b, &none)] {
            assert_eq!(x, y);
            assert!(x.shares_streams(y) && x.replays_same_draws(y));
        }
        // Every other field takes part in `==`.
        let changes: [fn(&mut Provenance); 7] = [
            |p| p.model = "n".into(),
            |p| p.parameters.push(("k".into(), "v".into())),
            |p| p.seed = Some(5),
            |p| p.stream_scheme = Some("other/v1".into()),
            |p| p.samplers = None,
            |p| p.versions.push(("prospicio-x".into(), "0.0.0".into())),
            |p| p.input_hash = Some("blake3:0".into()),
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut other = a.clone();
            change(&mut other);
            assert_ne!(a, other, "field {i}");
        }
    }

    #[test]
    fn matches_an_independent_blake3() {
        // Reproduced with the Python `blake3` package from bytes built by
        // hand from the documented encoding:
        // validation/scripts/input_hash_golden.py.
        let h = InputHasher::new()
            .str("origin")
            .i64(1981)
            .u64(10)
            .f64s(&[5012.0, -0.0])
            .bytes(b"arrow")
            .finish();
        assert_eq!(h, GOLDEN);
        assert_eq!(InputHasher::new().finish(), GOLDEN_EMPTY);
    }

    const GOLDEN: &str = "blake3:ed7cae0b254756dbb56c21f9e069020938edd8bd1ddab977a75662dac9e53380";
    const GOLDEN_EMPTY: &str =
        "blake3:78ea3e208e78c7ab65dbea55824fdc5df3d386ef598ad5419bbf61d456013244";

    fn hash(f: impl FnOnce(&mut InputHasher)) -> String {
        let mut h = InputHasher::new();
        f(&mut h);
        h.finish()
    }

    #[test]
    fn field_boundaries_and_types_are_distinct() {
        assert_ne!(
            hash(|h| {
                h.str("ab").str("c");
            }),
            hash(|h| {
                h.str("a").str("bc");
            })
        );
        assert_ne!(
            hash(|h| {
                h.u64(1);
            }),
            hash(|h| {
                h.i64(1);
            })
        );
        assert_ne!(
            hash(|h| {
                h.str("a");
            }),
            hash(|h| {
                h.bytes(b"a");
            })
        );
        assert_ne!(
            hash(|h| {
                h.f64s(&[1.0, 2.0]);
            }),
            hash(|h| {
                h.f64s(&[1.0]).f64s(&[2.0]);
            })
        );
    }

    #[test]
    fn equal_numbers_hash_equal() {
        assert_eq!(
            hash(|h| {
                h.f64s(&[-0.0]);
            }),
            hash(|h| {
                h.f64s(&[0.0]);
            })
        );
        let other_nan = f64::from_bits(f64::NAN.to_bits() | 1);
        assert_eq!(
            hash(|h| {
                h.f64s(&[other_nan]);
            }),
            hash(|h| {
                h.f64s(&[f64::NAN]);
            })
        );
        assert_ne!(
            hash(|h| {
                h.f64s(&[1.0]);
            }),
            hash(|h| {
                h.f64s(&[1.0 + f64::EPSILON]);
            })
        );
    }

    #[test]
    fn is_not_plain_blake3() {
        assert_ne!(
            InputHasher::new().finish(),
            format!("blake3:{}", blake3::hash(b"").to_hex())
        );
    }
}
