//! Structural reinsurer default: a reinsurer fails when its share of an
//! industry loss exceeds its capital
//! (`docs/design/reinsurer-default-structural.md`).
//!
//! [`Panel`](crate::Panel) draws each reinsurer's default from a probability
//! and a one-factor wrong-way model. A [`StructuralPanel`] instead takes the
//! industry loss of each simulated year as an input: reinsurer `r`, with a
//! market share `m_r` and capital `K_r`, owes `I = m_r L` on an industry
//! loss `L` and defaults when `I > K_r`. Default is then a function of the
//! year, with no random draw, and the years in which the cedant's tower
//! loses most are, through a shared catastrophe, the years in which its
//! reinsurers fail. The exposure, collateral, credit loss by layer and the
//! result's components are those of [`Panel::apply`](crate::Panel::apply),
//! so the two models' results read alike.

use prospicio_core::{Error, Result};
use prospicio_prob::{ComponentKey, KeyValue, PredictiveDistribution};

use crate::reinsurance::fill_rows;

/// How far a named layer's lines may sum from 1, as for a [`crate::Panel`].
const LINES_TOLERANCE: f64 = 1e-9;
const CREDIT_LOSS: &str = "credit_loss";
const RECOVERED: &str = "recovered";
const NET_AFTER_DEFAULT: &str = "net_after_default";

fn invalid(name: &'static str, value: f64, reason: &'static str) -> Error {
    Error::InvalidParameter {
        name,
        value,
        reason,
    }
}

/// One reinsurer of a [`StructuralPanel`]: its share of the industry's
/// loss, the capital that absorbs it, what the cedant recovers when it
/// fails, and the collateral the cedant holds.
///
/// ```
/// use prospicio_aggregate::StructuralReinsurer;
///
/// // 2% of the industry's loss, 500 of capital: it fails on an industry
/// // loss above 25,000, and the cedant then recovers 40% of what it is
/// // owed above the 100 of collateral.
/// let re = StructuralReinsurer::new("Re A", 0.02, 500.0, 0.4)
///     .unwrap()
///     .collateral(100.0)
///     .unwrap();
/// assert_eq!(re.capital, 500.0);
/// assert!(StructuralReinsurer::new("Re B", 1.5, 500.0, 0.4).is_err());
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StructuralReinsurer {
    /// Its name, unique on the panel.
    pub name: String,
    /// Its share of the industry's loss, in `[0, 1]`.
    pub market_share: f64,
    /// The capital that absorbs its industry loss: finite and non-negative.
    pub capital: f64,
    /// In `[0, 1]`. With a fixed recovery, the share of the uncollateralised
    /// exposure the cedant recovers on default, as for a
    /// [`crate::Reinsurer`]. With a pro-rata estate, one minus the
    /// bankruptcy haircut: the share of the estate's solvency ratio
    /// `capital / I` that reaches its creditors.
    pub recovery: f64,
    /// The collateral the cedant holds against it, across all its layers:
    /// finite and non-negative. 0 by default.
    pub collateral: f64,
    /// Whether the recovery on default is the estate's pro-rata share,
    /// `recovery * capital / I` (`true`), or `recovery` itself (`false`,
    /// the default).
    pub pro_rata_estate: bool,
}

impl StructuralReinsurer {
    /// A reinsurer with `market_share` of the industry's loss, `capital`
    /// and a fixed `recovery`, no collateral. Fails on an empty name, a
    /// share or recovery outside `[0, 1]`, or capital that is negative or
    /// not finite.
    pub fn new(name: &str, market_share: f64, capital: f64, recovery: f64) -> Result<Self> {
        let r = Self {
            name: name.to_string(),
            market_share,
            capital,
            recovery,
            collateral: 0.0,
            pro_rata_estate: false,
        };
        r.check()?;
        Ok(r)
    }

    /// The reinsurer with `amount` of collateral, used up across its layers
    /// (and, over a term, across its years in default).
    pub fn collateral(mut self, amount: f64) -> Result<Self> {
        self.collateral = amount;
        self.check()?;
        Ok(self)
    }

    /// The reinsurer whose recovery on default is its estate's pro-rata
    /// share, `recovery * capital / I`, when `on` is true; the fixed
    /// `recovery` otherwise.
    pub fn pro_rata_estate(mut self, on: bool) -> Self {
        self.pro_rata_estate = on;
        self
    }

    fn check(&self) -> Result<()> {
        if self.name.is_empty() {
            return Err(Error::Data("a reinsurer needs a name".into()));
        }
        let unit = |x: f64| x.is_finite() && (0.0..=1.0).contains(&x);
        let non_negative = |x: f64| x.is_finite() && x >= 0.0;
        if !unit(self.market_share) {
            return Err(invalid(
                "market_share",
                self.market_share,
                "must be in [0, 1]",
            ));
        }
        if !non_negative(self.capital) {
            return Err(invalid(
                "capital",
                self.capital,
                "must be finite and non-negative",
            ));
        }
        if !unit(self.recovery) {
            return Err(invalid("recovery", self.recovery, "must be in [0, 1]"));
        }
        if !non_negative(self.collateral) {
            return Err(invalid(
                "collateral",
                self.collateral,
                "must be finite and non-negative",
            ));
        }
        Ok(())
    }

    /// The share of its uncollateralised exposure the cedant recovers when it
    /// fails on an industry loss `industry`, or `None` when it does not fail.
    ///
    /// It fails when `m L > K` strictly, so no share or no loss never fails;
    /// the test is exact, with no rounding or underflow in `m L` (see
    /// [`solvency_ratio`]).
    fn recovery_on(&self, industry: f64) -> Option<f64> {
        let ratio = solvency_ratio(self.market_share, industry, self.capital)?;
        Some(if self.pro_rata_estate {
            (self.recovery * ratio).clamp(0.0, 1.0)
        } else {
            self.recovery
        })
    }
}

/// `x = f 2^e` with `f` in `[0.5, 1)`, for a finite positive `x`.
fn frexp(x: f64) -> (f64, i32) {
    debug_assert!(x.is_finite() && x > 0.0);
    // A subnormal is lifted into the normal range first: by a power of 2,
    // so exactly.
    let (x, lift) = if x < f64::MIN_POSITIVE {
        (x * pow2(64), -64)
    } else {
        (x, 0)
    };
    const EXPONENT: u64 = 0x7ff << 52;
    let bits = x.to_bits();
    let e = ((bits & EXPONENT) >> 52) as i32 - 1022;
    (f64::from_bits((bits & !EXPONENT) | (1022 << 52)), e + lift)
}

/// `2^n` for `n` in `[-1022, 1023]`, built from its bits, so exactly.
fn pow2(n: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&n));
    f64::from_bits(((n + 1023) as u64) << 52)
}

/// `x 2^n`, exactly unless the result is subnormal or out of range.
fn ldexp(mut x: f64, mut n: i32) -> f64 {
    while n > 1000 {
        x *= pow2(1000);
        n -= 1000;
    }
    while n < -1000 {
        x *= pow2(-1000);
        n += 1000;
    }
    x * pow2(n)
}

/// `K / (m L)` when `m L > K` exactly, `None` when `m L <= K`, for `m` in
/// `[0, 1]` and finite non-negative `L` and `K`.
///
/// `m L` in floating point can round onto `K` from either side, or
/// underflow to 0 on a subnormal loss, and reverse the decision; so the
/// three are split into significands in `[0.5, 1)` and exponents, the
/// significands' product is held exactly as `hi + lo` (an FMA gives `lo`),
/// and the comparison is made on those. Since `hi` is `m L`'s significand
/// rounded to nearest and `K`'s significand is a float, `hi > K` or
/// `hi < K` already decides it, and on `hi == K` the sign of `lo` does.
fn solvency_ratio(m: f64, l: f64, k: f64) -> Option<f64> {
    if !(m > 0.0 && l > 0.0) {
        return None;
    }
    if k == 0.0 {
        return Some(0.0);
    }
    if l <= k {
        // m <= 1, so m L <= L <= K.
        return None;
    }
    let ((fm, em), (fl, el), (fk, ek)) = (frexp(m), frexp(l), frexp(k));
    // m L = (hi + lo) 2^(em + el) exactly, with hi in [0.25, 1).
    let hi = fm * fl;
    let lo = fm.mul_add(fl, -hi);
    // m L / K = (hi + lo) 2^d / fk, with fk in [0.5, 1).
    let d = em + el - ek;
    let fails = match d {
        // (hi + lo) 2^d >= 1 > fk.
        2.. => true,
        // (hi + lo) 2^d < 1/4 < fk.
        ..=-2 => false,
        _ => {
            // A power of 2 from 1/2 to 2: exact.
            let s = pow2(d);
            let (hi, lo) = (hi * s, lo * s);
            hi > fk || (hi == fk && lo > 0.0)
        }
    };
    fails.then(|| ldexp(fk / hi, -d).clamp(0.0, 1.0))
}

/// One reinsurer's line on a layer.
#[derive(Debug, Clone, PartialEq)]
struct Line {
    reinsurer: usize,
    layer: String,
    line: f64,
}

/// A panel of reinsurers that fail when their share of an industry loss
/// exceeds their capital, applied to a tower's result with the industry's
/// loss in each simulated year.
///
/// The lines, collateral, exposure and credit loss by layer are those of a
/// [`crate::Panel`] (its decisions (b), (d) and (f)); only who defaults, and
/// with what recovery, differs. Default needs no random numbers, so the
/// methods take no seed.
///
/// ```
/// use prospicio_aggregate::{Layer, StructuralPanel, StructuralReinsurer, Tower};
/// use prospicio_prob::{Empirical, KeyValue};
///
/// let tower = Tower::new(vec![Layer::xol("10 xs 10", 10.0, 10.0).unwrap()]).unwrap();
/// let years = tower.apply_annual(&[5.0, 25.0, 25.0]).unwrap();
/// let panel = StructuralPanel::new(vec![
///     StructuralReinsurer::new("Re A", 0.1, 50.0, 0.25).unwrap(),
/// ])
/// .unwrap()
/// .line("Re A", "10 xs 10", 1.0)
/// .unwrap();
/// // Re A fails in the third year only, where it owes 0.1 * 800 > 50.
/// let after = panel.apply(&years, &[100.0, 100.0, 800.0]).unwrap();
/// let key = vec![KeyValue::from("credit_loss"), KeyValue::from("10 xs 10")];
/// assert_eq!(Empirical::draws(&after.marginal(&key).unwrap()), [0.0, 0.0, 7.5]);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct StructuralPanel {
    reinsurers: Vec<StructuralReinsurer>,
    lines: Vec<Line>,
}

impl StructuralPanel {
    /// A panel of `reinsurers`, with no lines yet. Fails on an empty list,
    /// an invalid reinsurer or two reinsurers with the same name.
    pub fn new(reinsurers: Vec<StructuralReinsurer>) -> Result<Self> {
        if reinsurers.is_empty() {
            return Err(Error::Data("a panel needs at least one reinsurer".into()));
        }
        for (i, r) in reinsurers.iter().enumerate() {
            r.check()?;
            if reinsurers[..i].iter().any(|o| o.name == r.name) {
                return Err(Error::Data(format!(
                    "two reinsurers are named {:?}: names must be unique",
                    r.name
                )));
            }
        }
        Ok(Self {
            reinsurers,
            lines: Vec::new(),
        })
    }

    /// The panel with `reinsurer` writing `line` of `layer`'s ceded loss.
    /// Fails on an unknown reinsurer, an empty layer name, a line outside
    /// `(0, 1]` or a second line of the same reinsurer on the same layer.
    /// Whether the layer exists, and whether its lines sum to 1, is checked
    /// when the panel is applied; lines summing to 1 within 1e-9 but not
    /// exactly are then scaled to sum to 1.
    pub fn line(mut self, reinsurer: &str, layer: &str, line: f64) -> Result<Self> {
        let Some(r) = self.reinsurers.iter().position(|x| x.name == reinsurer) else {
            return Err(Error::Data(format!(
                "no reinsurer {reinsurer:?} on the panel"
            )));
        };
        if layer.is_empty() {
            return Err(Error::Data("a line needs a layer name".into()));
        }
        if !(line.is_finite() && line > 0.0 && line <= 1.0) {
            return Err(invalid("line", line, "must be in (0, 1]"));
        }
        if self
            .lines
            .iter()
            .any(|l| l.reinsurer == r && l.layer == layer)
        {
            return Err(Error::Data(format!(
                "{reinsurer:?} already has a line on {layer:?}"
            )));
        }
        self.lines.push(Line {
            reinsurer: r,
            layer: layer.to_string(),
            line,
        });
        Ok(self)
    }

    /// The panel's reinsurers, in the order given.
    pub fn reinsurers(&self) -> &[StructuralReinsurer] {
        &self.reinsurers
    }

    /// A one-year tower result (`Tower::apply`, `apply_annual` or
    /// `apply_aggregate`) after its reinsurers' defaults, given the
    /// industry's loss in each simulated year (`industry_loss[i]` for year
    /// `i`, finite and non-negative).
    ///
    /// The input's components are kept bit for bit, followed by
    /// `("credit_loss", layer)` and `("recovered", layer)` for each layer
    /// and `("net_after_default", "retained")`, with `""` in any label
    /// dimension, as [`crate::Panel::apply`] gives. Reinsurer `r` defaults
    /// in a year when `m_r L > K_r`, and then loses the cedant
    /// `(1 - R) (E - C)^+`, split across its layers in proportion to its
    /// exposure on each.
    pub fn apply(
        &self,
        tower: &PredictiveDistribution,
        industry_loss: &[f64],
    ) -> Result<PredictiveDistribution> {
        Overlay::new(self, tower, industry_loss, None)?.after_default()
    }

    /// A term's paths (`Tower::apply_term`) after the reinsurers' defaults,
    /// given the industry's loss in each path-year, path-major
    /// (`industry_loss[j * n_years + t]` for year `t` of path `j`).
    ///
    /// A reinsurer that fails in a year stays in default for the rest of
    /// the path, with the recovery of the year it failed in, and its
    /// collateral is used up across its years in default, as over a
    /// [`crate::Panel::apply_term`]. Each year's new components carry the
    /// year, as the input's do. A term of one year gives
    /// [`apply`](Self::apply)'s values.
    pub fn apply_term(
        &self,
        tower: &PredictiveDistribution,
        n_years: usize,
        industry_loss: &[f64],
    ) -> Result<PredictiveDistribution> {
        Overlay::new(self, tower, industry_loss, Some(n_years))?.after_default()
    }

    /// Each reinsurer's credit loss, exposure above its collateral and
    /// default (1 or 0) in each simulated year, with dims
    /// `["kind", "reinsurer"]`; see [`apply`](Self::apply).
    pub fn by_reinsurer(
        &self,
        tower: &PredictiveDistribution,
        industry_loss: &[f64],
    ) -> Result<PredictiveDistribution> {
        Overlay::new(self, tower, industry_loss, None)?.by_reinsurer()
    }

    /// [`by_reinsurer`](Self::by_reinsurer) over a term's paths, with dims
    /// `["kind", "reinsurer", "year"]`; see [`apply_term`](Self::apply_term).
    pub fn by_reinsurer_term(
        &self,
        tower: &PredictiveDistribution,
        n_years: usize,
        industry_loss: &[f64],
    ) -> Result<PredictiveDistribution> {
        Overlay::new(self, tower, industry_loss, Some(n_years))?.by_reinsurer()
    }

    /// Reinsurer `r`'s terms, for the provenance.
    fn terms(&self, r: usize) -> String {
        let re = &self.reinsurers[r];
        let mut s = format!(
            "market share {}, capital {}, recovery {}, collateral {}, {}",
            re.market_share,
            re.capital,
            re.recovery,
            re.collateral,
            if re.pro_rata_estate {
                "pro-rata estate"
            } else {
                "fixed recovery"
            }
        );
        for line in self.lines.iter().filter(|l| l.reinsurer == r) {
            s.push_str(&format!(", line {} on {}", line.line, line.layer));
        }
        s
    }
}

/// One path's working values, reused from path to path.
#[derive(Debug, Default)]
struct PathDraws {
    /// Each year's ceded loss by layer, `x[t * n_layers + l]`.
    x: Vec<f64>,
    /// Each year's exposure by reinsurer, `[t * n_reinsurers + r]`.
    exposure: Vec<f64>,
    /// Each year's exposure above the collateral left.
    uncovered: Vec<f64>,
    /// Whether each reinsurer is in default in each year.
    default: Vec<bool>,
    /// Each year's credit loss by reinsurer.
    credit: Vec<f64>,
    /// The recovery each reinsurer in default has, fixed in the year it
    /// failed; `None` before it fails.
    rate: Vec<Option<f64>>,
    /// The collateral each reinsurer has left.
    left: Vec<f64>,
    /// A year's credit loss by layer.
    by_layer: Vec<f64>,
}

/// A structural panel matched to a tower's result and the industry losses.
struct Overlay<'a> {
    panel: &'a StructuralPanel,
    tower: &'a PredictiveDistribution,
    industry: &'a [f64],
    /// `Some(T)` for a term's paths of `T` years, `None` for a one-year
    /// result.
    term: Option<usize>,
    /// The input's layers, in the order of their first ceded component.
    layers: Vec<KeyValue>,
    /// Each year's ceded components by layer, `ceded[t][l]`.
    ceded: Vec<Vec<Vec<usize>>>,
    /// Each year's net components.
    net: Vec<Vec<usize>>,
    /// Each reinsurer's lines, as `(layer index, line)`.
    lines: Vec<Vec<(usize, f64)>>,
}

impl<'a> Overlay<'a> {
    fn new(
        panel: &'a StructuralPanel,
        tower: &'a PredictiveDistribution,
        industry: &'a [f64],
        term: Option<usize>,
    ) -> Result<Self> {
        let dims = tower.dims();
        if dims.len() < 2 || dims[0] != "kind" || dims[1] != "layer" {
            return Err(Error::Data(format!(
                "a panel applies to a tower's result, with dims [\"kind\", \"layer\", ...], \
                 not {dims:?}"
            )));
        }
        let year_dim = dims.iter().position(|d| d == "year");
        let has_int_years = year_dim.is_some_and(|t| {
            tower
                .components()
                .iter()
                .any(|k| matches!(k[t], KeyValue::Int(_)))
        });
        let n_years = match term {
            None if has_int_years => {
                return Err(Error::Data(
                    "this looks like a term's paths (apply_term): StructuralPanel::apply takes \
                     a one-year result; use StructuralPanel::apply_term for a term"
                        .into(),
                ));
            }
            None => 1,
            Some(0) => return Err(Error::Data("a term needs at least one year".into())),
            Some(_) if !has_int_years => {
                return Err(Error::Data(
                    "StructuralPanel::apply_term takes a term's paths (Tower::apply_term), with \
                     dims [\"kind\", \"layer\", \"year\"] and integer years; use \
                     StructuralPanel::apply for a one-year result"
                        .into(),
                ));
            }
            Some(_) if dims.len() != 3 || dims[2] != "year" => {
                return Err(Error::Data(format!(
                    "a term's paths have dims [\"kind\", \"layer\", \"year\"], not {dims:?}"
                )));
            }
            Some(n) => n,
        };
        if term.is_some() && n_years > tower.n_components() {
            return Err(Error::Data(format!(
                "a term of {n_years} years needs components in every year, but the result \
                 has only {} components",
                tower.n_components()
            )));
        }
        let Some(n) = tower.n_sims().checked_mul(n_years) else {
            return Err(Error::Data(format!(
                "{} paths of {n_years} years overflow the number of path-years",
                tower.n_sims()
            )));
        };
        if industry.len() != n {
            return Err(Error::Data(if term.is_some() {
                format!(
                    "the industry loss has {} values for {} paths of {n_years} years: give one \
                     per path-year, path-major",
                    industry.len(),
                    tower.n_sims()
                )
            } else {
                format!(
                    "the industry loss has {} values for {n} simulated years",
                    industry.len()
                )
            }));
        }
        if let Some((k, &x)) = industry
            .iter()
            .enumerate()
            .find(|(_, x)| !(x.is_finite() && **x >= 0.0))
        {
            return Err(Error::Data(format!(
                "industry loss {} is {x}: industry losses must be finite and non-negative",
                k + 1
            )));
        }
        let mut seen = vec![false; n_years];
        let mut year_of = Vec::with_capacity(tower.n_components());
        for key in tower.components() {
            if term.is_none() {
                year_of.push(0);
                continue;
            }
            match key[2] {
                KeyValue::Int(y) if y >= 1 && (y as u64) <= n_years as u64 => {
                    seen[y as usize - 1] = true;
                    year_of.push(y as usize - 1);
                }
                KeyValue::Int(y) => {
                    return Err(Error::Data(format!(
                        "the term has a component in year {y}, outside 1..={n_years}"
                    )));
                }
                ref y => {
                    return Err(Error::Data(format!(
                        "the term has a component whose year {y} is not an integer"
                    )));
                }
            }
        }
        if term.is_some()
            && let Some(t) = seen.iter().position(|s| !s)
        {
            return Err(Error::Data(format!(
                "the term has no components in year {} of the {n_years} asked for",
                t + 1
            )));
        }
        let mut layers: Vec<KeyValue> = Vec::new();
        let mut ceded_at: Vec<(usize, usize, usize)> = Vec::new();
        let mut net = vec![Vec::new(); n_years];
        for (j, key) in tower.components().iter().enumerate() {
            let t = year_of[j];
            match text(&key[0]) {
                Some("ceded") => {
                    let l = match layers.iter().position(|l| *l == key[1]) {
                        Some(l) => l,
                        None => {
                            layers.push(key[1].clone());
                            layers.len() - 1
                        }
                    };
                    ceded_at.push((t, l, j));
                }
                Some("net") => net[t].push(j),
                Some(kind @ (CREDIT_LOSS | RECOVERED | NET_AFTER_DEFAULT)) => {
                    return Err(Error::Data(format!(
                        "the result already has {kind:?} components: a panel applies once, \
                         to a tower's result"
                    )));
                }
                _ => {}
            }
        }
        if ceded_at.is_empty() || net.iter().any(Vec::is_empty) {
            return Err(Error::Data(
                "a panel needs the tower's ceded and net components".into(),
            ));
        }
        let mut ceded = vec![vec![Vec::new(); layers.len()]; n_years];
        for (t, l, j) in ceded_at {
            ceded[t][l].push(j);
        }
        let mut lines = vec![Vec::new(); panel.reinsurers.len()];
        let mut totals = vec![0.0; layers.len()];
        for line in &panel.lines {
            let Some(l) = layers.iter().position(|k| text(k) == Some(&line.layer)) else {
                return Err(Error::Data(format!(
                    "the panel has a line on {:?}, which is not a layer of the tower's result",
                    line.layer
                )));
            };
            lines[line.reinsurer].push((l, line.line));
            totals[l] += line.line;
        }
        for (l, &total) in totals.iter().enumerate() {
            if total != 0.0 && (total - 1.0).abs() > LINES_TOLERANCE {
                return Err(Error::Data(format!(
                    "the lines on {} sum to {total}: a named layer's lines must sum to 1",
                    layers[l]
                )));
            }
        }
        // Lines summing to 1 within the tolerance are scaled to sum to 1, so
        // the reinsurers' exposures, their credit losses, the layers' credit
        // losses and the net after default all share out no more than each
        // layer ceded; lines that sum to 1 exactly are kept as given.
        for (l, s) in lines.iter_mut().flatten() {
            if totals[*l] != 1.0 {
                *s /= totals[*l];
            }
        }
        Ok(Self {
            panel,
            tower,
            industry,
            term,
            layers,
            ceded,
            net,
            lines,
        })
    }

    fn n_years(&self) -> usize {
        self.term.unwrap_or(1)
    }

    /// A new component's key: `kind` and `name`, then `""` in every label
    /// dimension of a one-year result, or year `t` (from 0) of a term.
    fn key(&self, kind: &str, name: &KeyValue, t: usize) -> ComponentKey {
        let mut key = vec![KeyValue::from(kind), name.clone()];
        match self.term {
            Some(_) => key.push(KeyValue::Int(t as i64 + 1)),
            None => key.extend((2..self.tower.dims().len()).map(|_| KeyValue::from(""))),
        }
        key
    }

    /// Path `j`'s ceded losses by layer, the reinsurers' exposures and
    /// defaults, year by year, into `w`.
    fn path(&self, j: usize, w: &mut PathDraws) {
        let n_years = self.n_years();
        let n_layers = self.layers.len();
        let reinsurers = &self.panel.reinsurers;
        let row = self.tower.row(j).expect("a row of the input");
        w.x.clear();
        for ceded in &self.ceded[..n_years] {
            w.x.extend(
                ceded
                    .iter()
                    .map(|cols| cols.iter().map(|&c| row[c]).sum::<f64>()),
            );
        }
        w.exposure.clear();
        w.uncovered.clear();
        w.default.clear();
        w.credit.clear();
        w.rate.clear();
        w.rate.resize(reinsurers.len(), None);
        w.left.clear();
        w.left.extend(reinsurers.iter().map(|r| r.collateral));
        for t in 0..n_years {
            let x = &w.x[t * n_layers..(t + 1) * n_layers];
            let industry = self.industry[j * n_years + t];
            for (r, re) in reinsurers.iter().enumerate() {
                if w.rate[r].is_none() {
                    w.rate[r] = re.recovery_on(industry);
                }
                let e: f64 = self.lines[r].iter().map(|&(l, s)| s * x[l]).sum();
                let held = w.left[r];
                let uncovered = (e - held).max(0.0);
                w.exposure.push(e);
                w.uncovered.push(uncovered);
                w.default.push(w.rate[r].is_some());
                match w.rate[r] {
                    Some(rate) => {
                        w.left[r] = (held - e.max(0.0)).max(0.0);
                        w.credit.push((1.0 - rate) * uncovered);
                    }
                    None => w.credit.push(0.0),
                }
            }
        }
    }

    /// The tower's result with each year's credit loss and recovered
    /// amount by layer and its net after default.
    fn after_default(&self) -> Result<PredictiveDistribution> {
        let tower = self.tower;
        let n_layers = self.layers.len();
        let n_reinsurers = self.panel.reinsurers.len();
        let n_years = self.n_years();
        let mut components = tower.components().to_vec();
        for t in 0..n_years {
            for kind in [CREDIT_LOSS, RECOVERED] {
                components.extend(self.layers.iter().map(|l| self.key(kind, l, t)));
            }
            components.push(self.key(NET_AFTER_DEFAULT, &KeyValue::from("retained"), t));
        }
        let draws = fill_rows(
            tower.n_sims(),
            components.len(),
            |w: &mut PathDraws, row, j| {
                self.path(j, w);
                let input = tower.row(j).expect("a row of the input");
                row.extend_from_slice(input);
                for t in 0..n_years {
                    let x = &w.x[t * n_layers..(t + 1) * n_layers];
                    let exposure = &w.exposure[t * n_reinsurers..(t + 1) * n_reinsurers];
                    let credit = &w.credit[t * n_reinsurers..(t + 1) * n_reinsurers];
                    w.by_layer.clear();
                    w.by_layer.resize(n_layers, 0.0);
                    for (r, lines) in self.lines.iter().enumerate() {
                        let (e, c) = (exposure[r], credit[r]);
                        if c == 0.0 || e <= 0.0 {
                            continue;
                        }
                        for &(l, s) in lines {
                            w.by_layer[l] += c * (s * x[l] / e);
                        }
                    }
                    // Rounding in the split never loses more than the layer
                    // ceded.
                    for (c, &x) in w.by_layer.iter_mut().zip(x) {
                        if *c > x && x >= 0.0 {
                            *c = x;
                        }
                    }
                    row.extend_from_slice(&w.by_layer);
                    row.extend(x.iter().zip(&w.by_layer).map(|(x, c)| x - c));
                    // The net after default adds the layers' credit losses
                    // as given, so the two reconcile.
                    let net: f64 = self.net[t].iter().map(|&c| input[c]).sum();
                    row.push(net + w.by_layer.iter().sum::<f64>());
                }
            },
        );
        PredictiveDistribution::from_draws(
            tower.dims().to_vec(),
            components,
            draws,
            self.provenance(),
        )
    }

    /// Each reinsurer's credit loss, exposure above its collateral and
    /// default in each year.
    fn by_reinsurer(&self) -> Result<PredictiveDistribution> {
        let reinsurers = &self.panel.reinsurers;
        let n_reinsurers = reinsurers.len();
        let mut dims = vec!["kind".to_string(), "reinsurer".to_string()];
        if self.term.is_some() {
            dims.push("year".into());
        }
        let n_years = self.n_years();
        let mut components = Vec::with_capacity(3 * n_reinsurers * n_years);
        for t in 0..n_years {
            for kind in [CREDIT_LOSS, "exposure", "default"] {
                for re in reinsurers {
                    let mut key = vec![KeyValue::from(kind), KeyValue::from(re.name.as_str())];
                    if self.term.is_some() {
                        key.push(KeyValue::Int(t as i64 + 1));
                    }
                    components.push(key);
                }
            }
        }
        let draws = fill_rows(
            self.tower.n_sims(),
            components.len(),
            |w: &mut PathDraws, row, j| {
                self.path(j, w);
                for t in 0..n_years {
                    let span = t * n_reinsurers..(t + 1) * n_reinsurers;
                    row.extend_from_slice(&w.credit[span.clone()]);
                    row.extend_from_slice(&w.uncovered[span.clone()]);
                    row.extend(w.default[span].iter().map(|&d| if d { 1.0 } else { 0.0 }));
                }
            },
        );
        PredictiveDistribution::from_draws(dims, components, draws, self.provenance())
    }

    /// The tower's provenance (its seed and streams, since no draw is
    /// added), with the panel's terms.
    fn provenance(&self) -> prospicio_prob::Provenance {
        let mut p = self
            .tower
            .provenance()
            .clone()
            .param("default_model", "structural")
            .param(
                "default_industry_loss",
                if self.term.is_some() {
                    "given by path-year, path-major"
                } else {
                    "given by year"
                },
            );
        if let Some(n) = self.term {
            p = p.param("default_term_years", n.to_string());
        }
        p = p.param(
            "default_industry_loss_digest",
            format!("fnv1a64:{:016x}", fnv1a64(self.industry)),
        );
        for (r, re) in self.panel.reinsurers.iter().enumerate() {
            p = p.param(format!("reinsurer:{}", re.name), self.panel.terms(r));
        }
        p
    }
}

/// The 64-bit FNV-1a hash of `xs`' bits, little-endian, so that results from
/// the same tower on different industry losses have different provenances.
fn fnv1a64(xs: &[f64]) -> u64 {
    xs.iter()
        .flat_map(|x| x.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// The text of a key value, `None` for a number or a period.
fn text(k: &KeyValue) -> Option<&str> {
    match k {
        KeyValue::Text(s) => Some(s.as_str()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EventSet, Layer, Tower};
    use prospicio_prob::Empirical;

    fn column(pd: &PredictiveDistribution, key: &[&str]) -> Vec<f64> {
        let key: ComponentKey = key.iter().map(|&k| KeyValue::from(k)).collect();
        Empirical::draws(&pd.marginal(&key).unwrap()).to_vec()
    }

    fn term_column(pd: &PredictiveDistribution, kind: &str, name: &str, year: i64) -> Vec<f64> {
        let key = vec![
            KeyValue::from(kind),
            KeyValue::from(name),
            KeyValue::Int(year),
        ];
        Empirical::draws(&pd.marginal(&key).unwrap()).to_vec()
    }

    fn bits(pd: &PredictiveDistribution) -> Vec<u64> {
        pd.draw_matrix().iter().map(|x| x.to_bits()).collect()
    }

    fn tower() -> Tower {
        Tower::new(vec![
            Layer::xol("a", 10.0, 10.0).unwrap(),
            Layer::xol("b", 20.0, 20.0).unwrap(),
        ])
        .unwrap()
    }

    /// Annual losses from 0 to 60, many of them 0.
    fn losses(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    (i * 37 % 61) as f64
                }
            })
            .collect()
    }

    /// One reinsurer "X" taking all of both layers.
    fn solo(re: StructuralReinsurer) -> StructuralPanel {
        StructuralPanel::new(vec![re])
            .unwrap()
            .line("X", "a", 1.0)
            .unwrap()
            .line("X", "b", 1.0)
            .unwrap()
    }

    #[test]
    fn the_reinsurer_is_validated() {
        assert!(StructuralReinsurer::new("", 0.1, 1.0, 0.5).is_err());
        for m in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(StructuralReinsurer::new("X", m, 1.0, 0.5).is_err());
        }
        for k in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(StructuralReinsurer::new("X", 0.1, k, 0.5).is_err());
        }
        for r in [-0.1, 1.1, f64::NAN] {
            assert!(StructuralReinsurer::new("X", 0.1, 1.0, r).is_err());
        }
        let ok = StructuralReinsurer::new("X", 0.0, 0.0, 1.0).unwrap();
        assert!(ok.clone().collateral(-1.0).is_err());
        assert!(ok.clone().collateral(f64::INFINITY).is_err());
        assert!(!ok.pro_rata_estate);
        assert!(ok.pro_rata_estate(true).pro_rata_estate);
    }

    #[test]
    fn the_panel_and_its_lines_are_validated() {
        let x = StructuralReinsurer::new("X", 0.1, 1.0, 0.5).unwrap();
        assert!(StructuralPanel::new(vec![]).is_err());
        assert!(StructuralPanel::new(vec![x.clone(), x.clone()]).is_err());
        let p = StructuralPanel::new(vec![x]).unwrap();
        assert!(p.clone().line("Y", "a", 0.5).is_err());
        assert!(p.clone().line("X", "", 0.5).is_err());
        for bad in [0.0, -0.1, 1.1, f64::NAN] {
            assert!(p.clone().line("X", "a", bad).is_err());
        }
        assert!(
            p.clone()
                .line("X", "a", 0.5)
                .unwrap()
                .line("X", "a", 0.5)
                .is_err()
        );
        let years = tower().apply_annual(&losses(30)).unwrap();
        let industry = vec![1.0; 30];
        // An unknown layer, and a named layer whose lines do not sum to 1.
        assert!(
            p.clone()
                .line("X", "c", 1.0)
                .unwrap()
                .apply(&years, &industry)
                .is_err()
        );
        assert!(
            p.clone()
                .line("X", "a", 0.5)
                .unwrap()
                .apply(&years, &industry)
                .is_err()
        );
        // Within the tolerance is accepted.
        assert!(
            p.line("X", "a", 1.0 - 1e-10)
                .unwrap()
                .apply(&years, &industry)
                .is_ok()
        );
    }

    #[test]
    fn bad_industry_losses_are_refused() {
        let years = tower().apply_annual(&losses(30)).unwrap();
        let p = solo(StructuralReinsurer::new("X", 0.1, 1.0, 0.5).unwrap());
        assert!(p.apply(&years, &[1.0; 29]).is_err());
        assert!(p.apply(&years, &[1.0; 31]).is_err());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut industry = vec![1.0; 30];
            industry[7] = bad;
            let err = p.apply(&years, &industry).unwrap_err().to_string();
            assert!(err.contains("industry loss 8"), "{err}");
            assert!(p.by_reinsurer(&years, &industry).is_err());
        }
        // -0.0 is non-negative.
        let mut industry = vec![1.0; 30];
        industry[0] = -0.0;
        assert!(p.apply(&years, &industry).is_ok());
    }

    #[test]
    fn default_starts_strictly_above_the_capital() {
        // m = 0.5 and L = 2 K, so m L == K exactly: no default.
        let k = 3.0;
        let years = tower().apply_annual(&[30.0, 30.0]).unwrap();
        let p = solo(StructuralReinsurer::new("X", 0.5, k, 0.0).unwrap());
        let industry = [2.0 * k, 2.0 * k.next_up()];
        let after = p.apply(&years, &industry).unwrap();
        // Year 1: 10 on "a", 10 on "b", no default; year 2 loses it all.
        assert_eq!(column(&after, &["credit_loss", "a"]), [0.0, 10.0]);
        assert_eq!(column(&after, &["credit_loss", "b"]), [0.0, 10.0]);
        let by = p.by_reinsurer(&years, &industry).unwrap();
        assert_eq!(column(&by, &["default", "X"]), [0.0, 1.0]);
    }

    #[test]
    fn no_share_never_fails_and_no_capital_fails_on_any_loss() {
        let years = tower().apply_annual(&[30.0, 30.0, 30.0]).unwrap();
        let none = solo(StructuralReinsurer::new("X", 0.0, 0.0, 0.0).unwrap());
        let by = none.by_reinsurer(&years, &[0.0, 1e300, f64::MAX]).unwrap();
        assert_eq!(column(&by, &["default", "X"]), [0.0, 0.0, 0.0]);
        let thin = solo(StructuralReinsurer::new("X", 0.1, 0.0, 0.0).unwrap());
        let by = thin.by_reinsurer(&years, &[0.0, 1e-300, 5.0]).unwrap();
        assert_eq!(column(&by, &["default", "X"]), [0.0, 1.0, 1.0]);
    }

    #[test]
    fn the_estate_recovers_its_solvency_ratio() {
        let years = tower().apply_annual(&[40.0, 40.0, 40.0, 40.0]).unwrap();
        // Exposure 30 (10 on "a", 20 on "b") in every year.
        let pro = |r| {
            solo(
                StructuralReinsurer::new("X", 1.0, 10.0, r)
                    .unwrap()
                    .pro_rata_estate(true),
            )
        };
        // I = 2 K with no haircut recovers 50%; I = 4 K with 0.8 recovers
        // 20%; I = 1e6 K recovers almost nothing.
        let after = pro(1.0).apply(&years, &[5.0, 20.0, 40.0, 1e7]).unwrap();
        let lost = column(&after, &["credit_loss", "a"]);
        assert_eq!(lost[0], 0.0);
        assert_eq!(lost[1], 5.0);
        assert_eq!(lost[2], 7.5);
        assert!(lost[3] > 10.0 * (1.0 - 1e-5) && lost[3] < 10.0);
        let after = pro(0.8).apply(&years, &[40.0, 40.0, 40.0, 40.0]).unwrap();
        assert_eq!(column(&after, &["credit_loss", "b"]), [16.0; 4]);
        // A fixed recovery ignores how deep the failure is.
        let fixed = solo(StructuralReinsurer::new("X", 1.0, 10.0, 0.8).unwrap());
        let after = fixed.apply(&years, &[20.0, 1e7, 5.0, 40.0]).unwrap();
        let lost = column(&after, &["credit_loss", "a"]);
        assert!((lost[0] - 2.0).abs() < 1e-12 && lost[0] == lost[1] && lost[1] == lost[3]);
        assert_eq!(lost[2], 0.0);
    }

    #[test]
    fn collateral_is_netted_across_the_layers() {
        // Exposure 0.6 * 10 + 1.0 * 20 = 26 on a loss of 60; collateral 13
        // leaves 13 uncovered, lost in full and split 6 : 20.
        let p = StructuralPanel::new(vec![
            StructuralReinsurer::new("X", 1.0, 0.0, 0.0)
                .unwrap()
                .collateral(13.0)
                .unwrap(),
            StructuralReinsurer::new("Y", 0.0, 0.0, 0.5).unwrap(),
        ])
        .unwrap()
        .line("X", "a", 0.6)
        .unwrap()
        .line("Y", "a", 0.4)
        .unwrap()
        .line("X", "b", 1.0)
        .unwrap();
        let years = tower().apply_annual(&[60.0]).unwrap();
        let after = p.apply(&years, &[1.0]).unwrap();
        assert!((column(&after, &["credit_loss", "a"])[0] - 3.0).abs() < 1e-12);
        assert!((column(&after, &["credit_loss", "b"])[0] - 10.0).abs() < 1e-12);
        assert!((column(&after, &["recovered", "a"])[0] - 7.0).abs() < 1e-12);
        assert!((column(&after, &["recovered", "b"])[0] - 10.0).abs() < 1e-12);
        let net = column(&years, &["net", "retained"])[0];
        assert_eq!(
            column(&after, &["net_after_default", "retained"])[0],
            net + 13.0
        );
        let by = p.by_reinsurer(&years, &[1.0]).unwrap();
        assert_eq!(column(&by, &["exposure", "X"]), [13.0]);
        assert_eq!(column(&by, &["credit_loss", "Y"]), [0.0]);
        assert_eq!(column(&by, &["default", "Y"]), [0.0]);
    }

    #[test]
    fn lines_summing_just_above_one_never_recover_a_negative_amount() {
        let p = StructuralPanel::new(vec![
            StructuralReinsurer::new("X", 1.0, 0.0, 0.0).unwrap(),
            StructuralReinsurer::new("Y", 1.0, 0.0, 0.0).unwrap(),
        ])
        .unwrap()
        .line("X", "a", 0.5 + 4e-10)
        .unwrap()
        .line("Y", "a", 0.5 + 4e-10)
        .unwrap();
        let years = tower().apply_annual(&losses(200)).unwrap();
        let after = p.apply(&years, &[1.0; 200]).unwrap();
        let ceded = column(&years, &["ceded", "a"]);
        let lost = column(&after, &["credit_loss", "a"]);
        for ((r, c), x) in column(&after, &["recovered", "a"])
            .iter()
            .zip(&lost)
            .zip(&ceded)
        {
            assert!(*r >= 0.0 && c <= x);
        }
    }

    #[test]
    fn the_input_is_kept_and_a_panel_applies_once() {
        let years = tower().apply_annual(&losses(100)).unwrap();
        let p = solo(StructuralReinsurer::new("X", 0.5, 10.0, 0.3).unwrap());
        let industry: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let after = p.apply(&years, &industry).unwrap();
        let w = years.n_components();
        for j in 0..100 {
            let (a, b) = (after.row(j).unwrap(), years.row(j).unwrap());
            assert_eq!(
                a[..w].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
        assert_eq!(after.provenance().seed, years.provenance().seed);
        let err = p.apply(&after, &industry).unwrap_err().to_string();
        assert!(err.contains("applies once"), "{err}");
    }

    #[test]
    fn labelled_results_get_an_empty_label() {
        let l = losses(90);
        let n = l.len();
        let events = EventSet::from_years(l.iter().map(|&x| vec![x]).collect(), 3)
            .unwrap()
            .with_labels(vec![(
                "peril".into(),
                (0..n)
                    .map(|k| ["wind", "quake"][k % 2].to_string())
                    .collect(),
            )])
            .unwrap();
        let labelled = tower().apply(&events).unwrap();
        let p = solo(StructuralReinsurer::new("X", 0.5, 10.0, 0.3).unwrap());
        let industry: Vec<f64> = (0..n).map(|i| (i % 50) as f64).collect();
        let after = p.apply(&labelled, &industry).unwrap();
        assert_eq!(after.dims(), labelled.dims());
        let flat = tower()
            .apply(&EventSet::from_years(l.iter().map(|&x| vec![x]).collect(), 3).unwrap())
            .unwrap();
        let plain = p.apply(&flat, &industry).unwrap();
        assert_eq!(
            column(&after, &["credit_loss", "a", ""]),
            column(&plain, &["credit_loss", "a"])
        );
        assert_eq!(
            column(&after, &["net_after_default", "retained", ""]),
            column(&plain, &["net_after_default", "retained"])
        );
    }

    /// A term of `n_years` years over `n` paths, one event a year.
    fn term(n: usize, n_years: usize) -> PredictiveDistribution {
        let years: Vec<EventSet> = (0..n_years)
            .map(|t| {
                let l = losses(n + 7 * t);
                EventSet::from_years(l[7 * t..].iter().map(|&x| vec![x]).collect(), t as u64)
                    .unwrap()
            })
            .collect();
        tower().apply_term(&years).unwrap()
    }

    #[test]
    fn a_term_of_one_year_gives_applys_values() {
        let l = losses(400);
        let events = EventSet::from_years(l.iter().map(|&x| vec![x]).collect(), 3).unwrap();
        let one = tower().apply(&events).unwrap();
        let term = tower().apply_term(std::slice::from_ref(&events)).unwrap();
        let p = StructuralPanel::new(vec![
            StructuralReinsurer::new("X", 0.4, 8.0, 0.4)
                .unwrap()
                .collateral(2.0)
                .unwrap(),
            StructuralReinsurer::new("Y", 0.2, 3.0, 0.9)
                .unwrap()
                .pro_rata_estate(true),
        ])
        .unwrap()
        .line("X", "a", 0.6)
        .unwrap()
        .line("Y", "a", 0.4)
        .unwrap()
        .line("Y", "b", 1.0)
        .unwrap();
        let industry: Vec<f64> = (0..400).map(|i| (i * 13 % 47) as f64).collect();
        assert_eq!(
            bits(&p.apply(&one, &industry).unwrap()),
            bits(&p.apply_term(&term, 1, &industry).unwrap())
        );
        assert_eq!(
            bits(&p.by_reinsurer(&one, &industry).unwrap()),
            bits(&p.by_reinsurer_term(&term, 1, &industry).unwrap())
        );
        // Each refuses the other's input.
        assert!(p.apply(&term, &industry).is_err());
        assert!(p.apply_term(&one, 1, &industry).is_err());
    }

    #[test]
    fn default_is_final_and_collateral_is_used_up_over_a_term() {
        let n = 60;
        let paths = term(n, 3);
        // Fails on an industry loss above 10; collateral 15.
        let p = solo(
            StructuralReinsurer::new("X", 1.0, 10.0, 0.25)
                .unwrap()
                .collateral(15.0)
                .unwrap()
                .pro_rata_estate(true),
        );
        // Path j breaches in year 2 only (industry 40), then 0 in year 3.
        let industry: Vec<f64> = (0..n).flat_map(|_| [5.0, 40.0, 0.0]).collect();
        let by = p.by_reinsurer_term(&paths, 3, &industry).unwrap();
        assert!(
            term_column(&by, "default", "X", 1)
                .iter()
                .all(|&d| d == 0.0)
        );
        assert!(
            term_column(&by, "default", "X", 2)
                .iter()
                .all(|&d| d == 1.0)
        );
        assert!(
            term_column(&by, "default", "X", 3)
                .iter()
                .all(|&d| d == 1.0)
        );
        // The breach year's recovery, 0.25 * 10 / 40, holds in year 3.
        let rate = 0.25 * 10.0 / 40.0;
        let after = p.apply_term(&paths, 3, &industry).unwrap();
        for j in 0..n {
            let e2: f64 = ["a", "b"]
                .iter()
                .map(|l| term_column(&paths, "ceded", l, 2)[j])
                .sum();
            let e3: f64 = ["a", "b"]
                .iter()
                .map(|l| term_column(&paths, "ceded", l, 3)[j])
                .sum();
            let left = (15.0 - e2).max(0.0);
            let c2 = term_column(&by, "credit_loss", "X", 2)[j];
            let c3 = term_column(&by, "credit_loss", "X", 3)[j];
            assert!((c2 - (1.0 - rate) * (e2 - 15.0).max(0.0)).abs() < 1e-12);
            assert!((c3 - (1.0 - rate) * (e3 - left).max(0.0)).abs() < 1e-12);
            assert_eq!(term_column(&by, "credit_loss", "X", 1)[j], 0.0);
            let lost: f64 = ["a", "b"]
                .iter()
                .map(|l| term_column(&after, "credit_loss", l, 3)[j])
                .sum();
            assert!((lost - c3).abs() < 1e-12);
        }
    }

    #[test]
    fn bad_terms_are_refused() {
        let paths = term(30, 2);
        let p = solo(StructuralReinsurer::new("X", 0.5, 1.0, 0.5).unwrap());
        assert!(p.apply_term(&paths, 0, &[1.0; 60]).is_err());
        assert!(p.apply_term(&paths, 3, &[1.0; 90]).is_err());
        assert!(p.apply_term(&paths, 2, &[1.0; 30]).is_err());
        assert!(p.apply_term(&paths, usize::MAX, &[1.0; 60]).is_err());
        let mut industry = vec![1.0; 60];
        industry[59] = f64::NAN;
        assert!(p.apply_term(&paths, 2, &industry).is_err());
        assert!(p.by_reinsurer_term(&paths, 2, &industry).is_err());
        assert!(p.apply_term(&paths, 2, &[1.0; 60]).is_ok());
    }

    #[test]
    fn the_results_join_with_other_results() {
        let years = tower().apply_annual(&losses(50)).unwrap();
        let p = solo(StructuralReinsurer::new("X", 0.5, 10.0, 0.3).unwrap());
        let industry: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let after = p.apply(&years, &industry).unwrap();
        let other = tower().apply_annual(&losses(50)).unwrap();
        let joined = PredictiveDistribution::join(
            &[("after", &after), ("other", &other)],
            "book",
            prospicio_prob::portfolio::Pairing::SameSimulations,
        );
        assert!(joined.is_ok(), "{joined:?}");
    }
    /// `x = mantissa 2^exponent` exactly, for a finite non-negative `x`.
    fn decode(x: f64) -> (u128, i32) {
        let bits = x.to_bits();
        let (e, f) = ((bits >> 52) as i32 & 0x7ff, bits & ((1 << 52) - 1));
        if e == 0 {
            (u128::from(f), -1074)
        } else {
            (u128::from(f | (1 << 52)), e - 1075)
        }
    }

    /// `m L > K` in exact integer arithmetic, as a reference.
    fn exceeds(m: f64, l: f64, k: f64) -> bool {
        let ((a, ea), (b, eb), (c, ec)) = (decode(m), decode(l), decode(k));
        let p = a * b;
        if p == 0 {
            return false;
        }
        if c == 0 {
            return true;
        }
        let len = |x: u128| 128 - x.leading_zeros() as i32;
        let e = ea + eb - ec;
        if len(p) + e != len(c) {
            return len(p) + e > len(c);
        }
        if e >= 0 { p << e > c } else { p > c << -e }
    }

    #[test]
    fn the_breach_test_is_exact() {
        let eps = f64::EPSILON;
        let d = f64::from_bits(1);
        // m L underflows to 0 on a subnormal loss: still above no capital.
        assert_eq!(solvency_ratio(0.5, d, 0.0), Some(0.0));
        // m L rounds down onto K, from 0.75 + 2.25 eps.
        assert!(solvency_ratio(0.75, 1.0 + 3.0 * eps, 0.75 + 2.0 * eps).is_some());
        // m L rounds up onto K, from 0.75 + 0.75 eps.
        assert_eq!(solvency_ratio(0.75, 1.0 + eps, 0.75 + eps), None);
        // m L == K exactly, and one ulp either side of it.
        assert_eq!(solvency_ratio(0.5, 6.0, 3.0), None);
        assert!(solvency_ratio(0.5, 6.0, 3f64.next_down()).is_some());
        assert_eq!(solvency_ratio(0.5, 6.0, 3f64.next_up()), None);
        // Extremes neither overflow nor underflow.
        let r = solvency_ratio(0.75, f64::MAX, 1e308).unwrap();
        assert!((r - 1e308 / (0.75 * (f64::MAX / 2.0)) / 2.0).abs() < 1e-15);
        assert!(solvency_ratio(1.0, f64::MAX, 1.0).unwrap() > 0.0);
        assert_eq!(solvency_ratio(d, 2.0, d), Some(0.5));
        assert_eq!(solvency_ratio(d, 1.0, d), None);
        // Against exact integer arithmetic, on capitals within a few ulps of
        // the rounded m L, from subnormal to huge.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for _ in 0..50_000 {
            let m = (next() >> 11) as f64 * 2f64.powi(-53) + f64::EPSILON / 2.0;
            let l = f64::from_bits(next() % 0x7fef_ffff_ffff_ffff + 1);
            let mut k = m * l;
            for _ in 0..next() % 4 {
                k = if next() % 2 == 0 {
                    k.next_up()
                } else {
                    k.next_down()
                };
            }
            if !k.is_finite() || k < 0.0 {
                continue;
            }
            assert_eq!(
                solvency_ratio(m, l, k).is_some(),
                exceeds(m, l, k),
                "m {m:e}, L {l:e}, K {k:e}"
            );
        }
    }

    #[test]
    fn the_estate_recovers_its_ratio_on_subnormal_losses() {
        let d = f64::from_bits(1);
        // m L = 1.5 d against K = d: the estate pays 2/3, where 0.75 * 2 d
        // rounds to 2 d and would pay 1/2.
        let r = solvency_ratio(0.75, 2.0 * d, d).unwrap();
        assert!((r - 2.0 / 3.0).abs() < 1e-15);
        let tower = Tower::new(vec![Layer::xol("a", 12.0, 0.0).unwrap()]).unwrap();
        let years = tower.apply_annual(&[12.0]).unwrap();
        let p = StructuralPanel::new(vec![
            StructuralReinsurer::new("X", 0.75, d, 1.0)
                .unwrap()
                .pro_rata_estate(true),
        ])
        .unwrap()
        .line("X", "a", 1.0)
        .unwrap();
        let after = p.apply(&years, &[2.0 * d]).unwrap();
        assert!((column(&after, &["credit_loss", "a"])[0] - 4.0).abs() < 1e-12);
        // m L underflows to 0 here: it still fails on no capital.
        let thin =
            StructuralPanel::new(vec![StructuralReinsurer::new("X", 0.5, 0.0, 0.0).unwrap()])
                .unwrap()
                .line("X", "a", 1.0)
                .unwrap();
        let by = thin.by_reinsurer(&years, &[d]).unwrap();
        assert_eq!(column(&by, &["default", "X"]), [1.0]);
    }

    #[test]
    fn lines_within_the_tolerance_share_out_no_more_than_was_ceded() {
        // Lines summing to 1 + 5e-10 on a loss of 1e12, all of it ceded and
        // all of it lost: no output may lose 500 more than was ceded.
        let x = 1e12;
        let tower = Tower::new(vec![Layer::xol("a", x, 0.0).unwrap()]).unwrap();
        let p = StructuralPanel::new(vec![
            StructuralReinsurer::new("X", 1.0, 0.0, 0.0).unwrap(),
            StructuralReinsurer::new("Y", 1.0, 0.0, 0.0).unwrap(),
        ])
        .unwrap()
        .line("X", "a", 0.500_000_000_5)
        .unwrap()
        .line("Y", "a", 0.5)
        .unwrap();
        let close = |a: f64| (a - x).abs() <= x * 4.0 * f64::EPSILON;
        let years = tower.apply_annual(&[x]).unwrap();
        let after = p.apply(&years, &[1.0]).unwrap();
        let lost = column(&after, &["credit_loss", "a"])[0];
        let net = column(&years, &["net", "retained"])[0];
        assert!(close(lost) && lost <= x, "{lost}");
        assert_eq!(
            column(&after, &["net_after_default", "retained"])[0],
            net + lost
        );
        let by = p.by_reinsurer(&years, &[1.0]).unwrap();
        let by_lost = column(&by, &["credit_loss", "X"])[0] + column(&by, &["credit_loss", "Y"])[0];
        assert_eq!(by_lost, lost);
        // The same over a term of one year.
        let events = EventSet::from_years(vec![vec![x]], 0).unwrap();
        let paths = tower.apply_term(std::slice::from_ref(&events)).unwrap();
        let after = p.apply_term(&paths, 1, &[1.0]).unwrap();
        let lost = term_column(&after, "credit_loss", "a", 1)[0];
        let net = term_column(&paths, "net", "retained", 1)[0];
        assert!(close(lost) && lost <= x, "{lost}");
        assert_eq!(
            term_column(&after, "net_after_default", "retained", 1)[0],
            net + lost
        );
        let by = p.by_reinsurer_term(&paths, 1, &[1.0]).unwrap();
        let by_lost =
            term_column(&by, "credit_loss", "X", 1)[0] + term_column(&by, "credit_loss", "Y", 1)[0];
        assert_eq!(by_lost, lost);
    }

    #[test]
    fn the_provenance_tells_industry_losses_apart() {
        let years = tower().apply_annual(&losses(20)).unwrap();
        let p = solo(StructuralReinsurer::new("X", 0.5, 10.0, 0.3).unwrap());
        let digest = |industry: &[f64]| {
            let after = p.apply(&years, industry).unwrap();
            after
                .provenance()
                .parameters
                .iter()
                .find(|(k, _)| k == "default_industry_loss_digest")
                .map(|(_, v)| v.clone())
                .unwrap()
        };
        let a: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let mut b = a.clone();
        b[19] = 19f64.next_up();
        assert_eq!(digest(&a), digest(&a));
        assert_ne!(digest(&a), digest(&b));
        assert!(digest(&a).starts_with("fnv1a64:"));
    }
}
