//! Aggregate lane: R bindings for `prospicio_esg` (the economic scenario
//! generator) and `prospicio_aggregate::dfa` (the multi-year projection on
//! its paths), `docs/design/esg-dfa.md` PR 5, for R's `esg.R`. They mirror
//! the Python bindings (`crates/prospicio-python/src/esg.rs`): paths come
//! back as R matrices of simulations by steps (the scenarios) or by years
//! (the projection). Indices are 0-based here; `esg.R` turns R's 1-based
//! paths and maturities into them.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_aggregate::dfa::{
    BondBucket, Breach, CapitalBasis, CapitalRule, Cycle, Estimate, Line, LossDependence,
    Projection, ProjectionPaths, RequiredCapital, Tax,
};
use prospicio_esg::{
    Cir, Curve, Esg, HullWhite, Index, Inflation, InitialCurve, Scenarios, ShortRate, Step,
    Superimposed, Svensson, Vasicek,
};
use prospicio_prob::copula::Archimedean;

use crate::{row_major, to_r, unknown_name, whole};

fn step_named(name: &str) -> Result<Step> {
    Step::from_name(name).ok_or_else(|| unknown_name("step", name, Step::NAMES))
}

fn index_named(name: &str) -> Result<Index> {
    Index::from_name(name).ok_or_else(|| unknown_name("index", name, Index::NAMES))
}

fn line_named(name: &str) -> Result<Line> {
    Line::from_name(name).ok_or_else(|| unknown_name("line", name, Line::NAMES))
}

fn count(x: f64, name: &str) -> Result<usize> {
    Ok(whole(x, name)? as usize)
}

/// The Vasicek short rate.
#[extendr]
pub(crate) struct EsgVasicek {
    inner: Vasicek,
}

#[extendr]
impl EsgVasicek {
    fn new(a: f64, b: f64, sigma: f64, r0: f64) -> Result<Self> {
        Ok(Self {
            inner: Vasicek::new(a, b, sigma, r0).map_err(to_r)?,
        })
    }

    /// `c(a, b, sigma, r0)`.
    fn parameters(&self) -> Vec<f64> {
        let v = &self.inner;
        vec![v.a, v.b, v.sigma, v.r0]
    }

    fn mean(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.mean(t)).collect()
    }

    fn variance(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.variance(t)).collect()
    }

    fn bond_price(&self, r: f64, tau: Vec<f64>) -> Vec<f64> {
        tau.iter()
            .map(|&tau| self.inner.bond_price(r, tau))
            .collect()
    }
}

/// The Cox-Ingersoll-Ross short rate.
#[extendr]
pub(crate) struct EsgCir {
    inner: Cir,
}

#[extendr]
impl EsgCir {
    fn new(a: f64, b: f64, sigma: f64, r0: f64) -> Result<Self> {
        Ok(Self {
            inner: Cir::new(a, b, sigma, r0).map_err(to_r)?,
        })
    }

    /// `c(a, b, sigma, r0)`.
    fn parameters(&self) -> Vec<f64> {
        let c = &self.inner;
        vec![c.a, c.b, c.sigma, c.r0]
    }

    fn feller(&self) -> bool {
        self.inner.feller()
    }

    fn mean(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.mean(t)).collect()
    }

    fn variance(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.variance(t)).collect()
    }

    fn bond_price(&self, r: f64, tau: Vec<f64>) -> Vec<f64> {
        tau.iter()
            .map(|&tau| self.inner.bond_price(r, tau))
            .collect()
    }
}

/// A Nelson-Siegel-Svensson curve.
#[extendr]
pub(crate) struct EsgSvensson {
    inner: Svensson,
}

fn four(v: &[f64], name: &str, n: usize) -> Result<()> {
    if v.len() == n {
        Ok(())
    } else {
        Err(Error::Other(format!(
            "{name} must have {n} values, got {}",
            v.len()
        )))
    }
}

#[extendr]
impl EsgSvensson {
    fn new(beta: Vec<f64>, tau: Vec<f64>) -> Result<Self> {
        four(&beta, "beta", 4)?;
        four(&tau, "tau", 2)?;
        Ok(Self {
            inner: Svensson::new([beta[0], beta[1], beta[2], beta[3]], [tau[0], tau[1]])
                .map_err(to_r)?,
        })
    }

    fn fit(maturities: Vec<f64>, yields: Vec<f64>) -> Result<Self> {
        Ok(Self {
            inner: Svensson::fit(&maturities, &yields).map_err(to_r)?,
        })
    }

    fn beta(&self) -> Vec<f64> {
        self.inner.beta.to_vec()
    }

    fn tau(&self) -> Vec<f64> {
        self.inner.tau.to_vec()
    }

    fn spot(&self, m: Vec<f64>) -> Vec<f64> {
        m.iter().map(|&m| self.inner.spot(m)).collect()
    }

    fn forward(&self, m: Vec<f64>) -> Vec<f64> {
        m.iter().map(|&m| self.inner.forward(m)).collect()
    }

    fn discount(&self, m: Vec<f64>) -> Vec<f64> {
        m.iter().map(|&m| self.inner.discount(m)).collect()
    }
}

/// The Hull-White one-factor short rate, fitted to an initial curve.
#[extendr]
pub(crate) struct EsgHullWhite {
    inner: HullWhite,
}

#[extendr]
impl EsgHullWhite {
    /// The initial curve as annually compounded spot rates by maturity.
    fn from_spot(a: f64, sigma: f64, maturities: Vec<f64>, rates: Vec<f64>) -> Result<Self> {
        let initial = InitialCurve::spot(maturities, rates).map_err(to_r)?;
        Ok(Self {
            inner: HullWhite::new(a, sigma, initial).map_err(to_r)?,
        })
    }

    /// The initial curve as a Svensson curve.
    fn from_svensson(a: f64, sigma: f64, svensson: &EsgSvensson) -> Result<Self> {
        let initial = InitialCurve::Svensson(svensson.inner);
        Ok(Self {
            inner: HullWhite::new(a, sigma, initial).map_err(to_r)?,
        })
    }

    /// `c(a, sigma)`.
    fn parameters(&self) -> Vec<f64> {
        vec![self.inner.a, self.inner.sigma]
    }

    fn discount(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.initial.discount(t)).collect()
    }

    fn forward(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.initial.forward(t)).collect()
    }
}

/// Economic inflation, an Ornstein-Uhlenbeck rate.
#[extendr]
pub(crate) struct EsgInflation {
    inner: Inflation,
}

#[extendr]
impl EsgInflation {
    fn new(kappa: f64, mean: f64, sigma: f64, i0: f64) -> Result<Self> {
        Ok(Self {
            inner: Inflation::new(kappa, mean, sigma, i0).map_err(to_r)?,
        })
    }

    /// `c(kappa, mean, sigma, i0)`.
    fn parameters(&self) -> Vec<f64> {
        let i = &self.inner;
        vec![i.kappa, i.mean, i.sigma, i.i0]
    }

    fn mean(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.mean(t)).collect()
    }

    fn variance(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.variance(t)).collect()
    }

    fn stationary_variance(&self) -> f64 {
        self.inner.stationary_variance()
    }

    fn index_mean(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.index_mean(t)).collect()
    }

    fn log_index_mean(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter().map(|&t| self.inner.log_index_mean(t)).collect()
    }

    fn log_index_variance(&self, t: Vec<f64>) -> Vec<f64> {
        t.iter()
            .map(|&t| self.inner.log_index_variance(t))
            .collect()
    }
}

/// Superimposed claims inflation, an AR(1) by year.
#[extendr]
pub(crate) struct EsgSuperimposed {
    inner: Superimposed,
}

#[extendr]
impl EsgSuperimposed {
    fn new(mean: f64, persistence: f64, sigma: f64) -> Result<Self> {
        Ok(Self {
            inner: Superimposed::new(mean, persistence, sigma).map_err(to_r)?,
        })
    }

    /// `c(mean, persistence, sigma)`.
    fn parameters(&self) -> Vec<f64> {
        let s = &self.inner;
        vec![s.mean, s.persistence, s.sigma]
    }

    fn variance(&self, years: Vec<f64>) -> Result<Vec<f64>> {
        years
            .iter()
            .map(|&y| Ok(self.inner.variance(count(y, "years")?)))
            .collect()
    }

    fn stationary_variance(&self) -> f64 {
        self.inner.stationary_variance()
    }
}

/// The underwriting cycle, an AR(2) on the log rate adequacy.
#[extendr]
pub(crate) struct EsgCycle {
    inner: Cycle,
}

#[extendr]
impl EsgCycle {
    fn new(mean: f64, phi1: f64, phi2: f64, sigma: f64, x0: f64) -> Result<Self> {
        Ok(Self {
            inner: Cycle::new(mean, phi1, phi2, sigma, x0).map_err(to_r)?,
        })
    }

    /// `c(mean, phi1, phi2, sigma, x0)`.
    fn parameters(&self) -> Vec<f64> {
        let c = &self.inner;
        vec![c.mean, c.phi1, c.phi2, c.sigma, c.x0]
    }

    /// The period in years, `NA` when the cycle does not oscillate.
    fn period(&self) -> f64 {
        self.inner.period().unwrap_or(f64::NAN)
    }

    fn mean_at(&self, t: Vec<f64>) -> Result<Vec<f64>> {
        t.iter()
            .map(|&t| Ok(self.inner.mean_at(count(t, "t")?)))
            .collect()
    }

    fn variance_at(&self, t: Vec<f64>) -> Result<Vec<f64>> {
        t.iter()
            .map(|&t| Ok(self.inner.variance_at(count(t, "t")?)))
            .collect()
    }

    fn stationary_variance(&self) -> f64 {
        self.inner.stationary_variance()
    }
}

fn short_rate(rate: &Robj) -> Result<ShortRate> {
    if let Ok(v) = <&EsgVasicek>::try_from(rate) {
        return Ok(v.inner.into());
    }
    if let Ok(c) = <&EsgCir>::try_from(rate) {
        return Ok(c.inner.into());
    }
    if let Ok(h) = <&EsgHullWhite>::try_from(rate) {
        return Ok(h.inner.clone().into());
    }
    Err(Error::Other(
        "rate must be a vasicek(), cir() or hull_white()".into(),
    ))
}

/// An economic scenario generator.
#[extendr]
pub(crate) struct EsgModel {
    inner: Esg,
}

#[extendr]
impl EsgModel {
    /// `correlation` is a row-major square matrix, empty for independence;
    /// `maturities` empty for none.
    fn new(
        rate: Robj,
        inflation: Nullable<&EsgInflation>,
        superimposed: Nullable<&EsgSuperimposed>,
        correlation: Vec<f64>,
        step: &str,
        maturities: Vec<f64>,
    ) -> Result<Self> {
        let mut esg = Esg::new(short_rate(&rate)?).with_step(step_named(step)?);
        if let NotNull(i) = inflation {
            esg = esg.with_inflation(i.inner);
        }
        if let NotNull(s) = superimposed {
            esg = esg.with_superimposed(s.inner);
        }
        if !correlation.is_empty() {
            let k = (correlation.len() as f64).sqrt().round() as usize;
            if k * k != correlation.len() {
                return Err(Error::Other("correlation must be a square matrix".into()));
            }
            esg = esg.with_correlation(correlation.chunks(k).map(<[f64]>::to_vec).collect());
        }
        if !maturities.is_empty() {
            esg = esg.with_maturities(maturities);
        }
        Ok(Self { inner: esg })
    }

    fn simulate(&self, years: f64, sims: f64, seed: f64) -> Result<EsgScenarios> {
        let inner = self
            .inner
            .simulate(
                count(years, "years")?,
                count(sims, "sims")?,
                whole(seed, "seed")?,
            )
            .map_err(to_r)?;
        Ok(EsgScenarios { inner })
    }
}

/// Simulated economic paths.
#[extendr]
pub(crate) struct EsgScenarios {
    inner: Scenarios,
}

impl EsgScenarios {
    fn by_step(
        &self,
        f: impl Fn(usize, usize) -> prospicio_core::Result<f64>,
    ) -> Result<RMatrix<f64>> {
        let (n, k) = (self.inner.n_sims(), self.inner.n_steps() + 1);
        let mut out = Vec::with_capacity(n * k);
        for s in 0..n {
            for j in 0..k {
                out.push(f(s, j).map_err(to_r)?);
            }
        }
        Ok(row_major(&out, k))
    }
}

#[extendr]
impl EsgScenarios {
    fn n_sims(&self) -> f64 {
        self.inner.n_sims() as f64
    }

    fn n_steps(&self) -> f64 {
        self.inner.n_steps() as f64
    }

    fn step(&self) -> &'static str {
        self.inner.step().name()
    }

    fn times(&self) -> Vec<f64> {
        (0..=self.inner.n_steps())
            .map(|k| self.inner.time(k))
            .collect()
    }

    fn maturities(&self) -> Vec<f64> {
        self.inner.maturities().to_vec()
    }

    fn short_rates(&self) -> Result<RMatrix<f64>> {
        self.by_step(|s, k| self.inner.short_rate(s, k))
    }

    fn deflators(&self) -> Result<RMatrix<f64>> {
        self.by_step(|s, k| self.inner.deflator(s, k))
    }

    /// `j` is the 0-based maturity.
    fn bond_prices(&self, j: f64) -> Result<RMatrix<f64>> {
        let j = count(j, "maturity")?;
        self.by_step(|s, k| self.inner.bond_price(s, k, j))
    }

    /// `list(maturities, rates)` of 0-based path `sim` at step `k`.
    fn curve(&self, sim: f64, k: f64) -> Result<List> {
        let c: Curve = self
            .inner
            .curve(count(sim, "sim")?, count(k, "step")?)
            .map_err(to_r)?;
        Ok(list!(maturities = c.maturities, rates = c.rates))
    }

    fn inflation_rates(&self) -> Result<RMatrix<f64>> {
        self.by_step(|s, k| self.inner.inflation_rate(s, k))
    }

    fn index_levels(&self, index: &str) -> Result<RMatrix<f64>> {
        let index = index_named(index)?;
        self.by_step(|s, k| self.inner.index_level(index, s, k))
    }

    fn superimposed(&self) -> Result<RMatrix<f64>> {
        let n = self.inner.n_sims();
        let years = self.inner.n_steps() / self.inner.step().per_year();
        let mut out = Vec::with_capacity(n * years);
        for s in 0..n {
            for t in 1..=years {
                out.push(self.inner.superimposed(s, t).map_err(to_r)?);
            }
        }
        Ok(row_major(&out, years))
    }
}

/// A copula family for the losses' rank dependence on the index growth.
fn dependence(family: &str, parameter: f64, nu: f64) -> Result<LossDependence> {
    Ok(match family {
        "gaussian" => LossDependence::Gaussian { rho: parameter },
        "t" | "student_t" => {
            if nu.is_nan() {
                return Err(Error::Other("a t copula needs nu".into()));
            }
            LossDependence::StudentT { rho: parameter, nu }
        }
        other => match Archimedean::from_name(other) {
            Some(family) => LossDependence::Archimedean {
                family,
                theta: parameter,
            },
            None => {
                return Err(Error::Other(format!(
                    "dependence must be \"gaussian\", \"t\" or an Archimedean family ({}), got {other:?}",
                    Archimedean::NAMES
                        .iter()
                        .map(|(n, _)| format!("{n:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        },
    })
}

/// A company's multi-year projection along economic scenarios.
#[extendr]
pub(crate) struct DfaProjection {
    inner: Projection,
}

/// `NaN` for an absent optional number.
fn some(x: f64) -> Option<f64> {
    (!x.is_nan()).then_some(x)
}

#[extendr]
impl DfaProjection {
    /// `losses` is row-major, `sims` rows of `years`; empty vectors and
    /// `NaN` numbers stand for absent options, `""` for no dependence.
    #[allow(clippy::too_many_arguments)]
    fn new(
        losses: Vec<f64>,
        sims: f64,
        years: f64,
        opening_assets: f64,
        premiums: Vec<f64>,
        expense_ratio: f64,
        opening_reserves: Vec<f64>,
        payout: Vec<f64>,
        bond_shares: Vec<f64>,
        bond_durations: Vec<f64>,
        index: &str,
        cycle: Nullable<&EsgCycle>,
        cycle_seed: f64,
        tax_rate: f64,
        carry_forward: bool,
        dividend_above: f64,
        inject_below: f64,
        capital_basis: &str,
        dependence: &str,
        dependence_parameter: f64,
        dependence_nu: f64,
        dependence_seed: f64,
    ) -> Result<Self> {
        let years = count(years, "years")?;
        let sims = count(sims, "sims")?;
        let premiums = if premiums.is_empty() {
            vec![0.0; years]
        } else {
            premiums
        };
        let mut p = Projection::new(years, opening_assets, losses, sims)
            .map_err(to_r)?
            .with_premiums(premiums)
            .with_expense_ratio(expense_ratio)
            .with_index(index_named(index)?);
        if !opening_reserves.is_empty() {
            p = p.with_opening_reserves(opening_reserves);
        }
        if !payout.is_empty() {
            p = p.with_payout(payout);
        }
        if !bond_shares.is_empty() {
            if bond_shares.len() != bond_durations.len() {
                return Err(Error::Other("bonds need one duration per share".into()));
            }
            p = p.with_bonds(
                bond_shares
                    .iter()
                    .zip(&bond_durations)
                    .map(|(&share, &duration)| BondBucket { share, duration })
                    .collect(),
            );
        }
        if let NotNull(c) = cycle {
            p = p.with_cycle(c.inner, whole(cycle_seed, "cycle_seed")?);
        }
        if let Some(rate) = some(tax_rate) {
            p = p.with_tax(Tax {
                rate,
                carry_forward,
            });
        }
        let (dividend_above, inject_below) = (some(dividend_above), some(inject_below));
        if dividend_above.is_some() || inject_below.is_some() {
            let basis = CapitalBasis::from_name(capital_basis)
                .ok_or_else(|| unknown_name("capital_basis", capital_basis, CapitalBasis::NAMES))?;
            p = p.with_capital(CapitalRule {
                basis,
                dividend_above,
                inject_below,
            });
        }
        if !dependence.is_empty() {
            p = p.with_loss_dependence(
                self::dependence(dependence, dependence_parameter, dependence_nu)?,
                whole(dependence_seed, "dependence_seed")?,
            );
        }
        Ok(Self { inner: p })
    }

    fn run(&self, scenarios: Nullable<&EsgScenarios>) -> Result<DfaPaths> {
        let inner = match scenarios {
            NotNull(sc) => self.inner.run(&sc.inner),
            Null => self.inner.run_without_economy(),
        }
        .map_err(to_r)?;
        Ok(DfaPaths { inner })
    }
}

fn estimate(e: Estimate) -> List {
    list!(
        probability = e.probability,
        standard_error = e.standard_error
    )
}

/// A projection's paths.
#[extendr]
pub(crate) struct DfaPaths {
    inner: ProjectionPaths,
}

#[extendr]
impl DfaPaths {
    fn lines() -> Vec<&'static str> {
        Line::NAMES.iter().map(|(n, _)| *n).collect()
    }

    fn n_sims(&self) -> f64 {
        self.inner.n_sims() as f64
    }

    fn years(&self) -> f64 {
        self.inner.years() as f64
    }

    fn opening_surplus(&self) -> f64 {
        self.inner.opening_surplus()
    }

    fn values(&self, line: &str) -> Result<RMatrix<f64>> {
        let v = self.inner.values(line_named(line)?);
        Ok(row_major(v, self.inner.years()))
    }

    fn ruin(&self, horizon: f64) -> Result<List> {
        Ok(estimate(
            self.inner.ruin(count(horizon, "horizon")?).map_err(to_r)?,
        ))
    }

    /// `basis` is `""` for an amount (one value) or amounts by year,
    /// otherwise `"premium"` or `"reserves"` with `capital` the ratio.
    fn breach(&self, horizon: f64, capital: Vec<f64>, basis: &str) -> Result<List> {
        let required = if basis.is_empty() {
            match capital.as_slice() {
                [x] => RequiredCapital::Fixed(*x),
                _ => RequiredCapital::ByYear(capital),
            }
        } else {
            let [ratio] = capital.as_slice() else {
                return Err(Error::Other(
                    "capital must be one ratio with a basis".into(),
                ));
            };
            match CapitalBasis::from_name(basis) {
                Some(CapitalBasis::Premium) => RequiredCapital::PremiumRatio(*ratio),
                Some(CapitalBasis::Reserves) => RequiredCapital::ReserveRatio(*ratio),
                None => return Err(unknown_name("basis", basis, CapitalBasis::NAMES)),
            }
        };
        let b: Breach = self
            .inner
            .breach(count(horizon, "horizon")?, &required)
            .map_err(to_r)?;
        let shortfall = b.shortfall.unwrap_or(f64::NAN);
        Ok(list!(
            probability = b.estimate.probability,
            standard_error = b.estimate.standard_error,
            shortfall = shortfall
        ))
    }
}

extendr_module! {
    mod esg;
    impl EsgVasicek;
    impl EsgCir;
    impl EsgSvensson;
    impl EsgHullWhite;
    impl EsgInflation;
    impl EsgSuperimposed;
    impl EsgCycle;
    impl EsgModel;
    impl EsgScenarios;
    impl DfaProjection;
    impl DfaPaths;
}
