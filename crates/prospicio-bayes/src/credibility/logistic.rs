//! Bayesian logistic credibility (Morris 2026, Section 2.5; #1236): the
//! joint model of [`prospicio_glm::logistic_credibility`] sampled with NUTS.
//!
//! The log posterior is the weighted log-likelihood of
//! [`LogisticCredibility::log_likelihood`] (same family, blend, complement,
//! designs, case weights `E^ω / mean(E^ω)` and analytic gradient) plus the
//! normal priors of the model's [`LogisticCredibilityPriors`]. Priors are
//! required on every free complement, `Z` and decay coefficient (only the
//! dispersion may be left flat on its log scale, where the data identify
//! it); [`BayesLogisticCredibility::paper`] is the paper's Listing 2 fit:
//! tercile decay, `ω = 1`, its priors and its sampler (four chains of 1,000
//! warm-up and 1,000 kept draws, `adapt_delta` 0.97, seed 48).
//!
//! The parameters are sampled on the model's own scales (logits of `Z` and
//! `λ`, log shape, log complement) over the whole real line, as the paper's
//! brms fit does: the box bounds of [`LogisticCredibility::bounds`] apply to
//! neither the sampler nor the MAP start, which is the model fitted with
//! [`LogisticCredibilityBounds::unbounded`] and the same priors, so the
//! start is the mode of the density sampled.
//!
//! With `ω ≠ 0` the weighted likelihood is a pseudo-likelihood and the
//! "posterior" a pseudo-posterior, as in the paper; its intervals describe
//! that weighted model. The pointwise log-likelihood for PSIS-LOO is the
//! weighted one, `w_it ln f(y_it)`, as brms's `log_lik` gives it for a fit
//! with `weights()`; observation-level LOO on a panel is optimistic (the
//! paper, Section 2.2) and is indicative only.
//!
//! The fit gives the posterior draws with R̂, bulk and tail ESS and the
//! divergences; each row's posterior of `Z`, `λ`, the rate and the absolute
//! rate with equal-tailed intervals ([`BayesLogisticCredibilityFit::account_posterior`]);
//! the conservative rate `R*(q)`, the `q` quantile of the rate's posterior
//! (Morris 2026, equation 9; [`BayesLogisticCredibilityFit::conservative_rate`]);
//! the posterior predictive of each row's outcome as a
//! [`PredictiveDistribution`], with intervals and their coverage; and
//! PSIS-LOO with the comparison of two fits.

use prospicio_core::{Error, Result, StreamRng};
use prospicio_glm::logistic_credibility::{
    BandCoverage, CredibilityComponents, ExperiencePanel, FeatureDesign, LikelihoodFamily,
    LogisticCredibility, LogisticCredibilityBounds, LogisticCredibilityFit,
    LogisticCredibilityPosterior, LogisticCredibilityPriors, PredictiveCoverage,
    PredictiveIntervals,
};
use prospicio_prob::risk::quantile_type1_sorted;
use prospicio_prob::{
    Counting, Distribution, Gamma, KeyValue, NegativeBinomial, Poisson, PredictiveDistribution,
    Provenance, Tweedie,
};
use rayon::prelude::*;

use crate::elpd::Loo;
use crate::nuts::{LogDensity, ParamSummary, PosteriorDraws, Sampler, sample};

/// A Bayesian logistic credibility model: the joint model and the NUTS
/// settings.
///
/// ```
/// use prospicio_bayes::credibility::{BayesLogisticCredibility, Sampler};
/// use prospicio_glm::logistic_credibility::{
///     ExperienceInput, ExperiencePanel, ExperiencePanelOptions, LogisticCredibility,
///     LogisticCredibilityPriors,
/// };
///
/// // Twelve accounts over six years; the last year is held out.
/// let (mut acc, mut per, mut expo, mut ratio, mut train) = (vec![], vec![], vec![], vec![], vec![]);
/// for a in 0..12 {
///     for t in 0..6 {
///         acc.push(format!("A{a}"));
///         per.push(2000 + t as i64);
///         expo.push(10.0 * (1.0 + a as f64));
///         ratio.push(0.6 + 0.02 * a as f64 + 0.05 * (((a * 7 + t * 3) % 5) as f64 - 2.0));
///         train.push(t < 5);
///     }
/// }
/// let panel = ExperiencePanel::new(
///     &acc, &per, &expo, &ratio, ExperienceInput::Ratio, &train,
///     ExperiencePanelOptions::new().max_lags(3),
/// )
/// .unwrap();
/// let model = LogisticCredibility::new().priors(LogisticCredibilityPriors::listing_2());
/// let spec = BayesLogisticCredibility::new(model).sampler(Sampler {
///     chains: 2,
///     tune: 200,
///     draws: 200,
///     seed: 1,
///     ..Sampler::default()
/// });
/// let fit = spec.fit(&panel).unwrap();
/// let held_out: Vec<bool> = panel.periods().iter().map(|&t| t == 2005).collect();
/// let rows = fit.account_posterior(&panel, Some(&held_out), 0.95, None).unwrap();
/// assert_eq!(rows.rows.len(), 12);
/// let cons = fit.conservative_rate(&panel, 0.95, Some(&held_out), None).unwrap();
/// assert!(cons.rate.iter().zip(&rows.rate.mean).all(|(q, m)| q > m));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct BayesLogisticCredibility {
    /// The joint model (family, blend, complement, designs, `ω`, priors,
    /// fixed parameters). Its bounds are not used.
    pub model: LogisticCredibility,
    /// NUTS settings.
    pub sampler: Sampler,
}

impl BayesLogisticCredibility {
    /// The model with the paper's sampler ([`BayesLogisticCredibility::paper_sampler`]).
    pub fn new(model: LogisticCredibility) -> Self {
        Self {
            model,
            sampler: Self::paper_sampler(),
        }
    }

    /// Morris (2026), Listing 2: the gamma likelihood with constant shape,
    /// arithmetic blend, complement `exp(α + β log E)`, `Z` on
    /// `log_lookback_exposure`, a decay rate per exposure tercile, `ω = 1`,
    /// the Listing 2 priors ([`LogisticCredibilityPriors::listing_2`]: no
    /// prior on the shape, where brms's default is `Gamma(0.01, 0.01)` on the
    /// shape), and [`BayesLogisticCredibility::paper_sampler`]. The panel
    /// needs three exposure bands.
    pub fn paper() -> Self {
        Self::new(
            LogisticCredibility::new()
                .decay_features(Some(FeatureDesign::exposure_bands(3)))
                .weight_exponent(1.0)
                .priors(LogisticCredibilityPriors::listing_2()),
        )
    }

    /// The paper's sampler: four chains of 1,000 warm-up and 1,000 kept
    /// draws (brms's `iter = 2000`), target acceptance 0.97, tree depth at
    /// most 10, seed 48.
    pub fn paper_sampler() -> Sampler {
        Sampler {
            chains: 4,
            tune: 1000,
            draws: 1000,
            seed: 48,
            target_accept: 0.97,
            max_depth: 10,
        }
    }

    /// The same model with other NUTS settings.
    pub fn sampler(mut self, sampler: Sampler) -> Self {
        self.sampler = sampler;
        self
    }

    /// Fits the model on the panel's estimation rows (training rows with
    /// positive exposure): the MAP fit of the unbounded model, then NUTS
    /// from it.
    ///
    /// Fails when a free complement, `Z` or decay coefficient has no prior
    /// (the posterior can then be improper: a decay that runs to `λ = 1` is
    /// a flat direction of the likelihood); when a free negative binomial
    /// size (`log_shape`, `log_shape.log_exposure`) has none (as the size
    /// grows the likelihood tends to the Poisson's, a positive constant, so
    /// a flat prior on it cannot be normalised; the gamma's and Tweedie's
    /// shapes may be left flat, their likelihoods vanishing at both ends);
    /// when the MAP fit, the chains' start, does not converge; on the errors
    /// of [`LogisticCredibility::fit`]; and when the sampler cannot start.
    pub fn fit(&self, panel: &ExperiencePanel) -> Result<BayesLogisticCredibilityFit> {
        self.sampler.validate()?;
        let model = self
            .model
            .clone()
            .bounds(LogisticCredibilityBounds::unbounded());
        let posterior = model.posterior(panel)?;
        let free_names = posterior.free_names();
        if free_names.is_empty() {
            return Err(Error::Data(
                "every parameter is fixed: there is nothing to sample".into(),
            ));
        }
        let negative_binomial = matches!(model.family, LikelihoodFamily::NegativeBinomial);
        for (&j, name) in posterior.free().iter().zip(&free_names) {
            if posterior.has_prior(j) {
                continue;
            }
            if !name.starts_with("log_shape") {
                return Err(Error::Data(format!(
                    "the Bayesian fit needs a prior on {name}: set the model's priors \
                     (LogisticCredibilityPriors::listing_2() is the paper's) or fix it; \
                     only the gamma's and Tweedie's dispersion may be left flat"
                )));
            }
            if negative_binomial {
                return Err(Error::Data(format!(
                    "the Bayesian negative binomial fit needs a proper prior on {name}: as the \
                     size grows the likelihood tends to the Poisson's, so a flat prior on the \
                     log size cannot be normalised; set a normal prior on it, a gamma prior on \
                     the size (LogisticCredibilityPriors::set_log_shape_gamma, as listing_2 \
                     does), or fix it"
                )));
            }
        }
        let map = model.fit(panel)?;
        if !map.converged() {
            return Err(Error::Data(format!(
                "the MAP fit, from which the chains start, did not converge (largest gradient \
                 component {:.3e} after {} iterations); raise the model's max_iterations or \
                 n_starts, or loosen its tolerance, and fit again",
                map.gradient_norm(),
                map.iterations()
            )));
        }
        let start: Vec<f64> = posterior.free().iter().map(|&j| map.params()[j]).collect();
        let draws = sample(&Density(&posterior), &start, self.sampler)?.with_names(free_names)?;
        let full: Vec<Vec<f64>> = (0..draws.n_draws())
            .map(|d| posterior.expand(draws.draw(d)))
            .collect();
        let pointwise: Vec<Vec<f64>> = full
            .par_iter()
            .map(|theta| posterior.pointwise_log_likelihood(theta))
            .collect::<Result<_>>()?;
        let n_obs = posterior.rows().len();
        let log_lik: Vec<f64> = pointwise.concat();
        if let Some(bad) = log_lik.iter().find(|v| !v.is_finite()) {
            return Err(Error::Data(format!(
                "a posterior draw gives a non-finite pointwise log-likelihood ({bad})"
            )));
        }
        let accounts = panel.accounts();
        let periods = panel.periods();
        let estimation = posterior
            .rows()
            .iter()
            .map(|&i| (accounts[i].clone(), periods[i]))
            .collect();
        let weights = posterior.weights().to_vec();
        let outcomes = posterior.scored_outcomes();
        let map_log_density = posterior.log_density(&start, None);
        let free = posterior.free().to_vec();
        let names = posterior.names().to_vec();
        let fixed: Vec<f64> = posterior.expand(&vec![0.0; free.len()]);
        Ok(BayesLogisticCredibilityFit {
            spec: self.clone(),
            model,
            map,
            map_log_density,
            draws,
            names,
            free,
            fixed,
            log_lik,
            n_obs,
            estimation,
            weights,
            outcomes,
        })
    }
}

/// The log posterior as the sampler wants it.
struct Density<'a, 'b>(&'a LogisticCredibilityPosterior<'b>);

impl LogDensity for Density<'_, '_> {
    fn dim(&self) -> usize {
        self.0.free().len()
    }

    fn log_density(&self, position: &[f64], gradient: &mut [f64]) -> Option<f64> {
        let v = self.0.log_density(position, Some(gradient));
        v.is_finite().then_some(v)
    }
}

/// An equal-tailed posterior interval of one parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterInterval {
    /// Parameter name (`lambda...` for a decay rate on its natural scale).
    pub name: String,
    /// Posterior mean.
    pub mean: f64,
    /// Posterior median.
    pub median: f64,
    /// Lower end, the `(1 - level) / 2` quantile.
    pub lower: f64,
    /// Upper end, the `(1 + level) / 2` quantile.
    pub upper: f64,
    /// Nominal coverage.
    pub level: f64,
}

/// Posterior means, standard deviations and equal-tailed intervals of one
/// per-row quantity, in the order of [`AccountPosterior::rows`].
#[derive(Debug, Clone, PartialEq)]
pub struct RowIntervals {
    /// Posterior mean (`NaN` where the quantity is undefined in a draw).
    pub mean: Vec<f64>,
    /// Posterior standard deviation.
    pub sd: Vec<f64>,
    /// The `(1 - level) / 2` quantile.
    pub lower: Vec<f64>,
    /// The `(1 + level) / 2` quantile.
    pub upper: Vec<f64>,
}

/// Each chosen row's posterior of the credibility weight, the decay rate and
/// the rate ([`BayesLogisticCredibilityFit::account_posterior`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AccountPosterior {
    /// Nominal coverage of the intervals.
    pub level: f64,
    /// The panel rows summarised.
    pub rows: Vec<usize>,
    /// Their accounts.
    pub accounts: Vec<String>,
    /// Their periods.
    pub periods: Vec<i64>,
    /// `Z` (0 in every draw for a row without history).
    pub z: RowIntervals,
    /// `λ` (1 without a decay design).
    pub decay: RowIntervals,
    /// The rate on the modelling scale.
    pub rate: RowIntervals,
    /// The rate on the absolute scale (times the calendar period mean of a
    /// normalised panel; the paper's scale).
    pub absolute_rate: RowIntervals,
    /// The rate at the posterior means of the parameters (the companion
    /// code's prediction), on the absolute scale.
    pub plug_in_absolute_rate: Vec<f64>,
}

/// The conservative rate `R*(q)`: the `q` quantile of each chosen row's
/// rate posterior ([`BayesLogisticCredibilityFit::conservative_rate`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ConservativeRate {
    /// The quantile level `q`.
    pub q: f64,
    /// The panel rows.
    pub rows: Vec<usize>,
    /// `R*(q)` on the modelling scale.
    pub rate: Vec<f64>,
    /// `R*(q)` on the absolute scale (the paper's).
    pub absolute_rate: Vec<f64>,
}

/// The sampler's health in one place.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerDiagnostics {
    /// Divergent transitions among the kept draws, per chain.
    pub divergences: Vec<usize>,
    /// The largest R̂ over the sampled parameters.
    pub max_rhat: f64,
    /// The smallest bulk ESS.
    pub min_ess_bulk: f64,
    /// The smallest tail ESS.
    pub min_ess_tail: f64,
    /// Kept draws over all chains.
    pub n_draws: usize,
}

/// The PSIS-LOO comparison of two fits on the same estimation rows
/// ([`BayesLogisticCredibilityFit::compare`]).
#[derive(Debug, Clone, PartialEq)]
pub struct LooComparison {
    /// `elpd(self) - elpd(other)`: positive when this fit predicts better.
    pub elpd_diff: f64,
    /// Standard error of the difference, `√(N Var(elpd_i,self - elpd_i,other))`.
    pub se: f64,
    /// `elpd_diff / se`, the paper's "LOO-CV ratio" (above about 2 suggests
    /// a real improvement).
    pub ratio: f64,
    /// Observations compared.
    pub n: usize,
}

/// A fitted [`BayesLogisticCredibility`].
#[derive(Debug, Clone)]
pub struct BayesLogisticCredibilityFit {
    spec: BayesLogisticCredibility,
    /// The unbounded model sampled.
    model: LogisticCredibility,
    map: LogisticCredibilityFit,
    map_log_density: f64,
    draws: PosteriorDraws,
    /// Every parameter's name (model order).
    names: Vec<String>,
    /// Indices of the free (sampled) parameters.
    free: Vec<usize>,
    /// The full vector with free entries 0 and fixed entries at their values.
    fixed: Vec<f64>,
    /// Weighted pointwise log-likelihood, draws × `n_obs`, row-major.
    log_lik: Vec<f64>,
    n_obs: usize,
    estimation: Vec<(String, i64)>,
    weights: Vec<f64>,
    /// The outcome each estimation row scores: its count (count
    /// families), otherwise its modelling-scale response.
    outcomes: Vec<f64>,
}

impl BayesLogisticCredibilityFit {
    /// The specification fitted.
    pub fn spec(&self) -> &BayesLogisticCredibility {
        &self.spec
    }

    /// The MAP fit the chains started from (the model with the same priors,
    /// unbounded): the posterior mode.
    pub fn map(&self) -> &LogisticCredibilityFit {
        &self.map
    }

    /// The log posterior (as sampled) at the MAP fit.
    pub fn map_log_density(&self) -> f64 {
        self.map_log_density
    }

    /// The posterior draws of the free parameters, on the model's scales.
    pub fn draws(&self) -> &PosteriorDraws {
        &self.draws
    }

    /// Every parameter's name, fixed ones included.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Names of the sampled parameters.
    pub fn free_names(&self) -> &[String] {
        self.draws.names()
    }

    /// Full parameter vector (model order) of draw `d`.
    pub fn params(&self, d: usize) -> Vec<f64> {
        let mut theta = self.fixed.clone();
        for (k, &j) in self.free.iter().enumerate() {
            theta[j] = self.draws.draw(d)[k];
        }
        theta
    }

    /// The posterior mean of every parameter (fixed ones at their values).
    pub fn posterior_mean(&self) -> Vec<f64> {
        let mut theta = self.fixed.clone();
        for (k, m) in self.draws.mean().into_iter().enumerate() {
            theta[self.free[k]] = m;
        }
        theta
    }

    /// Mean, sd, 5/50/95% quantiles, R̂ and bulk and tail ESS of each
    /// sampled parameter.
    pub fn summary(&self) -> Result<Vec<ParamSummary>> {
        self.draws.summary()
    }

    /// Divergent transitions over all chains.
    pub fn divergences(&self) -> usize {
        self.draws.divergences().iter().sum()
    }

    /// R̂, ESS and divergences in one place.
    pub fn diagnostics(&self) -> Result<SamplerDiagnostics> {
        let s = self.summary()?;
        let fold = |f: fn(&ParamSummary) -> f64, init: f64, pick: fn(f64, f64) -> f64| {
            s.iter().map(f).fold(init, pick)
        };
        Ok(SamplerDiagnostics {
            divergences: self.draws.divergences().to_vec(),
            max_rhat: fold(|p| p.rhat, f64::NEG_INFINITY, f64::max),
            min_ess_bulk: fold(|p| p.ess_bulk, f64::INFINITY, f64::min),
            min_ess_tail: fold(|p| p.ess_tail, f64::INFINITY, f64::min),
            n_draws: self.draws.n_draws(),
        })
    }

    /// Equal-tailed intervals of nominal coverage `level` for every sampled
    /// parameter on the model's scale, followed by the decay rates on their
    /// natural scale when the decay design has no continuous feature:
    /// `lambda` for an intercept (and the rows of a band not in the design),
    /// `lambda.band:<label>` for each band column, `logistic(intercept +
    /// band)`.
    pub fn intervals(&self, level: f64) -> Result<Vec<ParameterInterval>> {
        check_level(level)?;
        let mut out = Vec::new();
        for (k, name) in self.draws.names().iter().enumerate() {
            let values: Vec<f64> = (0..self.draws.n_draws())
                .map(|d| self.draws.draw(d)[k])
                .collect();
            out.push(interval(name.clone(), values, level));
        }
        if let Some((names, values)) = self.lambda_draws() {
            let m = names.len();
            for (g, name) in names.into_iter().enumerate() {
                let v: Vec<f64> = values.iter().skip(g).step_by(m).copied().collect();
                out.push(interval(name, v, level));
            }
        }
        Ok(out)
    }

    /// The decay rates' draws on their natural scale (names, then draws ×
    /// names row-major), when the decay design has only an intercept and
    /// band columns.
    fn lambda_draws(&self) -> Option<(Vec<String>, Vec<f64>)> {
        let decay: Vec<usize> = (0..self.names.len())
            .filter(|&j| self.names[j].starts_with("decay."))
            .collect();
        if decay.is_empty()
            || decay.iter().any(|&j| {
                !(self.names[j] == "decay.intercept" || self.names[j].starts_with("decay.band:"))
            })
        {
            return None;
        }
        let intercept = decay
            .iter()
            .copied()
            .find(|&j| self.names[j] == "decay.intercept");
        let bands: Vec<usize> = decay
            .iter()
            .copied()
            .filter(|&j| self.names[j].starts_with("decay.band:"))
            .collect();
        let mut names = Vec::new();
        if intercept.is_some() {
            names.push("lambda".to_string());
        }
        names.extend(
            bands
                .iter()
                .map(|&j| format!("lambda.{}", &self.names[j]["decay.".len()..])),
        );
        let mut values = Vec::with_capacity(self.draws.n_draws() * names.len());
        for d in 0..self.draws.n_draws() {
            let theta = self.params(d);
            let level = intercept.map_or(0.0, |j| theta[j]);
            if intercept.is_some() {
                values.push(logistic(level));
            }
            values.extend(bands.iter().map(|&j| logistic(level + theta[j])));
        }
        Some((names, values))
    }

    /// The decay rates' posterior draws on their natural scale, with the
    /// chains kept, when the decay design has only an intercept and band
    /// columns (see [`BayesLogisticCredibilityFit::intervals`]).
    pub fn decay_draws(&self) -> Option<PosteriorDraws> {
        let (names, values) = self.lambda_draws()?;
        let m = names.len();
        let per_chain = self.draws.draws_per_chain() * m;
        let chains: Vec<Vec<f64>> = values.chunks(per_chain).map(<[f64]>::to_vec).collect();
        PosteriorDraws::from_chains(names, chains, self.draws.divergences().to_vec()).ok()
    }

    /// The components of every row of `panel` at the posterior means of the
    /// parameters, the companion code's plug-in prediction. `panel` is the
    /// training panel or one built with its standardisation;
    /// `fixed_complement` as for [`LogisticCredibilityFit::predict`].
    pub fn plug_in(
        &self,
        panel: &ExperiencePanel,
        fixed_complement: Option<&[f64]>,
    ) -> Result<CredibilityComponents> {
        self.map.predict(panel, fixed_complement)?;
        self.model
            .components(panel, &self.posterior_mean(), fixed_complement)
    }

    /// The chosen rows (all when `rows` is `None`), checked.
    fn chosen(&self, panel: &ExperiencePanel, rows: Option<&[bool]>) -> Result<Vec<usize>> {
        let n = panel.n_rows();
        match rows {
            None => Ok((0..n).collect()),
            Some(mask) if mask.len() == n => Ok((0..n).filter(|&i| mask[i]).collect()),
            Some(mask) => Err(Error::Data(format!(
                "rows has {} entries for a panel of {n} rows",
                mask.len()
            ))),
        }
    }

    /// For every draw, `K` values per chosen row: draws × rows × `K`,
    /// row-major, computed in parallel over draws.
    fn row_draws<const K: usize>(
        &self,
        panel: &ExperiencePanel,
        rows: &[usize],
        fixed_complement: Option<&[f64]>,
        f: impl Fn(&CredibilityComponents, usize, &[f64]) -> [f64; K] + Sync,
    ) -> Result<Vec<f64>> {
        // The MAP fit checks that the panel matches the training
        // standardisation, lags and calendar normalisation.
        self.map.predict(panel, fixed_complement)?;
        let per: Vec<Vec<f64>> = (0..self.draws.n_draws())
            .into_par_iter()
            .map(|d| {
                let theta = self.params(d);
                let c = self.model.components(panel, &theta, fixed_complement)?;
                let mut out = Vec::with_capacity(rows.len() * K);
                for &i in rows {
                    out.extend(f(&c, i, &theta));
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
        Ok(per.concat())
    }

    /// Each chosen row's posterior of `Z`, `λ`, the rate and the absolute
    /// rate, with means, standard deviations and equal-tailed intervals of
    /// nominal coverage `level`, and the plug-in rate at the posterior mean
    /// parameters. `rows` selects panel rows (all when `None`); `panel` is
    /// the training panel or one built with its standardisation.
    pub fn account_posterior(
        &self,
        panel: &ExperiencePanel,
        rows: Option<&[bool]>,
        level: f64,
        fixed_complement: Option<&[f64]>,
    ) -> Result<AccountPosterior> {
        check_level(level)?;
        let chosen = self.chosen(panel, rows)?;
        let values = self.row_draws::<4>(panel, &chosen, fixed_complement, |c, i, _| {
            [c.z[i], c.decay[i], c.rate[i], c.absolute_rate[i]]
        })?;
        let r = chosen.len();
        let s = self.draws.n_draws();
        let column = |q: usize| -> RowIntervals {
            let per_row: Vec<(f64, f64, f64, f64)> = (0..r)
                .into_par_iter()
                .map(|k| {
                    let v: Vec<f64> = (0..s).map(|d| values[(d * r + k) * 4 + q]).collect();
                    row_summary(v, level)
                })
                .collect();
            RowIntervals {
                mean: per_row.iter().map(|x| x.0).collect(),
                sd: per_row.iter().map(|x| x.1).collect(),
                lower: per_row.iter().map(|x| x.2).collect(),
                upper: per_row.iter().map(|x| x.3).collect(),
            }
        };
        let plug = self.plug_in(panel, fixed_complement)?;
        Ok(AccountPosterior {
            level,
            accounts: chosen
                .iter()
                .map(|&i| panel.accounts()[i].clone())
                .collect(),
            periods: chosen.iter().map(|&i| panel.periods()[i]).collect(),
            z: column(0),
            decay: column(1),
            rate: column(2),
            absolute_rate: column(3),
            plug_in_absolute_rate: chosen.iter().map(|&i| plug.absolute_rate[i]).collect(),
            rows: chosen,
        })
    }

    /// The conservative rate `R*(q)` of each chosen row (Morris 2026,
    /// equation 9): the `q` quantile of the posterior of its rate (`q =
    /// 0.95` in the paper), on the modelling and absolute scales. Parameter
    /// uncertainty only: no process variation (that is the predictive).
    pub fn conservative_rate(
        &self,
        panel: &ExperiencePanel,
        q: f64,
        rows: Option<&[bool]>,
        fixed_complement: Option<&[f64]>,
    ) -> Result<ConservativeRate> {
        if !(q > 0.0 && q < 1.0) {
            return Err(Error::InvalidParameter {
                name: "q",
                value: q,
                reason: "must lie in (0, 1)",
            });
        }
        let chosen = self.chosen(panel, rows)?;
        let values = self.row_draws::<2>(panel, &chosen, fixed_complement, |c, i, _| {
            [c.rate[i], c.absolute_rate[i]]
        })?;
        let r = chosen.len();
        let s = self.draws.n_draws();
        let quantile_of = |q_col: usize| -> Vec<f64> {
            (0..r)
                .into_par_iter()
                .map(|k| {
                    let v: Vec<f64> = (0..s).map(|d| values[(d * r + k) * 2 + q_col]).collect();
                    sorted_quantile(v, q)
                })
                .collect()
        };
        Ok(ConservativeRate {
            q,
            rate: quantile_of(0),
            absolute_rate: quantile_of(1),
            rows: chosen,
        })
    }

    /// Each chosen row's predictive distribution's parameters per draw:
    /// draws × rows × (mean, dispersion), with the observations.
    fn predictive_parameters(
        &self,
        panel: &ExperiencePanel,
        rows: &[usize],
        fixed_complement: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let family = self.model.family;
        let shape_index = self.names.iter().position(|n| n == "log_shape");
        let slope_index = self
            .names
            .iter()
            .position(|n| n == "log_shape.log_exposure");
        let centre = panel.standardization().log_exposure.mean;
        let exposure = panel.exposure();
        let period_mean = panel.row_period_means();
        self.row_draws::<2>(panel, rows, fixed_complement, move |c, i, theta| {
            let e = exposure[i];
            let rate = c.rate[i];
            let ls = shape_index.map_or(f64::NAN, |s| {
                theta[s] + slope_index.map_or(0.0, |k| theta[k] * (e.ln() - centre))
            });
            let mean = if family.is_count() {
                e * period_mean[i] * rate
            } else {
                rate
            };
            [mean, ls]
        })
    }

    /// The observed target of each chosen row: the response, or the count
    /// for the count families.
    fn observed(&self, panel: &ExperiencePanel, rows: &[usize]) -> Vec<f64> {
        let counts = panel.counts();
        rows.iter()
            .map(|&i| {
                if self.model.family.is_count() {
                    counts.map_or(f64::NAN, |c| c[i])
                } else {
                    panel.response()[i]
                }
            })
            .collect()
    }

    /// The posterior predictive distribution of each chosen row's outcome
    /// (the response on the modelling scale for the gamma and Tweedie, the
    /// claim count for the count families), with parameter and process
    /// uncertainty: simulation `k` picks a posterior draw uniformly with
    /// stream `k` of `seed`, then draws every chosen row's outcome given
    /// it by inversion (so the rows share the draw). Components are keyed
    /// by account and period. A row without positive exposure or a
    /// positive finite mean gives `NaN`.
    pub fn predictive(
        &self,
        panel: &ExperiencePanel,
        rows: Option<&[bool]>,
        n_sims: usize,
        seed: u64,
        fixed_complement: Option<&[f64]>,
    ) -> Result<PredictiveDistribution> {
        let chosen = self.chosen(panel, rows)?;
        if chosen.is_empty() {
            return Err(Error::Data("no rows chosen for the predictive".into()));
        }
        let params = self.predictive_parameters(panel, &chosen, fixed_complement)?;
        let r = chosen.len();
        let total = self.draws.n_draws();
        let family = self.model.family;
        let exposure: Vec<f64> = chosen.iter().map(|&i| panel.exposure()[i]).collect();
        let components = chosen
            .iter()
            .map(|&i| {
                vec![
                    KeyValue::from(panel.accounts()[i].as_str()),
                    KeyValue::from(panel.periods()[i]),
                ]
            })
            .collect();
        let provenance = Provenance::new("prospicio_bayes::credibility::BayesLogisticCredibility")
            .param("family", family.name())
            .param("posterior_draws", total)
            .param("posterior_seed", self.spec.sampler.seed);
        PredictiveDistribution::simulate(
            vec!["account".into(), "period".into()],
            components,
            n_sims,
            seed,
            provenance,
            |rng, out| {
                let d = ((rng.next_open01() * total as f64) as usize).min(total - 1);
                for k in 0..r {
                    let at = (d * r + k) * 2;
                    out[k] = row_draw(family, exposure[k], params[at], params[at + 1], rng);
                }
            },
        )
    }

    /// Each row's posterior predictive interval of nominal coverage `level`
    /// (equal-tailed), from one outcome per posterior draw (row `i` draws
    /// with stream `i` of `seed`; type 7 quantiles of the outcomes, or for
    /// counts the inverse of their empirical distribution function, so the
    /// ends are counts), with the posterior predictive mean, the
    /// posterior mean shape and the observation; the plug-in intervals of
    /// [`LogisticCredibilityFit::predictive`] with parameter uncertainty
    /// added (the paper's Tier 3). Rows without positive exposure or a
    /// positive finite mean in some draw have `NaN`.
    pub fn predictive_intervals(
        &self,
        panel: &ExperiencePanel,
        level: f64,
        seed: u64,
        fixed_complement: Option<&[f64]>,
    ) -> Result<PredictiveIntervals> {
        check_level(level)?;
        let rows: Vec<usize> = (0..panel.n_rows()).collect();
        let params = self.predictive_parameters(panel, &rows, fixed_complement)?;
        let r = rows.len();
        let s = self.draws.n_draws();
        let family = self.model.family;
        let (lo_q, hi_q) = ((1.0 - level) / 2.0, (1.0 + level) / 2.0);
        let per_row: Vec<[f64; 4]> = rows
            .par_iter()
            .map(|&i| {
                let e = panel.exposure()[i];
                let mut rng = StreamRng::new(seed, i as u64);
                let mut outcomes = Vec::with_capacity(s);
                let (mut mean, mut shape) = (0.0, 0.0);
                for d in 0..s {
                    let at = (d * r + i) * 2;
                    let y = row_draw(family, e, params[at], params[at + 1], &mut rng);
                    if y.is_nan() {
                        return [f64::NAN; 4];
                    }
                    outcomes.push(y);
                    mean += params[at] / s as f64;
                    shape += params[at + 1].exp() / s as f64;
                }
                outcomes.sort_by(f64::total_cmp);
                // A count's interval ends are counts: the inverse of the
                // empirical distribution function (type 1, with R's
                // four-ulp fuzz, so `(1 - 0.95) / 2 * 4000`, which rounds
                // to just above 100, takes the 100th value), not type 7's
                // interpolation.
                let q = |p: f64| {
                    if family.is_count() {
                        quantile_type1_sorted(&outcomes, p).unwrap_or(f64::NAN)
                    } else {
                        sorted_quantile_presorted(&outcomes, p)
                    }
                };
                [
                    mean,
                    if family.has_dispersion() {
                        shape
                    } else {
                        f64::NAN
                    },
                    q(lo_q),
                    q(hi_q),
                ]
            })
            .collect();
        Ok(PredictiveIntervals {
            level,
            target: if family.is_count() {
                "count"
            } else {
                "response"
            },
            mean: per_row.iter().map(|x| x[0]).collect(),
            shape: per_row.iter().map(|x| x[1]).collect(),
            lower: per_row.iter().map(|x| x[2]).collect(),
            upper: per_row.iter().map(|x| x[3]).collect(),
            observed: self.observed(panel, &rows),
        })
    }

    /// Empirical coverage of the posterior predictive intervals
    /// ([`BayesLogisticCredibilityFit::predictive_intervals`]) on the rows
    /// where `rows` is true (the held-out rows, typically), overall and by
    /// the panel's exposure bands, as [`LogisticCredibilityFit::coverage`]
    /// counts it: a row counts when its interval and observation are
    /// defined, and is covered when `lower ≤ observed ≤ upper`.
    pub fn coverage(
        &self,
        panel: &ExperiencePanel,
        rows: &[bool],
        level: f64,
        seed: u64,
        fixed_complement: Option<&[f64]>,
    ) -> Result<PredictiveCoverage> {
        if rows.len() != panel.n_rows() {
            return Err(Error::Data(format!(
                "rows has {} entries for a panel of {} rows",
                rows.len(),
                panel.n_rows()
            )));
        }
        let p = self.predictive_intervals(panel, level, seed, fixed_complement)?;
        let labels = &panel.standardization().exposure_band_names;
        let bands = panel.exposure_band_indices();
        let mut tally = vec![(0usize, 0usize); labels.len()];
        let (mut n, mut covered) = (0usize, 0usize);
        for i in 0..panel.n_rows() {
            let (lo, hi, y) = (p.lower[i], p.upper[i], p.observed[i]);
            if !rows[i] || lo.is_nan() || hi.is_nan() || y.is_nan() {
                continue;
            }
            let hit = lo <= y && y <= hi;
            n += 1;
            covered += usize::from(hit);
            if let Some(b) = bands[i] {
                tally[b].0 += 1;
                tally[b].1 += usize::from(hit);
            }
        }
        let rate = |c: usize, n: usize| {
            if n == 0 {
                f64::NAN
            } else {
                c as f64 / n as f64
            }
        };
        Ok(PredictiveCoverage {
            level,
            n,
            covered,
            rate: rate(covered, n),
            bands: labels
                .iter()
                .zip(&tally)
                .map(|(band, &(n, c))| BandCoverage {
                    band: band.clone(),
                    n,
                    covered: c,
                    rate: rate(c, n),
                })
                .collect(),
        })
    }

    /// The weighted pointwise log-likelihood `w_it ln f(y_it | θ_s)` of the
    /// estimation rows, draws × observations row-major (chain-major), and
    /// the number of observations.
    pub fn log_likelihood(&self) -> (&[f64], usize) {
        (&self.log_lik, self.n_obs)
    }

    /// The estimation rows by account and period, in the order of the
    /// pointwise log-likelihood.
    pub fn estimation_rows(&self) -> &[(String, i64)] {
        &self.estimation
    }

    /// PSIS-LOO on the weighted pointwise log-likelihood, with each
    /// observation's relative efficiency from the chains (as R's
    /// `loo(log_lik, r_eff = relative_eff(exp(log_lik), chain_id))`).
    /// Observation-level LOO on a panel leaves one account-year out while the
    /// account's other years stay in, so it is optimistic (Morris 2026,
    /// Section 2.2).
    pub fn loo(&self) -> Result<Loo> {
        let r_eff = self.draws.relative_efficiency(&self.log_lik, self.n_obs)?;
        crate::elpd::loo(&self.log_lik, self.n_obs, Some(&r_eff))
    }

    /// The PSIS-LOO comparison of this fit with `other` (the paper's ELPD
    /// difference over its standard error). Both fits must score the same
    /// kind of outcome (the ratio's density for the gamma and Tweedie, the
    /// count's probability for the count families; the two differ by the
    /// Jacobian `ln(E m_t)` of each row), have the same estimation rows,
    /// matched by account and period in any order, the same observed
    /// outcomes on them (the counts, or the responses on the modelling
    /// scale, so a rescaled or differently normalised response is refused),
    /// and the same case weights, so the pointwise terms are densities of
    /// the same data under the same pseudo-likelihood. Fits that differ only
    /// in their designs, blend, complement, priors or family within a kind
    /// compare.
    pub fn compare(&self, other: &Self) -> Result<LooComparison> {
        if self.model.family.is_count() != other.model.family.is_count() {
            return Err(Error::Data(format!(
                "a {} fit and a {} fit score different outcomes (a count's probability against                  the ratio's density); LOO compares fits of the same outcome",
                self.model.family.name(),
                other.model.family.name()
            )));
        }
        let order = |f: &Self| {
            let mut idx: Vec<usize> = (0..f.n_obs).collect();
            idx.sort_by(|&a, &b| f.estimation[a].cmp(&f.estimation[b]));
            idx
        };
        let (ia, ib) = (order(self), order(other));
        if self.n_obs != other.n_obs
            || ia
                .iter()
                .zip(&ib)
                .any(|(&a, &b)| self.estimation[a] != other.estimation[b])
        {
            return Err(Error::Data(
                "the fits have different estimation rows; LOO compares fits of the same rows"
                    .into(),
            ));
        }
        // Normalising or reordering can round a ratio or a weight. Compare
        // on its own scale, including near zero. Counts are observed integers.
        let same_relative =
            |x: f64, y: f64| x == y || (x - y).abs() / x.abs().max(y.abs()) <= 1e-12;
        let same_outcome = |a: usize, b: usize| {
            let (x, y) = (self.outcomes[a], other.outcomes[b]);
            if self.model.family.is_count() {
                x == y
            } else {
                same_relative(x, y)
            }
        };
        if let Some((&a, &b)) = ia.iter().zip(&ib).find(|&(&a, &b)| !same_outcome(a, b)) {
            let n = ia
                .iter()
                .zip(&ib)
                .filter(|&(&a, &b)| !same_outcome(a, b))
                .count();
            let (account, period) = &self.estimation[a];
            return Err(Error::Data(format!(
                "the fits score different outcomes on {n} of {} estimation rows (account \
                 {account}, period {period}: {} against {}); LOO compares fits of the same data",
                self.n_obs, self.outcomes[a], other.outcomes[b]
            )));
        }
        if ia
            .iter()
            .zip(&ib)
            .any(|(&a, &b)| !same_relative(self.weights[a], other.weights[b]))
        {
            return Err(Error::Data(
                "the fits have different case weights (another ω), so their weighted pointwise \
                 log-likelihoods are not comparable"
                    .into(),
            ));
        }
        let (a, b) = (self.loo()?, other.loo()?);
        let diff: Vec<f64> = ia
            .iter()
            .zip(&ib)
            .map(|(&i, &j)| a.estimate.pointwise[i] - b.estimate.pointwise[j])
            .collect();
        let n = diff.len();
        let sum: f64 = diff.iter().sum();
        let mean = sum / n as f64;
        let var = diff.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
        let se = (n as f64 * var).sqrt();
        Ok(LooComparison {
            elpd_diff: sum,
            se,
            ratio: sum / se,
            n,
        })
    }
}

fn check_level(level: f64) -> Result<()> {
    if !(level > 0.0 && level < 1.0) {
        return Err(Error::InvalidParameter {
            name: "level",
            value: level,
            reason: "must lie in (0, 1)",
        });
    }
    Ok(())
}

fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Type 7 quantile of unsorted values (`NaN` if any is `NaN`).
fn sorted_quantile(mut v: Vec<f64>, q: f64) -> f64 {
    if v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    sorted_quantile_presorted(&v, q)
}

fn sorted_quantile_presorted(sorted: &[f64], q: f64) -> f64 {
    prospicio_prob::risk::var_linear_sorted(sorted, q).unwrap_or(f64::NAN)
}

/// Mean, sd, lower and upper equal-tailed quantiles (`NaN` throughout if
/// any value is `NaN`).
fn row_summary(mut v: Vec<f64>, level: f64) -> (f64, f64, f64, f64) {
    if v.is_empty() || v.iter().any(|x| x.is_nan()) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let sd = if v.len() > 1 {
        (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
    } else {
        f64::NAN
    };
    v.sort_by(f64::total_cmp);
    (
        mean,
        sd,
        sorted_quantile_presorted(&v, (1.0 - level) / 2.0),
        sorted_quantile_presorted(&v, (1.0 + level) / 2.0),
    )
}

fn interval(name: String, mut values: Vec<f64>, level: f64) -> ParameterInterval {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.sort_by(f64::total_cmp);
    ParameterInterval {
        name,
        mean,
        median: sorted_quantile_presorted(&values, 0.5),
        lower: sorted_quantile_presorted(&values, (1.0 - level) / 2.0),
        upper: sorted_quantile_presorted(&values, (1.0 + level) / 2.0),
        level,
    }
}

/// One outcome of a row given its predictive mean and log shape, by
/// inversion of one uniform from `rng` (`NaN` when the row has no
/// distribution).
fn row_draw(
    family: LikelihoodFamily,
    exposure: f64,
    mean: f64,
    ls: f64,
    rng: &mut StreamRng,
) -> f64 {
    let u = rng.next_open01();
    if !(exposure > 0.0 && mean.is_finite() && mean > 0.0) {
        return f64::NAN;
    }
    let value = match family {
        LikelihoodFamily::Gamma => {
            let shape = ls.exp();
            Gamma::new(shape, mean / shape).and_then(|d| d.quantile(u))
        }
        LikelihoodFamily::Tweedie { power } => {
            Tweedie::new(mean, (-ls).exp(), power).and_then(|d| d.quantile(u))
        }
        LikelihoodFamily::Poisson => Poisson::new(mean)
            .and_then(|d| d.quantile(u))
            .map(|k| k as f64),
        LikelihoodFamily::NegativeBinomial => {
            let shape = ls.exp();
            NegativeBinomial::new(shape, mean / shape)
                .and_then(|d| d.quantile(u))
                .map(|k| k as f64)
        }
    };
    value.unwrap_or(f64::NAN)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prospicio_glm::logistic_credibility::{
        CalendarNormalization, Dispersion, ExperienceInput, ExperiencePanelOptions, NormalPrior,
    };

    /// `n` accounts over eight years (the last held out), gamma-like ratios
    /// from a fixed stream: an account effect shrunk by exposure, plus noise.
    fn panel(n: usize, seed: u64) -> ExperiencePanel {
        let mut rng = StreamRng::new(seed, 0);
        let (mut acc, mut per, mut expo, mut ratio, mut train) =
            (vec![], vec![], vec![], vec![], vec![]);
        for a in 0..n {
            let size = (1.5 + 1.2 * (rng.next_open01() - 0.5)).exp() * 10.0;
            let effect = 0.25 * (rng.next_open01() - 0.5);
            for t in 0..8 {
                let noise = 0.6 / size.sqrt() * (rng.next_open01() - 0.5);
                acc.push(format!("A{a:02}"));
                per.push(2000 + t);
                expo.push(size * (1.0 + 0.1 * (rng.next_open01() - 0.5)));
                ratio.push((0.6 + effect + noise).max(0.05));
                train.push(t < 7);
            }
        }
        ExperiencePanel::new(
            &acc,
            &per,
            &expo,
            &ratio,
            ExperienceInput::Ratio,
            &train,
            ExperiencePanelOptions::new().max_lags(4).exposure_bands(3),
        )
        .unwrap()
    }

    fn small() -> Sampler {
        Sampler {
            chains: 2,
            tune: 150,
            draws: 150,
            seed: 3,
            target_accept: 0.9,
            max_depth: 8,
        }
    }

    fn model() -> LogisticCredibility {
        LogisticCredibility::new()
            .decay_features(Some(FeatureDesign::exposure_bands(3)))
            .priors(LogisticCredibilityPriors::listing_2())
    }

    /// The reviewer's count fixture: nine accounts of six periods,
    /// exposure `2 + a`, counts `(7 i + 2 a) mod 4` (row `i`, account `a`),
    /// the last period held out.
    fn count_panel() -> ExperiencePanel {
        let (mut acc, mut per, mut expo, mut counts, mut train) =
            (vec![], vec![], vec![], vec![], vec![]);
        for i in 0..54usize {
            let a = i / 6;
            acc.push(format!("A{a}"));
            per.push(2000 + (i % 6) as i64);
            expo.push(2.0 + a as f64);
            counts.push(((7 * i + 2 * a) % 4) as f64);
            train.push(i % 6 < 5);
        }
        ExperiencePanel::new(
            &acc,
            &per,
            &expo,
            &counts,
            ExperienceInput::Count,
            &train,
            ExperiencePanelOptions::new().max_lags(3),
        )
        .unwrap()
    }

    /// The panel of [`panel`] with its rows in reverse order, or every
    /// ratio scaled, or calendar-normalised.
    fn variant(
        n: usize,
        seed: u64,
        reverse: bool,
        scale: f64,
        cal: CalendarNormalization,
    ) -> ExperiencePanel {
        let base = panel(n, seed);
        let mut idx: Vec<usize> = (0..base.n_rows()).collect();
        if reverse {
            idx.reverse();
        }
        let pick = |v: &[f64]| idx.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let acc: Vec<String> = idx.iter().map(|&i| base.accounts()[i].clone()).collect();
        let per: Vec<i64> = idx.iter().map(|&i| base.periods()[i]).collect();
        let train: Vec<bool> = idx.iter().map(|&i| base.is_train()[i]).collect();
        let ratio: Vec<f64> = pick(base.raw_ratios()).iter().map(|r| r * scale).collect();
        ExperiencePanel::new(
            &acc,
            &per,
            &pick(base.exposure()),
            &ratio,
            ExperienceInput::Ratio,
            &train,
            ExperiencePanelOptions::new()
                .max_lags(4)
                .exposure_bands(3)
                .calendar_normalization(cal),
        )
        .unwrap()
    }

    #[test]
    fn the_density_is_the_glm_log_posterior() {
        let p = panel(24, 1);
        for m in [
            model(),
            model().dispersion(Dispersion::ByExposure),
            model()
                .weight_exponent(0.0)
                .fix("z.log_lookback_exposure", 0.2),
        ] {
            let m = m.bounds(LogisticCredibilityBounds::unbounded());
            let post = m.posterior(&p).unwrap();
            let k = post.free().len();
            let x0: Vec<f64> = (0..k).map(|j| 0.1 * j as f64 - 0.3).collect();
            let x1: Vec<f64> = (0..k).map(|j| -0.05 * j as f64 + 0.2).collect();
            let lp = |x: &[f64]| {
                let theta = post.expand(x);
                m.log_likelihood(&p, &theta).unwrap() + post.log_prior(&theta).unwrap()
            };
            let d = post.log_density(&x1, None) - post.log_density(&x0, None);
            assert!(
                (d - (lp(&x1) - lp(&x0))).abs() < 1e-9 * (1.0 + d.abs()),
                "{d}"
            );
            // The pointwise terms sum to the log-likelihood.
            let theta = post.expand(&x0);
            let sum: f64 = post.pointwise_log_likelihood(&theta).unwrap().iter().sum();
            assert!((sum - post.log_likelihood(&theta).unwrap()).abs() < 1e-9 * (1.0 + sum.abs()));
            // The gradient against central differences.
            let mut g = vec![0.0; k];
            let density = Density(&post);
            density.log_density(&x0, &mut g).unwrap();
            for j in 0..k {
                let h = 1e-6;
                let (mut a, mut b) = (x0.clone(), x0.clone());
                a[j] += h;
                b[j] -= h;
                let fd = (post.log_density(&a, None) - post.log_density(&b, None)) / (2.0 * h);
                assert!(
                    (g[j] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                    "{j}: {} {fd}",
                    g[j]
                );
            }
        }
    }

    #[test]
    fn it_needs_priors_on_everything_but_the_dispersion() {
        let p = panel(12, 2);
        let flat = BayesLogisticCredibility::new(LogisticCredibility::new()).sampler(small());
        let err = flat.fit(&p).unwrap_err().to_string();
        assert!(
            err.contains("needs a prior on complement.intercept"),
            "{err}"
        );
        // A missing class prior can be covered by an override or by fixing.
        let mut priors = LogisticCredibilityPriors::listing_2();
        priors.decay_level = None;
        let partial =
            BayesLogisticCredibility::new(model().priors(priors.clone())).sampler(small());
        assert!(
            partial
                .fit(&p)
                .unwrap_err()
                .to_string()
                .contains("decay.band:")
        );
        let mut covered = model().priors(priors);
        for band in ["Small", "Mid", "Large"] {
            covered = covered.fix(&format!("decay.band:{band}"), 0.0);
        }
        let fit = BayesLogisticCredibility::new(covered)
            .sampler(small())
            .fit(&p)
            .expect("fixed decay coefficients do not need priors");
        assert!(fit.map().converged());
        let paper = BayesLogisticCredibility::paper();
        assert_eq!(paper.sampler.target_accept, 0.97);
        assert_eq!(paper.sampler.seed, 48);
        assert_eq!(paper.model.priors, LogisticCredibilityPriors::listing_2());
    }

    #[test]
    fn a_fit_replays_from_its_seed_and_starts_at_the_mode() {
        let p = panel(20, 4);
        let spec = BayesLogisticCredibility::new(model()).sampler(small());
        let a = spec.fit(&p).unwrap();
        let b = spec.fit(&p).unwrap();
        assert_eq!(a.draws(), b.draws());
        assert_eq!(a.log_likelihood().0, b.log_likelihood().0);
        assert!(a.map().converged());
        // The start is the mode of the density sampled: no draw is higher.
        let model = a
            .spec()
            .model
            .clone()
            .bounds(LogisticCredibilityBounds::unbounded());
        let post = model.posterior(&p).unwrap();
        for d in 0..a.draws().n_draws() {
            assert!(post.log_density(a.draws().draw(d), None) <= a.map_log_density() + 1e-9);
        }
        // Outputs line up with the panel.
        let held: Vec<bool> = p.periods().iter().map(|&t| t == 2007).collect();
        let acc = a.account_posterior(&p, Some(&held), 0.9, None).unwrap();
        assert_eq!(acc.rows.len(), 20);
        for k in 0..20 {
            assert!(acc.z.lower[k] <= acc.z.mean[k] && acc.z.mean[k] <= acc.z.upper[k]);
            assert!(acc.rate.lower[k] < acc.rate.upper[k]);
        }
        let cons = a.conservative_rate(&p, 0.95, Some(&held), None).unwrap();
        assert!(cons.rate.iter().zip(&acc.rate.upper).all(|(c, u)| c <= u));
        let pd = a.predictive(&p, Some(&held), 500, 9, None).unwrap();
        assert_eq!(pd.n_sims(), 500);
        let iv = a.predictive_intervals(&p, 0.9, 5, None).unwrap();
        let plug = a.map().predictive(&p, 0.9, None).unwrap();
        // Parameter uncertainty widens the interval on average.
        let width = |l: &[f64], u: &[f64]| -> f64 {
            held.iter()
                .enumerate()
                .filter(|(_, h)| **h)
                .map(|(i, _)| u[i] - l[i])
                .sum()
        };
        assert!(width(&iv.lower, &iv.upper) > width(&plug.lower, &plug.upper));
        let cov = a.coverage(&p, &held, 0.9, 5, None).unwrap();
        assert_eq!(cov.n, 20);
        assert!(a.loo().is_ok());
        let cmp = a.compare(&b).unwrap();
        assert_eq!(cmp.elpd_diff, 0.0);
        // Other weights are not comparable.
        let c = BayesLogisticCredibility::new(model.clone().weight_exponent(0.0))
            .sampler(small())
            .fit(&p);
        assert!(
            a.compare(&c.unwrap())
                .unwrap_err()
                .to_string()
                .contains("case weights")
        );
        assert!(a.decay_draws().unwrap().names()[0].starts_with("lambda.band:"));
        assert!(
            a.account_posterior(&p, Some(&held[1..]), 0.9, None)
                .is_err()
        );
        assert!(a.conservative_rate(&p, 1.0, None, None).is_err());
    }

    #[test]
    fn count_families_predict_counts() {
        let mut rng = StreamRng::new(9, 0);
        let (mut acc, mut per, mut expo, mut counts, mut train) =
            (vec![], vec![], vec![], vec![], vec![]);
        for a in 0..15 {
            let e = 5.0 + a as f64;
            for t in 0..6 {
                let mean = 0.3 * e;
                // Poisson by inversion.
                let u = rng.next_open01();
                let (mut k, mut p, mut c) = (0.0, (-mean).exp(), (-mean).exp());
                while c < u {
                    k += 1.0;
                    p *= mean / k;
                    c += p;
                }
                acc.push(format!("C{a}"));
                per.push(t);
                expo.push(e);
                counts.push(k);
                train.push(t < 5);
            }
        }
        let p = ExperiencePanel::new(
            &acc,
            &per,
            &expo,
            &counts,
            ExperienceInput::Count,
            &train,
            ExperiencePanelOptions::new().max_lags(3),
        )
        .unwrap();
        let mut priors = LogisticCredibilityPriors::listing_2();
        priors.complement_intercept = Some(NormalPrior::new(-1.0, 1.0));
        let mut fits = Vec::new();
        for family in [
            LikelihoodFamily::Poisson,
            LikelihoodFamily::NegativeBinomial,
        ] {
            let m = LogisticCredibility::new()
                .family(family)
                .priors(priors.clone());
            let fit = BayesLogisticCredibility::new(m)
                .sampler(small())
                .fit(&p)
                .unwrap();
            for level in [0.9, 0.95] {
                let iv = fit.predictive_intervals(&p, level, 1, None).unwrap();
                assert_eq!(iv.target, "count");
                for i in 0..p.n_rows() {
                    assert_eq!(iv.lower[i], iv.lower[i].round());
                    assert_eq!(iv.upper[i], iv.upper[i].round());
                    assert!(iv.lower[i] <= iv.upper[i]);
                }
            }
            fits.push(fit);
        }
        // Two count families score the same outcome; a Tweedie on the
        // ratio at unit weights (ω = 0) has the same rows and weights but
        // scores the ratio's density, so LOO refuses to compare them.
        assert!(fits[0].compare(&fits[1]).is_ok());
        let tweedie = BayesLogisticCredibility::new(
            LogisticCredibility::new()
                .family(LikelihoodFamily::Tweedie { power: 1.5 })
                .weight_exponent(0.0)
                .priors(priors),
        )
        .sampler(small())
        .fit(&p)
        .unwrap();
        let err = tweedie.compare(&fits[0]).unwrap_err().to_string();
        assert!(err.contains("different outcomes"), "{err}");
    }

    #[test]
    fn a_free_negative_binomial_size_needs_a_proper_prior() {
        let p = count_panel();
        let mut flat = LogisticCredibilityPriors::listing_2();
        flat.set_log_shape_gamma(None);
        let nb = |priors: LogisticCredibilityPriors| {
            LogisticCredibility::new()
                .family(LikelihoodFamily::NegativeBinomial)
                .priors(priors)
        };
        let fit =
            |m: LogisticCredibility| BayesLogisticCredibility::new(m).sampler(small()).fit(&p);
        // No priors at all: refused on the first coefficient.
        let err = fit(nb(LogisticCredibilityPriors::none()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("needs a prior on complement.intercept"),
            "{err}"
        );
        // Priors on the coefficients, none on the size: refused before NUTS.
        let err = fit(nb(flat.clone())).unwrap_err().to_string();
        assert!(err.contains("proper prior on log_shape"), "{err}");
        // Under dispersion by exposure the size slope needs one too.
        let mut shape_only = flat.clone();
        shape_only.set("log_shape", Some(NormalPrior::new(1.0, 1.0)));
        let err = fit(nb(shape_only.clone()).dispersion(Dispersion::ByExposure))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("proper prior on log_shape.log_exposure"),
            "{err}"
        );
        // A proper prior on the size, normal or gamma, or a fixed size, samples.
        let mut gamma = flat.clone();
        gamma.set_log_shape_gamma(Some((2.0, 0.5)));
        for m in [
            nb(shape_only),
            nb(gamma),
            nb(flat.clone()).fix("log_shape", 1.0),
        ] {
            let f = fit(m).unwrap();
            assert!(f.diagnostics().unwrap().max_rhat.is_finite());
        }
        // The gamma and Tweedie shapes may stay flat; the Poisson has none.
        let mut gamma_flat = LogisticCredibilityPriors::listing_2();
        gamma_flat.set_log_shape_gamma(None);
        BayesLogisticCredibility::new(model().priors(gamma_flat))
            .sampler(small())
            .fit(&panel(24, 1))
            .unwrap();
        fit(LogisticCredibility::new()
            .family(LikelihoodFamily::Poisson)
            .priors(flat))
        .unwrap();
    }

    #[test]
    fn listing_2_puts_brms_gamma_prior_on_the_shape() {
        let p = panel(24, 1);
        let m = model().bounds(LogisticCredibilityBounds::unbounded());
        let post = m.posterior(&p).unwrap();
        let free = post.free_names();
        let k = free.iter().position(|n| n == "log_shape").unwrap();
        let (j, (a, b)) = post.shape_gamma().unwrap();
        assert_eq!((post.names()[j].as_str(), a, b), ("log_shape", 0.01, 0.01));
        assert!(post.prior(j).is_none() && post.has_prior(j));
        let base: Vec<f64> = (0..free.len()).map(|i| 0.05 * i as f64 - 0.2).collect();
        let at = |s: f64| {
            let mut x = base.clone();
            x[k] = s;
            x
        };
        let ll = |x: &[f64]| m.log_likelihood(&p, &post.expand(x)).unwrap();
        // The other priors are normal, identical at every s: the differences
        // in the log density over s are the likelihood's plus
        // 0.01 Δs - 0.01 Δe^s.
        let s0 = 1.0;
        for s1 in [-2.0, 0.0, 2.5, 4.0, 6.0] {
            let d = post.log_density(&at(s1), None) - post.log_density(&at(s0), None);
            let want = ll(&at(s1)) - ll(&at(s0)) + 0.01 * (s1 - s0) - 0.01 * (s1.exp() - s0.exp());
            assert!(
                (d - want).abs() < 1e-9 * (1.0 + d.abs()),
                "s = {s1}: {d} against {want}"
            );
            // The gradient in s: the likelihood's (central differences)
            // plus 0.01 (1 - e^s).
            let mut g = vec![0.0; free.len()];
            post.log_density(&at(s1), Some(&mut g));
            let h = 1e-5;
            let dll = (ll(&at(s1 + h)) - ll(&at(s1 - h))) / (2.0 * h);
            let want = dll + 0.01 * (1.0 - s1.exp());
            assert!(
                (g[k] - want).abs() < 1e-5 * (1.0 + want.abs()),
                "s = {s1}: {} against {want}",
                g[k]
            );
        }
        // The log prior's constant: a ln b - ln Γ(a) on top of the normals.
        let theta = post.expand(&at(0.7));
        let mut normals = 0.0;
        for &j in post.free() {
            if let Some(q) = post.prior(j) {
                let z = (theta[j] - q.mean) / q.sd;
                normals += -0.5 * z * z - q.sd.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
            }
        }
        let gamma = 0.01 * 0.7 - 0.01 * 0.7f64.exp() + 0.01 * 0.01f64.ln()
            - prospicio_math::special::ln_gamma(0.01);
        let lp = post.log_prior(&theta).unwrap();
        assert!(
            (lp - normals - gamma).abs() < 1e-10,
            "{lp} against {}",
            normals + gamma
        );
        // A normal prior on log_shape replaces it, by class or by name.
        for key in ["log_shape", "log_shape"] {
            let mut q = LogisticCredibilityPriors::listing_2();
            q.set(key, Some(NormalPrior::new(2.0, 1.0)));
            assert_eq!(q.log_shape_gamma, None);
        }
        let q = LogisticCredibilityPriors::listing_2()
            .with_prior("log_shape", NormalPrior::new(2.0, 1.0));
        assert_eq!(q.log_shape_gamma, None);
        // Both at once (built by hand) is refused rather than double-counted.
        let mut both = LogisticCredibilityPriors::listing_2();
        both.overrides
            .insert("log_shape".into(), NormalPrior::new(2.0, 1.0));
        let err = model().priors(both).fit(&p).unwrap_err().to_string();
        assert!(
            err.contains("both a normal prior and a gamma prior"),
            "{err}"
        );
    }

    #[test]
    fn a_nonconverged_map_fit_is_refused() {
        let mut m = model();
        m.max_iterations = 1;
        let err = BayesLogisticCredibility::new(m)
            .sampler(small())
            .fit(&panel(24, 1))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("did not converge") && err.contains("max_iterations"),
            "{err}"
        );
    }

    #[test]
    fn loo_compares_fits_of_the_same_data_only() {
        use CalendarNormalization as Cal;
        let fit = |p: &ExperiencePanel, m: LogisticCredibility| {
            BayesLogisticCredibility::new(m)
                .sampler(small())
                .fit(p)
                .unwrap()
        };
        let scalar = || model().decay_features(Some(FeatureDesign::intercept_only()));
        let base = fit(&variant(24, 1, false, 1.0, Cal::None), scalar());
        // The same rows in another order: compared, and the same posterior
        // up to the sampler's rounding.
        let reordered = fit(&variant(24, 1, true, 1.0, Cal::None), scalar());
        let c = base.compare(&reordered).unwrap();
        assert_eq!(c.n, base.log_likelihood().1);
        assert!(c.elpd_diff.abs() < 1.0, "{c:?}");
        // Another predictor specification on the same data: compared.
        base.compare(&fit(&variant(24, 1, false, 1.0, Cal::None), model()))
            .unwrap();
        // Every ratio scaled by 1.25: the same rows and weights, other data.
        let scaled = fit(&variant(24, 1, false, 1.25, Cal::None), scalar());
        let err = base.compare(&scaled).unwrap_err().to_string();
        assert!(err.contains("different outcomes on 168 of 168"), "{err}");
        // Calendar normalisation divides the scaling out: the scored
        // responses are the same, so those fits compare; against the
        // unnormalised fit they do not.
        let norm = fit(&variant(24, 1, false, 1.0, Cal::Retrospective), scalar());
        let norm_scaled = fit(&variant(24, 1, true, 1.25, Cal::Retrospective), scalar());
        norm.compare(&norm_scaled).unwrap();
        assert!(
            base.compare(&norm)
                .unwrap_err()
                .to_string()
                .contains("different outcomes")
        );

        // Counts: reordered compares; changed counts do not.
        let p = count_panel();
        let poisson = || {
            let mut q = LogisticCredibilityPriors::listing_2();
            q.complement_intercept = Some(NormalPrior::new(-1.0, 1.0));
            LogisticCredibility::new()
                .family(LikelihoodFamily::Poisson)
                .priors(q)
        };
        let a = fit(&p, poisson());
        let rows: Vec<usize> = (0..p.n_rows()).rev().collect();
        let rebuild = |bump: f64| {
            let counts: Vec<f64> = rows
                .iter()
                .map(|&i| p.counts().unwrap()[i] + if i == 3 { bump } else { 0.0 })
                .collect();
            ExperiencePanel::new(
                &rows
                    .iter()
                    .map(|&i| p.accounts()[i].clone())
                    .collect::<Vec<_>>(),
                &rows.iter().map(|&i| p.periods()[i]).collect::<Vec<_>>(),
                &rows.iter().map(|&i| p.exposure()[i]).collect::<Vec<_>>(),
                &counts,
                ExperienceInput::Count,
                &rows.iter().map(|&i| p.is_train()[i]).collect::<Vec<_>>(),
                ExperiencePanelOptions::new().max_lags(3),
            )
            .unwrap()
        };
        a.compare(&fit(&rebuild(0.0), poisson())).unwrap();
        let err = a
            .compare(&fit(&rebuild(1.0), poisson()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("different outcomes on 1 of"), "{err}");
    }
}
