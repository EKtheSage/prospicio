//! Models lane: the Bayesian logistic credibility fit by NUTS
//! (`prospicio_bayes::credibility::BayesLogisticCredibility`, issue #1236),
//! for the R `bayes_logistic_credibility()` API.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_bayes::credibility::{
    AccountPosterior, BayesLogisticCredibility, BayesLogisticCredibilityFit, ConservativeRate,
    LooComparison, ParameterInterval, RowIntervals, SamplerDiagnostics,
};
use prospicio_bayes::nuts::{ParamSummary, Sampler};

use crate::distributions::PredictiveDistribution;
use crate::logistic_credibility::{
    ExperiencePanelPtr, LogisticCredibilityFitPtr, build_model, components_list, coverage_list,
    predictive_list,
};
use crate::{row_major, to_r, whole};

fn rows_option(rows: &Logicals) -> Result<Option<Vec<bool>>> {
    if rows.is_empty() {
        return Ok(None);
    }
    rows.iter()
        .map(|b| {
            if b.is_na() {
                Err(Error::Other("rows must not contain NA".into()))
            } else {
                Ok(b.is_true())
            }
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

fn fc_option(fixed_complement: &[f64]) -> Option<&[f64]> {
    (!fixed_complement.is_empty()).then_some(fixed_complement)
}

fn summary_list(s: &[ParamSummary]) -> List {
    let col = |g: fn(&ParamSummary) -> f64| s.iter().map(g).collect::<Vec<f64>>();
    list!(
        parameter = s.iter().map(|p| p.name.clone()).collect::<Vec<_>>(),
        mean = col(|p| p.mean),
        sd = col(|p| p.sd),
        q05 = col(|p| p.q05),
        q50 = col(|p| p.q50),
        q95 = col(|p| p.q95),
        rhat = col(|p| p.rhat),
        ess_bulk = col(|p| p.ess_bulk),
        ess_tail = col(|p| p.ess_tail)
    )
}

fn intervals_list(iv: &[ParameterInterval]) -> List {
    let col = |g: fn(&ParameterInterval) -> f64| iv.iter().map(g).collect::<Vec<f64>>();
    list!(
        parameter = iv.iter().map(|p| p.name.clone()).collect::<Vec<_>>(),
        mean = col(|p| p.mean),
        median = col(|p| p.median),
        lower = col(|p| p.lower),
        upper = col(|p| p.upper),
        level = col(|p| p.level)
    )
}

fn row_intervals_list(r: &RowIntervals) -> List {
    list!(
        mean = r.mean.clone(),
        sd = r.sd.clone(),
        lower = r.lower.clone(),
        upper = r.upper.clone()
    )
}

/// Panel row indices as R's 1-based positions.
fn r_rows(rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|&i| (i + 1) as f64).collect()
}

fn account_posterior_list(a: &AccountPosterior) -> List {
    list!(
        level = a.level,
        rows = r_rows(&a.rows),
        accounts = a.accounts.clone(),
        periods = a.periods.iter().map(|&p| p as f64).collect::<Vec<_>>(),
        z = row_intervals_list(&a.z),
        decay = row_intervals_list(&a.decay),
        rate = row_intervals_list(&a.rate),
        absolute_rate = row_intervals_list(&a.absolute_rate),
        plug_in_absolute_rate = a.plug_in_absolute_rate.clone()
    )
}

fn conservative_rate_list(c: &ConservativeRate) -> List {
    list!(
        q = c.q,
        rows = r_rows(&c.rows),
        rate = c.rate.clone(),
        absolute_rate = c.absolute_rate.clone()
    )
}

fn diagnostics_list(d: &SamplerDiagnostics) -> List {
    list!(
        divergences = d.divergences.iter().map(|&k| k as f64).collect::<Vec<_>>(),
        max_rhat = d.max_rhat,
        min_ess_bulk = d.min_ess_bulk,
        min_ess_tail = d.min_ess_tail,
        n_draws = d.n_draws as f64
    )
}

fn comparison_list(c: &LooComparison) -> List {
    list!(
        elpd_diff = c.elpd_diff,
        se = c.se,
        ratio = c.ratio,
        n = c.n as f64
    )
}

/// Handle to a [`BayesLogisticCredibilityFit`] kept on the R side.
#[extendr]
pub(crate) struct BayesLogisticCredibilityFitPtr {
    inner: BayesLogisticCredibilityFit,
}

#[extendr]
impl BayesLogisticCredibilityFitPtr {
    fn values(&self) -> List {
        let f = &self.inner;
        let s = &f.spec().sampler;
        list!(
            names = f.names().to_vec(),
            free_names = f.free_names().to_vec(),
            posterior_mean = f.posterior_mean(),
            map_log_density = f.map_log_density(),
            chains = f.draws().chains() as f64,
            n_draws = f.draws().n_draws() as f64,
            divergences = f.divergences() as f64,
            sampler = list!(
                chains = s.chains as f64,
                tune = s.tune as f64,
                draws = s.draws as f64,
                seed = s.seed as f64,
                target_accept = s.target_accept,
                max_depth = s.max_depth as f64
            )
        )
    }

    /// The MAP fit the chains start from.
    fn map(&self) -> LogisticCredibilityFitPtr {
        LogisticCredibilityFitPtr {
            inner: self.inner.map().clone(),
        }
    }

    /// The free parameters' draws, `n_draws × p`, chain by chain.
    fn draws(&self) -> RMatrix<f64> {
        let d = self.inner.draws();
        let p = self.inner.free_names().len();
        let flat: Vec<f64> = (0..d.n_draws()).flat_map(|k| d.draw(k).to_vec()).collect();
        row_major(&flat, p)
    }

    fn summary(&self) -> Result<List> {
        Ok(summary_list(&self.inner.summary().map_err(to_r)?))
    }

    fn diagnostics(&self) -> Result<List> {
        Ok(diagnostics_list(&self.inner.diagnostics().map_err(to_r)?))
    }

    fn intervals(&self, level: f64) -> Result<List> {
        Ok(intervals_list(&self.inner.intervals(level).map_err(to_r)?))
    }

    fn plug_in(&self, panel: &ExperiencePanelPtr, fixed_complement: &[f64]) -> Result<List> {
        let c = self
            .inner
            .plug_in(&panel.inner, fc_option(fixed_complement))
            .map_err(to_r)?;
        Ok(components_list(&c))
    }

    fn account_posterior(
        &self,
        panel: &ExperiencePanelPtr,
        rows: Logicals,
        level: f64,
        fixed_complement: &[f64],
    ) -> Result<List> {
        let rows = rows_option(&rows)?;
        let a = self
            .inner
            .account_posterior(
                &panel.inner,
                rows.as_deref(),
                level,
                fc_option(fixed_complement),
            )
            .map_err(to_r)?;
        Ok(account_posterior_list(&a))
    }

    fn conservative_rate(
        &self,
        panel: &ExperiencePanelPtr,
        q: f64,
        rows: Logicals,
        fixed_complement: &[f64],
    ) -> Result<List> {
        let rows = rows_option(&rows)?;
        let c = self
            .inner
            .conservative_rate(
                &panel.inner,
                q,
                rows.as_deref(),
                fc_option(fixed_complement),
            )
            .map_err(to_r)?;
        Ok(conservative_rate_list(&c))
    }

    fn predictive(
        &self,
        panel: &ExperiencePanelPtr,
        rows: Logicals,
        n_sims: f64,
        seed: f64,
        fixed_complement: &[f64],
    ) -> Result<PredictiveDistribution> {
        let rows = rows_option(&rows)?;
        let inner = self
            .inner
            .predictive(
                &panel.inner,
                rows.as_deref(),
                whole(n_sims, "n_sims")? as usize,
                whole(seed, "seed")?,
                fc_option(fixed_complement),
            )
            .map_err(to_r)?;
        Ok(PredictiveDistribution { inner })
    }

    fn predictive_intervals(
        &self,
        panel: &ExperiencePanelPtr,
        level: f64,
        seed: f64,
        fixed_complement: &[f64],
    ) -> Result<List> {
        let p = self
            .inner
            .predictive_intervals(
                &panel.inner,
                level,
                whole(seed, "seed")?,
                fc_option(fixed_complement),
            )
            .map_err(to_r)?;
        Ok(predictive_list(&p))
    }

    fn coverage(
        &self,
        panel: &ExperiencePanelPtr,
        rows: Logicals,
        level: f64,
        seed: f64,
        fixed_complement: &[f64],
    ) -> Result<List> {
        let rows = rows_option(&rows)?
            .ok_or_else(|| Error::Other("rows must have one entry per panel row".into()))?;
        let c = self
            .inner
            .coverage(
                &panel.inner,
                &rows,
                level,
                whole(seed, "seed")?,
                fc_option(fixed_complement),
            )
            .map_err(to_r)?;
        Ok(coverage_list(&c))
    }

    /// The weighted pointwise log-likelihood, `n_draws × n` estimation rows,
    /// with the rows' accounts and periods.
    fn log_likelihood(&self) -> List {
        let (ll, n) = self.inner.log_likelihood();
        let rows = self.inner.estimation_rows();
        list!(
            values = row_major(ll, n),
            accounts = rows.iter().map(|(a, _)| a.clone()).collect::<Vec<_>>(),
            periods = rows.iter().map(|&(_, p)| p as f64).collect::<Vec<_>>()
        )
    }

    /// PSIS-LOO: `list(estimates, pointwise, pareto_k, k_threshold)`.
    fn loo(&self) -> Result<List> {
        let l = self.inner.loo().map_err(to_r)?;
        let e = &l.estimate;
        Ok(list!(
            estimates = vec![e.elpd, e.se, e.p, e.ic],
            pointwise = e.pointwise.clone(),
            pareto_k = l.pareto_k,
            k_threshold = l.k_threshold
        ))
    }

    fn compare(&self, other: &BayesLogisticCredibilityFitPtr) -> Result<List> {
        let c = self.inner.compare(&other.inner).map_err(to_r)?;
        Ok(comparison_list(&c))
    }
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn bayes_logistic_credibility_rust(
    panel: &ExperiencePanelPtr,
    family: &str,
    power: f64,
    dispersion: &str,
    blend: &str,
    complement: &str,
    complement_features: Vec<String>,
    z_features: Vec<String>,
    decay: Vec<String>,
    weight_exponent: f64,
    prior_preset: &str,
    prior_keys: Vec<String>,
    prior_means: &[f64],
    prior_sds: &[f64],
    fixed_names: Vec<String>,
    fixed_values: &[f64],
    fixed_complement: &[f64],
    n_starts: f64,
    seed: f64,
    tolerance: f64,
    max_iterations: f64,
    chains: f64,
    tune: f64,
    draws: f64,
    sampler_seed: f64,
    target_accept: f64,
    max_depth: f64,
) -> Result<BayesLogisticCredibilityFitPtr> {
    let model = build_model(
        &panel.inner,
        family,
        power,
        dispersion,
        blend,
        complement,
        &complement_features,
        &z_features,
        &decay,
        weight_exponent,
        prior_preset,
        &prior_keys,
        prior_means,
        prior_sds,
        &[],
        &[],
        &[],
        &fixed_names,
        fixed_values,
        fixed_complement,
        n_starts,
        seed,
        tolerance,
        max_iterations,
    )?;
    let sampler = Sampler {
        chains: whole(chains, "chains")? as usize,
        tune: whole(tune, "tune")? as usize,
        draws: whole(draws, "draws")? as usize,
        seed: whole(sampler_seed, "sampler_seed")?,
        target_accept,
        max_depth: whole(max_depth, "max_depth")?,
    };
    let inner = BayesLogisticCredibility::new(model)
        .sampler(sampler)
        .fit(&panel.inner)
        .map_err(to_r)?;
    Ok(BayesLogisticCredibilityFitPtr { inner })
}

extendr_module! {
    mod bayes_logistic_credibility;
    impl BayesLogisticCredibilityFitPtr;
    fn bayes_logistic_credibility_rust;
}
