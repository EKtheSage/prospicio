//! Probability lane: claim counts beyond the Poisson, negative binomial
//! and binomial (`prospicio_prob::count_families`) for R's
//! `distributions.R`.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_core::StreamRng;
use prospicio_prob::Counting;
use prospicio_prob::count_families::{
    CompoundPoisson, CountDist, EmpiricalCount, Logarithmic, MixedPoisson, Mixing, MixingFamily,
    ZeroModified,
};

use crate::distributions::{NegativeBinomial, Poisson};
use crate::{to_r, whole};

/// Any count R holds, as one CountDist.
pub(crate) fn count_dist(obj: &Robj) -> Result<CountDist> {
    if let Ok(n) = <&Poisson>::try_from(obj) {
        return Ok(CountDist::Poisson(n.inner));
    }
    if let Ok(n) = <&NegativeBinomial>::try_from(obj) {
        return Ok(CountDist::NegativeBinomial(n.inner));
    }
    if let Ok(n) = <&crate::pareto::Binomial>::try_from(obj) {
        return Ok(CountDist::Binomial(n.inner));
    }
    if let Ok(n) = <&ClaimCount>::try_from(obj) {
        return Ok(n.inner.clone());
    }
    Err(Error::Other("expected a claim count".into()))
}

/// A claim count from the families beyond the Poisson, negative binomial
/// and binomial.
#[extendr]
pub(crate) struct ClaimCount {
    pub(crate) inner: CountDist,
}

#[extendr]
impl ClaimCount {
    fn zero_modified(base: Robj, p0: f64) -> Result<Self> {
        let z = ZeroModified::new(count_dist(&base)?, p0).map_err(to_r)?;
        Ok(Self {
            inner: CountDist::ZeroModified(Box::new(z)),
        })
    }

    fn logarithmic(p: f64) -> Result<Self> {
        Ok(Self {
            inner: CountDist::Logarithmic(Logarithmic::new(p).map_err(to_r)?),
        })
    }

    /// `mixing` is "gamma", "inverse_gaussian", "beta", "sichel",
    /// "sichel_skewness", "sichel_gamma" or "sichel_ig"; `param` is the
    /// beta's `max`, the Sichel shape or skewness, or the matched `f`.
    fn mixed_poisson(mean: f64, cv: f64, mixing: &str, shift: f64, param: f64) -> Result<Self> {
        let family = MixingFamily::from_name(mixing)
            .ok_or_else(|| crate::unknown_name("mixing", mixing, MixingFamily::NAMES))?;
        let mixing = match family {
            MixingFamily::Gamma => Mixing::Gamma { cv },
            MixingFamily::InverseGaussian => Mixing::InverseGaussian { cv },
            MixingFamily::Beta => Mixing::Beta { cv, max: param },
            MixingFamily::Sichel => Mixing::Sichel { cv, shape: param },
            MixingFamily::SichelSkewness => Mixing::SichelSkewness {
                cv,
                skewness: param,
            },
            MixingFamily::SichelGamma => Mixing::sichel_gamma(cv, param),
            MixingFamily::SichelIg => Mixing::sichel_ig(cv, param),
        };
        Ok(Self {
            inner: CountDist::MixedPoisson(MixedPoisson::new(mean, mixing, shift).map_err(to_r)?),
        })
    }

    /// The solved generalized inverse Gaussian of a Sichel mixing,
    /// `c(shape, omega, eta)`, or an empty vector.
    fn gig(&self) -> Vec<f64> {
        match &self.inner {
            CountDist::MixedPoisson(m) => m
                .gig()
                .map(|g| vec![g.shape, g.omega, g.eta])
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    fn compound_poisson(rate: f64, secondary: Robj) -> Result<Self> {
        let c = CompoundPoisson::new(rate, count_dist(&secondary)?).map_err(to_r)?;
        Ok(Self {
            inner: CountDist::CompoundPoisson(Box::new(c)),
        })
    }

    fn empirical(probs: &[f64]) -> Result<Self> {
        Ok(Self {
            inner: CountDist::Empirical(EmpiricalCount::new(probs.to_vec()).map_err(to_r)?),
        })
    }

    /// A renewal count: `wait` is a distribution's pointer, or NULL with
    /// the waits in `values` and `probs`; `step` 0 for the default grid.
    fn renewal(
        wait: Robj,
        values: &[f64],
        probs: &[f64],
        horizon: f64,
        step: f64,
        points: f64,
        closed: bool,
    ) -> Result<Self> {
        use prospicio_aggregate::renewal::{Wait, WaitGrid, renewal_count};
        let grid = if step == 0.0 {
            None
        } else {
            Some(WaitGrid {
                step,
                points: whole(points, "points")? as usize,
                closed,
            })
        };
        let n = if wait.is_null() {
            renewal_count(&Wait::Atoms { values, probs }, horizon, grid)
        } else {
            let d = crate::distributions::dist_from_robj(&wait)?;
            renewal_count(&Wait::Law(&d), horizon, grid)
        }
        .map_err(to_r)?;
        Ok(Self {
            inner: CountDist::Empirical(n.count),
        })
    }

    fn fixed(n: f64) -> Result<Self> {
        let n = crate::whole(n, "n")?;
        Ok(Self {
            inner: CountDist::Empirical(EmpiricalCount::fixed(n)),
        })
    }

    fn bernoulli(p: f64) -> Result<Self> {
        Ok(Self {
            inner: CountDist::Binomial(prospicio_prob::Binomial::bernoulli(p).map_err(to_r)?),
        })
    }

    fn geometric(mean: f64) -> Result<Self> {
        Ok(Self {
            inner: CountDist::NegativeBinomial(
                prospicio_prob::NegativeBinomial::geometric(mean).map_err(to_r)?,
            ),
        })
    }

    fn kind(&self) -> &'static str {
        match &self.inner {
            CountDist::ZeroModified(_) => "zero_modified",
            CountDist::Logarithmic(_) => "logarithmic",
            CountDist::MixedPoisson(_) => "mixed_poisson",
            CountDist::CompoundPoisson(_) => "compound_poisson",
            CountDist::Empirical(_) => "empirical",
            CountDist::Poisson(_) => "poisson",
            CountDist::NegativeBinomial(_) => "negative_binomial",
            CountDist::Binomial(_) => "binomial",
        }
    }

    fn pmf(&self, k: &[f64]) -> Result<Vec<f64>> {
        k.iter()
            .map(|&k| Ok(self.inner.pmf(whole(k, "k")?)))
            .collect()
    }

    fn cdf(&self, k: &[f64]) -> Result<Vec<f64>> {
        k.iter()
            .map(|&k| Ok(self.inner.cdf(whole(k, "k")?)))
            .collect()
    }

    fn mean(&self) -> f64 {
        self.inner.mean()
    }

    fn variance(&self) -> f64 {
        self.inner.variance()
    }

    fn quantile(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter()
            .map(|&p| self.inner.quantile(p).map(|k| k as f64).map_err(to_r))
            .collect()
    }

    fn sample(&self, n: f64, seed: f64, stream: f64) -> Result<Vec<f64>> {
        let n = whole(n, "n")?;
        let mut rng = StreamRng::new(whole(seed, "seed")?, whole(stream, "stream")?);
        Ok(self
            .inner
            .sample(&mut rng, n as usize)
            .into_iter()
            .map(|k| k as f64)
            .collect())
    }
}

/// A claim count as a JSON document (`CountDist::to_json`), which fails
/// for a chain of nested counts deeper than `count_from_json_rust` reads.
#[extendr]
fn count_to_json_rust(count: Robj) -> Result<String> {
    count_dist(&count)?.to_json().map_err(to_r)
}

/// A claim count from a JSON document (`CountDist::from_json`):
/// `list(kind, ptr)`, the pointer a `Poisson`, `NegativeBinomial` or
/// `Binomial` for the kinds `"poisson"`, `"negative_binomial"` and
/// `"binomial"`, which have R classes of their own, and a `ClaimCount`
/// for every other family, of kind `"claim_count"`.
#[extendr]
fn count_from_json_rust(text: &str) -> Result<List> {
    let (kind, ptr): (&str, Robj) = match CountDist::from_json(text).map_err(to_r)? {
        CountDist::Poisson(inner) => ("poisson", Poisson { inner }.into()),
        CountDist::NegativeBinomial(inner) => {
            ("negative_binomial", NegativeBinomial { inner }.into())
        }
        CountDist::Binomial(inner) => ("binomial", crate::pareto::Binomial { inner }.into()),
        other => ("claim_count", ClaimCount { inner: other }.into()),
    };
    Ok(list!(kind = kind, ptr = ptr))
}

extendr_module! {
    mod counts;
    fn count_to_json_rust;
    fn count_from_json_rust;
    impl ClaimCount;
}
