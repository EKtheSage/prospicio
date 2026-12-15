//! The Munich chain ladder, `MunichFit`.

use super::*;

/// The Munich chain ladder fitted to every segment of a triangle's paid
/// and incurred columns (`docs/design/reserving-v02.md`, decision 33).
/// Per-origin vectors run over the origins of each segment in turn.
#[extendr]
pub(crate) struct MunichFit {
    pub(crate) inner: SegmentFits<MunichInner>,
}

impl MunichFit {
    fn per_origin(&self, f: impl Fn(&MunichInner) -> Vec<f64>) -> Vec<f64> {
        by_origin(&self.inner, f)
    }
}

#[extendr]
impl MunichFit {
    fn n_segments(&self) -> i32 {
        self.inner.len() as i32
    }

    fn keys(&self) -> Vec<String> {
        self.inner.key_names.clone()
    }

    /// The segment label (parts joined by " / ") of each per-origin value.
    fn row_segments(&self) -> Vec<String> {
        self.inner
            .iter()
            .flat_map(|(l, f)| std::iter::repeat_n(l.to_string(), f.origins.len()))
            .collect()
    }

    fn origins(&self) -> Vec<String> {
        self.inner
            .fits
            .iter()
            .flat_map(|f| f.origins.iter().map(ToString::to_string))
            .collect()
    }

    fn development(&self) -> Result<Vec<i32>> {
        let fit = single(&self.inner, "development", "development_frame()")?;
        Ok(fit.development.iter().map(|&a| a as i32).collect())
    }

    fn latest_paid(&self) -> Vec<f64> {
        self.per_origin(|f| f.latest_paid.clone())
    }

    fn latest_incurred(&self) -> Vec<f64> {
        self.per_origin(|f| f.latest_incurred.clone())
    }

    fn ultimate_paid(&self) -> Vec<f64> {
        self.per_origin(|f| f.ultimate_paid.clone())
    }

    fn ultimate_incurred(&self) -> Vec<f64> {
        self.per_origin(|f| f.ultimate_incurred.clone())
    }

    fn reserve_paid(&self) -> Vec<f64> {
        self.per_origin(MunichInner::reserve_paid)
    }

    fn ibnr_incurred(&self) -> Vec<f64> {
        self.per_origin(MunichInner::ibnr_incurred)
    }

    fn latest_ratio(&self) -> Vec<f64> {
        self.per_origin(MunichInner::latest_ratio)
    }

    fn ultimate_ratio(&self) -> Vec<f64> {
        self.per_origin(MunichInner::ultimate_ratio)
    }

    fn chain_ladder_paid(&self) -> Vec<f64> {
        self.per_origin(|f| f.paid.chain_ladder.ultimate.clone())
    }

    fn chain_ladder_incurred(&self) -> Vec<f64> {
        self.per_origin(|f| f.incurred.chain_ladder.ultimate.clone())
    }

    fn total_ultimate_paid(&self) -> f64 {
        self.inner
            .fits
            .iter()
            .map(MunichInner::total_ultimate_paid)
            .sum()
    }

    fn total_ultimate_incurred(&self) -> f64 {
        self.inner
            .fits
            .iter()
            .map(MunichInner::total_ultimate_incurred)
            .sum()
    }

    fn lambda_paid(&self) -> Result<f64> {
        Ok(single(&self.inner, "lambda_paid", "totals_frame()")?.lambda_paid)
    }

    fn lambda_incurred(&self) -> Result<f64> {
        Ok(single(&self.inner, "lambda_incurred", "totals_frame()")?.lambda_incurred)
    }

    fn n_residuals_paid(&self) -> Result<i32> {
        Ok(single(&self.inner, "n_residuals_paid", "totals_frame()")?.n_residuals_paid as i32)
    }

    fn n_residuals_incurred(&self) -> Result<i32> {
        Ok(
            single(&self.inner, "n_residuals_incurred", "totals_frame()")?.n_residuals_incurred
                as i32,
        )
    }

    fn q(&self) -> Result<Vec<f64>> {
        Ok(single(&self.inner, "q", "development_frame()")?.q.clone())
    }

    fn q_inverse(&self) -> Result<Vec<f64>> {
        Ok(single(&self.inner, "q_inverse", "development_frame()")?
            .q_inverse
            .clone())
    }

    fn rho_paid(&self) -> Result<Vec<f64>> {
        Ok(single(&self.inner, "rho_paid", "development_frame()")?
            .rho_paid
            .clone())
    }

    fn rho_incurred(&self) -> Result<Vec<f64>> {
        Ok(single(&self.inner, "rho_incurred", "development_frame()")?
            .rho_incurred
            .clone())
    }

    /// Mack's model of the paid column alone.
    fn mack_paid(&self) -> MackFit {
        MackFit {
            inner: self.inner.map(|f| f.paid.clone()),
        }
    }

    /// Mack's model of the incurred column alone.
    fn mack_incurred(&self) -> MackFit {
        MackFit {
            inner: self.inner.map(|f| f.incurred.clone()),
        }
    }

    fn long_table(&self) -> List {
        fit_table(self.inner.munich_long())
    }

    fn totals_table(&self) -> List {
        fit_table(self.inner.munich_totals())
    }

    fn development_table(&self) -> List {
        fit_table(self.inner.munich_development_table())
    }

    fn segment(&self, keys: Vec<String>, values: Vec<String>) -> Result<Self> {
        Ok(Self {
            inner: pick(&self.inner, keys, values)?,
        })
    }
}

/// The Munich chain ladder bootstrapped after Liu and Verrall (2010)
/// (`docs/design/reserving-v02.md`, decision 39), one segment.
#[extendr]
pub(crate) struct MunichBootstrapFit {
    pub(crate) inner: MunichBootstrapInner,
}

#[extendr]
impl MunichBootstrapFit {
    /// The Munich chain ladder on the triangle, the point estimate.
    fn munich(&self) -> MunichFit {
        MunichFit {
            inner: SegmentFits {
                key_names: Vec::new(),
                labels: vec![Label::new(Vec::<String>::new())],
                fits: vec![self.inner.munich.clone()],
            },
        }
    }

    fn origins(&self) -> Vec<String> {
        self.inner
            .munich
            .origins
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    fn development(&self) -> Vec<i32> {
        self.inner
            .munich
            .development
            .iter()
            .map(|&a| a as i32)
            .collect()
    }

    fn reserves_paid(&self) -> PredictiveDistribution {
        PredictiveDistribution {
            inner: self.inner.reserves_paid.clone(),
        }
    }

    fn reserves_incurred(&self) -> PredictiveDistribution {
        PredictiveDistribution {
            inner: self.inner.reserves_incurred.clone(),
        }
    }

    /// The residual grids, row-major over origin x development.
    fn residuals_paid(&self) -> Vec<f64> {
        self.inner.residuals_paid.clone()
    }

    fn residuals_q_inverse(&self) -> Vec<f64> {
        self.inner.residuals_q_inverse.clone()
    }

    fn residuals_incurred(&self) -> Vec<f64> {
        self.inner.residuals_incurred.clone()
    }

    fn residuals_q(&self) -> Vec<f64> {
        self.inner.residuals_q.clone()
    }

    fn correlation(&self) -> f64 {
        self.inner.correlation()
    }

    fn long_table(&self) -> List {
        fit_table(self.inner.to_long())
    }

    fn totals_table(&self) -> List {
        fit_table(self.inner.totals())
    }

    /// The completed triangle of `response` (`"paid"` or `"incurred"`).
    fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: Vec<f64>,
        response: &str,
    ) -> Result<crate::reserving_completed::CompletedTriangle> {
        let tri = &triangle.inner;
        crate::reserving_completed::wrap(match response {
            "paid" => self.inner.completed_paid(tri, column, &levels),
            "incurred" => self.inner.completed_incurred(tri, column, &levels),
            other => {
                return Err(Error::Other(format!(
                    "response must be \"paid\" or \"incurred\", not {other:?}"
                )));
            }
        })
    }

    /// The parameters of one resample, `picks` 0-based, as a named list.
    fn resampled(&self, picks: Vec<f64>) -> Result<List> {
        let picks = picks
            .into_iter()
            .map(|p| crate::whole(p, "picks").map(|p| p as usize))
            .collect::<Result<Vec<_>>>()?;
        let MunichResample {
            ldf_paid,
            sigma_paid,
            ldf_incurred,
            sigma_incurred,
            q,
            q_inverse,
            rho_paid,
            rho_incurred,
            lambda_paid,
            lambda_incurred,
            ultimate_paid,
            ultimate_incurred,
        } = self.inner.resampled(&picks).map_err(to_r)?;
        Ok(list!(
            ldf_paid = ldf_paid,
            sigma_paid = sigma_paid,
            ldf_incurred = ldf_incurred,
            sigma_incurred = sigma_incurred,
            q = q,
            q_inverse = q_inverse,
            rho_paid = rho_paid,
            rho_incurred = rho_incurred,
            lambda_paid = lambda_paid,
            lambda_incurred = lambda_incurred,
            ultimate_paid = ultimate_paid,
            ultimate_incurred = ultimate_incurred
        ))
    }
}

pub(super) fn terminal_pair(values: &[f64]) -> Result<Option<[f64; 2]>> {
    match values {
        [] => Ok(None),
        &[paid, incurred] => Ok(Some([paid, incurred])),
        _ => Err(Error::Other(
            "terminal_sigmas needs paid and incurred values".into(),
        )),
    }
}

/// Bootstraps the Munich chain ladder of a single-segment triangle's
/// `paid` and `incurred` columns.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn munich_bootstrap_rust(
    triangle: &Triangle,
    paid: &str,
    incurred: &str,
    n_sims: f64,
    seed: f64,
    process: &str,
    sigma_paid: &str,
    sigma_incurred: &str,
    cell_levels: Vec<f64>,
    terminal_sigmas: Vec<f64>,
) -> Result<MunichBootstrapFit> {
    let n_sims = crate::whole(n_sims, "n_sims")? as usize;
    if n_sims == 0 {
        return Err(Error::Other("n_sims must be positive".into()));
    }
    let process = MackProcess::from_name(process)
        .ok_or_else(|| crate::unknown_name("process", process, MackProcess::NAMES))?;
    let dev = |sigma: &str| -> Result<Development> {
        let sigma_interpolation = SigmaInterpolation::from_name(sigma).ok_or_else(|| {
            crate::unknown_name("sigma_interpolation", sigma, SigmaInterpolation::NAMES)
        })?;
        Ok(Development {
            sigma_interpolation,
            ..Default::default()
        })
    };
    let boot = MunichBootstrap {
        munich: MunichChainLadder {
            paid: dev(sigma_paid)?,
            incurred: dev(sigma_incurred)?,
            ..Default::default()
        },
        n_sims,
        seed: crate::whole(seed, "seed")?,
        process,
        cell_levels,
    };
    let sigmas = terminal_pair(&terminal_sigmas)?;
    let inner = crate::progress::with_progress(|obs| {
        boot.fit_with_terminal_sigmas_observed(&triangle.inner, paid, incurred, sigmas, obs)
            .map_err(to_r)
    })?;
    Ok(MunichBootstrapFit { inner })
}

extendr_module! {
    mod munich;
    impl MunichFit;
    impl MunichBootstrapFit;
    fn munich_bootstrap_rust;
}
