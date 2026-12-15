//! The Munich chain ladder bootstrapped, after Liu and Verrall (2010),
//! "Bootstrap Estimation of the Predictive Distributions of Reserves Using
//! Paid and Incurred Claims", Variance 4(2), 121-135
//! (`docs/design/reserving-v02.md`, decision 39).
//!
//! [`MunichFit`] projects paid and incurred together but has no prediction
//! error of its own: its `paid` and `incurred` Mack fits are the separate
//! chain ladders'. This bootstrap gives the Munich projection a predictive
//! distribution, each simulation following Liu and Verrall's Section 4.2:
//!
//! 1. **The residuals, grouped.** Every link from age `k` to `k + 1` of an
//!    origin, at a factor with two or more link ratios (the links
//!    [`MunichFit`]'s `lambda` regressions use), gives a quadruple of
//!    Pearson residuals: the paid and incurred link ratios'
//!    `(F - f) / sigma * sqrt(C)` and the ratios' at the link's starting
//!    cell, `(I/P - q^-1) / rho_P * sqrt(P)` and `(P/I - q) / rho_I *
//!    sqrt(I)`, each times `sqrt(n_k / (n_k - 1))`, `n_k` the link ratios
//!    at the factor (their bias adjustment). The four are kept together:
//!    the paid link ratio is correlated with the incurred-to-paid ratio at
//!    its start, which the quadruple keeps, so the paid-incurred dependence
//!    the model rests on survives the resampling.
//! 2. **Resampling.** Each link position draws a quadruple with
//!    replacement (the same quadruple for all four of its residuals) from
//!    the donors, the quadruples finite in every residual whose deviation is
//!    positive at some link, and turns it back into pseudo data: `F* = f + r
//!    sigma / sqrt(C)` and `Q*^-1 = q^-1 + r rho_P / sqrt(P)` (and the same
//!    for incurred and `Q*`), with the observed cells as weights. Where a
//!    deviation is 0 (a link whose ratios are all equal, an age whose
//!    ratios are) every observation is at its centre: that residual is NaN,
//!    the position keeps its observed value, and a quadruple missing a
//!    residual another link needs is no donor. A link at a factor with a
//!    single link ratio keeps its observed link ratio, and the latest
//!    diagonal its observed ratios: they have no residual (the paper leaves
//!    out the zero residuals and the last diagonal of the ratios).
//! 3. **Re-estimation.** The pseudo factors `f*` and ratios `q*^-1`, `q*`
//!    are the averages of the pseudo data weighted by the observed cells
//!    (`q*` over every origin observed at the age, the latest diagonal at
//!    its observed ratio). The sigmas `sigma*` are re-estimated from the
//!    pseudo link ratios, and the ratios' deviations `rho*` from the pseudo
//!    ratios of the cells that drew a residual (the paper's step 5, the
//!    divisor one less than their number); those that cannot be estimated
//!    are filled as the fit fills them (its sigma interpolation for
//!    `sigma*`, log-linear for `rho*`). The slopes `lambda*` are the
//!    regressions through the origin of the drawn residuals themselves
//!    (the paper's step 4), paid on incurred-to-paid and incurred on
//!    paid-to-incurred.
//! 4. **Projection with process error.** From each origin's observed
//!    latest paid and incurred, step by step to the oldest age, the next
//!    cumulative value has the Munich mean, `P (f*_P + lambda*_P sigma*_P /
//!    rho*_P (I/P - q*^-1))` and the same for incurred, on the current
//!    simulated pair, and variance `sigma*^2 |C|`, drawn by
//!    [`MunichBootstrap::process`] (normal, as the paper does, by default),
//!    paid and incurred independently: given the past, the model's paid and
//!    incurred of the same step are independent, and the dependence enters
//!    through the ratio each next step is corrected by.
//!
//! Each simulation records the paid reserve (paid ultimate less latest
//! paid), the incurred projection's reserve (incurred ultimate less latest
//! paid: the outstanding claims it implies, the paper's Table 3), and each
//! future cumulative paid and incurred cell, which
//! [`MunichBootstrapFit::completed_paid`] and
//! [`completed_incurred`](MunichBootstrapFit::completed_incurred) summarise
//! (`reserving-v02.md` decision 38).
//!
//! The paper leaves the residuals uncentred, and so does this bootstrap. Its
//! means sit somewhat above the Munich point estimate: the pseudo factors
//! compound, and `sigma* / rho*` is a ratio of two deviations estimated
//! from a few cells. On Quarg and Mack's example the simulated paid reserve
//! is about 4% above the fit's and the incurred one at it; on Liu and
//! Verrall's Lloyd's example both are about 1% above
//! (`validation/tests/reserving_munich_bootstrap.rs`).

use prospicio_core::RunObserver;
use std::sync::Mutex;

use prospicio_core::{Lag, Period, StreamRng};
use prospicio_prob::{
    ComponentKey, Distribution, InputHasher, KeyValue, PredictiveDistribution, Provenance,
};

use crate::completed::{
    CellSummary, CompletedTriangle, DEFAULT_LEVELS, Rows, check_levels, fill, history,
};
use crate::development::{SigmaInterpolation, interpolate_sigma};
use crate::error::{Error, Result};
use crate::mack_bootstrap::MackProcess;
use crate::munich::{MunichChainLadder, MunichFit};
use crate::segments::FitTable;
use crate::triangle::{Segment, Triangle};

/// The Munich chain ladder bootstrapped after Liu and Verrall (2010): the
/// predictive distribution of the paid and incurred projections' reserves
/// and of each future cell; see the [module
/// documentation](crate::munich_bootstrap).
///
/// ```
/// use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, MunichBootstrap, Triangle};
/// use prospicio_prob::Distribution;
///
/// let origin = [2020, 2020, 2020, 2020, 2021, 2021, 2021, 2022, 2022, 2023].map(Month::january);
/// let tri = Triangle::from_long(&Long {
///     keys: &[],
///     origin: &origin,
///     development: DevelopmentColumn::Age(&[12, 24, 36, 48, 12, 24, 36, 12, 24, 12]),
///     values: &[
///         ("paid", &[100.0, 150.0, 165.0, 170.0, 110.0, 170.0, 180.0, 120.0, 175.0, 130.0]),
///         ("incurred", &[160.0, 175.0, 172.0, 171.0, 150.0, 190.0, 185.0, 200.0, 185.0, 210.0]),
///     ],
///     origin_grain: Grain::Year,
///     development_grain: Grain::Year,
///     cumulative: true,
/// })?;
/// let boot = MunichBootstrap { n_sims: 2_000, seed: 1, ..Default::default() };
/// let fit = boot.fit(&tri, "paid", "incurred")?;
/// assert_eq!(fit.reserves_paid.dims(), ["origin"]);
/// // 2020 is fully developed: no paid reserve.
/// assert!(fit.reserves_paid.draw_matrix().chunks(4).all(|row| row[0] == 0.0));
/// assert!(fit.reserves_paid.std_dev() > 0.0);
/// // The completed paid triangle, each projected cell with its spread.
/// let paid = fit.completed_paid(&tri, "paid", &[])?;
/// assert!(paid.std_dev(3, 3).unwrap() > 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct MunichBootstrap {
    /// The Munich chain ladder whose fit is bootstrapped: each column's
    /// Mack model (volume-weighted, its sigma interpolation also filling
    /// the pseudo sigmas). Its tails must leave a factor of 1: the bootstrap
    /// develops to the oldest age (a tail is a later item).
    pub munich: MunichChainLadder,
    /// Number of simulations.
    pub n_sims: usize,
    /// Seed of the simulation streams; simulation `i` uses stream `i`.
    pub seed: u64,
    /// Process error on each next cumulative paid and incurred value, with
    /// the Munich mean and variance `sigma*^2 |C|`. Normal by default, as
    /// Liu and Verrall draw it; [`MackProcess::Gamma`] and
    /// [`MackProcess::Lognormal`] keep the values positive,
    /// [`MackProcess::Residuals`] resamples the column's own link-ratio
    /// residuals standardised to mean 0 and variance 1 over the pool, so
    /// that each draw has the Munich mean and variance, and
    /// [`MackProcess::None`] leaves the parameter error only. A column
    /// whose variance is 0 at every step (every link ratio at its factor)
    /// needs no pool and is projected at its mean; a positive variance with
    /// fewer than two different residuals to standardise makes the fit
    /// return [`Error::Munich`].
    pub process: MackProcess,
    /// The percentile levels at which each projected cell's simulated
    /// cumulative value is summarised, for
    /// [`MunichBootstrapFit::completed_paid`] and
    /// [`completed_incurred`](MunichBootstrapFit::completed_incurred); 5%,
    /// 50% and 95% by default, none when empty.
    pub cell_levels: Vec<f64>,
}

impl Default for MunichBootstrap {
    fn default() -> Self {
        Self {
            munich: MunichChainLadder::default(),
            n_sims: 10_000,
            seed: 0,
            process: MackProcess::Normal,
            cell_levels: DEFAULT_LEVELS.to_vec(),
        }
    }
}

/// A fitted bootstrap of the Munich chain ladder ([`MunichBootstrap::fit`]).
#[derive(Debug, Clone)]
pub struct MunichBootstrapFit {
    /// The Munich chain ladder on the observed triangle, as
    /// [`MunichChainLadder::fit`] gives it: its point estimates, and in its
    /// `paid` and `incurred` the separate chain ladders' Mack standard
    /// errors, which are not the Munich projection's.
    pub munich: MunichFit,
    /// The bias-adjusted Pearson residuals of the paid link ratios, the
    /// first of each quadruple, row-major over origin × development:
    /// element `(o, k)` is the link from age `k` to `k + 1`. NaN where the
    /// link gives no quadruple (no link, or a factor with a single link
    /// ratio) or the column's sigma is 0 there.
    pub residuals_paid: Vec<f64>,
    /// The incurred-to-paid ratio residuals at each link's starting cell,
    /// the second of each quadruple, laid out as
    /// [`residuals_paid`](Self::residuals_paid).
    pub residuals_q_inverse: Vec<f64>,
    /// The incurred link-ratio residuals, the third of each quadruple.
    pub residuals_incurred: Vec<f64>,
    /// The paid-to-incurred ratio residuals at each link's starting cell,
    /// the fourth of each quadruple.
    pub residuals_q: Vec<f64>,
    /// Joint distribution of the paid projection's reserve, each origin's
    /// simulated paid at the oldest age less its latest paid: dimension
    /// `origin`, one component per origin period.
    pub reserves_paid: PredictiveDistribution,
    /// Joint distribution of the incurred projection's reserve, each
    /// origin's simulated incurred at the oldest age less its latest
    /// **paid** (the outstanding claims the incurred projection implies, as
    /// Liu and Verrall's Table 3 reports it), row `i` the same simulation
    /// as in [`reserves_paid`](Self::reserves_paid). Its IBNR on incurred
    /// is this less each origin's case reserve, `latest_incurred -
    /// latest_paid`, a constant.
    pub reserves_incurred: PredictiveDistribution,
    /// Each projected paid cell's simulated cumulative value summarised at
    /// [`MunichBootstrap::cell_levels`]; `None` when those were empty.
    pub cell_summary_paid: Option<CellSummary>,
    /// Each projected incurred cell's simulated cumulative value summarised
    /// at [`MunichBootstrap::cell_levels`]; `None` when those were empty.
    pub cell_summary_incurred: Option<CellSummary>,
    /// The observed links and cells and the pool, for
    /// [`resampled`](Self::resampled).
    model: Model,
}

/// The parameters one simulation of [`MunichBootstrap`] estimates from its
/// resampled residuals ([`MunichBootstrapFit::resampled`]), and the
/// projection they give with no process error.
#[derive(Debug, Clone, PartialEq)]
pub struct MunichResample {
    /// The pseudo paid factors `f*_P`, one per link.
    pub ldf_paid: Vec<f64>,
    /// The pseudo paid sigmas `sigma*_P`, one per link.
    pub sigma_paid: Vec<f64>,
    /// The pseudo incurred factors `f*_I`.
    pub ldf_incurred: Vec<f64>,
    /// The pseudo incurred sigmas `sigma*_I`.
    pub sigma_incurred: Vec<f64>,
    /// The pseudo paid-to-incurred ratios `q*`, one per age.
    pub q: Vec<f64>,
    /// The pseudo incurred-to-paid ratios `q*^-1`, one per age; unlike the
    /// fit's, not `1 / q*`.
    pub q_inverse: Vec<f64>,
    /// The pseudo deviations `rho*_P` of the incurred-to-paid ratios.
    pub rho_paid: Vec<f64>,
    /// The pseudo deviations `rho*_I` of the paid-to-incurred ratios.
    pub rho_incurred: Vec<f64>,
    /// The slope `lambda*_P` of the drawn paid residuals on the drawn
    /// incurred-to-paid ones.
    pub lambda_paid: f64,
    /// The slope `lambda*_I` of the drawn incurred residuals on the drawn
    /// paid-to-incurred ones.
    pub lambda_incurred: f64,
    /// Each origin's paid at the oldest age under these parameters, with no
    /// process error.
    pub ultimate_paid: Vec<f64>,
    /// Each origin's incurred at the oldest age under these parameters,
    /// with no process error.
    pub ultimate_incurred: Vec<f64>,
}

/// One link of one origin observed at both ages: the paid and incurred at
/// its start and end, and the quadruple it gives, if any.
#[derive(Debug, Clone, Copy)]
struct Link {
    p0: f64,
    p1: f64,
    i0: f64,
    i1: f64,
    slot: Option<usize>,
}

/// One cell of one age: the paid and incurred there, and the quadruple of
/// the link that starts there, if any.
#[derive(Debug, Clone, Copy)]
struct Cell {
    p: f64,
    i: f64,
    slot: Option<usize>,
}

/// What every simulation of one fit shares: the observed links and cells,
/// the pool of quadruples, and the fit's own parameters.
#[derive(Debug, Clone)]
struct Model {
    /// Per link `k`, every origin's link observed at both ages.
    links: Vec<Vec<Link>>,
    /// Per age, every origin's observed cell.
    cells: Vec<Vec<Cell>>,
    /// The bias-adjusted quadruples `[paid, q_inverse, incurred, q]`, link
    /// by link and within a link by origin; quadruple `s` is the one of the
    /// links and cells whose `slot` is `s`. A residual is NaN where its
    /// deviation is 0 (every observation at its centre).
    pool: Vec<[f64; 4]>,
    /// The link `k` of each slot, whose deviations decide which of the
    /// slot's four pseudo values a drawn quadruple moves.
    link_of: Vec<usize>,
    /// The slots whose quadruples can be drawn: finite in each of the four
    /// residuals whose deviation is positive at some slot. The destinations
    /// are every slot; the donors only these.
    donors: Vec<usize>,
    /// The finite paid and incurred link-ratio residuals standardised to
    /// mean 0 and variance 1 over the pool (population moments), for the
    /// [`MackProcess::Residuals`] process, so that its draw has the Munich
    /// mean and variance exactly; `None` when fewer than two values differ.
    process_pool: [Option<Vec<f64>>; 2],
    ldf: [Vec<f64>; 2],
    sigma: [Vec<f64>; 2],
    q: Vec<f64>,
    q_inverse: Vec<f64>,
    rho: [Vec<f64>; 2],
    sigma_interpolation: [SigmaInterpolation; 2],
    terminal_sigmas: Option<[f64; 2]>,
    latest_position: Vec<usize>,
    latest: [Vec<f64>; 2],
    /// The slot of each origin's link from each age, row-major over origin
    /// × development, `None` where the link gives no quadruple.
    starts: Vec<Option<usize>>,
}

/// One simulation's parameters, as [`MunichResample`] without the
/// projection.
struct Params {
    ldf: [Vec<f64>; 2],
    sigma: [Vec<f64>; 2],
    q: Vec<f64>,
    q_inverse: Vec<f64>,
    rho: [Vec<f64>; 2],
    lambda: [f64; 2],
}

/// Paid and incurred, as indices into the pairs of arrays above.
const PAID: usize = 0;
const INCURRED: usize = 1;

impl Model {
    fn new(
        fit: &MunichFit,
        munich: &MunichChainLadder,
        p: &Segment,
        i: &Segment,
        terminal_sigmas: Option<[f64; 2]>,
    ) -> Self {
        let (cp, ci) = (&fit.paid.chain_ladder, &fit.incurred.chain_ladder);
        let (dp, di) = (&cp.development, &ci.development);
        let n_dev = p.n_dev;
        let n_origins = p.n_origins;
        let mut pool = Vec::new();
        let mut link_of = Vec::new();
        let mut links = Vec::with_capacity(n_dev.saturating_sub(1));
        let mut starts = vec![None; n_origins * n_dev];
        for k in 0..n_dev.saturating_sub(1) {
            let resampled = dp.n_links[k] >= 2 && di.n_links[k] >= 2;
            let adjust = (dp.n_links[k] as f64 / (dp.n_links[k] as f64 - 1.0)).sqrt();
            let mut at_k = Vec::new();
            for o in 0..n_origins {
                let (Some(p0), Some(p1), Some(i0), Some(i1)) =
                    (p.get(o, k), p.get(o, k + 1), i.get(o, k), i.get(o, k + 1))
                else {
                    continue;
                };
                let slot = resampled.then(|| {
                    // The same residuals as `MunichFit`'s regressions.
                    let quad = [
                        (p1 / p0 - cp.ldf()[k]) / dp.sigma[k] * p0.sqrt(),
                        (i0 / p0 - 1.0 / fit.q[k]) / fit.rho_paid[k] * p0.sqrt(),
                        (i1 / i0 - ci.ldf()[k]) / di.sigma[k] * i0.sqrt(),
                        (p0 / i0 - fit.q[k]) / fit.rho_incurred[k] * i0.sqrt(),
                    ];
                    // A zero deviation gives 0/0, or a ratio over 0 where
                    // the factor rounds a unit in the last place away from
                    // the equal ratios: either way no residual, NaN.
                    pool.push(quad.map(|r| if r.is_finite() { r * adjust } else { f64::NAN }));
                    link_of.push(k);
                    pool.len() - 1
                });
                starts[o * n_dev + k] = slot;
                at_k.push(Link {
                    p0,
                    p1,
                    i0,
                    i1,
                    slot,
                });
            }
            links.push(at_k);
        }
        let cells = (0..n_dev)
            .map(|d| {
                (0..n_origins)
                    .filter_map(|o| {
                        Some(Cell {
                            p: p.get(o, d)?,
                            i: i.get(o, d)?,
                            slot: starts[o * n_dev + d],
                        })
                    })
                    .collect()
            })
            .collect();
        let finite = |j: usize| -> Vec<f64> {
            pool.iter()
                .map(|q| q[j])
                .filter(|r| r.is_finite())
                .collect()
        };
        let process_pool = [standardised(finite(0)), standardised(finite(2))];
        let mut model = Self {
            links,
            cells,
            process_pool,
            pool,
            link_of,
            donors: Vec::new(),
            ldf: [cp.ldf().to_vec(), ci.ldf().to_vec()],
            sigma: [dp.sigma.clone(), di.sigma.clone()],
            q: fit.q.clone(),
            q_inverse: fit.q_inverse.clone(),
            rho: [fit.rho_paid.clone(), fit.rho_incurred.clone()],
            terminal_sigmas,
            sigma_interpolation: [
                munich.paid.sigma_interpolation,
                munich.incurred.sigma_interpolation,
            ],
            latest_position: fit.latest_position.clone(),
            latest: [fit.latest_paid.clone(), fit.latest_incurred.clone()],
            starts,
        };
        // A residual is needed where some destination's deviation is
        // positive; a quadruple missing a needed one cannot be drawn whole.
        let needed = model.needed();
        model.donors = (0..model.pool.len())
            .filter(|&s| needed.iter().all(|&j| model.pool[s][j].is_finite()))
            .collect();
        model
    }

    /// Whether residual `j` of a quadruple drawn into slot `s` moves its
    /// pseudo value: the slot's deviation for it is positive. Where it is 0
    /// every observation sits at the centre, and the pseudo value is the
    /// observed one whatever is drawn.
    fn varies(&self, s: usize, j: usize) -> bool {
        let k = self.link_of[s];
        let dev = match j {
            0 => self.sigma[PAID][k],
            1 => self.rho[PAID][k],
            2 => self.sigma[INCURRED][k],
            _ => self.rho[INCURRED][k],
        };
        dev > 0.0
    }

    /// The residuals (0 to 3) whose deviation is positive at some slot.
    fn needed(&self) -> Vec<usize> {
        (0..4)
            .filter(|&j| (0..self.pool.len()).any(|s| self.varies(s, j)))
            .collect()
    }

    /// The parameters estimated from the quadruple `quad(s)` drawn for each
    /// slot `s`, Liu and Verrall's steps 2 to 5.
    fn params(&self, quad: impl Fn(usize) -> [f64; 4]) -> Params {
        let n_dev = self.cells.len();
        let n_links = self.links.len();
        // The quadruple drawn into each slot, all four residuals from the
        // same donor, except those whose deviation is 0 at the slot: they
        // are known to be at their centre, are NaN as in the fit's own
        // residuals, and leave the observed value.
        let drawn: Vec<[f64; 4]> = (0..self.pool.len())
            .map(|s| {
                let mut d = quad(s);
                for (j, r) in d.iter_mut().enumerate() {
                    if !self.varies(s, j) {
                        *r = f64::NAN;
                    }
                }
                d
            })
            .collect();

        // A pseudo value: the centre plus the drawn residual times the
        // deviation over the root of the weight, or the observed value
        // where there is no residual (no slot, or a deviation of 0 there).
        let pseudo =
            |slot: Option<usize>, j: usize, centre: f64, dev: f64, w: f64, seen: f64| match slot
                .map(|s| drawn[s][j])
            {
                Some(r) if r.is_finite() => centre + r * dev / w.sqrt(),
                _ => seen,
            };

        let mut ldf = [Vec::with_capacity(n_links), Vec::with_capacity(n_links)];
        let mut sigma: [Vec<Option<f64>>; 2] = [vec![], vec![]];
        for (k, at_k) in self.links.iter().enumerate() {
            for (c, j) in [(PAID, 0), (INCURRED, 2)] {
                let (f, s) = (self.ldf[c][k], self.sigma[c][k]);
                let pairs: Vec<(f64, f64)> = at_k
                    .iter()
                    .map(|l| {
                        let (x0, x1) = if c == PAID {
                            (l.p0, l.p1)
                        } else {
                            (l.i0, l.i1)
                        };
                        (x0, pseudo(l.slot, j, f, s, x0, x1 / x0))
                    })
                    .collect();
                let w: f64 = pairs.iter().map(|(x, _)| x).sum();
                let fk = pairs.iter().map(|(x, r)| x * r).sum::<f64>() / w;
                ldf[c].push(fk);
                sigma[c].push((pairs.len() >= 2).then(|| {
                    // Every pseudo link ratio the same (a flat link keeps
                    // its observed ones; one donor drawn into equal
                    // weights gives equal ones): a measured 0, whatever the
                    // round-off of re-averaging them, so that it is no
                    // point of the fill below.
                    if all_equal(pairs.iter().map(|p| p.1)) {
                        return 0.0;
                    }
                    let ss: f64 = pairs.iter().map(|(x, r)| x * (r - fk).powi(2)).sum();
                    (ss / (pairs.len() - 1) as f64).sqrt()
                }));
            }
        }
        // A sigma* the resample cannot fill (fewer than two positive values
        // to fit the log-linear line, as when every pseudo link ratio of a
        // short column drew a zero residual) is the fit's. A measured 0
        // (above) stays 0 and is left out of the fill, as in the fit; only
        // a link with a single ratio is filled.
        let sigma = [0, 1].map(|c| {
            let mut filled = interpolate_sigma(&sigma[c], self.sigma_interpolation[c]);
            for (v, &fit) in filled.iter_mut().zip(&self.sigma[c]) {
                if !v.is_finite() {
                    *v = fit;
                }
            }
            // This link has no residual in the resampling pool. Keep
            // the supplied process scale in every refit as in the fit.
            if let Some(last) = self.terminal_sigmas {
                filled[n_links - 1] = last[c];
            }
            filled
        });

        let mut q = Vec::with_capacity(n_dev);
        let mut q_inverse = Vec::with_capacity(n_dev);
        let mut rho: [Vec<Option<f64>>; 2] = [vec![], vec![]];
        for (d, at_d) in self.cells.iter().enumerate() {
            // Paid weights the incurred-to-paid ratio, incurred the
            // paid-to-incurred one.
            let inverse: Vec<(f64, f64, bool)> = at_d
                .iter()
                .map(|c| {
                    let r = pseudo(
                        c.slot,
                        1,
                        self.q_inverse[d],
                        self.rho[PAID][d],
                        c.p,
                        c.i / c.p,
                    );
                    (c.p, r, c.slot.is_some())
                })
                .collect();
            let direct: Vec<(f64, f64, bool)> = at_d
                .iter()
                .map(|c| {
                    let r = pseudo(c.slot, 3, self.q[d], self.rho[INCURRED][d], c.i, c.p / c.i);
                    (c.i, r, c.slot.is_some())
                })
                .collect();
            let mut centres = [0.0; 2];
            for (c, ratios) in [(PAID, &inverse), (INCURRED, &direct)] {
                let w: f64 = ratios.iter().map(|(x, _, _)| x).sum();
                let centre = ratios.iter().map(|(x, r, _)| x * r).sum::<f64>() / w;
                centres[c] = centre;
                // Step 5: over the cells that drew a residual.
                let drew: Vec<&(f64, f64, bool)> = ratios.iter().filter(|t| t.2).collect();
                rho[c].push((drew.len() >= 2).then(|| {
                    // Every cell's ratio the same, those that drew and the
                    // oldest age's alike, so the centre is made of them: a
                    // measured 0, as in the fit. Equal drawn ratios away
                    // from a centre that other cells move keep the formula.
                    if all_equal(ratios.iter().map(|t| t.1)) {
                        return 0.0;
                    }
                    let ss: f64 = drew.iter().map(|(x, r, _)| x * (r - centre).powi(2)).sum();
                    (ss / (drew.len() - 1) as f64).sqrt()
                }));
            }
            q_inverse.push(centres[PAID]);
            q.push(centres[INCURRED]);
        }
        let rho = [0, 1].map(|c| {
            let mut filled = interpolate_sigma(&rho[c], SigmaInterpolation::LogLinear);
            for (v, &fit) in filled.iter_mut().zip(&self.rho[c]) {
                if !v.is_finite() {
                    *v = fit;
                }
            }
            filled
        });

        // Step 4: the slopes of the drawn residuals.
        let slope = |y: usize, x: usize| {
            let (mut xy, mut xx) = (0.0, 0.0);
            for d in &drawn {
                if d[x].is_finite() && d[y].is_finite() {
                    xy += d[x] * d[y];
                    xx += d[x] * d[x];
                }
            }
            if xx > 0.0 { xy / xx } else { 0.0 }
        };
        Params {
            ldf,
            sigma,
            q,
            q_inverse,
            rho,
            lambda: [slope(0, 1), slope(2, 3)],
        }
    }

    /// Projects every origin from its latest observed paid and incurred to
    /// the oldest age under `params` (step 7), each next value drawn by
    /// `process` from `rng` (paid, then incurred, step by step, origin by
    /// origin). `keep(origin, step, paid, incurred)` takes each projected
    /// pair. Returns the paid and incurred at the oldest age, or the column
    /// (`PAID` or `INCURRED`) whose residual process met a positive
    /// variance without a pool to draw from.
    fn project(
        &self,
        params: &Params,
        process: MackProcess,
        rng: &mut StreamRng,
        mut keep: impl FnMut(usize, usize, f64, f64),
    ) -> std::result::Result<[Vec<f64>; 2], usize> {
        let n_dev = self.cells.len();
        let n_origins = self.latest_position.len();
        let [mut last_paid, mut last_incurred] = [vec![0.0; n_origins], vec![0.0; n_origins]];
        let correction = |c: usize, k: usize, ratio: f64, centre: f64| {
            let lambda = params.lambda[c];
            if lambda == 0.0 {
                return 0.0;
            }
            let v = lambda * params.sigma[c][k] / params.rho[c][k] * (ratio - centre);
            // As the fit: a missing correction is 0.
            if v.is_nan() { 0.0 } else { v }
        };
        // A zero variance is the mean and never reaches the pool; only a
        // positive one needs the standardised residuals.
        let draw = |c: usize, mean: f64, variance: f64, rng: &mut StreamRng| {
            match (process, self.process_pool[c].as_deref()) {
                (MackProcess::Residuals, None) if variance != 0.0 => {
                    // A NaN variance fails the simulation as any other.
                    if variance.is_nan() {
                        Ok(f64::NAN)
                    } else {
                        Err(c)
                    }
                }
                (_, pool) => Ok(process.draw(mean, variance, pool.unwrap_or(&[]), rng)),
            }
        };
        for o in 0..n_origins {
            let (mut pv, mut iv) = (self.latest[PAID][o], self.latest[INCURRED][o]);
            for k in self.latest_position[o]..n_dev - 1 {
                let mp =
                    pv * (params.ldf[PAID][k] + correction(PAID, k, iv / pv, params.q_inverse[k]));
                let mi =
                    iv * (params.ldf[INCURRED][k] + correction(INCURRED, k, pv / iv, params.q[k]));
                let vp = params.sigma[PAID][k].powi(2) * pv.abs();
                let vi = params.sigma[INCURRED][k].powi(2) * iv.abs();
                pv = draw(PAID, mp, vp, rng)?;
                iv = draw(INCURRED, mi, vi, rng)?;
                keep(o, k + 1, pv, iv);
            }
            (last_paid[o], last_incurred[o]) = (pv, iv);
        }
        Ok([last_paid, last_incurred])
    }
}

impl MunichBootstrap {
    /// Bootstraps the Munich chain ladder of the `paid` and `incurred`
    /// columns of a single-segment cumulative triangle; see the [module
    /// documentation](crate::munich_bootstrap). The triangle must fit
    /// [`MunichChainLadder::fit`] with [`munich`](Self::munich), whose
    /// tails must be none ([`Error::NotSupported`]), and give at least one
    /// quadruple of residuals (a factor with two link ratios) and, when a
    /// residual varies somewhere, one finite in each that does, or the call
    /// returns [`Error::Bootstrap`]. A simulation whose projection is not
    /// finite (a value drawn at zero under a normal process, from which a
    /// ratio is taken) fails, and the call returns [`Error::Munich`] with
    /// the number that failed.
    pub fn fit(
        &self,
        triangle: &Triangle,
        paid: &str,
        incurred: &str,
    ) -> Result<MunichBootstrapFit> {
        self.fit_observed(triangle, paid, incurred, None)
    }

    /// [`Self::fit`] with progress in blocks of up to 256 joint simulations.
    pub fn fit_observed(
        &self,
        triangle: &Triangle,
        paid: &str,
        incurred: &str,
        observer: Option<&dyn RunObserver>,
    ) -> Result<MunichBootstrapFit> {
        self.fit_with_terminal_sigmas_observed(triangle, paid, incurred, None, observer)
    }

    /// Use the supplied paid and incurred sigmas for the final link
    /// of the point fit and every refit. See
    /// [`MunichChainLadder::fit_with_terminal_sigmas`] for the conditions.
    pub fn fit_with_terminal_sigmas(
        &self,
        triangle: &Triangle,
        paid: &str,
        incurred: &str,
        terminal_sigmas: [f64; 2],
    ) -> Result<MunichBootstrapFit> {
        self.fit_with_terminal_sigmas_observed(
            triangle,
            paid,
            incurred,
            Some(terminal_sigmas),
            None,
        )
    }

    /// [`Self::fit_observed`] with an optional fixed pair of final
    /// link sigmas, paid then incurred.
    pub fn fit_with_terminal_sigmas_observed(
        &self,
        triangle: &Triangle,
        paid: &str,
        incurred: &str,
        terminal_sigmas: Option<[f64; 2]>,
        observer: Option<&dyn RunObserver>,
    ) -> Result<MunichBootstrapFit> {
        check_levels(&self.cell_levels)?;
        let munich =
            self.munich
                .fit_with_terminal_sigmas(triangle, paid, incurred, terminal_sigmas)?;
        for (mack, name) in [
            (&munich.paid, "tail_paid"),
            (&munich.incurred, "tail_incurred"),
        ] {
            if mack.chain_ladder.tail.factor != 1.0 {
                return Err(Error::NotSupported {
                    setting: name,
                    method: "the Munich chain ladder bootstrap",
                    reason: "Liu and Verrall's bootstrap develops to the oldest age",
                });
            }
        }
        let (p, i) = (triangle.segment(paid)?, triangle.segment(incurred)?);
        let model = Model::new(&munich, &self.munich, &p, &i, terminal_sigmas);
        if model.pool.is_empty() {
            return Err(Error::Bootstrap(
                "the Munich bootstrap has no residuals to resample: no factor has two link ratios",
            ));
        }
        if model.donors.is_empty() && !model.needed().is_empty() {
            return Err(Error::Bootstrap(
                "the Munich bootstrap has no quadruple to draw: none is finite in each of the four \
                 residuals whose deviation is positive at some link",
            ));
        }
        let n_origins = p.n_origins;
        let n_dev = p.n_dev;
        // The projected cells, origin by origin and age by age.
        let (origins, ages) = (&p.origins, &p.ages);
        let keys: Vec<(Period, Lag)> = (0..n_origins)
            .flat_map(|o| {
                ((model.latest_position[o] + 1)..n_dev).map(move |d| (origins[o], ages[d]))
            })
            .collect();
        let offsets: Vec<usize> = {
            let mut at = 0;
            (0..n_origins)
                .map(|o| {
                    let s = at;
                    at += n_dev - 1 - model.latest_position[o];
                    s
                })
                .collect()
        };
        let n_cells = keys.len();
        let width = 2 * n_origins + 2 * n_cells;
        let components: Vec<ComponentKey> =
            (0..width).map(|j| vec![KeyValue::Int(j as i64)]).collect();
        let mut provenance = self.provenance(&p, &i, paid, incurred);
        if let Some([paid_sigma, incurred_sigma]) = terminal_sigmas {
            provenance = provenance
                .param("terminal_sigma_paid", paid_sigma)
                .param("terminal_sigma_incurred", incurred_sigma);
        }
        let failed = Mutex::new(0usize);
        // Per column, the simulations whose residual process met a positive
        // variance with no pool to standardise.
        let unpooled = Mutex::new([0usize; 2]);
        let (n_pool, n_donors) = (model.pool.len(), model.donors.len());
        let wide = PredictiveDistribution::simulate_observed(
            true,
            vec!["output".into()],
            components,
            self.n_sims,
            self.seed,
            provenance,
            observer,
            |rng, row| {
                // Every slot draws a donor; with none, nothing varies and
                // every slot keeps its observed values.
                let picks: Vec<usize> = if n_donors == 0 {
                    (0..n_pool).collect()
                } else {
                    (0..n_pool)
                        .map(|_| model.donors[pick(n_donors, rng)])
                        .collect()
                };
                let params = model.params(|s| model.pool[picks[s]]);
                let (head, cells) = row.split_at_mut(2 * n_origins);
                let (paid_cells, incurred_cells) = cells.split_at_mut(n_cells);
                let mut previous = [model.latest[PAID].clone(), model.latest[INCURRED].clone()];
                let projected = model.project(&params, self.process, rng, |o, d, pv, iv| {
                    let at = offsets[o] + d - model.latest_position[o] - 1;
                    paid_cells[at] = pv - previous[PAID][o];
                    incurred_cells[at] = iv - previous[INCURRED][o];
                    previous[PAID][o] = pv;
                    previous[INCURRED][o] = iv;
                });
                let last = match projected {
                    Ok(last) => last,
                    Err(c) => {
                        row.fill(0.0);
                        unpooled.lock().unwrap_or_else(|e| e.into_inner())[c] += 1;
                        return;
                    }
                };
                for o in 0..n_origins {
                    head[o] = last[PAID][o] - model.latest[PAID][o];
                    head[n_origins + o] = last[INCURRED][o] - model.latest[PAID][o];
                }
                if row.iter().any(|x| !x.is_finite()) {
                    // Keep the draws finite; the failure is reported.
                    row.fill(0.0);
                    *failed.lock().unwrap_or_else(|e| e.into_inner()) += 1;
                }
            },
        )?;
        let unpooled = unpooled.into_inner().unwrap_or_else(|e| e.into_inner());
        for (c, name) in [(PAID, "paid"), (INCURRED, "incurred")] {
            if unpooled[c] > 0 {
                return Err(Error::Munich(format!(
                    "the residual process needs a positive {name} innovation variance in {} of \
                     {} simulations, but fewer than two different finite {name} link-ratio \
                     residuals are there to standardise; choose another process",
                    unpooled[c], self.n_sims
                )));
            }
        }
        let failed = failed.into_inner().unwrap_or_else(|e| e.into_inner());
        if failed > 0 {
            return Err(Error::Munich(format!(
                "{failed} of {} simulations of the bootstrap gave a value that is not finite: a \
                 simulated paid or incurred value reached zero, from which a ratio is taken; a \
                 positive process (gamma or lognormal) avoids it",
                self.n_sims
            )));
        }

        let rows = wide.draw_matrix();
        let column = |offset: usize, n: usize| -> Vec<f64> {
            rows.chunks(width)
                .flat_map(|r| r[offset..offset + n].iter().copied())
                .collect()
        };
        let origin_keys: Vec<ComponentKey> = p.origins.iter().map(|&o| vec![o.into()]).collect();
        let reserves = |offset: usize, response: &str| {
            PredictiveDistribution::from_draws(
                vec!["origin".into()],
                origin_keys.clone(),
                column(offset, n_origins),
                wide.provenance().clone().param("response", response),
            )
        };
        let reserves_paid = reserves(0, "paid")?;
        let reserves_incurred = reserves(n_origins, "incurred")?;
        let summary = |offset: usize, latest: &[f64]| -> Result<Option<CellSummary>> {
            if self.cell_levels.is_empty() {
                return Ok(None);
            }
            Ok(Some(CellSummary::of_draws(
                &p.origins,
                latest,
                &keys,
                self.n_sims,
                |s, j| rows[s * width + offset + j],
                &self.cell_levels,
            )?))
        };
        let cell_summary_paid = summary(2 * n_origins, &model.latest[PAID])?;
        let cell_summary_incurred = summary(2 * n_origins + n_cells, &model.latest[INCURRED])?;
        let grid = |j: usize| -> Vec<f64> {
            model
                .starts
                .iter()
                .map(|s| s.map_or(f64::NAN, |s| model.pool[s][j]))
                .collect()
        };
        Ok(MunichBootstrapFit {
            residuals_paid: grid(0),
            residuals_q_inverse: grid(1),
            residuals_incurred: grid(2),
            residuals_q: grid(3),
            munich,
            reserves_paid,
            reserves_incurred,
            cell_summary_paid,
            cell_summary_incurred,
            model,
        })
    }

    fn provenance(&self, p: &Segment, i: &Segment, paid: &str, incurred: &str) -> Provenance {
        let mut hasher = InputHasher::new();
        hasher.str(paid);
        hasher.str(incurred);
        for s in [p, i] {
            for o in 0..s.n_origins {
                hasher.str(&s.origins[o].to_string());
                for d in 0..s.n_dev {
                    if let Some(v) = s.get(o, d) {
                        hasher.i64(s.ages[d] as i64);
                        hasher.f64s(&[v]);
                    }
                }
            }
        }
        Provenance::new("munich_bootstrap")
            .param("n_sims", self.n_sims)
            .param("process", format!("{:?}", self.process))
            .param("paid_development", format!("{:?}", self.munich.paid))
            .param(
                "incurred_development",
                format!("{:?}", self.munich.incurred),
            )
            .param("paid", paid)
            .param("incurred", incurred)
            .version("prospicio-reserving", env!("CARGO_PKG_VERSION"))
            .input_hash(hasher.finish())
    }
}

/// The values standardised to mean 0 and variance 1 (population moments,
/// over the values themselves), or `None` when fewer than two differ.
/// Whether every value is the same finite `f64`.
fn all_equal(mut values: impl Iterator<Item = f64>) -> bool {
    let Some(first) = values.next() else {
        return true;
    };
    first.is_finite() && values.all(|v| v == first)
}

fn standardised(values: Vec<f64>) -> Option<Vec<f64>> {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sd = (values.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n).sqrt();
    // Equal values give a mean off them by round-off, and a tiny sd.
    let differ = values.iter().any(|&r| r != values[0]);
    (differ && sd > 0.0).then(|| values.iter().map(|r| (r - mean) / sd).collect())
}

/// An index into a pool of `n` drawn uniformly from `rng`.
fn pick(n: usize, rng: &mut StreamRng) -> usize {
    ((rng.next_open01() * n as f64) as usize).min(n - 1)
}

impl MunichBootstrapFit {
    /// The parameters a simulation estimates when link position `s` (the
    /// quadruples in the order of the residual grids, link by link and
    /// within a link by origin) draws quadruple `picks[s]` of the pool, and
    /// the projection they give with no process error: Liu and Verrall's
    /// steps 2 to 6 for one resample. Fails with [`Error::Bootstrap`]
    /// unless there is one pick per quadruple (per link at a factor with
    /// two or more link ratios in both columns), each one of the pool's
    /// that can be drawn: finite in every residual whose deviation is
    /// positive at some link. A quadruple from a link whose sigma or rho is
    /// 0 is NaN in that residual, and cannot be drawn when another link
    /// needs it.
    pub fn resampled(&self, picks: &[usize]) -> Result<MunichResample> {
        let model = &self.model;
        let n = model.pool.len();
        if picks.len() != n || picks.iter().any(|&k| k >= n) {
            return Err(Error::Bootstrap(
                "resampled takes one pick per quadruple of residuals, each below their number",
            ));
        }
        if !model.donors.is_empty() && picks.iter().any(|k| model.donors.binary_search(k).is_err())
        {
            return Err(Error::Bootstrap(
                "resampled cannot draw a quadruple that is not finite in a residual whose \
                 deviation is positive at some link",
            ));
        }
        let params = model.params(|s| model.pool[picks[s]]);
        let mut rng = StreamRng::new(0, 0);
        let Ok([ultimate_paid, ultimate_incurred]) =
            model.project(&params, MackProcess::None, &mut rng, |_, _, _, _| {})
        else {
            unreachable!("no process error draws from no pool");
        };
        let Params {
            ldf: [ldf_paid, ldf_incurred],
            sigma: [sigma_paid, sigma_incurred],
            q,
            q_inverse,
            rho: [rho_paid, rho_incurred],
            lambda: [lambda_paid, lambda_incurred],
        } = params;
        Ok(MunichResample {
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
        })
    }

    /// The completed triangle of paid: the observed cumulative cells of
    /// `column` of `triangle` (the paid column the bootstrap was fitted
    /// on), and after each origin's latest age each projected cell's
    /// simulated cumulative paid: its mean as the value, with its standard
    /// deviation and its percentiles at `levels` (the fit's
    /// [`MunichBootstrap::cell_levels`] when empty; any others must be
    /// among them). Each row ends at the latest paid plus the mean
    /// simulated paid reserve, not at the fit's
    /// [`ultimate_paid`](MunichFit::ultimate_paid): the bootstrap's mean is
    /// its own (see the [module documentation](crate::munich_bootstrap)).
    /// No tail age: the bootstrap develops to the oldest age.
    ///
    /// Fails with [`Error::Completed`] when the triangle's column is not
    /// the paid column the fit was made on or a level was not kept, and
    /// with [`Error::NotSupported`] when the fit kept no summary (its
    /// `cell_levels` were empty).
    pub fn completed_paid(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        self.completed(triangle, column, levels, PAID)
    }

    /// The completed triangle of incurred, as
    /// [`completed_paid`](Self::completed_paid): each projected cell the
    /// simulated cumulative incurred, each row ending at the latest
    /// incurred plus the mean simulated incurred development.
    pub fn completed_incurred(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        self.completed(triangle, column, levels, INCURRED)
    }

    fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
        response: usize,
    ) -> Result<CompletedTriangle> {
        let (mack, summary) = if response == PAID {
            (&self.munich.paid, &self.cell_summary_paid)
        } else {
            (&self.munich.incurred, &self.cell_summary_incurred)
        };
        let cl = &mack.chain_ladder;
        let segment = history(cl, triangle, column)?;
        let summary = summary.as_ref().ok_or(Error::NotSupported {
            setting: "cell_levels",
            method: "the Munich chain ladder bootstrap",
            reason: "the fit kept no summary of the cells (its cell_levels were empty), which \
                     the completed triangle reads: fit with cell_levels",
        })?;
        let rows = Rows {
            origins: &cl.origins,
            latest: &cl.latest,
            latest_position: &cl.latest_position,
            development: self.munich.development.clone(),
            has_tail_age: false,
        };
        fill(&segment, rows, summary, levels, column)
    }

    /// One row per origin: the Munich fit's `latest_paid`,
    /// `latest_incurred`, `ultimate_paid` and `ultimate_incurred`, its
    /// point reserves `reserve_paid` (paid ultimate less latest paid) and
    /// `reserve_incurred` (incurred ultimate less latest paid), and the
    /// bootstrap's `mean_paid`, `std_dev_paid`, `mean_incurred` and
    /// `std_dev_incurred` of the two reserves.
    pub fn to_long(&self) -> FitTable {
        let f = &self.munich;
        let point_incurred: Vec<f64> = f
            .ultimate_incurred
            .iter()
            .zip(&f.latest_paid)
            .map(|(u, l)| u - l)
            .collect();
        let moments = |d: &PredictiveDistribution| -> (Vec<f64>, Vec<f64>) {
            (0..d.n_components())
                .map(|j| {
                    let m = d
                        .marginal(&d.components()[j])
                        .expect("a component of its own");
                    (m.mean(), m.std_dev())
                })
                .unzip()
        };
        let (mean_paid, std_dev_paid) = moments(&self.reserves_paid);
        let (mean_incurred, std_dev_incurred) = moments(&self.reserves_incurred);
        FitTable {
            keys: Vec::new(),
            origin: Some(f.origins.clone()),
            age: None,
            values: [
                ("latest_paid", f.latest_paid.clone()),
                ("latest_incurred", f.latest_incurred.clone()),
                ("ultimate_paid", f.ultimate_paid.clone()),
                ("ultimate_incurred", f.ultimate_incurred.clone()),
                ("reserve_paid", f.reserve_paid()),
                ("reserve_incurred", point_incurred),
                ("mean_paid", mean_paid),
                ("std_dev_paid", std_dev_paid),
                ("mean_incurred", mean_incurred),
                ("std_dev_incurred", std_dev_incurred),
            ]
            .into_iter()
            .map(|(n, v)| (n.to_string(), v))
            .collect(),
        }
    }

    /// One row: the totals of [`to_long`](Self::to_long)'s point columns,
    /// the mean and standard deviation of the simulated total reserves, and
    /// `correlation`, the correlation of the paid and incurred
    /// projections' simulated total reserves.
    pub fn totals(&self) -> FitTable {
        let f = &self.munich;
        let sum = |v: &[f64]| v.iter().sum::<f64>();
        let (lp, li) = (sum(&f.latest_paid), sum(&f.latest_incurred));
        let (up, ui) = (f.total_ultimate_paid(), f.total_ultimate_incurred());
        let (tp, ti) = (self.reserves_paid.total(), self.reserves_incurred.total());
        FitTable {
            keys: Vec::new(),
            origin: None,
            age: None,
            values: [
                ("latest_paid", lp),
                ("latest_incurred", li),
                ("ultimate_paid", up),
                ("ultimate_incurred", ui),
                ("reserve_paid", up - lp),
                ("reserve_incurred", ui - lp),
                ("mean_paid", tp.mean()),
                ("std_dev_paid", tp.std_dev()),
                ("mean_incurred", ti.mean()),
                ("std_dev_incurred", ti.std_dev()),
                ("correlation", self.correlation()),
            ]
            .into_iter()
            .map(|(n, v)| (n.to_string(), vec![v]))
            .collect(),
        }
    }

    /// The correlation of the paid and incurred projections' simulated
    /// total reserves, simulation by simulation; NaN when either does not
    /// vary.
    pub fn correlation(&self) -> f64 {
        let row_sums = |d: &PredictiveDistribution| -> Vec<f64> {
            d.draw_matrix()
                .chunks(d.n_components())
                .map(|r| r.iter().sum())
                .collect()
        };
        let (a, b) = (
            row_sums(&self.reserves_paid),
            row_sums(&self.reserves_incurred),
        );
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(&b) {
            sab += (x - ma) * (y - mb);
            saa += (x - ma) * (x - ma);
            sbb += (y - mb) * (y - mb);
        }
        sab / (saa * sbb).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::triangle::{DevelopmentColumn, Long};
    use prospicio_core::{Grain, Month};

    /// Quarg and Mack's (2004) example, Liu and Verrall's Tables 1 and 2.
    const MCL_PAID: [&[f64]; 7] = [
        &[576.0, 1804.0, 1970.0, 2024.0, 2074.0, 2102.0, 2131.0],
        &[866.0, 1948.0, 2162.0, 2232.0, 2284.0, 2348.0],
        &[1412.0, 3758.0, 4252.0, 4416.0, 4494.0],
        &[2286.0, 5292.0, 5724.0, 5850.0],
        &[1868.0, 3778.0, 4648.0],
        &[1442.0, 4010.0],
        &[2044.0],
    ];
    const MCL_INCURRED: [&[f64]; 7] = [
        &[978.0, 2104.0, 2134.0, 2144.0, 2174.0, 2182.0, 2174.0],
        &[1844.0, 2552.0, 2466.0, 2480.0, 2508.0, 2454.0],
        &[2904.0, 4354.0, 4698.0, 4600.0, 4644.0],
        &[3502.0, 5958.0, 6070.0, 6142.0],
        &[2812.0, 4882.0, 4852.0],
        &[2642.0, 4406.0],
        &[5022.0],
    ];

    fn mcl() -> Triangle {
        paid_incurred(&MCL_PAID, &MCL_INCURRED)
    }

    /// A triangle of rows of paid and incurred from 2001, ages 12, 24, ...
    fn paid_incurred(paid: &[&[f64]], incurred: &[&[f64]]) -> Triangle {
        let (mut origin, mut ages, mut p, mut i) = (vec![], vec![], vec![], vec![]);
        for (k, (rp, ri)) in paid.iter().zip(incurred).enumerate() {
            for d in 0..rp.len() {
                origin.push(Month::january(2001 + k as i32));
                ages.push(12 * (d as Lag + 1));
                p.push(rp[d]);
                i.push(ri[d]);
            }
        }
        Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("paid", &p), ("incurred", &i)],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap()
    }

    fn model() -> (MunichFit, Model) {
        let tri = mcl();
        let munich = MunichChainLadder::default();
        let fit = munich.fit(&tri, "paid", "incurred").unwrap();
        let (p, i) = (
            tri.segment("paid").unwrap(),
            tri.segment("incurred").unwrap(),
        );
        let model = Model::new(&fit, &munich, &p, &i, None);
        (fit, model)
    }

    /// Each quadruple's bias adjustment, `sqrt(n_k / (n_k - 1))`.
    fn adjustments(model: &Model) -> Vec<f64> {
        let mut out = vec![0.0; model.pool.len()];
        for at_k in &model.links {
            let n = at_k.len() as f64;
            for l in at_k {
                if let Some(s) = l.slot {
                    out[s] = (n / (n - 1.0)).sqrt();
                }
            }
        }
        out
    }

    fn close(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).abs() <= tol * w.abs().max(1.0),
                "got {got:?}, want {want:?}"
            );
        }
    }

    #[test]
    fn each_link_drawing_its_own_unadjusted_residuals_gives_the_fit() {
        let (fit, model) = model();
        assert_eq!(model.pool.len(), fit.n_residuals_paid);
        let adjust = adjustments(&model);
        let params = model.params(|s| model.pool[s].map(|r| r / adjust[s]));
        let (cp, ci) = (&fit.paid.chain_ladder, &fit.incurred.chain_ladder);
        close(&params.ldf[PAID], cp.ldf(), 1e-13);
        close(&params.ldf[INCURRED], ci.ldf(), 1e-13);
        close(&params.sigma[PAID], &cp.development.sigma, 1e-12);
        close(&params.sigma[INCURRED], &ci.development.sigma, 1e-12);
        close(&params.q, &fit.q, 1e-13);
        close(&params.q_inverse, &fit.q_inverse, 1e-13);
        close(&[params.lambda[PAID]], &[fit.lambda_paid], 1e-13);
        close(&[params.lambda[INCURRED]], &[fit.lambda_incurred], 1e-13);
        // rho* is the paper's step 5, over the cells that drew a residual
        // (not the latest diagonal) with one degree of freedom less, so it
        // is not the fit's; with the fit's, the projection is the fit's.
        assert!(params.rho[PAID] != fit.rho_paid);
        let params = Params {
            rho: [fit.rho_paid.clone(), fit.rho_incurred.clone()],
            ..params
        };
        let mut rng = StreamRng::new(0, 0);
        let [up, ui] = model
            .project(&params, MackProcess::None, &mut rng, |_, _, _, _| {})
            .unwrap();
        close(&up, &fit.ultimate_paid, 1e-11);
        close(&ui, &fit.ultimate_incurred, 1e-11);
    }

    /// The paid and incurred total reserves' standard deviations over
    /// `n` simulations, each resample's slopes `lambda` set to zero when
    /// `zero` (Liu and Verrall's chain-ladder bootstrap).
    fn spread(model: &Model, n: u64, zero: bool) -> (Vec<f64>, Vec<f64>) {
        let n_origins = model.latest_position.len();
        let mut draws = vec![Vec::new(); 2 * (n_origins + 1)];
        for sim in 0..n {
            let mut rng = StreamRng::new(17, sim);
            let picks: Vec<usize> = (0..model.pool.len())
                .map(|_| pick(model.pool.len(), &mut rng))
                .collect();
            let mut params = model.params(|s| model.pool[picks[s]]);
            if zero {
                params.lambda = [0.0, 0.0];
            }
            let [up, ui] = model
                .project(&params, MackProcess::Normal, &mut rng, |_, _, _, _| {})
                .unwrap();
            let (mut tp, mut ti) = (0.0, 0.0);
            for o in 0..n_origins {
                let rp = up[o] - model.latest[PAID][o];
                let ri = ui[o] - model.latest[PAID][o];
                draws[o].push(rp);
                draws[n_origins + 1 + o].push(ri);
                tp += rp;
                ti += ri;
            }
            draws[n_origins].push(tp);
            draws[2 * n_origins + 1].push(ti);
        }
        let sd = |x: &[f64]| {
            let m = x.iter().sum::<f64>() / x.len() as f64;
            (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
        };
        let sds: Vec<f64> = draws.iter().map(|x| sd(x)).collect();
        (sds[..=n_origins].to_vec(), sds[n_origins + 1..].to_vec())
    }

    #[test]
    fn without_the_correction_the_totals_are_near_table_4s_mack_columns() {
        // Liu and Verrall's Table 4, the Mack columns, paid 991 and incurred
        // 980 in total: the totals of this resampling with both lambdas 0
        // agree within four combined Monte Carlo standard errors of a
        // standard deviation (the paper's 10,000 simulations and these
        // 20,000, about 0.7% and 0.5%). The origins do not (0, 3, 46, 62,
        // 66, 291, 900 paid against the paper's 0, 15, 53, 68, 72, 289,
        // 897), so this is no validation of Table 4 by origin, and they are
        // not asserted: decision 39 item 9 records them and the conventions
        // that may explain them.
        let (_, model) = model();
        let (paid, incurred) = spread(&model, 20_000, true);
        let tol = 4.0 * (0.5f64 / 10_000.0 + 0.5 / 20_000.0).sqrt();
        assert!((paid[7] / 991.0 - 1.0).abs() < tol, "paid {paid:?}");
        assert!(
            (incurred[7] / 980.0 - 1.0).abs() < tol,
            "incurred {incurred:?}"
        );
        // With the correction the Munich spread is narrower (Table 4: 776
        // and 782).
        let (munich_paid, munich_incurred) = spread(&model, 20_000, false);
        assert!(munich_paid[7] < 0.9 * paid[7] && munich_incurred[7] < 0.9 * incurred[7]);
    }

    #[test]
    fn a_sigma_the_resample_cannot_fill_is_the_fits() {
        // On four origins two factors have two or more link ratios. Drawing
        // the residual of 2001's first link (exactly 0) everywhere leaves
        // both resampled paid sigmas 0, with no positive value to fit the
        // log-linear line to: the unestimable one is the fit's, not NaN,
        // and a normal-process bootstrap of the triangle succeeds.
        let tri = paid_incurred(
            &[
                &[100.0, 150.0, 165.0, 170.0],
                &[110.0, 170.0, 180.0],
                &[120.0, 175.0],
                &[130.0],
            ],
            &[
                &[160.0, 175.0, 172.0, 171.0],
                &[150.0, 190.0, 185.0],
                &[200.0, 185.0],
                &[210.0],
            ],
        );
        let boot = MunichBootstrap {
            n_sims: 2_000,
            seed: 1,
            ..Default::default()
        };
        let fit = boot.fit(&tri, "paid", "incurred").unwrap();
        assert_eq!(fit.residuals_paid[0], 0.0);
        let n = fit.residuals_paid.iter().filter(|r| !r.is_nan()).count();
        let r = fit.resampled(&vec![0; n]).unwrap();
        assert_eq!(&r.sigma_paid[..2], &[0.0, 0.0]);
        assert_eq!(
            r.sigma_paid[2],
            fit.munich.paid.chain_ladder.development.sigma[2]
        );
        assert!(r.ultimate_paid.iter().all(|u| u.is_finite()));
        assert!(fit.reserves_paid.std_dev() > 0.0);
    }

    #[test]
    fn the_quadruples_keep_the_paid_incurred_dependence() {
        // Drawn together, a link's residual and its ratio residual keep
        // their regression: the resampled slope centres on the fit's.
        // Drawn apart (the ratio residual from another quadruple), it
        // centres on zero, and the projections would lose their
        // correction.
        let (fit, model) = model();
        let n = model.pool.len();
        let mut together = 0.0;
        let mut apart = 0.0;
        let sims = 4_000;
        for sim in 0..sims {
            let mut rng = StreamRng::new(5, sim);
            let a: Vec<usize> = (0..n).map(|_| pick(n, &mut rng)).collect();
            let b: Vec<usize> = (0..n).map(|_| pick(n, &mut rng)).collect();
            together += model.params(|s| model.pool[a[s]]).lambda[PAID];
            apart += model
                .params(|s| {
                    let mut q = model.pool[a[s]];
                    q[1] = model.pool[b[s]][1];
                    q
                })
                .lambda[PAID];
        }
        let (together, apart) = (together / sims as f64, apart / sims as f64);
        assert!((together - fit.lambda_paid).abs() < 0.05, "{together}");
        assert!(apart.abs() < 0.1, "{apart}");
    }

    #[test]
    fn the_residual_process_draws_have_the_munich_moments() {
        // Unequal exposures: the bias-adjusted paid and incurred link-ratio
        // residuals have pool means of -0.29 and -0.49 and population
        // standard deviations of 0.96 and 0.87, so drawing them raw missed
        // the Munich mean and variance. Standardised, a uniform draw from
        // the pool has exactly the conditional mean and variance.
        let tri = paid_incurred(
            &[
                &[1000.0, 1900.0, 2350.0, 2550.0, 2620.0],
                &[100.0, 175.0, 210.0, 230.0],
                &[110.0, 190.0, 230.0],
                &[95.0, 165.0],
                &[105.0],
            ],
            &[
                &[1400.0, 2050.0, 2450.0, 2600.0, 2640.0],
                &[150.0, 205.0, 235.0, 245.0],
                &[165.0, 215.0, 245.0],
                &[140.0, 190.0],
                &[155.0],
            ],
        );
        let boot = MunichBootstrap {
            n_sims: 10,
            process: MackProcess::Residuals,
            ..Default::default()
        };
        let fit = boot.fit(&tri, "paid", "incurred").unwrap();
        for (c, j) in [(PAID, 0), (INCURRED, 2)] {
            let raw: Vec<f64> = fit.model.pool.iter().map(|q| q[j]).collect();
            let m = raw.iter().sum::<f64>() / raw.len() as f64;
            assert!(m < -0.25, "{m}");
            let pool = fit.model.process_pool[c].as_deref().unwrap();
            assert_eq!(pool.len(), raw.len());
            let (mean, variance) = (150.0, 40.0_f64);
            let n = pool.len() as f64;
            let draws: Vec<f64> = pool.iter().map(|z| mean + variance.sqrt() * z).collect();
            let got_mean = draws.iter().sum::<f64>() / n;
            let got_var = draws.iter().map(|x| (x - got_mean).powi(2)).sum::<f64>() / n;
            assert!((got_mean - mean).abs() < 1e-12, "{got_mean}");
            assert!((got_var - variance).abs() < 1e-11, "{got_var}");
        }
        // Too few values to standardise.
        assert!(standardised(vec![]).is_none());
        assert!(standardised(vec![0.7]).is_none());
        assert!(standardised(vec![0.7, 0.7, 0.7]).is_none());
        assert_eq!(standardised(vec![1.0, 3.0]), Some(vec![-1.0, 1.0]));
    }

    #[test]
    fn a_positive_variance_without_a_pool_is_an_error() {
        // Equal link ratios once reached this through a round-off sigma
        // (decision 39 item 5); since their sigma is exactly 0, no input
        // found has a positive sigma with fewer than two different
        // residuals in its column, though that is not proven. So the pool
        // is taken away: the projection reports the column instead of
        // sampling an empty slice, while a zero variance still needs no
        // pool.
        let (_, mut model) = model();
        model.process_pool[PAID] = None;
        let params = model.params(|s| model.pool[s]);
        let mut rng = StreamRng::new(0, 0);
        let got = model.project(&params, MackProcess::Residuals, &mut rng, |_, _, _, _| {});
        assert_eq!(got.err(), Some(PAID));
        let flat = Params {
            sigma: [
                vec![0.0; params.sigma[PAID].len()],
                params.sigma[INCURRED].clone(),
            ],
            ..model.params(|s| model.pool[s])
        };
        let got = model.project(&flat, MackProcess::Residuals, &mut rng, |_, _, _, _| {});
        assert!(got.is_ok());
    }
}
