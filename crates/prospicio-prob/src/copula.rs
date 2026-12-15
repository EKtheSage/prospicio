//! Copulas: dependence between marginals, separate from the marginals.
//!
//! A copula draws one vector of uniforms per simulation; marginals are
//! applied by inverse transform ([`simulate`]). Simulation `i` uses only
//! `StreamRng::new(seed, i)`, so results do not depend on thread count and
//! any simulation replays alone (see `docs/design/risk.md`).

use prospicio_core::{Error, Result, StreamRng};
use prospicio_math::linalg::{cholesky, lower_mul, lower_solve};
use prospicio_math::mvn::{MvnEstimate, MvnSettings, mvn_cdf};
use prospicio_math::qmc::{Scramble, Sobol};
use prospicio_math::special::{
    bivariate_norm_cdf, ln_gamma, norm_cdf, norm_quantile, student_t_cdf, student_t_quantile,
};
use rayon::prelude::*;

use crate::distribution::Distribution;
use crate::gamma::standard_gamma;
use crate::predictive::{ComponentKey, PredictiveDistribution};
use crate::provenance::{Provenance, SIM_INDEX_SCHEME};

/// A `d`-dimensional copula.
pub trait Copula: Sync {
    /// Number of dimensions.
    fn dim(&self) -> usize;

    /// Fills `u` (length [`dim`](Self::dim)) with one draw of uniforms in
    /// `(0, 1)`.
    fn sample(&self, rng: &mut StreamRng, u: &mut [f64]);

    /// The copula's distribution function `C(u) = P(U_1 ≤ u_1, …, U_d ≤ u_d)`
    /// at `u` in `[0, 1]^d`. A copula without a closed-form cdf returns an
    /// error; the default does.
    fn cdf(&self, u: &[f64]) -> Result<f64> {
        let _ = u;
        Err(Error::Data(
            "this copula has no closed-form distribution function".into(),
        ))
    }

    /// The copula as text that names its family and its parameters, for a
    /// record of what was simulated ([`Provenance`]): the JSON document of
    /// [`copula_serial`](crate::copula_serial) for the copulas that have
    /// one, vines included. `None`, the default, for a copula without a
    /// document: a nested tree too deep to save, or a caller's own type.
    fn document(&self) -> Option<String> {
        None
    }
}

/// Checks `u` for [`Copula::cdf`]: its length, values in `[0, 1]`. Returns
/// `Some(c)` at the boundary, where `C` is known exactly (0 if any
/// coordinate is 0), and otherwise the coordinates below 1, since a
/// coordinate at 1 does not constrain.
fn cdf_arguments(u: &[f64], dim: usize) -> Result<std::result::Result<f64, Vec<f64>>> {
    if u.len() != dim {
        return Err(Error::Data(format!(
            "{} arguments for a {dim}-dimensional copula",
            u.len()
        )));
    }
    if let Some(&bad) = u.iter().find(|x| !(0.0..=1.0).contains(*x)) {
        return Err(invalid("u", bad, "must be in [0, 1]"));
    }
    if u.contains(&0.0) {
        return Ok(Ok(0.0));
    }
    let inner: Vec<f64> = u.iter().copied().filter(|&x| x < 1.0).collect();
    match inner.len() {
        0 => Ok(Ok(1.0)),
        1 => Ok(Ok(inner[0])),
        _ => Ok(Err(inner)),
    }
}

/// The Gaussian copula with correlation matrix `R`.
///
/// One draw takes `d` standard normals `z` by inverse transform, in order,
/// sets `y = L z` with `L Lᵀ = R`, and returns `u_j = Φ(y_j)`. Kendall's
/// tau between dimensions `i` and `j` is `(2 / π) asin(R_ij)`; there is no
/// tail dependence.
///
/// ```
/// use prospicio_core::StreamRng;
/// use prospicio_prob::copula::{Copula, GaussianCopula};
///
/// let c = GaussianCopula::new(&[1.0, 0.5, 0.5, 1.0], 2).unwrap();
/// let mut u = [0.0; 2];
/// c.sample(&mut StreamRng::new(1, 0), &mut u);
/// assert!(u.iter().all(|&x| x > 0.0 && x < 1.0));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianCopula {
    dim: usize,
    chol: Vec<f64>,
}

impl GaussianCopula {
    /// A Gaussian copula from a `d × d` correlation matrix, row-major. It
    /// must be symmetric with a unit diagonal and positive definite.
    pub fn new(correlation: &[f64], dim: usize) -> Result<Self> {
        Ok(Self {
            dim,
            chol: correlation_factor(correlation, dim)?,
        })
    }

    /// The Cholesky factor `L` of the correlation matrix, row-major.
    pub fn factor(&self) -> &[f64] {
        &self.chol
    }

    /// A Gaussian copula from the Cholesky factor `L` that
    /// [`factor`](Self::factor) returns, kept bit for bit (the bindings'
    /// pickling uses it, #978). `L` must be lower triangular with a positive
    /// diagonal and rows of unit length to within `1e-12`.
    ///
    /// ```
    /// use prospicio_prob::copula::GaussianCopula;
    ///
    /// let c = GaussianCopula::new(&[1.0, 0.3, 0.3, 1.0], 2).unwrap();
    /// assert_eq!(GaussianCopula::from_factor(c.factor(), 2).unwrap(), c);
    /// ```
    pub fn from_factor(factor: &[f64], dim: usize) -> Result<Self> {
        check_factor(factor, dim)?;
        Ok(Self {
            dim,
            chol: factor.to_vec(),
        })
    }

    /// The correlation matrix `L Lᵀ`, row-major.
    pub fn correlation(&self) -> Vec<f64> {
        let d = self.dim;
        let mut r = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..=i {
                let x: f64 = (0..=j)
                    .map(|k| self.chol[i * d + k] * self.chol[j * d + k])
                    .sum();
                r[i * d + j] = x;
                r[j * d + i] = x;
            }
        }
        r
    }

    /// `P(U ≤ u)` with its error estimate, under `settings`: exact in two
    /// dimensions (and wherever at most two coordinates are below 1), by
    /// Genz's randomized quasi-Monte Carlo method in more
    /// ([`prospicio_math::mvn`]). [`Copula::cdf`] is this at the default
    /// settings, an absolute error of `1e-5` (three standard errors).
    ///
    /// ```
    /// use prospicio_math::mvn::MvnSettings;
    /// use prospicio_prob::copula::GaussianCopula;
    ///
    /// let r = [1.0, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 1.0];
    /// let c = GaussianCopula::new(&r, 3).unwrap();
    /// // P(all three below their medians) = 1/4 at ρ = ½.
    /// let tight = MvnSettings { abs_tol: 1e-7, ..MvnSettings::default() };
    /// let p = c.cdf_with(&[0.5; 3], tight).unwrap();
    /// assert!((p.value - 0.25).abs() < 1e-6 && p.error < 1e-7);
    /// ```
    pub fn cdf_with(&self, u: &[f64], settings: MvnSettings) -> Result<MvnEstimate> {
        let exact = |v: f64| MvnEstimate {
            value: v,
            error: 0.0,
            points: 0,
            converged: true,
        };
        match cdf_arguments(u, self.dim)? {
            Ok(c) => Ok(exact(c)),
            Err(v) if v.len() == 2 && self.dim == 2 => {
                // L = [[1, 0], [ρ, √(1 − ρ²)]], row-major.
                let rho = self.chol[2];
                Ok(exact(bivariate_norm_cdf(
                    norm_quantile(v[0]),
                    norm_quantile(v[1]),
                    rho,
                )))
            }
            Err(_) => {
                let upper: Vec<f64> = u
                    .iter()
                    .map(|&x| {
                        if x >= 1.0 {
                            f64::INFINITY
                        } else {
                            norm_quantile(x)
                        }
                    })
                    .collect();
                mvn_cdf(&upper, &self.correlation(), settings).map_err(Error::Data)
            }
        }
    }

    /// `n` draws from the copula on scrambled Sobol points (quasi-Monte
    /// Carlo), row-major `n × d`: each point `w` in `(0, 1)^d` becomes
    /// `Φ(L Φ⁻¹(w))`. Over `2^m` points the margins are far more even than
    /// random draws, so a statistic of the draws converges faster; the
    /// rows are not independent, so a standard error needs several seeds.
    /// At most 1,111 dimensions.
    ///
    /// ```
    /// use prospicio_prob::copula::GaussianCopula;
    ///
    /// let c = GaussianCopula::new(&[1.0, 0.6, 0.6, 1.0], 2).unwrap();
    /// let u = c.sample_qmc(1024, 7).unwrap();
    /// // Each margin holds one point in each 1/1024 of [0, 1).
    /// let mut cells: Vec<usize> = u.chunks(2).map(|r| (r[0] * 1024.0) as usize).collect();
    /// cells.sort();
    /// assert_eq!(cells, (0..1024).collect::<Vec<_>>());
    /// ```
    pub fn sample_qmc(&self, n: usize, seed: u64) -> Result<Vec<f64>> {
        let d = self.dim;
        let mut seq = Sobol::new(d, Scramble::Lms { seed }).map_err(Error::Data)?;
        let mut w = vec![0.0; d];
        let mut z = vec![0.0; d];
        let mut out = vec![0.0; n * d];
        for row in out.chunks_exact_mut(d) {
            seq.next_point(&mut w);
            for (zi, &wi) in z.iter_mut().zip(&w) {
                // The point's cell centre at 2^-33, so no coordinate is 0.
                *zi = norm_quantile(open01(wi + 0.5 / 4_294_967_296.0));
            }
            lower_mul(&self.chol, &z, row);
            for x in row.iter_mut() {
                *x = open01(norm_cdf(*x));
            }
        }
        Ok(out)
    }
}

impl Copula for GaussianCopula {
    fn dim(&self) -> usize {
        self.dim
    }

    fn document(&self) -> Option<String> {
        Some(self.to_json())
    }

    fn sample(&self, rng: &mut StreamRng, u: &mut [f64]) {
        correlated_normals(&self.chol, rng, u);
        for x in u.iter_mut() {
            *x = open01(norm_cdf(*x));
        }
    }

    /// `Φ₂(Φ⁻¹(u), Φ⁻¹(v); ρ)` in two dimensions (Genz's BVND, about
    /// `1e-15`), and in more by Genz's quasi-Monte Carlo method within an
    /// absolute error of about `1e-5` ([`GaussianCopula::cdf_with`] for the
    /// settings and the error estimate).
    ///
    /// ```
    /// use prospicio_prob::copula::{Copula, GaussianCopula};
    ///
    /// let c = GaussianCopula::new(&[1.0, 0.5, 0.5, 1.0], 2).unwrap();
    /// // P(U ≤ ½, V ≤ ½) = 1/4 + asin(ρ) / (2π) = 1/3 at ρ = ½.
    /// assert!((c.cdf(&[0.5, 0.5]).unwrap() - 1.0 / 3.0).abs() < 1e-15);
    /// assert_eq!(c.cdf(&[0.3, 1.0]).unwrap(), 0.3);
    /// ```
    fn cdf(&self, u: &[f64]) -> Result<f64> {
        Ok(self.cdf_with(u, MvnSettings::default())?.value)
    }
}

/// The Student t copula with correlation matrix `R` and `nu` degrees of
/// freedom.
///
/// One draw takes `y = L z` as the Gaussian copula does, then a chi-square
/// `w` with `nu` degrees of freedom (Marsaglia–Tsang gamma from the same
/// stream), and returns `u_j = T_nu(y_j / sqrt(w / nu))`. Kendall's tau is
/// `(2 / π) asin(R_ij)`, as for the Gaussian, but extremes occur together:
/// the tail dependence is `2 T_{nu+1}(-sqrt((nu + 1)(1 - R_ij) / (1 + R_ij)))`.
#[derive(Debug, Clone, PartialEq)]
pub struct StudentTCopula {
    dim: usize,
    chol: Vec<f64>,
    nu: f64,
}

impl StudentTCopula {
    /// A t copula from a `d × d` correlation matrix (row-major, as for
    /// [`GaussianCopula::new`]) and `nu > 0` degrees of freedom.
    pub fn new(correlation: &[f64], dim: usize, nu: f64) -> Result<Self> {
        if !nu.is_finite() || nu <= 0.0 {
            return Err(invalid("nu", nu, "must be finite and positive"));
        }
        Ok(Self {
            dim,
            chol: correlation_factor(correlation, dim)?,
            nu,
        })
    }

    /// Degrees of freedom.
    pub fn nu(&self) -> f64 {
        self.nu
    }

    /// The Cholesky factor `L` of the correlation matrix, row-major.
    pub fn factor(&self) -> &[f64] {
        &self.chol
    }

    /// A t copula from the Cholesky factor [`factor`](Self::factor)
    /// returns and `nu`, kept bit for bit; `L` is checked as in
    /// [`GaussianCopula::from_factor`].
    pub fn from_factor(factor: &[f64], dim: usize, nu: f64) -> Result<Self> {
        if !nu.is_finite() || nu <= 0.0 {
            return Err(invalid("nu", nu, "must be finite and positive"));
        }
        check_factor(factor, dim)?;
        Ok(Self {
            dim,
            chol: factor.to_vec(),
            nu,
        })
    }
}

impl Copula for StudentTCopula {
    fn dim(&self) -> usize {
        self.dim
    }

    fn document(&self) -> Option<String> {
        Some(self.to_json())
    }

    fn sample(&self, rng: &mut StreamRng, u: &mut [f64]) {
        correlated_normals(&self.chol, rng, u);
        let w = 2.0 * standard_gamma(rng, 0.5 * self.nu);
        let scale = (w / self.nu).sqrt();
        for x in u.iter_mut() {
            *x = open01(student_t_cdf(*x / scale, self.nu));
        }
    }
}

/// An Archimedean copula family; see [`ArchimedeanCopula`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Archimedean {
    Clayton,
    Gumbel,
    Frank,
    Joe,
}

impl Archimedean {
    /// Every name the Python, R and Excel front ends accept, with its
    /// variant, the canonical name of each first and any alias after it
    /// (#990, #1035). A front end normalizes its own input before it looks
    /// the name up here.
    pub const NAMES: &'static [(&'static str, Self)] = &[
        ("clayton", Self::Clayton),
        ("gumbel", Self::Gumbel),
        ("frank", Self::Frank),
        ("joe", Self::Joe),
    ];

    /// The Archimedean named `name` ([`NAMES`](Self::NAMES)), or `None`.
    ///
    /// ```
    /// use prospicio_prob::Archimedean;
    ///
    /// assert_eq!(Archimedean::from_name("frank"), Some(Archimedean::Frank));
    /// assert_eq!(Archimedean::from_name("gaussian"), None);
    /// ```
    pub fn from_name(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, v)| v)
    }

    /// The canonical name: one of `"clayton"`, `"gumbel"`, `"frank"`, `"joe"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Clayton => "clayton",
            Self::Gumbel => "gumbel",
            Self::Frank => "frank",
            Self::Joe => "joe",
        }
    }
}

/// An exchangeable `d`-dimensional Archimedean copula with generator
/// `ψ_θ`, sampled by Marshall and Olkin's frailty method: draw a frailty
/// `V` (whose Laplace transform is `ψ`), then `d` unit exponentials `E_j`,
/// and return `u_j = ψ(E_j / V)`.
///
/// | Family | `ψ(t)` | Frailty `V` | `θ` | Kendall's tau |
/// |---|---|---|---|---|
/// | Clayton | `(1 + t)^(-1/θ)` | Gamma(`1/θ`) | `> 0` | `θ / (θ + 2)` |
/// | Gumbel | `exp(-t^(1/θ))` | positive stable(`1/θ`) | `>= 1` | `1 - 1/θ` |
/// | Frank | `-ln(1 - (1 - e^-θ) e^-t) / θ` | logarithmic(`1 - e^-θ`) | `> 0` | `1 + 4 (D_1(θ) - 1) / θ` |
/// | Joe | `1 - (1 - e^-t)^(1/θ)` | Sibuya(`1/θ`) | `>= 1` | `1 - 4 Σ_k 1 / (k (θk + 2)(θ(k - 1) + 2))` |
///
/// Clayton has lower-tail dependence `2^(-1/θ)`; Gumbel and Joe have
/// upper-tail dependence `2 - 2^(1/θ)`; Frank has none. Draws use the
/// frailty first, then the exponentials, all from the simulation's stream.
///
/// ```
/// use prospicio_core::StreamRng;
/// use prospicio_prob::copula::{Archimedean, ArchimedeanCopula, Copula};
///
/// // Clayton with tau = 0.5.
/// let c = ArchimedeanCopula::new(Archimedean::Clayton, 2.0, 3).unwrap();
/// let mut u = [0.0; 3];
/// c.sample(&mut StreamRng::new(1, 0), &mut u);
/// assert!(u.iter().all(|&x| x > 0.0 && x < 1.0));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ArchimedeanCopula {
    family: Archimedean,
    theta: f64,
    dim: usize,
}

impl ArchimedeanCopula {
    /// A `dim`-dimensional copula of `family` with parameter `theta`.
    pub fn new(family: Archimedean, theta: f64, dim: usize) -> Result<Self> {
        let ok = theta.is_finite()
            && match family {
                Archimedean::Clayton | Archimedean::Frank => theta > 0.0,
                Archimedean::Gumbel | Archimedean::Joe => theta >= 1.0,
            };
        if !ok {
            let reason = match family {
                Archimedean::Clayton | Archimedean::Frank => "must be finite and positive",
                Archimedean::Gumbel | Archimedean::Joe => "must be finite and at least 1",
            };
            return Err(invalid("theta", theta, reason));
        }
        if dim == 0 {
            return Err(invalid("dim", 0.0, "must be positive"));
        }
        Ok(Self { family, theta, dim })
    }

    pub fn family(&self) -> Archimedean {
        self.family
    }

    pub fn theta(&self) -> f64 {
        self.theta
    }

    /// The inverse of the generator, `ψ⁻¹(u)` for `u` in `(0, 1]`.
    ///
    /// ```
    /// use prospicio_prob::copula::{Archimedean, ArchimedeanCopula};
    ///
    /// for family in [Archimedean::Clayton, Archimedean::Gumbel, Archimedean::Frank, Archimedean::Joe] {
    ///     let c = ArchimedeanCopula::new(family, 2.0, 2).unwrap();
    ///     let t = c.inverse_generator(0.3);
    ///     assert!((c.generator(t) - 0.3).abs() < 1e-14);
    /// }
    /// ```
    pub fn inverse_generator(&self, u: f64) -> f64 {
        let th = self.theta;
        match self.family {
            Archimedean::Clayton => u.powf(-th) - 1.0,
            Archimedean::Gumbel => (-u.ln()).powf(th),
            // -ln((1 − e^-θu) / (1 − e^-θ)).
            Archimedean::Frank => -((-th * u).exp_m1() / (-th).exp_m1()).ln(),
            // -ln(1 − (1 − u)^θ).
            Archimedean::Joe => -(-(th * (-u).ln_1p()).exp()).ln_1p(),
        }
    }

    /// The generator `ψ(t)` for `t >= 0`.
    pub fn generator(&self, t: f64) -> f64 {
        let th = self.theta;
        match self.family {
            Archimedean::Clayton => (-(t.ln_1p()) / th).exp(),
            Archimedean::Gumbel => (-t.powf(1.0 / th)).exp(),
            // -ln(1 + e^-t (e^-θ - 1)) / θ.
            Archimedean::Frank => -((-t).exp() * (-th).exp_m1()).ln_1p() / th,
            // 1 - (1 - e^-t)^(1/θ).
            Archimedean::Joe => -((-(-t).exp_m1()).ln() / th).exp_m1(),
        }
    }

    fn frailty(&self, rng: &mut StreamRng) -> f64 {
        let th = self.theta;
        match self.family {
            Archimedean::Clayton => standard_gamma(rng, 1.0 / th),
            Archimedean::Gumbel => positive_stable(rng, 1.0 / th),
            Archimedean::Frank => logarithmic(rng, th),
            Archimedean::Joe => sibuya(rng, 1.0 / th),
        }
    }
}

impl Copula for ArchimedeanCopula {
    fn dim(&self) -> usize {
        self.dim
    }

    fn document(&self) -> Option<String> {
        Some(self.to_json())
    }

    fn sample(&self, rng: &mut StreamRng, u: &mut [f64]) {
        let v = self.frailty(rng);
        for x in u.iter_mut() {
            let e = -rng.next_open01().ln();
            *x = open01(self.generator(e / v));
        }
    }

    /// `ψ(Σ ψ⁻¹(u_j))`, in any dimension.
    ///
    /// ```
    /// use prospicio_prob::copula::{Archimedean, ArchimedeanCopula, Copula};
    ///
    /// // Clayton: (u^-θ + v^-θ − 1)^(-1/θ).
    /// let c = ArchimedeanCopula::new(Archimedean::Clayton, 2.0, 2).unwrap();
    /// let want = (0.3f64.powi(-2) + 0.6f64.powi(-2) - 1.0).powf(-0.5);
    /// assert!((c.cdf(&[0.3, 0.6]).unwrap() - want).abs() < 1e-15);
    /// ```
    fn cdf(&self, u: &[f64]) -> Result<f64> {
        match cdf_arguments(u, self.dim)? {
            Ok(c) => Ok(c),
            Err(v) => {
                let t: f64 = v.iter().map(|&x| self.inverse_generator(x)).sum();
                Ok(self.generator(t))
            }
        }
    }
}

/// One node of a [`NestedArchimedeanCopula`]: its parameter, the
/// dimensions joined at this level (`leaves`, 0-based) and the nested
/// copulas below it (`children`).
#[derive(Debug, Clone, PartialEq)]
pub struct NestedNode {
    pub theta: f64,
    pub leaves: Vec<usize>,
    pub children: Vec<NestedNode>,
}

impl NestedNode {
    /// A node with parameter `theta`, leaves and children.
    pub fn new(theta: f64, leaves: Vec<usize>, children: Vec<NestedNode>) -> Self {
        Self {
            theta,
            leaves,
            children,
        }
    }
}

/// A nested (hierarchical) Archimedean copula: groups of dimensions joined
/// by their own Archimedean copula, and the groups joined by an outer one
/// with weaker dependence, to any depth. Lines within a class can depend
/// more strongly on each other than on other classes, which an
/// exchangeable copula cannot express.
///
/// The cdf recurses: a node is
/// `ψ_θ(Σ_leaves ψ_θ⁻¹(u_j) + Σ_children ψ_θ⁻¹(C_child(u)))`. Every node
/// has the same family, Clayton or Gumbel, and each child's `θ` is at
/// least its parent's (the sufficient nesting condition, McNeil 2008), so
/// Kendall's tau between two dimensions is that of the node where they
/// first meet.
///
/// Draws follow McNeil (2008): the root's frailty `V` as in
/// [`ArchimedeanCopula`]; at each node, a unit exponential `E` per leaf in
/// order, `u = ψ_θ(E / V)`, then each child in order with an inner frailty
/// whose Laplace transform is `exp(−V ψ_θ⁻¹(ψ_θc(t)))`. For Gumbel that is
/// `V^(1/α) S` with `S` positive stable of index `α = θ/θc`. For Clayton it
/// is `exp(−V((1 + t)^α − 1))`, an exponentially tilted stable, drawn as a
/// sum of `m = ⌈V⌉` tilted stables of size `V/m`, each by rejection with
/// acceptance at least `e^−1`, so a draw costs `O(V)`.
///
/// ```
/// use prospicio_prob::copula::{Archimedean, Copula, NestedArchimedeanCopula, NestedNode};
///
/// // Dimensions 1 and 2 joined at θ = 4 (tau 0.75), with 0 at θ = 2 (tau 0.5).
/// let c = NestedArchimedeanCopula::new(
///     Archimedean::Gumbel,
///     NestedNode::new(2.0, vec![0], vec![NestedNode::new(4.0, vec![1, 2], vec![])]),
/// )
/// .unwrap();
/// assert_eq!(c.dim(), 3);
/// // ψ₂(ψ₂⁻¹(u₀) + ψ₂⁻¹(ψ₄(ψ₄⁻¹(u₁) + ψ₄⁻¹(u₂)))).
/// let inner = (-((-0.6f64.ln()).powi(4) + (-0.7f64.ln()).powi(4)).powf(0.25)).exp();
/// let want = (-((-0.5f64.ln()).powi(2) + (-inner.ln()).powi(2)).sqrt()).exp();
/// assert!((c.cdf(&[0.5, 0.6, 0.7]).unwrap() - want).abs() < 1e-14);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct NestedArchimedeanCopula {
    family: Archimedean,
    root: NestedNode,
    dim: usize,
}

impl NestedArchimedeanCopula {
    /// A nested copula of `family` (Clayton or Gumbel) with the tree
    /// `root`: the leaves across the tree are `0..d` once each, every node
    /// joins at least two members (leaves and children), and no child has
    /// a smaller `θ` than its parent.
    pub fn new(family: Archimedean, root: NestedNode) -> Result<Self> {
        if !matches!(family, Archimedean::Clayton | Archimedean::Gumbel) {
            return Err(Error::Data(
                "nested Archimedean copulas are built for the Clayton and Gumbel families".into(),
            ));
        }
        let mut seen = Vec::new();
        check_node(family, &root, None, &mut seen)?;
        seen.sort_unstable();
        if seen.iter().enumerate().any(|(i, &j)| i != j) {
            return Err(Error::Data(format!(
                "the leaves must be 0..{} once each, got {seen:?}",
                seen.len()
            )));
        }
        let dim = seen.len();
        Ok(Self { family, root, dim })
    }

    pub fn family(&self) -> Archimedean {
        self.family
    }

    /// The tree.
    pub fn root(&self) -> &NestedNode {
        &self.root
    }

    fn generator(&self, theta: f64) -> ArchimedeanCopula {
        ArchimedeanCopula {
            family: self.family,
            theta,
            dim: 2,
        }
    }

    fn sample_node(&self, node: &NestedNode, v: f64, rng: &mut StreamRng, u: &mut [f64]) {
        let g = self.generator(node.theta);
        for &j in &node.leaves {
            let e = -rng.next_open01().ln();
            u[j] = open01(g.generator(e / v));
        }
        for child in &node.children {
            let w = inner_frailty(self.family, node.theta / child.theta, v, rng);
            self.sample_node(child, w, rng, u);
        }
    }

    fn cdf_node(&self, node: &NestedNode, u: &[f64]) -> f64 {
        let g = self.generator(node.theta);
        let mut t: f64 = node.leaves.iter().map(|&j| g.inverse_generator(u[j])).sum();
        for child in &node.children {
            t += g.inverse_generator(self.cdf_node(child, u));
        }
        g.generator(t)
    }
}

fn check_node(
    family: Archimedean,
    node: &NestedNode,
    parent: Option<f64>,
    seen: &mut Vec<usize>,
) -> Result<()> {
    ArchimedeanCopula::new(family, node.theta, 2)?;
    if let Some(p) = parent
        && node.theta < p
    {
        return Err(invalid(
            "theta",
            node.theta,
            "a nested copula's theta must be at least its parent's",
        ));
    }
    if node.leaves.len() + node.children.len() < 2 {
        return Err(Error::Data(
            "each node of a nested copula joins at least two members".into(),
        ));
    }
    seen.extend(&node.leaves);
    for child in &node.children {
        check_node(family, child, Some(node.theta), seen)?;
    }
    Ok(())
}

/// A child's frailty given its parent's `v`, with `alpha = θ_parent/θ_child`
/// in `(0, 1]` (see [`NestedArchimedeanCopula`]).
fn inner_frailty(family: Archimedean, alpha: f64, v: f64, rng: &mut StreamRng) -> f64 {
    if alpha >= 1.0 {
        return v;
    }
    match family {
        Archimedean::Gumbel => v.powf(1.0 / alpha) * positive_stable(rng, alpha),
        _ => {
            let m = v.ceil().max(1.0);
            let scale = (v / m).powf(1.0 / alpha);
            (0..m as usize)
                .map(|_| {
                    loop {
                        let s = scale * positive_stable(rng, alpha);
                        if rng.next_open01() <= (-s).exp() {
                            break s;
                        }
                    }
                })
                .sum()
        }
    }
}

impl Copula for NestedArchimedeanCopula {
    fn dim(&self) -> usize {
        self.dim
    }

    fn document(&self) -> Option<String> {
        self.to_json().ok()
    }

    fn sample(&self, rng: &mut StreamRng, u: &mut [f64]) {
        let v = self.generator(self.root.theta).frailty(rng);
        self.sample_node(&self.root, v, rng, u);
    }

    fn cdf(&self, u: &[f64]) -> Result<f64> {
        if u.len() != self.dim {
            return Err(Error::Data(format!(
                "{} arguments for a {}-dimensional copula",
                u.len(),
                self.dim
            )));
        }
        if let Some(&bad) = u.iter().find(|x| !(0.0..=1.0).contains(*x)) {
            return Err(invalid("u", bad, "must be in [0, 1]"));
        }
        if u.contains(&0.0) {
            return Ok(0.0);
        }
        Ok(self.cdf_node(&self.root, u).clamp(0.0, 1.0))
    }
}

/// Simulates marginals joined by a copula: in simulation `i`, draws `u`
/// from `copula` with `StreamRng::new(seed, i)` and sets component `j` to
/// `marginals[j].quantile(u_j)`.
///
/// The result has one component per marginal, keyed by `components`
/// under `dims`, and records the seed in its provenance.
///
/// ```
/// use prospicio_prob::copula::{GaussianCopula, simulate};
/// use prospicio_prob::{Distribution, KeyValue, Lognormal, Provenance};
///
/// let motor = Lognormal::from_mean_cv(100.0, 0.2).unwrap();
/// let property = Lognormal::from_mean_cv(50.0, 1.0).unwrap();
/// let copula = GaussianCopula::new(&[1.0, 0.4, 0.4, 1.0], 2).unwrap();
/// let pd = simulate(
///     &copula,
///     &[&motor, &property],
///     vec!["lob".into()],
///     vec![vec![KeyValue::from("motor")], vec![KeyValue::from("property")]],
///     10_000,
///     42,
///     Provenance::new("portfolio"),
/// )
/// .unwrap();
/// assert!((pd.mean() - 150.0).abs() < 3.0);
/// ```
pub fn simulate(
    copula: &dyn Copula,
    marginals: &[&(dyn Distribution + Sync)],
    dims: Vec<String>,
    components: Vec<ComponentKey>,
    n_sims: usize,
    seed: u64,
    provenance: Provenance,
) -> Result<PredictiveDistribution> {
    if marginals.len() != copula.dim() {
        return Err(invalid(
            "marginals",
            marginals.len() as f64,
            "must have one marginal per copula dimension",
        ));
    }
    let parallel = marginals.iter().all(|m| m.is_parallel_safe());
    PredictiveDistribution::simulate_with(
        parallel,
        dims,
        components,
        n_sims,
        seed,
        provenance,
        |rng, row| {
            copula.sample(rng, row);
            for (x, m) in row.iter_mut().zip(marginals) {
                *x = m.quantile(*x).expect("copula uniforms lie in (0, 1)");
            }
        },
    )
}

/// Whether sorting the columns of `n` rows on several threads pays: below
/// this many rows the thread hand-off costs more than the sorts.
fn parallel_sorts(n: usize, m: usize) -> bool {
    m > 1 && n >= PARALLEL_SORT_MIN_ROWS
}

const PARALLEL_SORT_MIN_ROWS: usize = 4096;

/// Iman–Conover target ranks: for each of `m` columns, the rank (0-based,
/// ascending) that each of `n` rows should take so that the columns' rank
/// correlation is close to `correlation`. Column `j > 0` shuffles its
/// normal scores with stream `j` of `seed`.
pub(crate) fn target_ranks(
    n: usize,
    m: usize,
    correlation: &[f64],
    seed: u64,
) -> Result<Vec<Vec<usize>>> {
    target_ranks_with(n, m, correlation, seed, &Scores::Normal)
}

/// [`target_ranks`] on the reference scores `scores`.
pub(crate) fn target_ranks_with(
    n: usize,
    m: usize,
    correlation: &[f64],
    seed: u64,
    scores: &Scores,
) -> Result<Vec<Vec<usize>>> {
    let target = correlation_factor(correlation, m)?;
    if n < m + 1 {
        return Err(invalid(
            "n_sims",
            n as f64,
            "must exceed the number of components",
        ));
    }

    // Shuffled reference scores, column-major.
    let scores = scores.values(n)?;
    let mut cols: Vec<Vec<f64>> = (0..m)
        .map(|j| {
            let mut c = scores.clone();
            if j > 0 {
                StreamRng::new(seed, j as u64).shuffle(&mut c);
            }
            c
        })
        .collect();

    // Rotate to exactly the target correlation: T = M F^-T P^T, row by row.
    let actual = correlation_factor(&sample_correlation(&cols), m)
        .map_err(|_| invalid("n_sims", n as f64, "too few to decorrelate the scores"))?;
    let (mut row, mut y, mut t) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    for i in 0..n {
        for (r, col) in row.iter_mut().zip(&cols) {
            *r = col[i];
        }
        lower_solve(&actual, &row, &mut y);
        lower_mul(&target, &y, &mut t);
        for (col, v) in cols.iter_mut().zip(&t) {
            col[i] = *v;
        }
    }

    let rank_of = |col: &Vec<f64>| {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| col[a].total_cmp(&col[b]));
        let mut rank = vec![0; n];
        for (r, &i) in order.iter().enumerate() {
            rank[i] = r;
        }
        rank
    };
    // The columns are independent and each keeps its own stable sort, so
    // the ranks do not depend on the number of threads.
    Ok(if parallel_sorts(n, m) {
        cols.par_iter().map(rank_of).collect()
    } else {
        cols.iter().map(rank_of).collect()
    })
}

/// The reference scores of [`iman_conover_with`]: the values whose
/// shuffled columns are rotated to the target correlation, so their joint
/// tails set the tails of the result.
#[derive(Debug, Clone, PartialEq)]
pub enum Scores {
    /// Normal scores `Φ⁻¹(i / (n + 1))`, as [`iman_conover`] uses.
    Normal,
    /// Student t scores with these degrees of freedom: more joint
    /// extremes than normal scores at the same correlation (CAS Monograph
    /// 15, section 8.2.3; `aggregate`'s `iman_conover(..., dof=...)`).
    StudentT(f64),
    /// Scores of the caller's own, one per simulation, in any order.
    Given(Vec<f64>),
}

impl Scores {
    fn values(&self, n: usize) -> Result<Vec<f64>> {
        let at = |i: usize| i as f64 / (n + 1) as f64;
        Ok(match self {
            Scores::Normal => (1..=n).map(|i| norm_quantile(at(i))).collect(),
            Scores::StudentT(nu) => {
                if !(nu.is_finite() && *nu > 0.0) {
                    return Err(invalid("dof", *nu, "must be finite and positive"));
                }
                (1..=n).map(|i| student_t_quantile(at(i), *nu)).collect()
            }
            Scores::Given(v) => {
                if v.len() != n {
                    return Err(invalid(
                        "scores",
                        v.len() as f64,
                        "need one score per simulation",
                    ));
                }
                if let Some(&bad) = v.iter().find(|x| !x.is_finite()) {
                    return Err(invalid("scores", bad, "must be finite"));
                }
                let mut s = v.clone();
                s.sort_by(f64::total_cmp);
                s
            }
        })
    }
}

/// Options for [`iman_conover_with`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImanConover {
    pub scores: Scores,
    /// Shuffle the result's rows, by stream `m` of the seed (the column
    /// shuffles use streams 1 to `m − 1`). Without it the first
    /// component comes back sorted ascending, which matters to anything
    /// that reads the rows in order or takes a slice of them (CAS
    /// Monograph 15, section 8.2.5, item 6).
    pub shuffle_rows: bool,
}

impl Default for ImanConover {
    /// Normal scores, rows not shuffled: [`iman_conover`].
    fn default() -> Self {
        Self {
            scores: Scores::Normal,
            shuffle_rows: false,
        }
    }
}

/// Reorders each component's draws so the components have (close to) the
/// target correlation of normal scores, by Iman and Conover (1982). Every component
/// keeps exactly its own draws; only their pairing across simulations
/// changes.
///
/// Builds an `n × m` matrix whose columns are the normal scores
/// `Φ⁻¹(i / (n + 1))`, shuffled independently (column `j` by
/// `StreamRng::new(seed, j)`; column 0 is not shuffled), transforms it to
/// have exactly the correlation `correlation`, and gives each component's
/// draws the ranks of the matching column. The correlation of the
/// result's normal scores (van der Waerden) is then close to
/// `correlation`, not exact, and Spearman's rho is close to
/// `(6 / π) asin(correlation / 2)`, as for a Gaussian copula.
///
/// Use it to join results simulated separately, for example a reserve and
/// a premium-risk distribution, without resimulating either.
///
/// The first component comes back sorted ascending, row by row, because
/// its column of scores is not shuffled. Whole-sample statistics do not
/// notice; anything that reads the rows in order, or a slice of them,
/// does. [`iman_conover_with`] shuffles the rows and takes other scores.
///
/// ```
/// use prospicio_prob::copula::iman_conover;
/// use prospicio_prob::{Empirical, KeyValue, PredictiveDistribution, Provenance};
///
/// // Two components, both 1..=1000, simulated independently.
/// let n = 1000;
/// let draws: Vec<f64> = (0..n).flat_map(|i| [i as f64, ((i * 7919) % n) as f64]).collect();
/// let pd = PredictiveDistribution::from_draws(
///     vec!["lob".into()],
///     vec![vec![KeyValue::Int(0)], vec![KeyValue::Int(1)]],
///     draws,
///     Provenance::new("example"),
/// )
/// .unwrap();
/// let joined = iman_conover(&pd, &[1.0, 0.7, 0.7, 1.0], 3).unwrap();
/// assert_eq!(joined.marginal(&vec![KeyValue::Int(1)]).unwrap().sorted(),
///            pd.marginal(&vec![KeyValue::Int(1)]).unwrap().sorted());
/// ```
pub fn iman_conover(
    pd: &PredictiveDistribution,
    correlation: &[f64],
    seed: u64,
) -> Result<PredictiveDistribution> {
    iman_conover_with(pd, correlation, seed, &ImanConover::default())
}

/// [`iman_conover`] with other reference scores, or with the result's rows
/// shuffled ([`ImanConover`]).
///
/// ```
/// use prospicio_prob::copula::{iman_conover_with, ImanConover, Scores};
/// use prospicio_prob::{KeyValue, PredictiveDistribution, Provenance};
///
/// let n = 1000;
/// let draws: Vec<f64> = (0..n).flat_map(|i| [i as f64, ((i * 7919) % n) as f64]).collect();
/// let pd = PredictiveDistribution::from_draws(
///     vec!["lob".into()],
///     vec![vec![KeyValue::Int(0)], vec![KeyValue::Int(1)]],
///     draws,
///     Provenance::new("example"),
/// )
/// .unwrap();
/// let options = ImanConover { scores: Scores::StudentT(2.0), shuffle_rows: true };
/// let joined = iman_conover_with(&pd, &[1.0, 0.7, 0.7, 1.0], 3, &options).unwrap();
/// // The rows are shuffled: the first component no longer comes back sorted.
/// let first: Vec<f64> = (0..n).map(|i| joined.row(i).unwrap()[0]).collect();
/// assert!(first.windows(2).any(|w| w[1] < w[0]));
/// ```
pub fn iman_conover_with(
    pd: &PredictiveDistribution,
    correlation: &[f64],
    seed: u64,
    options: &ImanConover,
) -> Result<PredictiveDistribution> {
    let m = pd.n_components();
    let n = pd.n_sims();
    let ranks = target_ranks_with(n, m, correlation, seed, &options.scores)?;
    let mut rows: Vec<usize> = (0..n).collect();
    if options.shuffle_rows {
        StreamRng::new(seed, m as u64).shuffle(&mut rows);
    }

    // Each component takes its sorted draws in the target ranks. The
    // columns sort independently; the rows are written afterwards.
    let column = |(j, rank): (usize, &Vec<usize>)| -> Vec<f64> {
        let mut sorted: Vec<f64> = (0..n).map(|i| pd.row(i).expect("in range")[j]).collect();
        sorted.sort_by(f64::total_cmp);
        rank.iter().map(|&r| sorted[r]).collect()
    };
    let columns: Vec<Vec<f64>> = if parallel_sorts(n, m) {
        ranks.par_iter().enumerate().map(column).collect()
    } else {
        ranks.iter().enumerate().map(column).collect()
    };
    let mut draws = vec![0.0; n * m];
    for (j, values) in columns.iter().enumerate() {
        for (i, &v) in values.iter().enumerate() {
            draws[rows[i] * m + j] = v;
        }
    }
    // Column zero keeps its scores in order. A one-column result only
    // draws from this key if the caller also shuffles the output rows.
    let rank_stream = (m > 1 || options.shuffle_rows)
        .then(|| Provenance::new("iman_conover").seed(seed, SIM_INDEX_SCHEME));
    let mut provenance = pd
        .provenance()
        .with_rank_stream(rank_stream)
        .param("iman_conover_correlation", format!("{correlation:?}"))
        .param("iman_conover_seed", seed);
    if options != &ImanConover::default() {
        provenance = provenance.param(
            "iman_conover_options",
            format!("{:?}", (&options.scores, options.shuffle_rows)),
        );
    }
    PredictiveDistribution::from_draws(
        pd.dims().to_vec(),
        pd.components().to_vec(),
        draws,
        provenance,
    )
}

/// Pearson correlation matrix of columns, row-major.
fn sample_correlation(cols: &[Vec<f64>]) -> Vec<f64> {
    let m = cols.len();
    let n = cols[0].len() as f64;
    let centred: Vec<Vec<f64>> = cols
        .iter()
        .map(|c| {
            let mean = c.iter().sum::<f64>() / n;
            c.iter().map(|x| x - mean).collect()
        })
        .collect();
    let norms: Vec<f64> = centred
        .iter()
        .map(|c| c.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect();
    let mut r = vec![0.0; m * m];
    for i in 0..m {
        r[i * m + i] = 1.0;
        for j in 0..i {
            let dot: f64 = centred[i].iter().zip(&centred[j]).map(|(a, b)| a * b).sum();
            let v = dot / (norms[i] * norms[j]);
            r[i * m + j] = v;
            r[j * m + i] = v;
        }
    }
    r
}

/// Keeps a uniform inside `(0, 1)`, where `norm_cdf` or a generator can
/// round to 0 or 1 far in a tail; marginal quantiles are infinite there.
fn open01(u: f64) -> f64 {
    u.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON / 2.0)
}

/// A positive stable draw with Laplace transform `exp(-t^alpha)`,
/// `0 < alpha <= 1`, by Kanter's representation (Chambers, Mallows and
/// Stuck): one uniform angle, then one unit exponential.
fn positive_stable(rng: &mut StreamRng, alpha: f64) -> f64 {
    if alpha == 1.0 {
        return 1.0;
    }
    let theta = std::f64::consts::PI * rng.next_open01();
    let w = -rng.next_open01().ln();
    let a = (alpha * theta).sin() / theta.sin().powf(1.0 / alpha);
    let b = (((1.0 - alpha) * theta).sin() / w).powf((1.0 - alpha) / alpha);
    a * b
}

/// A logarithmic-series draw, `P(V = k) = p^k / (-k ln(1 - p))` with
/// `p = 1 - e^-theta`, by Kemp's (1981) LK algorithm: two uniforms.
fn logarithmic(rng: &mut StreamRng, theta: f64) -> f64 {
    let p = -(-theta).exp_m1();
    let v = rng.next_open01();
    let u = rng.next_open01();
    if v > p {
        return 1.0;
    }
    // q = 1 - (1 - p)^u = 1 - e^(-theta u).
    let q = -(-theta * u).exp_m1();
    if v < q * q {
        (1.0 + v.ln() / q.ln()).floor()
    } else if v > q {
        1.0
    } else {
        2.0
    }
}

/// A Sibuya draw, `P(V > k) = Γ(k + 1 - alpha) / (Γ(k + 1) Γ(1 - alpha))`
/// for `0 < alpha <= 1`, by inverting the distribution function with one
/// uniform. The tail is heavy (no mean), so the search runs in `f64`.
fn sibuya(rng: &mut StreamRng, alpha: f64) -> f64 {
    let u = rng.next_open01();
    if alpha == 1.0 || u <= alpha {
        return 1.0;
    }
    let target = (1.0 - u).ln();
    let ln_survival =
        |k: f64| ln_gamma(k + 1.0 - alpha) - ln_gamma(k + 1.0) - ln_gamma(1.0 - alpha);
    // Smallest k with P(V > k) <= 1 - u: double, then bisect.
    let (mut lo, mut hi) = (1.0, 2.0);
    while ln_survival(hi) > target {
        lo = hi;
        hi *= 2.0;
        if hi > 1e300 {
            return hi;
        }
    }
    while hi - lo > 1.0 {
        let mid = (lo + (hi - lo) / 2.0).floor();
        if ln_survival(mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Checks a correlation matrix and returns its Cholesky factor.
fn correlation_factor(r: &[f64], dim: usize) -> Result<Vec<f64>> {
    if dim == 0 || r.len() != dim * dim {
        return Err(invalid(
            "correlation",
            r.len() as f64,
            "must be a non-empty dim × dim matrix",
        ));
    }
    for i in 0..dim {
        if r[i * dim + i] != 1.0 {
            return Err(invalid("correlation", r[i * dim + i], "diagonal must be 1"));
        }
        for j in 0..i {
            let (a, b) = (r[i * dim + j], r[j * dim + i]);
            if a != b {
                return Err(invalid("correlation", a, "must be symmetric"));
            }
            if !(-1.0..=1.0).contains(&a) {
                return Err(invalid("correlation", a, "entries must be in [-1, 1]"));
            }
        }
    }
    cholesky(r, dim).ok_or_else(|| invalid("correlation", 0.0, "must be positive definite"))
}

/// Checks that `l` is the Cholesky factor of a `dim × dim` correlation
/// matrix: lower triangular, finite, a positive diagonal, unit rows.
fn check_factor(l: &[f64], dim: usize) -> Result<()> {
    if dim == 0 || l.len() != dim * dim {
        return Err(invalid(
            "factor",
            l.len() as f64,
            "must be a non-empty dim × dim matrix",
        ));
    }
    if let Some(&bad) = l.iter().find(|x| !x.is_finite()) {
        return Err(invalid("factor", bad, "must be finite"));
    }
    for i in 0..dim {
        let row = &l[i * dim..(i + 1) * dim];
        if row[i] <= 0.0 {
            return Err(invalid("factor", row[i], "diagonal must be positive"));
        }
        if let Some(&bad) = row[i + 1..].iter().find(|x| **x != 0.0) {
            return Err(invalid("factor", bad, "must be lower triangular"));
        }
        let norm: f64 = row.iter().map(|x| x * x).sum();
        if (norm - 1.0).abs() > 1e-12 {
            return Err(invalid("factor", norm, "rows must have unit length"));
        }
    }
    Ok(())
}

/// Fills `out` with `L z` for standard normals `z` drawn in order by
/// inverse transform.
fn correlated_normals(chol: &[f64], rng: &mut StreamRng, out: &mut [f64]) {
    for o in out.iter_mut() {
        *o = norm_quantile(rng.next_open01());
    }
    // `L z` in place, rows from the last: row `i` reads only `z[0..=i]`, which
    // later (smaller) rows have not yet overwritten. Same sums, same order
    // as `lower_mul`.
    let n = out.len();
    for i in (0..n).rev() {
        out[i] = (0..=i).map(|k| chol[i * n + k] * out[k]).sum();
    }
}

fn invalid(name: &'static str, value: f64, reason: &'static str) -> Error {
    Error::InvalidParameter {
        name,
        value,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn copulas_rebuild_from_their_factor_bit_for_bit() {
        let r = [1.0, 0.5, 0.2, 0.5, 1.0, -0.3, 0.2, -0.3, 1.0];
        let g = GaussianCopula::new(&r, 3).unwrap();
        assert_eq!(GaussianCopula::from_factor(g.factor(), 3).unwrap(), g);
        let t = StudentTCopula::new(&r, 3, 4.5).unwrap();
        assert_eq!(StudentTCopula::from_factor(t.factor(), 3, 4.5).unwrap(), t);
        assert!(StudentTCopula::from_factor(t.factor(), 3, 0.0).is_err());
        let mut upper = g.factor().to_vec();
        upper[1] = 0.1;
        assert!(GaussianCopula::from_factor(&upper, 3).is_err());
        assert!(GaussianCopula::from_factor(&[2.0], 1).is_err());
        assert!(GaussianCopula::from_factor(&[-1.0], 1).is_err());
        assert!(GaussianCopula::from_factor(&[1.0, 0.0], 1).is_err());
    }

    #[test]
    fn correlated_normals_in_place_match_a_separate_buffer() {
        let r = [1.0, 0.5, 0.2, 0.5, 1.0, -0.3, 0.2, -0.3, 1.0];
        let chol = cholesky(&r, 3).unwrap();
        for seed in 0..5 {
            let mut got = [0.0; 3];
            correlated_normals(&chol, &mut StreamRng::new(seed, 0), &mut got);
            let mut rng = StreamRng::new(seed, 0);
            let z: Vec<f64> = (0..3).map(|_| norm_quantile(rng.next_open01())).collect();
            let mut want = [0.0; 3];
            lower_mul(&chol, &z, &mut want);
            assert_eq!(got, want);
        }
    }

    fn draws(c: &dyn Copula, n: usize, seed: u64) -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| {
                let mut u = vec![0.0; c.dim()];
                c.sample(&mut StreamRng::new(seed, i as u64), &mut u);
                u
            })
            .collect()
    }

    fn kendall_tau(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len();
        let mut s = 0.0;
        for i in 0..n {
            for j in 0..i {
                s += ((x[i] - x[j]) * (y[i] - y[j])).signum();
            }
        }
        s / (n * (n - 1) / 2) as f64
    }

    /// Kolmogorov–Smirnov distance from the uniform distribution.
    fn ks_uniform(mut u: Vec<f64>) -> f64 {
        u.sort_by(f64::total_cmp);
        let n = u.len() as f64;
        u.iter()
            .enumerate()
            .map(|(i, &x)| (x - i as f64 / n).max((i + 1) as f64 / n - x))
            .fold(0.0, f64::max)
    }

    #[test]
    fn nested_archimedean_one_node_is_the_exchangeable_copula() {
        for family in [Archimedean::Clayton, Archimedean::Gumbel] {
            let flat = ArchimedeanCopula::new(family, 2.5, 3).unwrap();
            let nested =
                NestedArchimedeanCopula::new(family, NestedNode::new(2.5, vec![0, 1, 2], vec![]))
                    .unwrap();
            assert_eq!(draws(&flat, 50, 3), draws(&nested, 50, 3));
            let u = [0.3, 0.7, 0.5];
            assert!((flat.cdf(&u).unwrap() - nested.cdf(&u).unwrap()).abs() < 1e-15);
        }
    }

    #[test]
    fn nested_archimedean_taus_follow_the_tree() {
        // {0, {1, 2}, {3, 4}}: tau 1/3 across classes, 0.6 and 0.75 within.
        for (family, outer, a, b) in [
            (Archimedean::Gumbel, 1.5, 2.5, 4.0),
            (Archimedean::Clayton, 1.0, 3.0, 6.0),
        ] {
            let tau = |th: f64| match family {
                Archimedean::Gumbel => 1.0 - 1.0 / th,
                _ => th / (th + 2.0),
            };
            let c = NestedArchimedeanCopula::new(
                family,
                NestedNode::new(
                    outer,
                    vec![0],
                    vec![
                        NestedNode::new(a, vec![1, 2], vec![]),
                        NestedNode::new(b, vec![3, 4], vec![]),
                    ],
                ),
            )
            .unwrap();
            let d = draws(&c, 3000, 7);
            let col = |j: usize| d.iter().map(|u| u[j]).collect::<Vec<_>>();
            for (i, j, want) in [
                (1, 2, tau(a)),
                (3, 4, tau(b)),
                (0, 1, tau(outer)),
                (2, 3, tau(outer)),
            ] {
                let got = kendall_tau(&col(i), &col(j));
                assert!(
                    (got - want).abs() < 0.03,
                    "{family:?} {i}{j}: {got} vs {want}"
                );
            }
            for j in 0..5 {
                assert!(ks_uniform(col(j)) < 0.03, "{family:?} margin {j}");
            }
            // The cdf against the share of draws below a point.
            let n = 20_000;
            let d = draws(&c, n, 9);
            for p in [[0.5; 5], [0.3, 0.6, 0.7, 0.8, 0.4]] {
                let hit = d
                    .iter()
                    .filter(|u| u.iter().zip(&p).all(|(x, q)| x <= q))
                    .count();
                let want = c.cdf(&p).unwrap();
                let se = (want * (1.0 - want) / n as f64).sqrt();
                assert!(
                    (hit as f64 / n as f64 - want).abs() < 4.0 * se,
                    "{family:?}"
                );
            }
        }
    }

    #[test]
    fn clayton_inner_frailty_has_its_laplace_transform() {
        // E[e^(-tW)] = exp(-V((1 + t)^α − 1)) for the tilted stable.
        let (v, alpha) = (3.7, 0.5);
        let n = 100_000;
        let w: Vec<f64> = (0..n)
            .map(|i| inner_frailty(Archimedean::Clayton, alpha, v, &mut StreamRng::new(2, i)))
            .collect();
        for t in [0.3, 1.0, 4.0] {
            let got = w.iter().map(|x| (-t * x).exp()).sum::<f64>() / n as f64;
            let want = (-v * ((1.0 + t).powf(alpha) - 1.0)).exp();
            assert!((got - want).abs() < 4e-3, "{t}: {got} vs {want}");
        }
    }

    #[test]
    fn nested_archimedean_refuses_bad_trees() {
        let node = |th, l: Vec<usize>, c| NestedNode::new(th, l, c);
        let g = Archimedean::Gumbel;
        // A child weaker than its parent.
        assert!(
            NestedArchimedeanCopula::new(
                g,
                node(3.0, vec![0], vec![node(2.0, vec![1, 2], vec![])])
            )
            .is_err()
        );
        // Leaves not 0..d, a node with one member, an unsupported family.
        assert!(NestedArchimedeanCopula::new(g, node(2.0, vec![0, 2], vec![])).is_err());
        assert!(
            NestedArchimedeanCopula::new(g, node(2.0, vec![0], vec![node(3.0, vec![1], vec![])]))
                .is_err()
        );
        assert!(
            NestedArchimedeanCopula::new(Archimedean::Frank, node(2.0, vec![0, 1], vec![]))
                .is_err()
        );
        let c = NestedArchimedeanCopula::new(g, node(2.0, vec![0, 1], vec![])).unwrap();
        assert!(c.cdf(&[0.5]).is_err());
        assert_eq!(c.cdf(&[0.0, 0.5]).unwrap(), 0.0);
        assert_eq!(c.cdf(&[1.0, 0.5]).unwrap(), 0.5);
    }

    const R: [f64; 9] = [1.0, 0.6, -0.3, 0.6, 1.0, 0.1, -0.3, 0.1, 1.0];

    #[test]
    fn kendall_tau_matches_the_arcsine_law() {
        let gauss = GaussianCopula::new(&R, 3).unwrap();
        let t = StudentTCopula::new(&R, 3, 4.0).unwrap();
        let t_half = StudentTCopula::new(&R, 3, 0.7).unwrap();
        let n = 4_000;
        for c in [&gauss as &dyn Copula, &t, &t_half] {
            let u = draws(c, n, 9);
            for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                let x: Vec<f64> = u.iter().map(|r| r[i]).collect();
                let y: Vec<f64> = u.iter().map(|r| r[j]).collect();
                let want = 2.0 / PI * R[i * 3 + j].asin();
                // Standard error of tau is below 0.012 at n = 4,000.
                let got = kendall_tau(&x, &y);
                assert!((got - want).abs() < 0.04, "({i}, {j}): {got} vs {want}");
            }
        }
    }

    #[test]
    fn margins_are_uniform() {
        let n = 50_000;
        for c in [
            &GaussianCopula::new(&R, 3).unwrap() as &dyn Copula,
            &StudentTCopula::new(&R, 3, 3.0).unwrap(),
            &StudentTCopula::new(&R, 3, 0.7).unwrap(),
        ] {
            let u = draws(c, n, 2);
            for j in 0..3 {
                let d = ks_uniform(u.iter().map(|r| r[j]).collect());
                // 0.1% critical value: 1.95 / sqrt(n).
                assert!(d < 1.95 / (n as f64).sqrt(), "dimension {j}: {d}");
                assert!(u.iter().all(|r| r[j] > 0.0 && r[j] < 1.0));
            }
        }
    }

    #[test]
    fn t_copula_has_joint_extremes() {
        let r = [1.0, 0.5, 0.5, 1.0];
        let n = 200_000;
        let q = 0.995;
        let joint = |c: &dyn Copula| {
            draws(c, n, 4)
                .iter()
                .filter(|u| u[0] > q && u[1] > q)
                .count() as f64
                / (n as f64 * (1.0 - q))
        };
        let gauss = joint(&GaussianCopula::new(&r, 2).unwrap());
        let t = joint(&StudentTCopula::new(&r, 2, 3.0).unwrap());
        // Limits as q -> 1: 0 for the Gaussian, 0.3125 for t(3) at 0.5.
        let lambda = 2.0 * student_t_cdf(-(4.0f64 * 0.5 / 1.5).sqrt(), 4.0);
        assert!((lambda - 0.3125).abs() < 1e-3, "{lambda}");
        assert!(t > 1.5 * gauss, "t {t} vs Gaussian {gauss}");
        assert!((t - lambda).abs() < 0.1, "{t} vs {lambda}");
    }

    #[test]
    fn gamma_moments() {
        for shape in [0.35, 1.0, 2.5, 40.0] {
            let n = 100_000;
            let mut rng = StreamRng::new(3, 0);
            let x: Vec<f64> = (0..n).map(|_| standard_gamma(&mut rng, shape)).collect();
            let mean = x.iter().sum::<f64>() / n as f64;
            let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
            let se = (shape / n as f64).sqrt();
            assert!(
                (mean - shape).abs() < 4.0 * se,
                "shape {shape}: mean {mean}"
            );
            assert!((var / shape - 1.0).abs() < 0.05, "shape {shape}: var {var}");
        }
    }

    #[test]
    fn rejects_bad_correlations() {
        assert!(GaussianCopula::new(&[1.0, 0.5, 0.4, 1.0], 2).is_err());
        assert!(GaussianCopula::new(&[1.0, 1.5, 1.5, 1.0], 2).is_err());
        assert!(GaussianCopula::new(&[2.0, 0.0, 0.0, 1.0], 2).is_err());
        assert!(GaussianCopula::new(&[1.0, 0.0, 0.0], 2).is_err());
        // Each pair is valid; the matrix is not positive definite.
        let r = [1.0, 0.9, -0.9, 0.9, 1.0, 0.9, -0.9, 0.9, 1.0];
        assert!(GaussianCopula::new(&r, 3).is_err());
        assert!(StudentTCopula::new(&[1.0], 1, 0.0).is_err());
    }

    #[test]
    fn simulate_is_reproducible_and_checks_dimensions() {
        use crate::{KeyValue, Lognormal};
        let a = Lognormal::from_mean_cv(10.0, 0.5).unwrap();
        let b = Lognormal::from_mean_cv(20.0, 0.5).unwrap();
        let c = StudentTCopula::new(&[1.0, 0.3, 0.3, 1.0], 2, 5.0).unwrap();
        let keys = || vec![vec![KeyValue::Int(0)], vec![KeyValue::Int(1)]];
        let run = || {
            simulate(
                &c,
                &[&a, &b],
                vec!["lob".into()],
                keys(),
                500,
                8,
                Provenance::new("t"),
            )
            .unwrap()
        };
        let (x, y) = (run(), run());
        assert_eq!(x.draw_matrix(), y.draw_matrix());
        // Row 17 replays alone.
        let mut u = [0.0; 2];
        c.sample(&mut StreamRng::new(8, 17), &mut u);
        assert_eq!(
            x.row(17).unwrap(),
            [a.quantile(u[0]).unwrap(), b.quantile(u[1]).unwrap()]
        );
        assert!(
            simulate(
                &c,
                &[&a],
                vec!["lob".into()],
                keys(),
                10,
                1,
                Provenance::new("t")
            )
            .is_err()
        );
    }

    /// Pearson correlation of `f(rank / (n + 1))` for 1-based ranks.
    fn rank_correlation(x: &[f64], y: &[f64], f: fn(f64) -> f64) -> f64 {
        let n = x.len();
        let scores = |v: &[f64]| {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
            let mut r = vec![0.0; n];
            for (k, &i) in order.iter().enumerate() {
                r[i] = f((k + 1) as f64 / (n + 1) as f64);
            }
            r
        };
        sample_correlation(&[scores(x), scores(y)])[1]
    }

    #[test]
    fn iman_conover_keeps_marginals_and_reaches_the_target() {
        use crate::{Empirical, KeyValue, Lognormal};
        let a = Lognormal::from_mean_cv(100.0, 0.3).unwrap();
        let b = Lognormal::from_mean_cv(50.0, 1.5).unwrap();
        let c = Lognormal::from_mean_cv(10.0, 0.8).unwrap();
        let independent =
            GaussianCopula::new(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 3).unwrap();
        let keys: Vec<ComponentKey> = (0..3).map(|j| vec![KeyValue::Int(j)]).collect();
        let n = 10_000;
        let pd = simulate(
            &independent,
            &[&a, &b, &c],
            vec!["lob".into()],
            keys.clone(),
            n,
            1,
            Provenance::new("t"),
        )
        .unwrap();
        let joined = iman_conover(&pd, &R, 7).unwrap();
        for key in &keys {
            assert_eq!(
                joined.marginal(key).unwrap().sorted(),
                pd.marginal(key).unwrap().sorted()
            );
        }
        let col = |j: usize| -> Vec<f64> { (0..n).map(|i| joined.row(i).unwrap()[j]).collect() };
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let r = R[i * 3 + j];
            let normal_scores = rank_correlation(&col(i), &col(j), norm_quantile);
            assert!(
                (normal_scores - r).abs() < 0.01,
                "({i}, {j}): {normal_scores} vs {r}"
            );
            let spearman = rank_correlation(&col(i), &col(j), |u| u);
            let want = 6.0 / PI * (r / 2.0).asin();
            assert!(
                (spearman - want).abs() < 0.01,
                "({i}, {j}): {spearman} vs {want}"
            );
        }
        // Reproducible, and recorded.
        assert_eq!(
            iman_conover(&pd, &R, 7).unwrap().draw_matrix(),
            joined.draw_matrix()
        );
        assert!(
            joined
                .provenance()
                .parameters
                .iter()
                .any(|(k, _)| k == "iman_conover_seed")
        );
        // Bad inputs.
        assert!(iman_conover(&pd, &[1.0, 0.5, 0.5, 1.0], 7).is_err());
    }

    /// t scores give more joint extremes than normal scores at the same
    /// correlation; given normal scores reproduce `iman_conover`; shuffled
    /// rows are the same rows in another order.
    #[test]
    fn iman_conover_scores_and_row_shuffle() {
        use crate::{KeyValue, Lognormal};
        let a = Lognormal::from_mean_cv(100.0, 0.3).unwrap();
        let b = Lognormal::from_mean_cv(50.0, 1.5).unwrap();
        let independent = GaussianCopula::new(&[1.0, 0.0, 0.0, 1.0], 2).unwrap();
        let keys: Vec<ComponentKey> = (0..2).map(|j| vec![KeyValue::Int(j)]).collect();
        let n = 10_000;
        let pd = simulate(
            &independent,
            &[&a, &b],
            vec!["lob".into()],
            keys,
            n,
            1,
            Provenance::new("t"),
        )
        .unwrap();
        let r = [1.0, 0.3, 0.3, 1.0];
        let joint_tail = |pd: &PredictiveDistribution| -> usize {
            let col = |j: usize| -> Vec<f64> { (0..n).map(|i| pd.row(i).unwrap()[j]).collect() };
            let q = |c: &[f64]| {
                let mut s = c.to_vec();
                s.sort_by(f64::total_cmp);
                s[n - n / 100]
            };
            let (x, y) = (col(0), col(1));
            let (qx, qy) = (q(&x), q(&y));
            x.iter()
                .zip(&y)
                .filter(|(u, v)| **u >= qx && **v >= qy)
                .count()
        };
        let normal = iman_conover(&pd, &r, 5).unwrap();
        let options = |scores| ImanConover {
            scores,
            shuffle_rows: false,
        };
        let t2 = iman_conover_with(&pd, &r, 5, &options(Scores::StudentT(2.0))).unwrap();
        assert!(
            joint_tail(&t2) as f64 > 1.5 * joint_tail(&normal) as f64,
            "{} vs {}",
            joint_tail(&t2),
            joint_tail(&normal)
        );
        let given: Vec<f64> = (1..=n)
            .rev()
            .map(|i| norm_quantile(i as f64 / (n + 1) as f64))
            .collect();
        let same = iman_conover_with(&pd, &r, 5, &options(Scores::Given(given))).unwrap();
        assert_eq!(same.draw_matrix(), normal.draw_matrix());
        let shuffled = iman_conover_with(
            &pd,
            &r,
            5,
            &ImanConover {
                scores: Scores::Normal,
                shuffle_rows: true,
            },
        )
        .unwrap();
        let rows = |pd: &PredictiveDistribution| {
            let mut v: Vec<Vec<f64>> = (0..n).map(|i| pd.row(i).unwrap().to_vec()).collect();
            v.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
            v
        };
        assert_eq!(rows(&shuffled), rows(&normal));
        let first: Vec<f64> = (0..n).map(|i| normal.row(i).unwrap()[0]).collect();
        assert!(
            first.windows(2).all(|w| w[0] <= w[1]),
            "the documented order"
        );
        let first: Vec<f64> = (0..n).map(|i| shuffled.row(i).unwrap()[0]).collect();
        assert!(first.windows(2).any(|w| w[1] < w[0]));
        assert!(iman_conover_with(&pd, &r, 5, &options(Scores::StudentT(0.0))).is_err());
        assert!(iman_conover_with(&pd, &r, 5, &options(Scores::Given(vec![1.0; 3]))).is_err());
    }

    fn frank_tau(theta: f64) -> f64 {
        // Debye D_1(θ) = (1/θ) ∫_0^θ t / (e^t - 1) dt, by Simpson's rule.
        let n = 20_000;
        let h = theta / n as f64;
        let f = |t: f64| if t == 0.0 { 1.0 } else { t / t.exp_m1() };
        let mut sum = f(0.0) + f(theta);
        for i in 1..n {
            sum += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        let d1 = sum * h / 3.0 / theta;
        1.0 + 4.0 * (d1 - 1.0) / theta
    }

    fn joe_tau(theta: f64) -> f64 {
        let s: f64 = (1..2_000_000)
            .map(|k| {
                let k = k as f64;
                1.0 / (k * (theta * k + 2.0) * (theta * (k - 1.0) + 2.0))
            })
            .sum();
        1.0 - 4.0 * s
    }

    #[test]
    fn archimedean_kendall_tau() {
        use Archimedean::*;
        let n = 3_000;
        for (family, theta, want) in [
            (Clayton, 2.0, 0.5),
            (Clayton, 0.3, 0.3 / 2.3),
            (Gumbel, 1.0, 0.0),
            (Gumbel, 2.5, 0.6),
            (Frank, 5.0, frank_tau(5.0)),
            (Frank, 0.5, frank_tau(0.5)),
            (Joe, 2.0, joe_tau(2.0)),
            (Joe, 6.0, joe_tau(6.0)),
        ] {
            let c = ArchimedeanCopula::new(family, theta, 3).unwrap();
            let u = draws(&c, n, 21);
            for (i, j) in [(0, 1), (1, 2)] {
                let x: Vec<f64> = u.iter().map(|r| r[i]).collect();
                let y: Vec<f64> = u.iter().map(|r| r[j]).collect();
                let got = kendall_tau(&x, &y);
                assert!(
                    (got - want).abs() < 0.04,
                    "{family:?}({theta}) ({i}, {j}): {got} vs {want}"
                );
            }
        }
        // Frank at θ = 5 has tau 0.4567 (Nelsen, Table 5.1 rounding).
        assert!((frank_tau(5.0) - 0.4567).abs() < 1e-3);
    }

    #[test]
    fn archimedean_margins_are_uniform() {
        use Archimedean::*;
        let n = 30_000;
        for (family, theta) in [(Clayton, 1.5), (Gumbel, 3.0), (Frank, 8.0), (Joe, 4.0)] {
            let c = ArchimedeanCopula::new(family, theta, 2).unwrap();
            let u = draws(&c, n, 6);
            for j in 0..2 {
                let d = ks_uniform(u.iter().map(|r| r[j]).collect());
                assert!(
                    d < 1.95 / (n as f64).sqrt(),
                    "{family:?} dimension {j}: {d}"
                );
            }
        }
    }

    #[test]
    fn archimedean_tails() {
        use Archimedean::*;
        let n = 200_000;
        let q = 0.995;
        let upper = |c: &dyn Copula| {
            draws(c, n, 13)
                .iter()
                .filter(|u| u[0] > q && u[1] > q)
                .count() as f64
                / (n as f64 * (1.0 - q))
        };
        let lower = |c: &dyn Copula| {
            draws(c, n, 13)
                .iter()
                .filter(|u| u[0] < 1.0 - q && u[1] < 1.0 - q)
                .count() as f64
                / (n as f64 * (1.0 - q))
        };
        let clayton = ArchimedeanCopula::new(Clayton, 2.0, 2).unwrap();
        let gumbel = ArchimedeanCopula::new(Gumbel, 2.0, 2).unwrap();
        // Clayton: lower tail 2^(-1/2) = 0.707, little in the upper tail.
        assert!((lower(&clayton) - 0.5f64.sqrt()).abs() < 0.08);
        assert!(upper(&clayton) < 0.2);
        // Gumbel: upper tail 2 - 2^(1/2) = 0.586, little in the lower tail.
        assert!((upper(&gumbel) - (2.0 - 2f64.sqrt())).abs() < 0.08);
        assert!(lower(&gumbel) < 0.2);
    }

    #[test]
    fn frailty_samplers() {
        let mut rng = StreamRng::new(17, 0);
        let n = 200_000;
        // Logarithmic: mean p / (-(1 - p) ln(1 - p)) with p = 1 - e^-θ.
        let theta: f64 = 3.0;
        let p = 1.0 - (-theta).exp();
        let mean = (0..n).map(|_| logarithmic(&mut rng, theta)).sum::<f64>() / n as f64;
        let want = p / ((1.0 - p) * theta);
        assert!((mean / want - 1.0).abs() < 0.02, "{mean} vs {want}");
        // Sibuya: P(V = 1) = alpha, P(V = 2) = alpha (1 - alpha) / 2.
        let alpha = 0.4;
        let v: Vec<f64> = (0..n).map(|_| sibuya(&mut rng, alpha)).collect();
        let share = |k: f64| v.iter().filter(|&&x| x == k).count() as f64 / n as f64;
        assert!((share(1.0) - alpha).abs() < 0.005);
        assert!((share(2.0) - alpha * (1.0 - alpha) / 2.0).abs() < 0.005);
        assert!(v.iter().all(|&x| x >= 1.0 && x.fract() == 0.0));
        // Positive stable: E[exp(-V)] = exp(-1) for any alpha.
        for alpha in [0.3, 0.7] {
            let m = (0..n)
                .map(|_| (-positive_stable(&mut rng, alpha)).exp())
                .sum::<f64>()
                / n as f64;
            assert!((m - (-1f64).exp()).abs() < 0.005, "alpha {alpha}: {m}");
        }
    }

    #[test]
    fn archimedean_rejects_bad_parameters() {
        use Archimedean::*;
        assert!(ArchimedeanCopula::new(Clayton, 0.0, 2).is_err());
        assert!(ArchimedeanCopula::new(Gumbel, 0.9, 2).is_err());
        assert!(ArchimedeanCopula::new(Frank, -1.0, 2).is_err());
        assert!(ArchimedeanCopula::new(Joe, f64::INFINITY, 2).is_err());
        assert!(ArchimedeanCopula::new(Clayton, 1.0, 0).is_err());
        let g = ArchimedeanCopula::new(Gumbel, 2.0, 2).unwrap();
        assert_eq!(g.generator(0.0), 1.0);
        assert!(g.generator(1e6) < 1e-300);
    }

    #[test]
    fn copula_cdfs_meet_their_bounds_and_refuse_bad_input() {
        let g = GaussianCopula::new(&[1.0, 0.4, 0.4, 1.0], 2).unwrap();
        let a = ArchimedeanCopula::new(Archimedean::Gumbel, 1.7, 3).unwrap();
        for c in [&g as &dyn Copula, &a as &dyn Copula] {
            let d = c.dim();
            let mut u = vec![0.6; d];
            // Fréchet–Hoeffding: max(Σu − d + 1, 0) ≤ C ≤ min u.
            let v = c.cdf(&u).unwrap();
            assert!(v <= 0.6 && v >= (0.6 * d as f64 - d as f64 + 1.0).max(0.0));
            u[0] = 0.0;
            assert_eq!(c.cdf(&u).unwrap(), 0.0);
            u.iter_mut().for_each(|x| *x = 1.0);
            u[d - 1] = 0.25;
            assert_eq!(c.cdf(&u).unwrap(), 0.25);
            assert!(c.cdf(&vec![0.5; d + 1]).is_err());
            u[0] = 1.5;
            assert!(c.cdf(&u).is_err());
        }
        // Increasing in each argument.
        assert!(g.cdf(&[0.3, 0.5]).unwrap() < g.cdf(&[0.31, 0.5]).unwrap());
        let three = GaussianCopula::new(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 3).unwrap();
        // Independent: the product, within the default tolerance.
        assert!((three.cdf(&[0.5, 0.3, 0.8]).unwrap() - 0.12).abs() < 1e-5);
        let t = StudentTCopula::new(&[1.0, 0.4, 0.4, 1.0], 2, 4.0).unwrap();
        assert!(t.cdf(&[0.5, 0.5]).is_err());
    }

    #[test]
    fn the_gaussian_cdf_in_more_dimensions() {
        let r = |d: usize, rho: f64| -> Vec<f64> {
            (0..d * d)
                .map(|k| if k % (d + 1) == 0 { 1.0 } else { rho })
                .collect()
        };
        let four = GaussianCopula::new(&r(4, 0.3), 4).unwrap();
        assert_eq!(four.correlation().len(), 16);
        for (x, y) in four.correlation().iter().zip(r(4, 0.3)) {
            assert!((x - y).abs() < 1e-15);
        }
        // A coordinate at 1 drops out: the three-dimensional margin.
        let three = GaussianCopula::new(&r(3, 0.3), 3).unwrap();
        let tight = MvnSettings {
            abs_tol: 1e-7,
            ..MvnSettings::default()
        };
        let a = four.cdf_with(&[0.4, 0.7, 1.0, 0.2], tight).unwrap();
        let b = three.cdf_with(&[0.4, 0.7, 0.2], tight).unwrap();
        assert!((a.value - b.value).abs() < a.error + b.error, "{a:?} {b:?}");
        // Two below 1 is the exact bivariate value.
        let two = four.cdf_with(&[0.4, 1.0, 1.0, 0.2], tight).unwrap();
        assert_eq!(two.error, 0.0);
        assert!(two.value > 0.0 && two.value < 0.2);
        // The orthant at ρ = ½: 1 / (d + 1).
        let five = GaussianCopula::new(&r(5, 0.5), 5).unwrap();
        let p = five.cdf_with(&[0.5; 5], tight).unwrap();
        assert!((p.value - 1.0 / 6.0).abs() < 3.0 * p.error.max(1e-9));
    }

    #[test]
    fn qmc_draws_have_the_copula_and_a_cdf_to_match() {
        let c = GaussianCopula::new(&[1.0, 0.5, 0.2, 0.5, 1.0, 0.4, 0.2, 0.4, 1.0], 3).unwrap();
        let n = 1 << 14;
        let u = c.sample_qmc(n, 11).unwrap();
        assert!(u.iter().all(|&x| x > 0.0 && x < 1.0));
        // The share of draws below a point is its cdf.
        let point = [0.6, 0.4, 0.7];
        let below = u
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|row| row.iter().zip(&point).all(|(x, p)| x <= p))
            .count() as f64
            / n as f64;
        assert!((below - c.cdf(&point).unwrap()).abs() < 2e-3, "{below}");
        // The normal scores' correlation.
        let z: Vec<[f64; 3]> = u
            .as_chunks::<3>()
            .0
            .iter()
            .map(|r| {
                [
                    norm_quantile(r[0]),
                    norm_quantile(r[1]),
                    norm_quantile(r[2]),
                ]
            })
            .collect();
        let corr = |i: usize, j: usize| z.iter().map(|x| x[i] * x[j]).sum::<f64>() / n as f64;
        assert!((corr(0, 1) - 0.5).abs() < 0.01 && (corr(1, 2) - 0.4).abs() < 0.01);
        assert_eq!(c.sample_qmc(8, 1).unwrap(), c.sample_qmc(8, 1).unwrap());
        assert_ne!(c.sample_qmc(8, 1).unwrap(), c.sample_qmc(8, 2).unwrap());
    }

    // Sequential copies of `target_ranks_with` and `iman_conover_with` as
    // they were before the columns were sorted in parallel.
    fn ref_target_ranks_with(
        n: usize,
        m: usize,
        correlation: &[f64],
        seed: u64,
        scores: &Scores,
    ) -> Result<Vec<Vec<usize>>> {
        let target = correlation_factor(correlation, m)?;
        if n < m + 1 {
            return Err(invalid(
                "n_sims",
                n as f64,
                "must exceed the number of components",
            ));
        }
        let scores = scores.values(n)?;
        let mut cols: Vec<Vec<f64>> = (0..m)
            .map(|j| {
                let mut c = scores.clone();
                if j > 0 {
                    StreamRng::new(seed, j as u64).shuffle(&mut c);
                }
                c
            })
            .collect();
        let actual = correlation_factor(&sample_correlation(&cols), m)
            .map_err(|_| invalid("n_sims", n as f64, "too few to decorrelate the scores"))?;
        let (mut row, mut y, mut t) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        for i in 0..n {
            for (r, col) in row.iter_mut().zip(&cols) {
                *r = col[i];
            }
            lower_solve(&actual, &row, &mut y);
            lower_mul(&target, &y, &mut t);
            for (col, v) in cols.iter_mut().zip(&t) {
                col[i] = *v;
            }
        }
        Ok(cols
            .iter()
            .map(|col| {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| col[a].total_cmp(&col[b]));
                let mut rank = vec![0; n];
                for (r, &i) in order.iter().enumerate() {
                    rank[i] = r;
                }
                rank
            })
            .collect())
    }

    fn ref_iman_conover_draws(
        pd: &PredictiveDistribution,
        correlation: &[f64],
        seed: u64,
        options: &ImanConover,
    ) -> Result<Vec<f64>> {
        let m = pd.n_components();
        let n = pd.n_sims();
        let ranks = ref_target_ranks_with(n, m, correlation, seed, &options.scores)?;
        let mut rows: Vec<usize> = (0..n).collect();
        if options.shuffle_rows {
            StreamRng::new(seed, m as u64).shuffle(&mut rows);
        }
        let mut draws = vec![0.0; n * m];
        for (j, rank) in ranks.iter().enumerate() {
            let mut sorted: Vec<f64> = (0..n).map(|i| pd.row(i).expect("in range")[j]).collect();
            sorted.sort_by(f64::total_cmp);
            for (i, &r) in rank.iter().enumerate() {
                draws[rows[i] * m + j] = sorted[r];
            }
        }
        Ok(draws)
    }

    fn exchangeable(m: usize, rho: f64) -> Vec<f64> {
        (0..m * m)
            .map(|k| if k / m == k % m { 1.0 } else { rho })
            .collect()
    }

    /// Draws with many ties and both zeros, from a seeded generator.
    fn tied_pd(n: usize, m: usize, seed: u64) -> PredictiveDistribution {
        let mut rng = StreamRng::new(seed, 999);
        let draws: Vec<f64> = (0..n * m)
            .map(|k| match k % 3 {
                0 => (rng.next_open01() * 6.0).floor() - 2.0,
                1 => [0.0, -0.0, 1.5][(rng.next_open01() * 3.0) as usize % 3],
                _ => rng.next_open01() * 100.0,
            })
            .collect();
        PredictiveDistribution::from_draws(
            vec!["lob".into()],
            (0..m as i64)
                .map(|j| vec![crate::predictive::KeyValue::Int(j)])
                .collect(),
            draws,
            Provenance::new("test"),
        )
        .unwrap()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn flat(pd: &PredictiveDistribution) -> Vec<f64> {
        (0..pd.n_sims())
            .flat_map(|i| pd.row(i).unwrap().to_vec())
            .collect()
    }

    #[test]
    fn column_sorts_in_parallel_give_the_sequential_bits() {
        let given: Vec<f64> = (0..20000)
            .map(|i| ((i * 7919) % 20011) as f64 * 0.37)
            .collect();
        for (n, m) in [
            (2, 1),
            (5, 1),
            (6, 3),
            (50, 2),
            (1000, 4),
            (20000, 3),
            (20000, 1),
        ] {
            for seed in [0u64, 1, 7] {
                let corr = exchangeable(m, 0.4);
                let scores = [
                    Scores::Normal,
                    Scores::StudentT(3.0),
                    Scores::Given(given[..n].to_vec()),
                ];
                let pd = tied_pd(n, m, seed);
                for sc in &scores {
                    assert_eq!(
                        target_ranks_with(n, m, &corr, seed, sc).unwrap(),
                        ref_target_ranks_with(n, m, &corr, seed, sc).unwrap(),
                        "target_ranks n={n} m={m} seed={seed}"
                    );
                    for shuffle_rows in [false, true] {
                        let options = ImanConover {
                            scores: sc.clone(),
                            shuffle_rows,
                        };
                        let got = flat(&iman_conover_with(&pd, &corr, seed, &options).unwrap());
                        let want = ref_iman_conover_draws(&pd, &corr, seed, &options).unwrap();
                        assert_eq!(bits(&got), bits(&want), "n={n} m={m} seed={seed}");
                    }
                }
                let got = flat(&iman_conover(&pd, &corr, seed).unwrap());
                let want =
                    ref_iman_conover_draws(&pd, &corr, seed, &ImanConover::default()).unwrap();
                assert_eq!(bits(&got), bits(&want));
                assert_eq!(
                    target_ranks(n, m, &corr, seed).unwrap(),
                    ref_target_ranks_with(n, m, &corr, seed, &Scores::Normal).unwrap()
                );
            }
        }
    }

    #[test]
    #[ignore = "timing; run by hand with --release -- --nocapture"]
    fn time_column_sorts() {
        let (n, m) = (100_000, 8);
        let corr = exchangeable(m, 0.3);
        let pd = tied_pd(n, m, 3);
        let t = std::time::Instant::now();
        let _ = ref_iman_conover_draws(&pd, &corr, 3, &ImanConover::default()).unwrap();
        let seq = t.elapsed();
        let t = std::time::Instant::now();
        let _ = iman_conover(&pd, &corr, 3).unwrap();
        println!("n={n} m={m} sequential {seq:?} current {:?}", t.elapsed());
        for n in [200usize, 1000, 5000, 20000] {
            let pd = tied_pd(n, 4, 3);
            let c = exchangeable(4, 0.3);
            let reps = (2_000_000 / n) as u32;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                let _ = ref_iman_conover_draws(&pd, &c, 3, &ImanConover::default()).unwrap();
            }
            let seq = t.elapsed() / reps;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                let _ = iman_conover(&pd, &c, 3).unwrap();
            }
            println!(
                "n={n} m=4 sequential {seq:?} current {:?}",
                t.elapsed() / reps
            );
        }
    }
}
