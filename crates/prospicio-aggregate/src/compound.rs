//! What every compound (aggregate) calculation reports.

/// How a compound distribution was computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompoundMethod {
    Panjer,
    Fft,
}

/// What a compound calculation produced and the error it introduced.
#[derive(Debug, Clone, PartialEq)]
pub struct CompoundReport {
    pub method: CompoundMethod,
    /// Number of points in the aggregate grid.
    pub points: usize,
    /// Mass above the last point, lumped onto it.
    pub tail_mass: f64,
    /// Mass below the first point, lumped onto it. The validation checks
    /// the total mass moved at both ends.
    pub lower_tail_mass: f64,
    /// Largest change in any returned probability when the FFT buffer is
    /// doubled: a measured bound on wrap-around (aliasing) error. Zero for
    /// Panjer, which does not alias.
    pub aliasing_error: f64,
    /// `E[N] * E[X]` on the severity grid: the aggregate mean before
    /// truncation.
    pub expected_mean: f64,
    /// Mean of the aggregate grid.
    pub grid_mean: f64,
    /// Moment and truncation checks on the grids just built. An automatic
    /// FFT or [`crate::fft_with_source`] compares to the original severity.
    /// With only a discrete input, that grid is the exact severity law.
    pub validation: crate::Validation,
}

impl CompoundReport {
    /// `grid_mean - expected_mean`, from truncating the aggregate grid.
    pub fn mean_error(&self) -> f64 {
        self.grid_mean - self.expected_mean
    }
}

/// Puts everything above the last point onto it, so the probabilities sum
/// to 1, and returns the mass that moved there from beyond the grid.
pub(crate) fn lump_tail(mut g: Vec<f64>) -> (Vec<f64>, f64) {
    let n = g.len();
    let below_last: f64 = g[..n - 1].iter().sum();
    let tail_mass = (1.0 - below_last - g[n - 1]).max(0.0);
    g[n - 1] = (1.0 - below_last).max(0.0);
    (g, tail_mass)
}

/// A method using array indices as loss amounts must reject a displaced
/// origin even if every negative bucket happens to contain no mass.
pub(crate) fn require_zero_origin(grid: &prospicio_prob::Grid) -> prospicio_core::Result<()> {
    if grid.zero_index() != 0 {
        return Err(prospicio_core::Error::Data(
            "this calculation requires a loss grid starting at zero".into(),
        ));
    }
    Ok(())
}
