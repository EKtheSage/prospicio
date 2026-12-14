//! Joint annual amounts from a single per-occurrence distribution.
use prospicio_core::{Error, Result};
use prospicio_prob::{Counting, Grid};

use crate::bivariate::{BivariateReport, JointGrid, fft_bivariate_visit};
use crate::{Tower, pnl::occurrence_pairs};

/// The three pairs of gross, ceded and net annual losses on one lattice.
/// Rows are the first named amount, columns the second. Each pair gives
/// both marginals, correlation and [`JointGrid::conditional_mean_above`].
#[derive(Debug, Clone, PartialEq)]
pub struct JointLosses {
    pub gross_ceded: JointGrid,
    pub gross_net: JointGrid,
    pub ceded_net: JointGrid,
    /// Tail and aliasing checks on the underlying annual gross and
    /// unlimited recovery, before applying annual terms. For a single
    /// layer with annual terms the recovery is at full share.
    pub report: BivariateReport,
}

// Split a fractional lattice position between its two neighbours.
// Snap integer amounts as Grid::map does, then clamp to the window.
fn split(u: f64, last: usize) -> [(usize, f64); 2] {
    let u = u.clamp(0.0, last as f64);
    let nearest = u.round();
    let u = if (u - nearest).abs() <= 1e-9 * nearest.max(1.0) {
        nearest
    } else {
        u
    };
    let k = u.floor() as usize;
    let w = u - k as f64;
    [(k, 1.0 - w), ((k + 1).min(last), w)]
}

impl Tower {
    /// Compound each claim and its cession together, then form all three
    /// pairs of annual amounts. For each pair `points` is the size of each
    /// axis. Use a modest grid: memory grows quadratically.
    ///
    /// The occurrence layers may inure to one another. A single layer
    /// can have annual terms. Several layers with separate annual terms
    /// require more than two coordinates. As for [`crate::pnl::occurrence_source`],
    /// event times, sums insured and loss-sensitive terms are unsupported.
    ///
    /// Net is formed before clipping either axis. Overlapping covers
    /// that cede more than gross are refused on a nonnegative lattice.
    /// The gross and net steps
    /// equal the severity step. For a layer with annual terms, the ceded
    /// step is that step times its share, as in [`Tower::on_grid`].
    /// Check `report` for insufficient window size and circular wrap.
    /// Before projecting the three pairs, ignore FFT residuals smaller in
    /// magnitude than `1e-15` times the largest cell.
    ///
    /// ```
    /// use prospicio_aggregate::{Layer, Tower};
    /// use prospicio_prob::{Grid, Poisson};
    /// let x = Grid::new(1.0, vec![0.0, 0.5, 0.5]).unwrap();
    /// let t = Tower::new(vec![Layer::xol("occ", 1.0, 1.0).unwrap()]).unwrap();
    /// let pairs = t.joint_on_grid(&Poisson::new(2.0).unwrap(), &x, 64).unwrap();
    /// assert!((pairs.gross_net.mean(1) - 2.0).abs() < 1e-9);
    /// let excess = pairs.gross_net.conditional_mean_above(0, 3.0).unwrap();
    /// assert!(excess > 2.0);
    /// ```
    pub fn joint_on_grid<N: Counting + ?Sized>(
        &self,
        frequency: &N,
        severity: &Grid,
        points: usize,
    ) -> Result<JointLosses> {
        // The FFT keeps several real and complex planes alive at once.
        // Bound their dimensions before allocating the per-claim matrix.
        if points == 0 || points > 2048 || severity.len() > 2048 {
            return Err(Error::Data("joint annual grids require 1 to 2048 points on each axis and at most 2048 severity points".into()));
        }
        let layer = match self.layers.as_slice() {
            [l] if l.has_annual_terms() || !l.reinstatement_rates.is_empty() => Some(l),
            _ => None,
        };
        let pairs = occurrence_pairs(severity, self, true)?;
        let h = severity.step();
        let share = layer.map_or(1.0, |l| l.share);
        let last = points - 1;
        let shape = [points; 2];
        let blank = || vec![0.0; points * points];
        let mut gc = layer.map(|_| blank());
        let (mut gn, mut cn) = (blank(), blank());

        let (unlimited, report) =
            fft_bivariate_visit(frequency, &pairs, shape, 1e-15, |i, j, p| {
                let row = i.min(last) * points;
                if let (Some(layer), Some(gc)) = (layer, &mut gc) {
                    // Apply the annual terms to the untruncated total. Project
                    // each exact amount onto its own lattice once. Rounding the
                    // recovery before computing net changes the net marginal.
                    let paid = layer.after_terms(j as f64 * h) / h;
                    let ceded = split(paid, last);
                    let net = split(i as f64 - share * paid, last);
                    for (c, w) in ceded {
                        if w == 0.0 {
                            continue;
                        }
                        gc[row + c] += w * p;
                        for (k, v) in net {
                            cn[c * points + k] += v * w * p;
                        }
                    }
                    for (k, v) in net {
                        gn[row + k] += v * p;
                    }
                } else {
                    let net = i.saturating_sub(j).min(last);
                    gn[row + net] += p;
                    cn[j.min(last) * points + net] += p;
                }
            })?;
        let grid = |steps, mut probs: Vec<f64>| {
            // Let signed roundoff cancel across every projection first.
            probs.iter_mut().for_each(|p| *p = p.max(0.0));
            JointGrid::new(steps, shape, probs)
        };
        Ok(JointLosses {
            gross_ceded: match gc {
                Some(g) => grid([h, h * share], g)?,
                None => unlimited,
            },
            gross_net: grid([h, h], gn)?,
            ceded_net: grid([h * share, h], cn)?,
            report,
        })
    }
}
