//! [`MonthlyPatterns::from_classes`] weights written and earned shares by
//! premium (#1394). The paid pattern of each simulation when each class pays
//! its losses by its own pattern (#1344): [`PatternDraws::from_classes`].
//! See `docs/design/time-value.md`, decision 39.

use prospicio_core::{Error, Result};
use prospicio_prob::PredictiveDistribution;

use super::{MonthlyPatterns, PatternDraws};

// The average of the class patterns weighted by `weights`, which
// are finite, not negative and not all zero. Their ratios are what
// counts, and a total of weights near the largest number would
// overflow, or a product with the smallest underflow, so they are
// first divided by the power of two at or below the largest (its
// exponent bits; the weight itself when it is too small to have
// one). Dividing by a power of two is exact, so the average has the
// bits of the plain formula wherever that neither overflows nor
// underflows. The total is taken in the order of the sum above
// it, so that patterns ending at 1 give one ending at exactly 1.
//
// An average lies between what it averages, but the rounded one
// can land a unit in the last place outside (`w × p / w` is not
// always `p`), and two blends would then end further apart than
// their classes do. So each month is held between the smallest and
// the largest of the patterns with a weight, which keeps the blend
// non-decreasing (both bounds are) and its end among the classes'.
//
// Nothing bounds a class pattern but being finite, so a product
// with a weight, or their sum, can pass the largest number. The
// average is then infinite or not a number, and the bounds would
// turn an infinite one into the largest class pattern, which is
// not the average: such a month has no blend (`None`).
fn weighted_pattern(class_patterns: &[Vec<f64>], weights: &[f64]) -> Option<Vec<f64>> {
    let months = class_patterns[0].len();
    let largest = weights.iter().copied().fold(0.0, f64::max);
    let power = f64::from_bits(largest.to_bits() & (0x7FF << 52));
    let unit = if power > 0.0 { power } else { largest };
    let shares: Vec<f64> = weights.iter().map(|w| w / unit).collect();
    let total: f64 = shares.iter().sum();
    (0..months)
        .map(|t| {
            let weighted = shares.iter().zip(class_patterns);
            let average = weighted.clone().map(|(s, p)| s * p[t]).sum::<f64>() / total;
            let (low, high) = weighted
                .filter(|(s, _)| **s > 0.0)
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), (_, p)| {
                    (low.min(p[t]), high.max(p[t]))
                });
            average.is_finite().then(|| average.clamp(low, high))
        })
        .collect()
}

fn cumulative(values: &[f64]) -> Vec<f64> {
    let mut total = 0.0;
    values
        .iter()
        .map(|x| {
            total += x;
            total
        })
        .collect()
}

impl MonthlyPatterns {
    /// Weight written and earned shares by class premium. Labels match
    /// independently of the input order. Premiums must be finite and
    /// non-negative, with at least one positive class. Every class must
    /// have both schedules, each as long as the cumulative `paid` pattern.
    ///
    /// With `incremental`, sum monthly written and earned shares before
    /// weighting. Otherwise both are cumulative. As in [`Self::new`],
    /// a schedule may end before full earning. The deal's `paid` pattern
    /// is unchanged. For simulated loss weights, use [`PatternDraws::from_classes`].
    pub fn from_classes(
        premiums: &[(&str, f64)],
        written: &[(&str, &[f64])],
        earned: &[(&str, &[f64])],
        paid: Vec<f64>,
        incremental: bool,
    ) -> Result<Self> {
        for (i, &(label, amount)) in premiums.iter().enumerate() {
            if label.is_empty() || premiums[..i].iter().any(|(n, _)| *n == label) {
                return Err(Error::Data(format!(
                    "empty or duplicate premium class {label:?}"
                )));
            }
            if !amount.is_finite() || amount < 0.0 {
                return Err(Error::Data(format!(
                    "premium of class {label:?} must be finite and non-negative"
                )));
            }
        }
        if !premiums.iter().any(|(_, p)| *p > 0.0) {
            return Err(Error::Data(
                "at least one class premium must be positive".into(),
            ));
        }
        let weights: Vec<_> = premiums.iter().map(|&(_, p)| p).collect();
        let blend = |kind: &str, patterns: &[(&str, &[f64])]| -> Result<Vec<f64>> {
            if patterns.len() != premiums.len() {
                return Err(Error::Data(format!(
                    "{} {kind} patterns for {} premium classes",
                    patterns.len(),
                    premiums.len()
                )));
            }
            let mut ordered = Vec::with_capacity(premiums.len());
            for &(label, _) in premiums {
                let &(_, row) = patterns
                    .iter()
                    .find(|(n, _)| *n == label)
                    .ok_or_else(|| Error::Data(format!("no {kind} pattern for class {label:?}")))?;
                if row.len() != paid.len() || row.is_empty() {
                    return Err(Error::Data(format!(
                        "{} {kind} months for class {label:?}, expected {} months and at least one",
                        row.len(),
                        paid.len()
                    )));
                }
                let row = if incremental {
                    cumulative(row)
                } else {
                    row.to_vec()
                };
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(Error::Data(format!(
                        "the {kind} pattern for class {label:?} must be finite"
                    )));
                }
                ordered.push(row);
            }
            weighted_pattern(&ordered, &weights)
                .ok_or_else(|| Error::Data(format!("the blended {kind} pattern is not finite")))
        };
        Self::new(blend("written", written)?, blend("earned", earned)?, paid)
    }
}

impl PatternDraws {
    /// Like [`Self::from_classes`], with incremental monthly shares per
    /// class. The returned patterns are cumulative.
    pub fn from_classes_incremental(
        losses: &PredictiveDistribution,
        dim: &str,
        patterns: &[(&str, &[f64])],
        fallback_weights: &[f64],
    ) -> Result<Self> {
        let rows: Vec<_> = patterns
            .iter()
            .map(|(name, row)| (*name, cumulative(row)))
            .collect();
        let classes: Vec<_> = rows
            .iter()
            .map(|(name, row)| (*name, row.as_slice()))
            .collect();
        Self::from_classes(losses, dim, &classes, fallback_weights)
    }

    /// The paid pattern of each simulation when each class's losses are
    /// paid by that class's pattern: the average of the class patterns
    /// weighted by each class's share of the simulation's loss.
    ///
    /// If class `c` has loss `L_c` in a simulation and has paid the share
    /// `p_c(t)` of its ultimate loss by the end of month `t`, the
    /// simulation has paid `Σ_c L_c p_c(t)` by then, so its pattern is
    /// `Σ_c L_c p_c(t) / Σ_c L_c`. That is exact, not an approximation:
    /// payments are linear in the losses. A simulation paid by this
    /// pattern on its total loss pays, month by month, what its classes
    /// pay by their own.
    ///
    /// `losses` has one simulation a row; the columns that share a label
    /// on the dimension `dim` are one class and are added (the result of
    /// `prospicio_aggregate::attritional_losses` has one column a class on
    /// `"class"`). `patterns` gives each class's monthly cumulative paid
    /// pattern by the class's label; a label that is a number or a period
    /// is matched by its text. `fallback_weights`, one per entry of
    /// `patterns` in the same order, weight the class patterns in a
    /// simulation whose total loss is zero, which has no pattern by the
    /// formula: the premiums, say. Only the ratios of the weights count,
    /// losses and fallback weights alike: they are scaled by a power of
    /// two before they are added, so a large total does not overflow. Each
    /// month of a blend lies between the smallest and the largest of the
    /// class patterns it averages, so a simulation with one class's loss
    /// has that class's pattern to the bit.
    ///
    /// A class whose columns cancel has no loss in the simulation: one
    /// with several columns whose total is within `n ε` times the sum of
    /// the columns' sizes of zero, on either side (`n` its number of
    /// columns, `ε` 2.2e-16). Columns of 0.3, -0.1 and -0.2 add to
    /// -2.8e-17 in floating point and are no loss, not a negative one. A
    /// true net loss as small as that is taken as no loss too, and the
    /// simulation is then paid by the patterns of its other classes. A
    /// class with one column is never changed.
    ///
    /// The result has one pattern a simulation, in the simulations' order,
    /// for [`CashflowTerms::run_with_patterns`](super::CashflowTerms::run_with_patterns),
    /// whose `u[j]` must then be simulation `j`'s total loss over the
    /// classes divided by the terms' premium.
    ///
    /// Fails if `losses` has no dimension `dim`, a class of the losses has
    /// no pattern, a pattern names no class of the losses or names one
    /// twice, a class's loss is negative in a simulation by more than that
    /// bound or the sizes of its columns add to more than the largest
    /// number, the weights are not one per pattern, finite, non-negative
    /// and not all zero, or the class patterns are not what
    /// [`PatternDraws::new`] takes (finite, non-decreasing, of one length
    /// and ending at one share), two of them end more than 1e-9 apart, or
    /// they are too large to average in a simulation (shares beyond about
    /// 9e307, where a product with a weight is past the largest number).
    ///
    /// ```
    /// use prospicio_pricing::cashflow::PatternDraws;
    /// use prospicio_prob::{PredictiveDistribution, Provenance};
    ///
    /// // Motor pays half its loss in the first month, liability a fifth.
    /// let losses = PredictiveDistribution::from_draws(
    ///     vec!["class".into()],
    ///     vec![vec!["motor".into()], vec!["liability".into()]],
    ///     vec![100.0, 0.0, 100.0, 100.0, 0.0, 0.0],
    ///     Provenance::new("example"),
    /// )
    /// .unwrap();
    /// let (motor, liability) = ([0.5, 1.0], [0.2, 1.0]);
    /// let draws = PatternDraws::from_classes(
    ///     &losses,
    ///     "class",
    ///     &[("motor", &motor), ("liability", &liability)],
    ///     &[3.0, 1.0],
    /// )
    /// .unwrap();
    /// assert_eq!(draws.pattern(0), [0.5, 1.0]);
    /// // Equal losses: (100 × 0.5 + 100 × 0.2) / 200.
    /// assert_eq!(draws.pattern(1), [0.35, 1.0]);
    /// // No loss: the weights 3 and 1 give (3 × 0.5 + 1 × 0.2) / 4.
    /// assert!((draws.pattern(2)[0] - 0.425).abs() < 1e-15);
    /// ```
    pub fn from_classes(
        losses: &PredictiveDistribution,
        dim: &str,
        patterns: &[(&str, &[f64])],
        fallback_weights: &[f64],
    ) -> Result<Self> {
        let Some(d) = losses.dims().iter().position(|name| name == dim) else {
            return Err(Error::Data(format!(
                "the losses have no dimension {dim:?} among {:?}",
                losses.dims()
            )));
        };
        for (k, (name, _)) in patterns.iter().enumerate() {
            if patterns[..k].iter().any(|(other, _)| other == name) {
                return Err(Error::Data(format!(
                    "two patterns are given for class {name:?}"
                )));
            }
        }
        // The class patterns pass the same checks as any paid patterns:
        // pattern `k` in a message is entry `k` of `patterns`.
        let class_patterns = PatternDraws::new(patterns.iter().map(|(_, p)| p.to_vec()).collect())?;
        let class_patterns = class_patterns.patterns();
        let n_classes = patterns.len();
        let months = class_patterns[0].len();
        // `new` compares each end with the first pattern's, so two other
        // ends can be further apart than its tolerance, and simulations
        // paid by one of those classes each would carry that difference.
        let end = |c: usize| class_patterns[c][months - 1];
        let (low, high) = (1..n_classes).fold((0, 0), |(low, high), c| {
            (
                if end(c) < end(low) { c } else { low },
                if end(c) > end(high) { c } else { high },
            )
        });
        if end(high) - end(low) > 1e-9 {
            return Err(Error::Data(format!(
                "the paid pattern of class {:?} ends at {} and that of class {:?} at {}; they \
                 need one ultimate share",
                patterns[high].0,
                end(high),
                patterns[low].0,
                end(low)
            )));
        }
        if fallback_weights.len() != n_classes {
            return Err(Error::Data(format!(
                "{} fallback weights for {n_classes} class patterns",
                fallback_weights.len()
            )));
        }
        if let Some(&bad) = fallback_weights
            .iter()
            .find(|w| !(w.is_finite() && **w >= 0.0))
        {
            return Err(Error::InvalidParameter {
                name: "fallback_weights",
                value: bad,
                reason: "must be finite and non-negative",
            });
        }
        if fallback_weights.iter().all(|&w| w == 0.0) {
            return Err(Error::Data(
                "the fallback weights are all zero; one must be positive".into(),
            ));
        }

        // Each column's class, as an index into `patterns`.
        let mut seen = vec![false; n_classes];
        let class_of: Vec<usize> = losses
            .components()
            .iter()
            .map(|key| {
                let label = key[d].to_string();
                let Some(c) = patterns.iter().position(|(name, _)| *name == label) else {
                    return Err(Error::Data(format!(
                        "class {label:?} of the losses has no pattern"
                    )));
                };
                seen[c] = true;
                Ok(c)
            })
            .collect::<Result<_>>()?;
        if let Some(c) = seen.iter().position(|&s| !s) {
            return Err(Error::Data(format!(
                "a pattern is given for {:?}, which is no class of the losses on {dim:?}",
                patterns[c].0
            )));
        }

        let blend = |weights: &[f64]| weighted_pattern(class_patterns, weights);
        // Refused only in a simulation that needs it.
        let fallback = blend(fallback_weights);
        // The number of columns of each class, for the rounding of its sum.
        let mut columns = vec![0.0; n_classes];
        for &c in &class_of {
            columns[c] += 1.0;
        }
        let mut by_class = vec![0.0; n_classes];
        // The sum of the columns' sizes, by class.
        let mut size = vec![0.0; n_classes];
        let mut rows = Vec::with_capacity(losses.n_sims());
        for (j, row) in losses
            .draw_matrix()
            .chunks_exact(losses.n_components())
            .enumerate()
        {
            by_class.fill(0.0);
            size.fill(0.0);
            for (x, &c) in row.iter().zip(&class_of) {
                by_class[c] += x;
                size[c] += x.abs();
            }
            for c in 0..n_classes {
                if !size[c].is_finite() {
                    return Err(Error::Data(format!(
                        "the losses of class {:?} in simulation {j} are too large to add: \
                         their sizes add to more than the largest number",
                        patterns[c].0
                    )));
                }
                // A sum of `n` columns is rounded by at most `n ε / 2`
                // times the sum of their sizes: a class within twice that
                // of zero has columns that cancel, and no loss. The bound
                // is on the size of the total, not on the rounding of this
                // sum alone, because the columns are rounded before they
                // come here: 0.3, -0.1 and -0.2 as stored add to -2.8e-17
                // without any rounding, so a sum free of error would still
                // refuse them as a negative loss. A true net within the
                // bound is therefore no loss either (decision 39).
                if by_class[c].abs() <= columns[c] * f64::EPSILON * size[c] {
                    by_class[c] = 0.0;
                }
            }
            if let Some(c) = by_class.iter().position(|&l| l < 0.0) {
                return Err(Error::Data(format!(
                    "class {:?} has a loss of {} in simulation {j}; a paid pattern needs losses \
                     that are not negative",
                    patterns[c].0, by_class[c]
                )));
            }
            let row = if by_class.iter().any(|&l| l > 0.0) {
                blend(&by_class)
            } else {
                fallback.clone()
            };
            let Some(row) = row else {
                return Err(Error::Data(format!(
                    "the paid pattern of simulation {j} is not finite: the class patterns are \
                     too large to average"
                )));
            };
            rows.push(row);
        }
        // The blends' ends lie between the class patterns' ends, which are
        // within the tolerance of each other.
        Self::new(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cashflow::{Base, CashflowTerms, MonthlyPatterns, Requirement, Term};
    use prospicio_prob::{KeyValue, Provenance};

    const FAST: [f64; 2] = [0.5, 1.0];
    const SLOW: [f64; 2] = [0.2, 1.0];

    fn losses(rows: &[[f64; 2]]) -> PredictiveDistribution {
        PredictiveDistribution::from_draws(
            vec!["class".into()],
            vec![vec!["motor".into()], vec!["liability".into()]],
            rows.iter().flatten().copied().collect(),
            Provenance::new("test"),
        )
        .unwrap()
    }

    fn two<'a>() -> [(&'a str, &'a [f64]); 2] {
        [("motor", &FAST), ("liability", &SLOW)]
    }

    #[test]
    fn two_classes_blend_by_their_share_of_the_loss() {
        // By hand: all motor pays as motor, all liability as liability,
        // 100 and 100 pay (100 × 0.5 + 100 × 0.2) / 200 = 0.35 in the
        // first month, and no loss falls back on the weights 3 and 1:
        // (3 × 0.5 + 1 × 0.2) / 4 = 0.425.
        let pd = losses(&[[100.0, 0.0], [0.0, 50.0], [100.0, 100.0], [0.0, 0.0]]);
        let draws = PatternDraws::from_classes(&pd, "class", &two(), &[3.0, 1.0]).unwrap();
        assert_eq!(draws.len(), 4);
        assert_eq!(draws.pattern(0), [0.5, 1.0]);
        assert_eq!(draws.pattern(1), [0.2, 1.0]);
        assert_eq!(draws.pattern(2), [0.35, 1.0]);
        assert!((draws.pattern(3)[0] - 0.425).abs() < 1e-15);
        assert_eq!(draws.pattern(3)[1], 1.0);
    }

    #[test]
    fn the_patterns_follow_their_names_not_their_order() {
        // The losses' columns are motor then liability; the second call
        // gives the patterns, and with them the fallback weights, in the
        // other order.
        let pd = losses(&[[100.0, 300.0], [0.0, 0.0]]);
        let a = PatternDraws::from_classes(&pd, "class", &two(), &[3.0, 1.0]).unwrap();
        let swapped: [(&str, &[f64]); 2] = [("liability", &SLOW), ("motor", &FAST)];
        let b = PatternDraws::from_classes(&pd, "class", &swapped, &[1.0, 3.0]).unwrap();
        for draws in [&a, &b] {
            // (100 × 0.5 + 300 × 0.2) / 400 = 0.275.
            assert!((draws.pattern(0)[0] - 0.275).abs() < 1e-15);
            // No loss: motor's weight is 3 and liability's 1 in both
            // calls, (3 × 0.5 + 1 × 0.2) / 4 = 0.425.
            assert!((draws.pattern(1)[0] - 0.425).abs() < 1e-15);
        }
    }

    #[test]
    fn a_blend_takes_the_ratios_of_its_weights_whatever_their_size() {
        // Losses and fallback weights whose total overflows, and losses
        // whose products with a share underflow, blend as their ratios:
        // equal weights give (0.1 + 0.2) / 2 = 0.15 and 0.4.
        let (a, b) = ([0.1, 0.4], [0.2, 0.4]);
        let classes: [(&str, &[f64]); 2] = [("motor", &a), ("liability", &b)];
        let pd = losses(&[[1e308, 1e308], [0.0, 0.0], [5e-324, 5e-324]]);
        let draws = PatternDraws::from_classes(&pd, "class", &classes, &[1e308, 1e308]).unwrap();
        for j in 0..3 {
            let p = draws.pattern(j);
            assert!((p[0] - 0.15).abs() < 1e-15, "{j}: {p:?}");
            assert!((p[1] - 0.4).abs() < 1e-15, "{j}: {p:?}");
        }
        // The scaling is by a power of two, so weights of an ordinary size
        // give the bits of the formula as it is written, where that lies
        // between the classes' shares. In the second month both classes
        // have paid 0.4 and the formula rounds to another number: the
        // blend is 0.4.
        let pd = losses(&[[123.456, 789.01]]);
        let draws = PatternDraws::from_classes(&pd, "class", &classes, &[1.0, 1.0]).unwrap();
        let plain = |t: usize| (123.456 * a[t] + 789.01 * b[t]) / (123.456 + 789.01);
        assert!(a[0] < plain(0) && plain(0) < b[0] && plain(1) != 0.4);
        assert_eq!(draws.pattern(0), [plain(0), 0.4]);
        // Patterns ending at 1 still end at exactly 1, and the smallest
        // loss there is pays by its class's pattern.
        let pd = losses(&[[1e308, 1e308], [5e-324, 0.0], [1e308, 5e-324]]);
        let draws = PatternDraws::from_classes(&pd, "class", &two(), &[1.0, 1.0]).unwrap();
        assert!((draws.pattern(0)[0] - 0.35).abs() < 1e-15);
        assert_eq!(draws.pattern(0)[1], 1.0);
        assert_eq!(draws.pattern(1), [0.5, 1.0]);
        assert_eq!(draws.pattern(2), [0.5, 1.0]);
    }

    /// Three classes `a`, `b` and `c`, one simulation a row.
    fn three(rows: &[[f64; 3]]) -> PredictiveDistribution {
        PredictiveDistribution::from_draws(
            vec!["class".into()],
            vec![vec!["a".into()], vec!["b".into()], vec!["c".into()]],
            rows.iter().flatten().copied().collect(),
            Provenance::new("test"),
        )
        .unwrap()
    }

    #[test]
    fn class_patterns_end_within_the_tolerance_of_each_other() {
        // `PatternDraws::new` compares each end with the first pattern's,
        // so it takes ends 1.8e-9 apart, which two simulations paid by one
        // of those classes each would then carry: refused by the classes'
        // names, not as a blend.
        let pd = three(&[[0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
        let a = [0.5, 1.0];
        let ends = |d: f64| -> ([f64; 2], [f64; 2]) { ([0.5, 1.0 + d], [0.5, 1.0 - d]) };
        let (b, c) = ends(0.9e-9);
        assert!(PatternDraws::new(vec![a.to_vec(), b.to_vec(), c.to_vec()]).is_ok());
        let classes: [(&str, &[f64]); 3] = [("a", &a), ("b", &b), ("c", &c)];
        let err = PatternDraws::from_classes(&pd, "class", &classes, &[1.0; 3]).unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("class \"b\" ends at 1.0000000009")
                && text.contains("class \"c\" at 0.9999999991")
                && text.contains("one ultimate share"),
            "{text}"
        );
        // Ends 0.8e-9 apart blend, each simulation with its class's end.
        let (b, c) = ends(0.4e-9);
        let classes: [(&str, &[f64]); 3] = [("a", &a), ("b", &b), ("c", &c)];
        let draws = PatternDraws::from_classes(&pd, "class", &classes, &[1.0; 3]).unwrap();
        assert_eq!(draws.pattern(0), b);
        assert_eq!(draws.pattern(1), c);
    }

    #[test]
    fn a_class_whose_columns_cancel_has_no_loss() {
        // Class 1 has three perils that add to zero exactly and to
        // -2.8e-17 in floating point (0.3 - 0.1 - 0.2): no loss, so the
        // simulation pays by class 2's pattern, and by the fallback when
        // class 2 has no loss either. The other order of the columns adds
        // to +5.6e-17 (0.1 + 0.2 - 0.3), which is no loss either.
        let pd = |row: [f64; 4]| {
            let key = |peril: &str, class: i64| vec![peril.into(), KeyValue::from(class)];
            PredictiveDistribution::from_draws(
                vec!["peril".into(), "class".into()],
                vec![
                    key("wind", 1),
                    key("flood", 1),
                    key("quake", 1),
                    key("wind", 2),
                ],
                row.to_vec(),
                Provenance::new("test"),
            )
            .unwrap()
        };
        let by_number: [(&str, &[f64]); 2] = [("1", &FAST), ("2", &SLOW)];
        let run = |row: [f64; 4]| {
            PatternDraws::from_classes(&pd(row), "class", &by_number, &[3.0, 1.0])
                .map(|draws| draws.pattern(0).to_vec())
        };
        let added = |columns: [f64; 3]| columns.iter().sum::<f64>();
        assert!(added([0.3, -0.1, -0.2]) < 0.0 && added([0.1, 0.2, -0.3]) > 0.0);
        assert_eq!(run([0.3, -0.1, -0.2, 10.0]).unwrap(), SLOW);
        assert_eq!(run([0.1, 0.2, -0.3, 10.0]).unwrap(), SLOW);
        let fallback = run([0.0, 0.0, 0.0, 0.0]).unwrap();
        assert!((fallback[0] - 0.425).abs() < 1e-15);
        assert_eq!(run([0.3, -0.1, -0.2, 0.0]).unwrap(), fallback);
        assert_eq!(run([0.1, 0.2, -0.3, 0.0]).unwrap(), fallback);
        // A total below zero by more than rounding is still refused.
        let err = run([0.3, -0.1, -0.2000001, 10.0]).unwrap_err();
        assert!(
            err.to_string().contains("class \"1\" has a loss of -"),
            "{err}"
        );
        // Columns too large to add are refused by class and simulation,
        // and so are columns whose sizes are (1.5e308 and -1e308 add to
        // 5e307, but the bound on their rounding is past the largest
        // number): the message says which.
        for row in [[1e308, 1e308, 0.0, 10.0], [1.5e308, -1e308, 0.0, 10.0]] {
            let err = run(row).unwrap_err();
            assert!(
                err.to_string().contains(
                    "class \"1\" in simulation 0 are too large to add: their sizes add to more \
                     than the largest number"
                ),
                "{err}"
            );
        }
    }

    #[test]
    fn the_bound_on_cancelling_columns_is_n_epsilon_of_their_sizes() {
        // Class 1 has two columns near 1e9, where a unit in the last place
        // is 2^-23 and the difference of the two is exact. The bound is
        // 2 ε times the sizes' sum of 2e9, which is 8.9e-7 or 7.45 units:
        // a net of 7 units is no loss on either side, and a net of 8 units
        // is a loss, refused when it is negative.
        let pd = |row: [f64; 3]| {
            let key = |peril: &str, class: i64| vec![peril.into(), KeyValue::from(class)];
            PredictiveDistribution::from_draws(
                vec!["peril".into(), "class".into()],
                vec![key("wind", 1), key("flood", 1), key("wind", 2)],
                row.to_vec(),
                Provenance::new("test"),
            )
            .unwrap()
        };
        let by_number: [(&str, &[f64]); 2] = [("1", &FAST), ("2", &SLOW)];
        let run = |row: [f64; 3]| {
            PatternDraws::from_classes(&pd(row), "class", &by_number, &[3.0, 1.0])
                .map(|draws| draws.pattern(0).to_vec())
        };
        let gross = 1e9_f64;
        let less = |units: u64| f64::from_bits(gross.to_bits() - units);
        let unit = gross - less(1);
        assert_eq!(unit, 2.0_f64.powi(-23));
        assert_eq!(gross - less(7), 7.0 * unit);
        assert_eq!(gross - less(8), 8.0 * unit);
        let bound = 2.0 * f64::EPSILON * 2e9 / unit;
        assert!(7.0 < bound && bound < 8.0);
        // Seven units, with class 2 at the same loss: class 1 has none, so
        // the simulation pays by class 2's pattern, and by the fallback
        // (3 × 0.5 + 1 × 0.2) / 4 when class 2 has no loss either. The
        // mirror, seven units below zero, is not refused.
        assert_eq!(run([gross, -less(7), 7.0 * unit]).unwrap(), SLOW);
        assert_eq!(run([less(7), -gross, 7.0 * unit]).unwrap(), SLOW);
        let fallback = run([gross, -less(7), 0.0]).unwrap();
        assert!((fallback[0] - 0.425).abs() < 1e-15);
        // Eight units are a loss: equal to class 2's, (0.5 + 0.2) / 2,
        // and class 1's pattern when it is the only one.
        assert_eq!(run([gross, -less(8), 8.0 * unit]).unwrap(), [0.35, 1.0]);
        assert_eq!(run([gross, -less(8), 0.0]).unwrap(), FAST);
        let err = run([less(8), -gross, 10.0]).unwrap_err();
        assert!(
            err.to_string().contains("class \"1\" has a loss of -"),
            "{err}"
        );
        // A class with one column is never changed: the smallest loss
        // there is pays by its class's pattern.
        assert_eq!(run([0.0, 0.0, 5e-324]).unwrap(), SLOW);
    }

    #[test]
    fn class_patterns_too_large_to_average_are_refused() {
        // Nothing bounds a class pattern but being finite. With shares
        // near the largest number the sum of the weighted patterns is
        // infinite (1e308 + 1.7e308), and holding it between the class
        // patterns would give 1.7e308 for an average of 1.35e308: refused
        // by simulation, as is a sum that is not a number (shares of
        // -1.7e308 and 1.7e308 with weights of 1.5 each).
        let pd = losses(&[[1.0, 0.0], [1.0, 1.0]]);
        let fails = |motor: [f64; 2], pd: &PredictiveDistribution, j: usize| {
            let liability = [1.7e308, 1.7e308];
            let classes: [(&str, &[f64]); 2] = [("motor", &motor), ("liability", &liability)];
            let err = PatternDraws::from_classes(pd, "class", &classes, &[1.0, 1.0]).unwrap_err();
            let want = format!(
                "the paid pattern of simulation {j} is not finite: the class patterns are too \
                 large to average"
            );
            assert!(err.to_string().contains(&want), "{err}");
        };
        fails([1e308, 1.7e308], &pd, 1);
        fails([-1.7e308, 1.7e308], &losses(&[[1.5, 1.5]]), 0);
        // The fallback blend is refused where a simulation needs it, and
        // only there: (1e308 + 1.7e308) / 2 with the weights 1 and 1.
        fails([1e308, 1.7e308], &losses(&[[1.0, 0.0], [0.0, 0.0]]), 1);
        let (motor, liability) = ([1e308, 1.7e308], [1.7e308, 1.7e308]);
        let classes: [(&str, &[f64]); 2] = [("motor", &motor), ("liability", &liability)];
        let draws =
            PatternDraws::from_classes(&losses(&[[1.0, 0.0]]), "class", &classes, &[1.0; 2]);
        assert_eq!(draws.unwrap().pattern(0), motor);
    }

    #[test]
    fn a_blend_stays_between_the_patterns_it_averages() {
        // Two class ends as far apart as the check allows, and a simulation
        // paid by one class alone: the formula `w × p / w` rounds to one
        // unit in the last place above that class's end, which
        // `PatternDraws::new` would refuse against the other class's end.
        // The blend is held between the patterns it averages, so each of
        // these simulations has its class's pattern to the bit.
        let (low, high) = (0.877_310_436_210_355_4_f64, 0.877_310_437_210_355_4_f64);
        assert!(high - low <= 1e-9 && f64::from_bits(high.to_bits() + 1) - low > 1e-9);
        let (motor, liability) = ([0.25, high], [0.25, low]);
        let classes: [(&str, &[f64]); 2] = [("motor", &motor), ("liability", &liability)];
        let loss = 911.421_476_104_507_5;
        let share = loss / 512.0;
        assert!(share * high / share > high);
        let pd = losses(&[[loss, 0.0], [0.0, 457.199_958_410_944_4]]);
        let draws = PatternDraws::from_classes(&pd, "class", &classes, &[1.0, 1.0]).unwrap();
        assert_eq!(draws.pattern(0), motor);
        assert_eq!(draws.pattern(1), liability);
        // Random ends at the tolerance and random losses: every blend is
        // taken, non-decreasing and between its classes' ends.
        let mut state = 1344_u64;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for _ in 0..2_000 {
            let low = 0.5 + uniform();
            let mut high = low + 1e-9;
            while high - low > 1e-9 {
                high = f64::from_bits(high.to_bits() - 1);
            }
            let (motor, liability) = ([0.25, high], [0.25, low]);
            let classes: [(&str, &[f64]); 2] = [("motor", &motor), ("liability", &liability)];
            let (v, w, x) = (
                1.0 + 1000.0 * uniform(),
                1.0 + 1000.0 * uniform(),
                1e-3 * uniform(),
            );
            let pd = losses(&[[v, 0.0], [0.0, w], [x, w], [v, x * 1e-12]]);
            let draws = PatternDraws::from_classes(&pd, "class", &classes, &[1.0, 1.0]).unwrap();
            assert_eq!(draws.pattern(0), motor);
            assert_eq!(draws.pattern(1), liability);
            for j in 2..4 {
                let p = draws.pattern(j);
                assert!(p[0] == 0.25 && low <= p[1] && p[1] <= high, "{p:?}");
            }
        }
    }

    #[test]
    fn columns_of_one_class_are_added_and_other_labels_match_by_text() {
        // Two perils of class 1 and one of class 2, the classes numbered.
        let pd = PredictiveDistribution::from_draws(
            vec!["peril".into(), "class".into()],
            vec![
                vec!["wind".into(), KeyValue::from(1)],
                vec!["flood".into(), KeyValue::from(1)],
                vec!["wind".into(), KeyValue::from(2)],
            ],
            vec![60.0, 40.0, 100.0],
            Provenance::new("test"),
        )
        .unwrap();
        let by_number: [(&str, &[f64]); 2] = [("1", &FAST), ("2", &SLOW)];
        let draws = PatternDraws::from_classes(&pd, "class", &by_number, &[1.0, 1.0]).unwrap();
        assert_eq!(draws.pattern(0), [0.35, 1.0]);
        // A negative column is allowed while its class's loss is not.
        let offset = PredictiveDistribution::from_draws(
            pd.dims().to_vec(),
            pd.components().to_vec(),
            vec![120.0, -20.0, 100.0],
            Provenance::new("test"),
        )
        .unwrap();
        let draws = PatternDraws::from_classes(&offset, "class", &by_number, &[1.0, 1.0]).unwrap();
        assert_eq!(draws.pattern(0), [0.35, 1.0]);
    }

    #[test]
    fn a_blend_is_non_decreasing_and_ends_at_the_classes_share() {
        // Patterns ending at 1 blend to one ending at exactly 1, whatever
        // the losses; patterns ending at 0.9 to one within the tolerance
        // of the engine's check.
        let ramp = |m: f64| -> Vec<f64> { (1..=24).map(|t| (f64::from(t) / m).min(1.0)).collect() };
        let (fast, slow) = (ramp(7.0), ramp(24.0));
        let rows: Vec<[f64; 2]> = (0..200)
            .map(|i| [0.1 + f64::from(i) * 1.37, 3.3 + f64::from(i % 17) * 0.71])
            .collect();
        let pd = losses(&rows);
        let classes: [(&str, &[f64]); 2] = [("motor", &fast), ("liability", &slow)];
        let draws = PatternDraws::from_classes(&pd, "class", &classes, &[1.0, 2.0]).unwrap();
        for j in 0..rows.len() {
            let p = draws.pattern(j);
            assert!(p.windows(2).all(|w| w[1] >= w[0]));
            assert_eq!(p[23], 1.0);
        }
        let short = |p: &[f64]| -> Vec<f64> { p.iter().map(|x| 0.9 * x).collect() };
        let (fast, slow) = (short(&fast), short(&slow));
        let classes: [(&str, &[f64]); 2] = [("motor", &fast), ("liability", &slow)];
        let draws = PatternDraws::from_classes(&pd, "class", &classes, &[1.0, 2.0]).unwrap();
        assert!((0..rows.len()).all(|j| (draws.pattern(j)[23] - 0.9).abs() < 1e-12));
    }

    #[test]
    fn a_simulation_pays_what_its_classes_pay() {
        // Two classes with premiums 60 and 40 and one deal with their
        // total: under the blended pattern the deal's claims paid each
        // month are the two classes' added.
        let ramp = |m: f64| -> Vec<f64> { (1..=12).map(|t| (f64::from(t) / m).min(1.0)).collect() };
        let (fast, slow) = (ramp(4.0), ramp(12.0));
        let terms = |premium: f64, paid: &[f64]| {
            let patterns = MonthlyPatterns::new(vec![1.0; 12], ramp(6.0), paid.to_vec()).unwrap();
            let requirement = Requirement::new(vec![Term::new(Base::Outstanding, 1.0)]);
            CashflowTerms::new(premium, 12, patterns, requirement).unwrap()
        };
        let rows = [[45.0, 10.0], [0.0, 70.0], [30.0, 30.0], [0.0, 0.0]];
        let pd = losses(&rows);
        let classes: [(&str, &[f64]); 2] = [("motor", &fast), ("liability", &slow)];
        let draws = PatternDraws::from_classes(&pd, "class", &classes, &[60.0, 40.0]).unwrap();
        // The deal's own paid pattern is any of the right length and end.
        let deal = terms(100.0, &fast);
        let u: Vec<f64> = rows.iter().map(|r| (r[0] + r[1]) / 100.0).collect();
        assert!(deal.run_with_patterns(&u, &[0.0; 4], &draws).is_ok());
        for (j, row) in rows.iter().enumerate() {
            let whole = deal
                .trace_with_pattern(u[j], 0.0, draws.pattern(j))
                .unwrap();
            let motor = terms(60.0, &fast).trace(row[0] / 60.0, 0.0).unwrap();
            let liability = terms(40.0, &slow).trace(row[1] / 40.0, 0.0).unwrap();
            for t in 0..12 {
                let sum = motor.paid[t] + liability.paid[t];
                assert!((whole.paid[t] - sum).abs() < 1e-12, "{j} {t}");
            }
        }
    }

    #[test]
    fn bad_inputs_are_refused() {
        let pd = losses(&[[100.0, 50.0]]);
        let fails = |patterns: &[(&str, &[f64])], weights: &[f64], what: &str| {
            let err = PatternDraws::from_classes(&pd, "class", patterns, weights).unwrap_err();
            assert!(err.to_string().contains(what), "{err}");
        };
        // A class without a pattern, and a pattern without a class.
        fails(
            &[("motor", &FAST)],
            &[1.0],
            "\"liability\" of the losses has no pattern",
        );
        let extra: [(&str, &[f64]); 3] =
            [("motor", &FAST), ("liability", &SLOW), ("marine", &SLOW)];
        fails(&extra, &[1.0; 3], "\"marine\", which is no class");
        let twice: [(&str, &[f64]); 3] = [("motor", &FAST), ("liability", &SLOW), ("motor", &SLOW)];
        fails(
            &twice,
            &[1.0; 3],
            "two patterns are given for class \"motor\"",
        );
        // Patterns of unequal length, falling, or ending at different shares.
        let long: [(&str, &[f64]); 2] = [("motor", &FAST), ("liability", &[0.2, 0.6, 1.0])];
        fails(&long, &[1.0; 2], "one positive length");
        let falls: [(&str, &[f64]); 2] = [("motor", &FAST), ("liability", &[1.0, 0.9])];
        fails(&falls, &[1.0; 2], "falls in month 1");
        let ends: [(&str, &[f64]); 2] = [("motor", &FAST), ("liability", &[0.2, 0.9])];
        fails(&ends, &[1.0; 2], "one ultimate share");
        fails(&[], &[], "at least one paid pattern");
        // The fallback weights.
        fails(&two(), &[0.0, 0.0], "all zero");
        fails(&two(), &[1.0], "1 fallback weights for 2 class patterns");
        fails(&two(), &[1.0, -1.0], "fallback_weights");
        fails(&two(), &[1.0, f64::NAN], "fallback_weights");
        // The dimension, and a negative class loss.
        let err = PatternDraws::from_classes(&pd, "lob", &two(), &[1.0, 1.0]).unwrap_err();
        assert!(err.to_string().contains("no dimension \"lob\""), "{err}");
        let negative = losses(&[[100.0, 50.0], [100.0, -1.0]]);
        let err = PatternDraws::from_classes(&negative, "class", &two(), &[1.0, 1.0]).unwrap_err();
        assert!(
            err.to_string()
                .contains("class \"liability\" has a loss of -1 in simulation 1"),
            "{err}"
        );
    }
}
