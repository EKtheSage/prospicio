//! The paid pattern of each simulation when each class of business pays
//! its losses by its own pattern (#1344): [`PatternDraws::from_classes`].
//! See `docs/design/time-value.md`, decision 39.

use prospicio_core::{Error, Result};
use prospicio_prob::PredictiveDistribution;

use super::PatternDraws;

impl PatternDraws {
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
    /// formula: the premiums, say.
    ///
    /// The result has one pattern a simulation, in the simulations' order,
    /// for [`CashflowTerms::run_with_patterns`](super::CashflowTerms::run_with_patterns),
    /// whose `u[j]` must then be simulation `j`'s total loss over the
    /// classes divided by the terms' premium.
    ///
    /// Fails if `losses` has no dimension `dim`, a class of the losses has
    /// no pattern, a pattern names no class of the losses or names one
    /// twice, a class's loss is negative in a simulation, the weights are
    /// not one per pattern, finite, non-negative and not all zero, or the
    /// class patterns are not what [`PatternDraws::new`] takes: finite,
    /// non-decreasing, of one length and ending at one share.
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

        let months = class_patterns[0].len();
        // The average of the class patterns weighted by `weights`, the
        // total taken in the order of the sum above it, so that patterns
        // ending at 1 give one ending at exactly 1.
        let blend = |weights: &[f64]| -> Vec<f64> {
            let total: f64 = weights.iter().sum();
            (0..months)
                .map(|t| {
                    weights
                        .iter()
                        .zip(class_patterns)
                        .map(|(w, p)| w * p[t])
                        .sum::<f64>()
                        / total
                })
                .collect()
        };
        let fallback = blend(fallback_weights);
        let mut by_class = vec![0.0; n_classes];
        let mut rows = Vec::with_capacity(losses.n_sims());
        for (j, row) in losses
            .draw_matrix()
            .chunks_exact(losses.n_components())
            .enumerate()
        {
            by_class.fill(0.0);
            for (x, &c) in row.iter().zip(&class_of) {
                by_class[c] += x;
            }
            if let Some(c) = by_class.iter().position(|&l| l < 0.0) {
                return Err(Error::Data(format!(
                    "class {:?} has a loss of {} in simulation {j}; a paid pattern needs losses \
                     that are not negative",
                    patterns[c].0, by_class[c]
                )));
            }
            rows.push(if by_class.iter().sum::<f64>() > 0.0 {
                blend(&by_class)
            } else {
                fallback.clone()
            });
        }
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
        let pd = losses(&[[100.0, 300.0]]);
        let a = PatternDraws::from_classes(&pd, "class", &two(), &[1.0, 1.0]).unwrap();
        let swapped: [(&str, &[f64]); 2] = [("liability", &SLOW), ("motor", &FAST)];
        let b = PatternDraws::from_classes(&pd, "class", &swapped, &[1.0, 1.0]).unwrap();
        // (100 × 0.5 + 300 × 0.2) / 400 = 0.275.
        assert!((a.pattern(0)[0] - 0.275).abs() < 1e-15);
        assert!((b.pattern(0)[0] - 0.275).abs() < 1e-15);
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
