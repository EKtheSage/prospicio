//! Saving and loading distributions: [`Dist::to_json`] and
//! [`Dist::from_json`], a versioned JSON document per distribution.
//!
//! The document holds the family and the parameters the family's
//! constructor takes, so a loaded distribution is rebuilt by the same
//! validated constructor and equals the saved one. Numbers round-trip bit
//! for bit; a non-finite value is written as `"NaN"`, `"inf"` or `"-inf"`.
//! A mixture is saved with its components, so it must have been built from
//! native severities ([`Mixture::from_dists`], which the bindings use). A
//! [`Custom`](crate::Custom) cannot be saved: it is a function in the
//! caller's language.
//!
//! ```json
//! {"format": "risk_rs.distribution", "format_version": 1,
//!  "family": "lognormal", "meanlog": 7.0, "sdlog": 0.5}
//! ```

use std::sync::Arc;

use prospicio_core::{Error, Result};
use serde_json::{Map, Value, json};

use crate::dist::{Dist, SeverityDist};
use crate::evt::Gpd;
use crate::sampled::Empirical;
use crate::{
    Affine, Beta, Burr, Exponential, Gamma, Grid, InverseGamma, InverseGaussian, Kappa,
    Kumaraswamy, LogAffinePareto, Loglogistic, Lognormal, Mixture, Pareto, PiecewisePareto,
    PolicyLimits, Sampled, SizeOfLoss, Truncated, Truncation, Tweedie, Weibull,
};

/// Value of the `format` field.
const FORMAT: &str = "risk_rs.distribution";
/// The format version this build writes and the newest it reads.
const FORMAT_VERSION: u64 = 1;

impl Dist {
    /// The distribution as a JSON document; [`from_json`](Self::from_json)
    /// reads it back to an equal distribution.
    ///
    /// Fails for a [`Custom`](crate::Custom) (a function in the caller's
    /// language) and for a mixture built from trait objects rather than
    /// with [`Mixture::from_dists`].
    ///
    /// ```
    /// use prospicio_prob::{Dist, Distribution, Lognormal};
    ///
    /// let d = Dist::from(Lognormal::new(7.0, 0.5).unwrap());
    /// let back = Dist::from_json(&d.to_json().unwrap()).unwrap();
    /// assert_eq!(back.family(), "lognormal");
    /// assert_eq!(back.mean(), d.mean());
    /// ```
    pub fn to_json(&self) -> Result<String> {
        let mut doc = Map::new();
        doc.insert("format".into(), json!(FORMAT));
        doc.insert("format_version".into(), json!(FORMAT_VERSION));
        for (k, v) in body(self)? {
            doc.insert(k, v);
        }
        Ok(serde_json::to_string(&Value::Object(doc)).expect("a JSON value serializes"))
    }

    /// Reads a document written by [`to_json`](Self::to_json). Fails on
    /// malformed JSON, another format, a newer format version, an unknown
    /// family, or parameters the family's constructor refuses.
    pub fn from_json(text: &str) -> Result<Self> {
        let doc: Value = serde_json::from_str(text)
            .map_err(|e| Error::Data(format!("not a JSON document: {e}")))?;
        let top = object(&doc, "document")?;
        match top.get("format").and_then(Value::as_str) {
            Some(FORMAT) => {}
            other => {
                return Err(Error::Data(format!(
                    "not a distribution document: format {other:?}, expected {FORMAT:?}"
                )));
            }
        }
        json::format_version(top, FORMAT_VERSION)?;
        from_body(top)
    }
}

/// The family and parameters, without the format fields.
fn body(d: &Dist) -> Result<Map<String, Value>> {
    let mut m = Map::new();
    m.insert("family".into(), json!(d.family()));
    let mut put = |k: &str, v: Value| {
        m.insert(k.into(), v);
    };
    match d {
        Dist::Lognormal(x) => {
            put("meanlog", num(x.meanlog()));
            put("sdlog", num(x.sdlog()));
        }
        Dist::Pareto(x) => {
            put("t", num(x.t()));
            put("alpha", num(x.alpha()));
            put("truncation", x.truncation().map_or(Value::Null, num));
        }
        Dist::PiecewisePareto(x) => {
            put("t", nums(x.thresholds()));
            put("alpha", nums(x.alphas()));
            match x.truncation() {
                Some((t, kind)) => {
                    put("truncation", num(t));
                    put("truncation_type", json!(truncation_name(kind)));
                }
                None => put("truncation", Value::Null),
            }
        }
        Dist::LogAffinePareto(x) => {
            put("t", num(x.t()));
            put("alpha0", num(x.alpha0()));
            put("gamma", num(x.gamma()));
        }
        Dist::GeneralizedPareto(x) => {
            put("xi", num(x.xi()));
            put("beta", num(x.beta()));
            put("location", num(x.location()));
        }
        Dist::Exponential(x) => put("mean", num(x.mean_param())),
        Dist::Gamma(x) => {
            put("shape", num(x.shape()));
            put("scale", num(x.scale()));
        }
        Dist::Tweedie(x) => {
            put("mean", num(x.mean_param()));
            put("dispersion", num(x.dispersion()));
            put("power", num(x.power()));
        }
        Dist::Weibull(x) => {
            put("shape", num(x.shape()));
            put("scale", num(x.scale()));
        }
        Dist::Loglogistic(x) => {
            put("shape", num(x.shape()));
            put("scale", num(x.scale()));
        }
        Dist::InverseGamma(x) => {
            put("shape", num(x.shape()));
            put("scale", num(x.scale()));
        }
        Dist::InverseGaussian(x) => {
            put("mean", num(x.mean_param()));
            put("shape", num(x.shape()));
        }
        Dist::Burr(x) => {
            put("alpha", num(x.alpha()));
            put("gamma", num(x.gamma()));
            put("scale", num(x.scale()));
        }
        Dist::Beta(x) => {
            put("a", num(x.a()));
            put("b", num(x.b()));
            put("scale", num(x.scale()));
        }
        Dist::Kumaraswamy(x) => {
            put("a", num(x.a()));
            put("b", num(x.b()));
            put("scale", num(x.scale()));
        }
        Dist::Kappa(x) => {
            put("xi", num(x.xi()));
            put("alpha", num(x.alpha()));
            put("k", num(x.k()));
            put("h", num(x.h()));
        }
        Dist::Truncated(x) => {
            put("lower", num(x.lower()));
            put("upper", num(x.upper()));
            put("inner", Value::Object(body(x.inner().dist())?));
        }
        Dist::Affine(x) => {
            put("scale", num(x.scale()));
            put("shift", num(x.shift()));
            put("inner", Value::Object(body(x.inner().dist())?));
        }
        Dist::PolicyLimits(x) => {
            put("limits", nums(x.limits()));
            put("weights", nums(x.weights()));
            put("base", Value::Object(body(x.base().dist())?));
        }
        Dist::Mixture(x) => {
            let dists = x.dists().ok_or_else(|| {
                Error::Data(
                    "this mixture was built from trait objects; build it with \
                     Mixture::from_dists to save it"
                        .into(),
                )
            })?;
            put("weights", nums(x.weights()));
            let parts = dists
                .iter()
                .map(|c| body(c.dist()).map(Value::Object))
                .collect::<Result<Vec<_>>>()?;
            put("components", Value::Array(parts));
        }
        Dist::Grid(x) => {
            // Old readers must reject an unfamiliar family instead of
            // silently shifting a signed lattice to the right.
            if x.zero_index() != 0 {
                put("family", json!("signed_grid"));
                put("zero_index", json!(x.zero_index()));
            }
            put("step", num(x.step()));
            put("probs", nums(x.probs()));
        }
        Dist::SizeOfLoss(x) => {
            put("bounds", nums(x.bounds()));
            put("counts", nums(x.counts()));
            put("losses", nums(x.losses()));
        }
        Dist::Sampled(x) => {
            put("draws", nums(x.draws()));
        }
        Dist::Custom(x) => {
            return Err(Error::Data(format!(
                "custom distribution {:?} is a function in the caller's language and \
                 cannot be saved",
                x.name()
            )));
        }
    }
    Ok(m)
}

/// `d` as the severity that `role` names (a mixture component, the inner
/// distribution of a wrapper), or the reason it is not one: sampled draws,
/// or a kappa distribution that is not a severity
/// ([`Kappa::is_severity`]).
fn severity(d: Dist, role: &str) -> Result<SeverityDist> {
    SeverityDist::try_from(d).map_err(|d| {
        Error::Data(match d {
            Dist::Kappa(_) => format!(
                "{role} cannot be a kappa distribution that is not a severity: one is a \
                 severity only with a finite lower end (h > 0, or k < 0), no shape above 1 \
                 and parameters in the range its tests cover"
            ),
            _ => format!("{role} cannot be sampled draws"),
        })
    })
}

fn from_body(m: &Map<String, Value>) -> Result<Dist> {
    let family = m
        .get("family")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Data("family is missing".into()))?;
    let f = |k: &str| float(m, k);
    Ok(match family {
        "lognormal" => Lognormal::new(f("meanlog")?, f("sdlog")?)?.into(),
        "pareto" => {
            let p = Pareto::new(f("t")?, f("alpha")?)?;
            match optional(m, "truncation")? {
                Some(t) => p.truncated(t)?,
                None => p,
            }
            .into()
        }
        "piecewise_pareto" => {
            let p = PiecewisePareto::new(floats(m, "t")?, floats(m, "alpha")?)?;
            match optional(m, "truncation")? {
                Some(t) => {
                    let kind = match m.get("truncation_type").and_then(Value::as_str) {
                        Some("lp") => Truncation::LastPiece,
                        Some("wd") => Truncation::WholeDistribution,
                        other => {
                            return Err(Error::Data(format!(
                                "truncation_type must be \"lp\" or \"wd\", got {other:?}"
                            )));
                        }
                    };
                    p.truncated(t, kind)?
                }
                None => p,
            }
            .into()
        }
        "log_affine_pareto" => LogAffinePareto::new(f("t")?, f("alpha0")?, f("gamma")?)?.into(),
        "generalized_pareto" => Gpd::new(f("xi")?, f("beta")?)?
            .shifted(f("location")?)?
            .into(),
        "exponential" => Exponential::new(f("mean")?)?.into(),
        "gamma" => Gamma::new(f("shape")?, f("scale")?)?.into(),
        "tweedie" => Tweedie::new(f("mean")?, f("dispersion")?, f("power")?)?.into(),
        "weibull" => Weibull::new(f("shape")?, f("scale")?)?.into(),
        "loglogistic" => Loglogistic::new(f("shape")?, f("scale")?)?.into(),
        "inverse_gamma" => InverseGamma::new(f("shape")?, f("scale")?)?.into(),
        "inverse_gaussian" => InverseGaussian::new(f("mean")?, f("shape")?)?.into(),
        "burr" => Burr::new(f("alpha")?, f("gamma")?, f("scale")?)?.into(),
        "beta" => Beta::new(f("a")?, f("b")?, f("scale")?)?.into(),
        "kumaraswamy" => Kumaraswamy::new(f("a")?, f("b")?, f("scale")?)?.into(),
        "kappa" => Kappa::new(f("xi")?, f("alpha")?, f("k")?, f("h")?)?.into(),
        "truncated" => {
            let inner = m
                .get("inner")
                .ok_or_else(|| Error::Data("inner is missing".into()))?;
            let d = from_body(object(inner, "inner distribution")?)?;
            let s = severity(d, "a truncated severity")?;
            Truncated::new(s, f("lower")?, f("upper")?)?.into()
        }
        "affine" => {
            let inner = m
                .get("inner")
                .ok_or_else(|| Error::Data("inner is missing".into()))?;
            let d = from_body(object(inner, "inner distribution")?)?;
            let s = severity(d, "an affine severity")?;
            Affine::new(s, f("scale")?, f("shift")?)?.into()
        }
        "policy_limits" => {
            let base = m
                .get("base")
                .ok_or_else(|| Error::Data("base is missing".into()))?;
            let d = from_body(object(base, "base distribution")?)?;
            let s = severity(d, "a severity under policy limits")?;
            PolicyLimits::from_saved(s, floats(m, "limits")?, floats(m, "weights")?)?.into()
        }
        "mixture" => {
            let weights = floats(m, "weights")?;
            let comps = m
                .get("components")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Data("components is missing".into()))?;
            if comps.len() != weights.len() {
                return Err(Error::Data("one weight per mixture component".into()));
            }
            let parts = weights
                .into_iter()
                .zip(comps)
                .map(|(w, c)| {
                    let d = from_body(object(c, "component")?)?;
                    let s = severity(d, "a mixture component")?;
                    Ok((w, s))
                })
                .collect::<Result<Vec<_>>>()?;
            Dist::Mixture(Arc::new(Mixture::from_dists(parts)?))
        }
        "grid" => Grid::new(f("step")?, floats(m, "probs")?)?.into(),
        "signed_grid" => {
            let zero = m
                .get("zero_index")
                .and_then(Value::as_u64)
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&i| i > 0)
                .ok_or_else(|| {
                    Error::Data("signed_grid needs a positive integer zero_index".into())
                })?;
            Grid::new(f("step")?, floats(m, "probs")?)?
                .with_zero_index(zero)?
                .into()
        }
        "size_of_loss" => SizeOfLoss::new(
            &floats(m, "bounds")?,
            &floats(m, "counts")?,
            &floats(m, "losses")?,
        )?
        .into(),
        "sampled" => Sampled::new(floats(m, "draws")?)?.into(),
        other => {
            return Err(Error::Data(format!("unknown family {other:?}")));
        }
    })
}

fn truncation_name(kind: Truncation) -> &'static str {
    match kind {
        Truncation::LastPiece => "lp",
        Truncation::WholeDistribution => "wd",
    }
}

fn nums(xs: &[f64]) -> Value {
    Value::Array(xs.iter().map(|&x| num(x)).collect())
}

fn optional(m: &Map<String, Value>, name: &str) -> Result<Option<f64>> {
    match m.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => to_f64(v, name).map(Some),
    }
}

fn floats(m: &Map<String, Value>, name: &str) -> Result<Vec<f64>> {
    m.get(name)
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Data(format!("{name} must be a list of numbers")))?
        .iter()
        .map(|v| to_f64(v, name))
        .collect()
}

/// Helpers shared by the JSON document formats of this crate,
/// `prospicio-aggregate` and `prospicio-reserving` (`risk_rs.distribution`,
/// `risk_rs.tower`, the event set, triangle and reserving fit documents):
/// numbers with non-finite values as the strings `"NaN"`, `"inf"` and
/// `"-inf"`, and the envelope's version check (#840), one rule for every
/// reader. Internal: public only for those crates.
#[doc(hidden)]
pub mod json {
    use prospicio_core::{Error, Result};
    use serde_json::{Map, Number, Value, json};

    /// `x` as a JSON number, or `"NaN"`, `"inf"` or `"-inf"`.
    pub fn num(x: f64) -> Value {
        match Number::from_f64(x) {
            Some(n) => Value::Number(n),
            None if x.is_nan() => json!("NaN"),
            None if x > 0.0 => json!("inf"),
            None => json!("-inf"),
        }
    }

    /// A number written by [`num`]; `name` names it in the error.
    pub fn to_f64(v: &Value, name: &str) -> Result<f64> {
        match v {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => match s.as_str() {
                "NaN" => Some(f64::NAN),
                "inf" => Some(f64::INFINITY),
                "-inf" => Some(f64::NEG_INFINITY),
                _ => None,
            },
            _ => None,
        }
        .ok_or_else(|| Error::Data(format!("{name} must be a number")))
    }

    /// The number under `name`, which must be present.
    pub fn float(m: &Map<String, Value>, name: &str) -> Result<f64> {
        to_f64(
            m.get(name)
                .ok_or_else(|| Error::Data(format!("{name} is missing")))?,
            name,
        )
    }

    /// `v` as an object; `what` names it in the error.
    pub fn object<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>> {
        v.as_object()
            .ok_or_else(|| Error::Data(format!("the {what} must be a JSON object")))
    }

    /// The envelope's `format_version`, from 1 to `newest`: missing, 0 and
    /// newer versions are errors, as in `prospicio_models::artifact`.
    pub fn format_version(top: &Map<String, Value>, newest: u64) -> Result<u64> {
        let version = top
            .get("format_version")
            .and_then(Value::as_u64)
            .ok_or_else(|| Error::Data("format_version is missing".into()))?;
        if version == 0 || version > newest {
            return Err(Error::Data(format!(
                "format_version {version}; this build reads 1 to {newest}"
            )));
        }
        Ok(version)
    }
}

use json::{float, num, object, to_f64};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Distribution, Severity};

    fn every() -> Vec<Dist> {
        let ln = Lognormal::new(7.0, 0.5).unwrap();
        vec![
            ln.into(),
            Pareto::new(1e5, 1.5).unwrap().into(),
            Pareto::new(1e5, 1.5)
                .unwrap()
                .truncated(1e7)
                .unwrap()
                .into(),
            PiecewisePareto::new(vec![1.0, 10.0, 100.0], vec![1.2, 1.8, 2.5])
                .unwrap()
                .into(),
            PiecewisePareto::new(vec![1.0, 10.0], vec![1.2, 1.8])
                .unwrap()
                .truncated(1000.0, Truncation::WholeDistribution)
                .unwrap()
                .into(),
            LogAffinePareto::new(100.0, 1.5, 0.3).unwrap().into(),
            Gpd::new(0.25, 3.0).unwrap().shifted(10.0).unwrap().into(),
            Exponential::new(750.0).unwrap().into(),
            Gamma::new(2.0, 500.0).unwrap().into(),
            Tweedie::new(1000.0, 2.0, 1.5).unwrap().into(),
            Weibull::new(1.5, 1000.0).unwrap().into(),
            Loglogistic::new(4.0, 900.0).unwrap().into(),
            InverseGamma::new(3.5, 2500.0).unwrap().into(),
            InverseGaussian::new(1000.0, 2000.0).unwrap().into(),
            Burr::new(2.0, 1.5, 900.0).unwrap().into(),
            Beta::new(2.0, 3.0, 5000.0).unwrap().into(),
            Kumaraswamy::new(0.1 + 0.2, 3.5, 5000.0).unwrap().into(),
            Kappa::new(1000.0, 0.1 + 0.2, -0.1, 0.5).unwrap().into(),
            Kappa::new(-2.5, 1.5, 0.3, 0.0).unwrap().into(),
            Truncated::new(
                SeverityDist::try_from(Dist::from(Gamma::new(2.0, 500.0).unwrap())).unwrap(),
                100.0,
                f64::INFINITY,
            )
            .unwrap()
            .into(),
            Affine::new(
                SeverityDist::try_from(Dist::from(Gamma::new(2.0, 500.0).unwrap())).unwrap(),
                10.0,
                20.0,
            )
            .unwrap()
            .into(),
            // A negative shift, the origin below zero (#1340).
            Affine::new(
                SeverityDist::try_from(Dist::from(Gamma::new(2.0, 500.0).unwrap())).unwrap(),
                1.5,
                -250.0,
            )
            .unwrap()
            .into(),
            SizeOfLoss::new(
                &[0.0, 100.0, 250.0, f64::INFINITY],
                &[3.0, 2.0, 1.0],
                &[120.0, 340.0, 900.0],
            )
            .unwrap()
            .into(),
            PolicyLimits::new(
                SeverityDist::try_from(Dist::from(Gamma::new(2.0, 500.0).unwrap())).unwrap(),
                vec![1000.0, f64::INFINITY],
                vec![0.75, 0.25],
            )
            .unwrap()
            .into(),
            Dist::Mixture(Arc::new(
                Truncated::splice(
                    vec![
                        (0.8, SeverityDist::try_from(Dist::from(ln)).unwrap()),
                        (
                            0.2,
                            SeverityDist::try_from(Dist::from(Pareto::new(3000.0, 2.0).unwrap()))
                                .unwrap(),
                        ),
                    ],
                    &[0.0, 3000.0, f64::INFINITY],
                )
                .unwrap(),
            )),
            Dist::Mixture(Arc::new(
                Mixture::from_dists(vec![
                    (0.7, SeverityDist::try_from(Dist::from(ln)).unwrap()),
                    (
                        0.3,
                        SeverityDist::try_from(Dist::from(Pareto::new(1e5, 2.0).unwrap())).unwrap(),
                    ),
                ])
                .unwrap(),
            )),
            Grid::new(0.5, vec![0.1, 0.4, 0.3, 0.2]).unwrap().into(),
            Sampled::new(vec![3.0, 1.0, 2.0, 0.1 + 0.2]).unwrap().into(),
        ]
    }

    #[test]
    fn every_family_round_trips_exactly() {
        for d in every() {
            let text = d.to_json().unwrap();
            let back = Dist::from_json(&text).unwrap();
            assert_eq!(back.family(), d.family(), "{text}");
            assert_eq!(back.to_json().unwrap(), text, "{text}");
            assert_eq!(back.mean().to_bits(), d.mean().to_bits(), "{text}");
            for p in [0.1, 0.5, 0.9] {
                let (a, b) = (back.quantile(p).unwrap(), d.quantile(p).unwrap());
                assert_eq!(a.to_bits(), b.to_bits(), "{text} at {p}");
            }
            if let (Some(a), Some(b)) = (back.as_severity(), d.as_severity()) {
                assert_eq!(a.lev(1500.0).to_bits(), b.lev(1500.0).to_bits(), "{text}");
            }
        }
    }

    #[test]
    fn policy_limits_reload_with_the_same_weights() {
        // [3, 3, 3, 1] divided by 10 sum to 0.9999999999999999, so a
        // second division by that sum moves the last bit of a weight.
        let base = || SeverityDist::try_from(Dist::from(Gamma::new(2.0, 500.0).unwrap())).unwrap();
        let limits = vec![500.0, 1000.0, 2000.0, f64::INFINITY];
        let d = PolicyLimits::new(base(), limits.clone(), vec![3.0, 3.0, 3.0, 1.0]).unwrap();
        let total: f64 = d.weights().iter().sum();
        assert_ne!(
            total, 1.0,
            "the case needs weights that do not sum to exactly 1"
        );
        let again: Vec<f64> = d.weights().iter().map(|w| w / total).collect();
        assert_ne!(again, d.weights(), "a second division must move a weight");
        let text = Dist::from(d.clone()).to_json().unwrap();
        let Dist::PolicyLimits(back) = Dist::from_json(&text).unwrap() else {
            panic!("not policy limits: {text}");
        };
        let bits = |w: &[f64]| w.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(back.weights()), bits(d.weights()), "{text}");
        assert_eq!(Dist::from(back.as_ref().clone()).to_json().unwrap(), text);
        // Weights written by hand as counts are still normalised.
        let counts = r#"{"format": "risk_rs.distribution", "format_version": 1,
            "family": "policy_limits", "limits": [500, 1000, 2000, "inf"],
            "weights": [3, 3, 3, 1],
            "base": {"family": "gamma", "shape": 2, "scale": 500}}"#;
        let Dist::PolicyLimits(c) = Dist::from_json(counts).unwrap() else {
            panic!("not policy limits");
        };
        assert_eq!(bits(c.weights()), bits(d.weights()));
    }

    #[test]
    fn refuses_what_it_cannot_save_or_read() {
        let custom = crate::Custom::new(
            "c",
            Arc::new(|x: f64| Ok((1.0 - (-x).exp()).max(0.0))),
            None,
            true,
        )
        .unwrap();
        assert!(Dist::from(custom).to_json().is_err());
        let boxed = Mixture::new(vec![(
            1.0,
            Box::new(Gamma::new(2.0, 1.0).unwrap()) as Box<dyn Severity + Send + Sync>,
        )])
        .unwrap();
        assert!(Dist::from(boxed).to_json().is_err());
        assert!(Dist::from_json("not json").is_err());
        assert!(Dist::from_json(r#"{"format": "risk_rs.glm_fit", "format_version": 1}"#).is_err());
        let newer = r#"{"format": "risk_rs.distribution", "format_version": 2, "family": "gamma", "shape": 2, "scale": 1}"#;
        assert!(Dist::from_json(newer).is_err());
        let bad = r#"{"format": "risk_rs.distribution", "format_version": 1, "family": "gamma", "shape": -2, "scale": 1}"#;
        assert!(Dist::from_json(bad).is_err());
        let unknown =
            r#"{"format": "risk_rs.distribution", "format_version": 1, "family": "cauchy"}"#;
        assert!(Dist::from_json(unknown).is_err());
    }

    #[test]
    fn a_kappa_that_is_not_a_severity_is_refused_where_a_severity_is_read() {
        // The Gumbel distribution reads back as a distribution, and is
        // refused by name as a mixture component and under a wrapper.
        let gumbel = r#"{"family": "kappa", "xi": 0, "alpha": 1, "k": 0, "h": 0}"#;
        let alone = format!(
            r#"{{"format": "risk_rs.distribution", "format_version": 1, {}"#,
            &gumbel[1..]
        );
        assert_eq!(Dist::from_json(&alone).unwrap().family(), "kappa");
        let head = r#""format": "risk_rs.distribution", "format_version": 1"#;
        let documents = [
            format!(r#"{{{head}, "family": "mixture", "weights": [1], "components": [{gumbel}]}}"#),
            format!(
                r#"{{{head}, "family": "truncated", "lower": 0, "upper": 1, "inner": {gumbel}}}"#
            ),
            format!(r#"{{{head}, "family": "affine", "scale": 2, "shift": 1, "inner": {gumbel}}}"#),
            format!(
                r#"{{{head}, "family": "policy_limits", "limits": [1], "weights": [1], "base": {gumbel}}}"#
            ),
        ];
        for text in documents {
            let error = Dist::from_json(&text).unwrap_err().to_string();
            assert!(
                error.contains("cannot be a kappa distribution that is not a severity"),
                "{error}"
            );
        }
        // A parameter that is not a number, or a scale of zero, is refused.
        let bad = format!(r#"{{{head}, "family": "kappa", "xi": 0, "alpha": 0, "k": 0, "h": 0}}"#);
        assert!(Dist::from_json(&bad).is_err());
        let missing = format!(r#"{{{head}, "family": "kappa", "xi": 0, "alpha": 1, "k": 0}}"#);
        assert!(Dist::from_json(&missing).is_err());
    }
}
