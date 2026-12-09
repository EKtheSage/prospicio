//! Saving and loading claim counts: [`CountDist::to_json`] and
//! [`CountDist::from_json`], a versioned JSON document per counting
//! distribution (#1316), in the style of the severity document of
//! [`serial`](crate::serial).
//!
//! The document holds the family and the parameters its constructor takes,
//! under the constructor's parameter names, so a loaded count is rebuilt by
//! the same validated constructor and equals the saved one. Numbers
//! round-trip bit for bit; a non-finite value is written as `"NaN"`,
//! `"inf"` or `"-inf"`. A zero-modified count nests its base count's body
//! under `base` and a compound Poisson count its secondary under
//! `secondary`, as a truncated severity nests `inner`.
//!
//! A document nests at most 127 levels of JSON, where the reader stops.
//! Each count on a chain of zero-modified and compound Poisson counts takes
//! one level, the outermost included, and the `mixing` of a mixed Poisson
//! count or the `probs` of an empirical count one more. So a chain of 127
//! counts is saved when the innermost is a Poisson, negative binomial,
//! binomial or logarithmic count, and one of 126 when it is a mixed Poisson
//! or empirical count. [`CountDist::to_json`] refuses a longer chain rather
//! than write a document that [`CountDist::from_json`] cannot read, which
//! is why it returns a `Result`.
//!
//! ```json
//! {"format": "risk_rs.count_distribution", "format_version": 1,
//!  "family": "negative_binomial", "r": 2.0, "beta": 3.0}
//! ```
//!
//! The families are `poisson` (`lambda`), `negative_binomial` (`r`,
//! `beta`), `binomial` (`n`, a JSON integer, and `p`), `logarithmic` (`p`),
//! `zero_modified` (`p0` and `base`), `mixed_poisson` (`lambda`, `shift` and
//! `mixing`, an object with the `family` of the mixing and its own
//! parameters), `compound_poisson` (`lambda` and `secondary`) and
//! `empirical` (`probs`).
//!
//! An empirical count's probabilities are kept as written when their sum
//! is within rounding of 1 (`2 n ε` for `n` of them): the constructor
//! [`EmpiricalCount::new`] divides them by their sum, which for values it
//! normalised itself can move the last bit, so the reader checks them and
//! keeps them (the same problem as #1326 for policy limits). Probabilities
//! whose sum is further from 1, within the constructor's `1e-9`, are
//! rescaled as the constructor rescales them.
//!
//! A key the family does not use is ignored, in the envelope and in a
//! nested body. Reading builds the count, so a document costs what its
//! constructor costs: a compound Poisson count computes its probability
//! table by a recursion whose work grows with the square of its mean, so
//! one with a mean in the millions takes very long to load.

use prospicio_core::{Error, Result};
use serde_json::{Map, Value, json};

use crate::count_families::{
    CompoundPoisson, CountDist, EmpiricalCount, Logarithmic, MixedPoisson, Mixing, MixingFamily,
    ZeroModified,
};
use crate::counting::{Binomial, NegativeBinomial, Poisson};
use crate::serial::json::{self, float, num, object, to_f64};

/// Value of the `format` field.
const FORMAT: &str = "risk_rs.count_distribution";
/// The format version this build writes and the newest it reads.
const FORMAT_VERSION: u64 = 1;
/// The deepest nesting a document holds, in levels of JSON: `serde_json`
/// reads 127. The document is level 1, the body of the count `k` places
/// down a chain of nested counts is level `k`, and a `mixing` object or a
/// `probs` list sits one level below its count.
const MAX_LEVELS: usize = 127;

impl CountDist {
    /// The count as a JSON document; [`from_json`](Self::from_json) reads it
    /// back to an equal count. Fails only for a chain of nested
    /// zero-modified and compound Poisson counts whose document would nest
    /// more than 127 levels of JSON, which `from_json` could not read back:
    /// more than 127 counts, the outermost and the innermost included, or
    /// more than 126 when the innermost is a mixed Poisson or empirical
    /// count.
    ///
    /// ```
    /// use prospicio_prob::{Counting, NegativeBinomial};
    /// use prospicio_prob::count_families::CountDist;
    ///
    /// let n = CountDist::NegativeBinomial(NegativeBinomial::new(2.0, 3.0).unwrap());
    /// let back = CountDist::from_json(&n.to_json().unwrap()).unwrap();
    /// assert_eq!(back, n);
    /// assert_eq!(back.pmf(4).to_bits(), n.pmf(4).to_bits());
    /// ```
    pub fn to_json(&self) -> Result<String> {
        let levels = levels(self);
        if levels > MAX_LEVELS {
            return Err(Error::Data(format!(
                "a count nested {levels} levels deep has no document: at most \
                 {MAX_LEVELS} levels are saved, one for each count on the chain and \
                 one more for a mixed Poisson or empirical count"
            )));
        }
        Ok(document(self))
    }

    /// Reads a document written by [`to_json`](Self::to_json). Fails on
    /// malformed JSON, another format, a missing, zero or newer format
    /// version, an unknown family, a document nested more than 127 levels
    /// deep, or parameters the family's constructor refuses.
    pub fn from_json(text: &str) -> Result<Self> {
        let doc: Value = serde_json::from_str(text)
            .map_err(|e| Error::Data(format!("not a JSON document: {e}")))?;
        let top = object(&doc, "document")?;
        match top.get("format").and_then(Value::as_str) {
            Some(FORMAT) => {}
            other => {
                return Err(Error::Data(format!(
                    "not a count distribution document: format {other:?}, expected {FORMAT:?}"
                )));
            }
        }
        json::format_version(top, FORMAT_VERSION)?;
        from_body(top)
    }
}

/// The document of a count, whatever its depth.
fn document(c: &CountDist) -> String {
    let mut doc = Map::new();
    doc.insert("format".into(), json!(FORMAT));
    doc.insert("format_version".into(), json!(FORMAT_VERSION));
    for (k, v) in body(c) {
        doc.insert(k, v);
    }
    serde_json::to_string(&Value::Object(doc)).expect("a JSON value serializes")
}

/// The levels of JSON the document of `c` nests: one for each count on the
/// chain from `c` to the innermost, and one more for the `mixing` object of
/// a mixed Poisson count or the `probs` list of an empirical count.
fn levels(c: &CountDist) -> usize {
    let mut c = c;
    let mut n = 1;
    loop {
        c = match c {
            CountDist::ZeroModified(x) => x.base(),
            CountDist::CompoundPoisson(x) => x.secondary(),
            CountDist::MixedPoisson(_) | CountDist::Empirical(_) => return n + 1,
            CountDist::Poisson(_)
            | CountDist::NegativeBinomial(_)
            | CountDist::Binomial(_)
            | CountDist::Logarithmic(_) => return n,
        };
        n += 1;
    }
}

/// The family and parameters, without the format fields.
fn body(c: &CountDist) -> Map<String, Value> {
    let mut m = Map::new();
    let mut put = |k: &str, v: Value| {
        m.insert(k.into(), v);
    };
    match c {
        CountDist::Poisson(x) => {
            put("family", json!("poisson"));
            put("lambda", num(x.lambda()));
        }
        CountDist::NegativeBinomial(x) => {
            put("family", json!("negative_binomial"));
            put("r", num(x.r()));
            put("beta", num(x.beta()));
        }
        CountDist::Binomial(x) => {
            put("family", json!("binomial"));
            put("n", json!(x.n()));
            put("p", num(x.p()));
        }
        CountDist::Logarithmic(x) => {
            put("family", json!("logarithmic"));
            put("p", num(x.p()));
        }
        CountDist::ZeroModified(x) => {
            put("family", json!("zero_modified"));
            put("p0", num(x.p0()));
            put("base", Value::Object(body(x.base())));
        }
        CountDist::MixedPoisson(x) => {
            put("family", json!("mixed_poisson"));
            put("lambda", num(x.lambda()));
            put("shift", num(x.shift()));
            put("mixing", Value::Object(mixing_body(x.mixing())));
        }
        CountDist::CompoundPoisson(x) => {
            put("family", json!("compound_poisson"));
            put("lambda", num(x.lambda()));
            put("secondary", Value::Object(body(x.secondary())));
        }
        CountDist::Empirical(x) => {
            put("family", json!("empirical"));
            put(
                "probs",
                Value::Array(x.probs().iter().map(|&p| num(p)).collect()),
            );
        }
    }
    m
}

/// A mixing as its family name and parameters. The skewness shortcuts
/// [`Mixing::sichel_gamma`] and [`Mixing::sichel_ig`] build a
/// `SichelSkewness`, which is what is saved.
fn mixing_body(mixing: Mixing) -> Map<String, Value> {
    let mut m = Map::new();
    let (family, params): (MixingFamily, Vec<(&str, f64)>) = match mixing {
        Mixing::Gamma { cv } => (MixingFamily::Gamma, vec![("cv", cv)]),
        Mixing::InverseGaussian { cv } => (MixingFamily::InverseGaussian, vec![("cv", cv)]),
        Mixing::Beta { cv, max } => (MixingFamily::Beta, vec![("cv", cv), ("max", max)]),
        Mixing::Sichel { cv, shape } => (MixingFamily::Sichel, vec![("cv", cv), ("shape", shape)]),
        Mixing::SichelSkewness { cv, skewness } => (
            MixingFamily::SichelSkewness,
            vec![("cv", cv), ("skewness", skewness)],
        ),
    };
    m.insert("family".into(), json!(family.name()));
    for (k, v) in params {
        m.insert(k.into(), num(v));
    }
    m
}

fn from_mixing(m: &Map<String, Value>) -> Result<Mixing> {
    let name = m
        .get("family")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Data("the mixing's family is missing".into()))?;
    let family = MixingFamily::from_name(name)
        .ok_or_else(|| Error::Data(format!("unknown mixing family {name:?}")))?;
    let f = |k: &str| float(m, k);
    Ok(match family {
        MixingFamily::Gamma => Mixing::Gamma { cv: f("cv")? },
        MixingFamily::InverseGaussian => Mixing::InverseGaussian { cv: f("cv")? },
        MixingFamily::Beta => Mixing::Beta {
            cv: f("cv")?,
            max: f("max")?,
        },
        MixingFamily::Sichel => Mixing::Sichel {
            cv: f("cv")?,
            shape: f("shape")?,
        },
        MixingFamily::SichelSkewness => Mixing::SichelSkewness {
            cv: f("cv")?,
            skewness: f("skewness")?,
        },
        MixingFamily::SichelGamma | MixingFamily::SichelIg => {
            return Err(Error::Data(format!(
                "the mixing family {name:?} is saved as \"sichel_skewness\" with its skewness"
            )));
        }
    })
}

/// The nested count under `key`.
fn nested(m: &Map<String, Value>, key: &str) -> Result<CountDist> {
    let v = m
        .get(key)
        .ok_or_else(|| Error::Data(format!("{key} is missing")))?;
    from_body(object(v, key)?)
}

fn from_body(m: &Map<String, Value>) -> Result<CountDist> {
    let family = m
        .get("family")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Data("family is missing".into()))?;
    let f = |k: &str| float(m, k);
    Ok(match family {
        "poisson" => CountDist::Poisson(Poisson::new(f("lambda")?)?),
        "negative_binomial" => {
            CountDist::NegativeBinomial(NegativeBinomial::new(f("r")?, f("beta")?)?)
        }
        "binomial" => {
            let n = m
                .get("n")
                .ok_or_else(|| Error::Data("n is missing".into()))?
                .as_u64()
                .ok_or_else(|| Error::Data("n must be a non-negative integer".into()))?;
            CountDist::Binomial(Binomial::new(n, f("p")?)?)
        }
        "logarithmic" => CountDist::Logarithmic(Logarithmic::new(f("p")?)?),
        "zero_modified" => {
            CountDist::ZeroModified(Box::new(ZeroModified::new(nested(m, "base")?, f("p0")?)?))
        }
        "mixed_poisson" => {
            let mixing = m
                .get("mixing")
                .ok_or_else(|| Error::Data("mixing is missing".into()))?;
            CountDist::MixedPoisson(MixedPoisson::new(
                f("lambda")?,
                from_mixing(object(mixing, "mixing")?)?,
                f("shift")?,
            )?)
        }
        "compound_poisson" => CountDist::CompoundPoisson(Box::new(CompoundPoisson::new(
            f("lambda")?,
            nested(m, "secondary")?,
        )?)),
        "empirical" => {
            let probs = m
                .get("probs")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Data("probs must be a list of numbers".into()))?
                .iter()
                .map(|v| to_f64(v, "probs"))
                .collect::<Result<Vec<_>>>()?;
            CountDist::Empirical(EmpiricalCount::from_saved(probs)?)
        }
        other => {
            return Err(Error::Data(format!("unknown family {other:?}")));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::counting::Counting;

    fn pois(l: f64) -> CountDist {
        CountDist::Poisson(Poisson::new(l).unwrap())
    }

    fn every() -> Vec<CountDist> {
        let nb = CountDist::NegativeBinomial(NegativeBinomial::new(2.0, 3.0).unwrap());
        let log = CountDist::Logarithmic(Logarithmic::new(0.4).unwrap());
        vec![
            pois(2.5),
            nb.clone(),
            CountDist::Binomial(Binomial::new(10, 0.3).unwrap()),
            log.clone(),
            CountDist::ZeroModified(Box::new(ZeroModified::new(pois(2.0), 0.3).unwrap())),
            CountDist::ZeroModified(Box::new(ZeroModified::truncated(nb.clone()).unwrap())),
            CountDist::MixedPoisson(
                MixedPoisson::new(10.0, Mixing::Gamma { cv: 0.5 }, 0.0).unwrap(),
            ),
            CountDist::CompoundPoisson(Box::new(CompoundPoisson::new(2.0, pois(3.0)).unwrap())),
            CountDist::CompoundPoisson(Box::new(CompoundPoisson::new(1.5, log).unwrap())),
            CountDist::CompoundPoisson(Box::new(
                CompoundPoisson::new(
                    1.0,
                    CountDist::ZeroModified(Box::new(ZeroModified::new(nb, 0.2).unwrap())),
                )
                .unwrap(),
            )),
            CountDist::ZeroModified(Box::new(
                ZeroModified::new(
                    CountDist::CompoundPoisson(Box::new(
                        CompoundPoisson::new(
                            2.0,
                            CountDist::NegativeBinomial(NegativeBinomial::new(1.5, 0.5).unwrap()),
                        )
                        .unwrap(),
                    )),
                    0.1,
                )
                .unwrap(),
            )),
            CountDist::Empirical(EmpiricalCount::new(vec![0.5, 0.25, 0.25]).unwrap()),
            CountDist::Empirical(EmpiricalCount::fixed(3)),
        ]
    }

    fn assert_exact(d: &CountDist) {
        let text = d.to_json().unwrap();
        let back = CountDist::from_json(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_eq!(&back, d, "{text}");
        assert_eq!(back.to_json().unwrap(), text);
        for k in [0, 1, 2, 10] {
            assert_eq!(back.pmf(k).to_bits(), d.pmf(k).to_bits(), "{text} at {k}");
        }
        assert_eq!(back.mean().to_bits(), d.mean().to_bits(), "{text}");
    }

    #[test]
    fn every_variant_and_nesting_round_trips_exactly() {
        for d in every() {
            assert_exact(&d);
        }
    }

    /// `counts` counts on a chain: `innermost` under `counts - 1`
    /// zero-modified counts, the third from the outside a compound Poisson
    /// count instead.
    fn chain(counts: usize, innermost: CountDist) -> CountDist {
        let mut d = innermost;
        for k in (1..counts).rev() {
            d = if k == 3 {
                CountDist::CompoundPoisson(Box::new(CompoundPoisson::new(0.5, d).unwrap()))
            } else {
                CountDist::ZeroModified(Box::new(ZeroModified::new(d, 0.3).unwrap()))
            };
        }
        d
    }

    #[test]
    fn a_chain_is_saved_to_the_depth_the_reader_takes() {
        let empirical = CountDist::Empirical(EmpiricalCount::new(vec![0.5, 0.25, 0.25]).unwrap());
        let mixed = CountDist::MixedPoisson(
            MixedPoisson::new(10.0, Mixing::Gamma { cv: 0.5 }, 0.0).unwrap(),
        );
        // The innermost count and the longest chain it is saved under: a
        // mixing or a list of probabilities takes a level of its own.
        for (innermost, longest) in [
            (pois(2.0), MAX_LEVELS),
            (
                CountDist::Logarithmic(Logarithmic::new(0.4).unwrap()),
                MAX_LEVELS,
            ),
            (empirical, MAX_LEVELS - 1),
            (mixed, MAX_LEVELS - 1),
        ] {
            // The longest chain the reader takes round trips.
            let d = chain(longest, innermost.clone());
            assert_eq!(levels(&d), MAX_LEVELS);
            let text = d.to_json().unwrap();
            let back = CountDist::from_json(&text).unwrap_or_else(|e| panic!("{longest}: {e}"));
            assert_eq!(back, d);
            assert_eq!(back.to_json().unwrap(), text);
            assert_eq!(back.pmf(2).to_bits(), d.pmf(2).to_bits());
            // One count more: the constructors build it, the reader refuses
            // its text, and so the writer refuses to write it.
            for counts in [longest + 1, 300] {
                let deep = chain(counts, innermost.clone());
                let text = document(&deep);
                let e = CountDist::from_json(&text).unwrap_err().to_string();
                assert!(e.contains("recursion limit"), "{counts} counts: {e}");
                let e = deep.to_json().unwrap_err().to_string();
                let nests = counts + levels(&innermost) - 1;
                assert!(e.contains(&format!("{nests} levels")), "{e}");
                assert!(e.contains("at most 127 levels"), "{e}");
            }
        }
    }

    #[test]
    fn every_mixing_round_trips_exactly_with_a_shift() {
        let mixings = [
            (Mixing::Gamma { cv: 0.6 }, 0.2),
            (Mixing::InverseGaussian { cv: 0.5 }, 0.25),
            (Mixing::Beta { cv: 0.3, max: 40.0 }, 0.0),
            (
                Mixing::Sichel {
                    cv: 0.5,
                    shape: -0.5,
                },
                0.0,
            ),
            (Mixing::sichel_gamma(0.4, 0.2), 0.0),
            (Mixing::sichel_ig(0.4, 0.2), 0.0),
        ];
        for (mixing, shift) in mixings {
            let d = CountDist::MixedPoisson(MixedPoisson::new(10.0, mixing, shift).unwrap());
            assert_exact(&d);
        }
        // The shortcuts save as the skewness mixing.
        let d = CountDist::MixedPoisson(
            MixedPoisson::new(10.0, Mixing::sichel_ig(0.4, 0.2), 0.0).unwrap(),
        );
        assert!(d.to_json().unwrap().contains("\"sichel_skewness\""));
    }

    #[test]
    fn an_empirical_count_reloads_with_its_last_bit() {
        // 0.3 + 0.3 + 0.3 + 0.1 is 0.9999999999999999, so the constructor's
        // division by the sum moves the probabilities.
        let given = [0.3, 0.3, 0.3, 0.1];
        let d = EmpiricalCount::new(given.to_vec()).unwrap();
        assert_ne!(d.probs(), given, "the case no longer exposes the problem");
        assert_exact(&CountDist::Empirical(d.clone()));
        // The proportions as counts, normalised: already normalised values
        // are not a fixed point of the constructor.
        let by_count: Vec<f64> = [3.0, 3.0, 3.0, 1.0].iter().map(|c| c / 10.0).collect();
        let e = EmpiricalCount::new(by_count).unwrap();
        assert_exact(&CountDist::Empirical(e.clone()));
        let text = CountDist::Empirical(e.clone()).to_json().unwrap();
        let back = CountDist::from_json(&text).unwrap();
        assert_eq!(back, CountDist::Empirical(e));
    }

    fn doc(extra: &str) -> String {
        format!(r#"{{"format": "risk_rs.count_distribution", {extra}}}"#)
    }

    #[test]
    fn an_empirical_count_off_by_more_than_rounding_loads_normalised() {
        // A hand-written document whose probabilities sum to 1 only within
        // the constructor's 1e-9 loads as the constructor builds it.
        let given = vec![0.5, 0.5000000005];
        let text =
            doc(r#""format_version": 1, "family": "empirical", "probs": [0.5, 0.5000000005]"#);
        let back = CountDist::from_json(&text).unwrap();
        let built = CountDist::Empirical(EmpiricalCount::new(given.clone()).unwrap());
        assert_eq!(back, built);
        let CountDist::Empirical(e) = &back else {
            panic!("not an empirical count");
        };
        assert_ne!(e.probs(), given.as_slice());
        // What it loads to is a saved count like any other.
        assert_exact(&back);
    }

    #[test]
    fn every_normalised_table_reloads_exactly() {
        // The reader keeps probabilities whose sum is within rounding of 1,
        // which must hold for every table the constructor normalised, long
        // ones included, or the reload would rescale them again.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for n in [1, 2, 3, 7, 10, 100, 1_000, 10_007, 100_003] {
            for _ in 0..if n > 1_000 { 3 } else { 200 } {
                let raw: Vec<f64> = (0..n).map(|_| next() + 1e-3).collect();
                let total: f64 = raw.iter().sum();
                let scaled: Vec<f64> = raw.iter().map(|w| w / total).collect();
                let e = EmpiricalCount::new(scaled).unwrap();
                let d = CountDist::Empirical(e);
                let back = CountDist::from_json(&d.to_json().unwrap()).unwrap();
                assert_eq!(back, d, "a table of {n}");
            }
        }
    }

    #[test]
    fn unknown_keys_are_ignored() {
        let plain = CountDist::ZeroModified(Box::new(
            ZeroModified::new(
                CountDist::CompoundPoisson(Box::new(CompoundPoisson::new(2.0, pois(3.0)).unwrap())),
                0.1,
            )
            .unwrap(),
        ));
        let text = doc(
            r#""format_version": 1, "note": "kept by hand", "family": "zero_modified", "p0": 0.1, "base": {"family": "compound_poisson", "lambda": 2, "weight": 7, "secondary": {"family": "poisson", "lambda": 3, "source": [1, 2]}}"#,
        );
        let back = CountDist::from_json(&text).unwrap();
        assert_eq!(back, plain);
        assert_eq!(back.to_json().unwrap(), plain.to_json().unwrap());
        let mixed = CountDist::MixedPoisson(
            MixedPoisson::new(5.0, Mixing::Gamma { cv: 0.5 }, 0.0).unwrap(),
        );
        let text = doc(
            r#""format_version": 1, "family": "mixed_poisson", "lambda": 5, "shift": 0, "mixing": {"family": "gamma", "cv": 0.5, "max": 40, "label": "x"}"#,
        );
        let back = CountDist::from_json(&text).unwrap();
        assert_eq!(back, mixed);
        assert_eq!(back.to_json().unwrap(), mixed.to_json().unwrap());
        // The severity reader has the same rule.
        let severity = r#"{"format": "risk_rs.distribution", "format_version": 1, "family": "lognormal", "meanlog": 7, "sdlog": 0.5, "note": 1}"#;
        let plain = r#"{"format": "risk_rs.distribution", "format_version": 1, "family": "lognormal", "meanlog": 7, "sdlog": 0.5}"#;
        let read = |text: &str| crate::Dist::from_json(text).unwrap().to_json().unwrap();
        assert_eq!(read(severity), read(plain));
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        let bad = |text: &str| {
            assert!(CountDist::from_json(text).is_err(), "{text}");
        };
        bad("not json");
        bad("[1, 2]");
        bad(
            r#"{"format": "risk_rs.distribution", "format_version": 1, "family": "poisson", "lambda": 2}"#,
        );
        bad(&doc(r#""family": "poisson", "lambda": 2"#));
        bad(&doc(
            r#""format_version": 0, "family": "poisson", "lambda": 2"#,
        ));
        bad(&doc(
            r#""format_version": 2, "family": "poisson", "lambda": 2"#,
        ));
        bad(&doc(r#""format_version": 1, "family": "geometric""#));
        bad(&doc(r#""format_version": 1, "family": "poisson""#));
        bad(&doc(
            r#""format_version": 1, "family": "poisson", "lambda": "two""#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "poisson", "lambda": -1"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "binomial", "n": 2.5, "p": 0.3"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "binomial", "n": 3.0, "p": 0.3"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "binomial", "n": -3, "p": 0.3"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "logarithmic", "p": 1.5"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "zero_modified", "p0": 0.2"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "zero_modified", "p0": 1.5, "base": {"family": "poisson", "lambda": 2}"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "compound_poisson", "lambda": 1, "secondary": 3"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "mixed_poisson", "lambda": 5, "shift": 0, "mixing": {"family": "lognormal", "cv": 0.5}"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "mixed_poisson", "lambda": 5, "shift": 0, "mixing": {"family": "sichel_gamma", "cv": 0.5}"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "mixed_poisson", "lambda": 5, "shift": 0, "mixing": {"family": "beta", "cv": 0.5}"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "empirical", "probs": [0.5, 0.2]"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "empirical", "probs": [1.5, -0.5]"#,
        ));
        bad(&doc(
            r#""format_version": 1, "family": "empirical", "probs": []"#,
        ));
        // A well-formed document reads.
        let ok = doc(r#""format_version": 1, "family": "poisson", "lambda": 2"#);
        assert_eq!(CountDist::from_json(&ok).unwrap(), pois(2.0));
    }
}
