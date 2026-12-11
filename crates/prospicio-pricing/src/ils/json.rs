//! The cat bond's saved document, `risk_rs.cat_bond` (#1320):
//!
//! ```text
//! {"format": "risk_rs.cat_bond", "format_version": 1, "bond": {
//!   "trigger": {"kind": "parametric", "weights": [...], "payout": [[x, s], ...]},
//!   "tranche": {"attachment": a, "exhaustion": e, "basis": "occurrence"},
//!   "principal": p, "term_years": n}}
//! ```
//!
//! The trigger's `kind` is `"indemnity"`, `"modelled_loss"`,
//! `"industry_index"` (with `weights`) or `"parametric"` (with `weights`
//! and `payout`), and the basis `"occurrence"` or `"aggregate"`: the names
//! the Python and R constructors take. Read back through [`CatBond::new`],
//! [`CatBond::principal`] and [`CatBond::term_years`].

use prospicio_core::{Error, Result};
use serde_json::{Value, json};

use super::{CatBond, Tranche, TrancheBasis, Trigger};
use crate::document::{
    body, child, envelope, field, float, floats, list, nums, object, text, uint, unknown,
};
use prospicio_prob::serial::json::{num, to_f64};

const FORMAT: &str = "risk_rs.cat_bond";

fn trigger_value(t: &Trigger) -> Value {
    match t {
        Trigger::Indemnity => json!({"kind": "indemnity"}),
        Trigger::ModelledLoss => json!({"kind": "modelled_loss"}),
        Trigger::IndustryIndex { weights } => {
            json!({"kind": "industry_index", "weights": nums(weights)})
        }
        Trigger::Parametric { weights, payout } => json!({
            "kind": "parametric",
            "weights": nums(weights),
            "payout": payout.iter().map(|&(x, s)| json!([num(x), num(s)])).collect::<Vec<_>>(),
        }),
    }
}

fn trigger_from(v: &Value) -> Result<Trigger> {
    let o = object(v, "trigger")?;
    Ok(match text(o, "kind")? {
        "indemnity" => Trigger::Indemnity,
        "modelled_loss" => Trigger::ModelledLoss,
        "industry_index" => Trigger::IndustryIndex {
            weights: floats(o, "weights")?,
        },
        "parametric" => Trigger::Parametric {
            weights: floats(o, "weights")?,
            payout: list(o, "payout")?
                .iter()
                .map(|p| match p.as_array().map(Vec::as_slice) {
                    Some([x, s]) => Ok((to_f64(x, "payout")?, to_f64(s, "payout")?)),
                    _ => Err(Error::Data(
                        "a payout point must be a [measure, share] pair".into(),
                    )),
                })
                .collect::<Result<_>>()?,
        },
        other => {
            return Err(unknown(
                "trigger",
                other,
                &["indemnity", "modelled_loss", "industry_index", "parametric"],
            ));
        }
    })
}

fn basis_name(b: TrancheBasis) -> &'static str {
    match b {
        TrancheBasis::PerOccurrence => "occurrence",
        TrancheBasis::AnnualAggregate => "aggregate",
    }
}

impl CatBond {
    /// The bond as a versioned JSON document (format `risk_rs.cat_bond`):
    /// its trigger, tranche, principal and term, numbers bit for bit, which
    /// [`CatBond::from_json`] reads back to an equal bond.
    ///
    /// ```
    /// use prospicio_pricing::ils::{CatBond, Tranche, TrancheBasis, Trigger};
    ///
    /// let tranche = Tranche { attachment: 50.0, exhaustion: 150.0, basis: TrancheBasis::PerOccurrence };
    /// let bond = CatBond::new(Trigger::IndustryIndex { weights: vec![0.10, 0.05] }, tranche)
    ///     .unwrap()
    ///     .principal(100.0)
    ///     .unwrap();
    /// assert_eq!(CatBond::from_json(&bond.to_json()).unwrap(), bond);
    /// ```
    pub fn to_json(&self) -> String {
        let t = self.tranche;
        envelope(
            FORMAT,
            "bond",
            json!({
                "trigger": trigger_value(&self.trigger),
                "tranche": {
                    "attachment": num(t.attachment),
                    "exhaustion": num(t.exhaustion),
                    "basis": basis_name(t.basis),
                },
                "principal": num(self.principal),
                "term_years": self.term_years,
            }),
        )
    }

    /// Reads a bond that [`CatBond::to_json`] wrote. Fails on text that is
    /// not such a document, a `format_version` other than 1, an unknown
    /// trigger or basis, or a bond that [`CatBond::new`] and its builders
    /// refuse, with their error.
    pub fn from_json(doc: &str) -> Result<Self> {
        let v = body(doc, FORMAT, "bond")?;
        let o = object(&v, "bond")?;
        let trigger = trigger_from(field(o, "trigger")?)?;
        let t = child(o, "tranche")?;
        let basis = match text(t, "basis")? {
            "occurrence" => TrancheBasis::PerOccurrence,
            "aggregate" => TrancheBasis::AnnualAggregate,
            other => return Err(unknown("basis", other, &["occurrence", "aggregate"])),
        };
        let tranche = Tranche {
            attachment: float(t, "attachment")?,
            exhaustion: float(t, "exhaustion")?,
            basis,
        };
        CatBond::new(trigger, tranche)?
            .principal(float(o, "principal")?)?
            .term_years(uint(o, "term_years")?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parametric() -> CatBond {
        CatBond::new(
            Trigger::Parametric {
                weights: vec![0.1, 1.0 / 3.0],
                payout: vec![(30.0, 0.0), (45.5, 0.25), (60.0, 1.0)],
            },
            Tranche {
                attachment: 0.05,
                exhaustion: 0.4,
                basis: TrancheBasis::AnnualAggregate,
            },
        )
        .unwrap()
        .principal(250.0)
        .unwrap()
        .term_years(3)
        .unwrap()
    }

    #[test]
    fn every_trigger_round_trips() {
        let tranche = Tranche {
            attachment: 10.0,
            exhaustion: 20.0,
            basis: TrancheBasis::PerOccurrence,
        };
        for trigger in [
            Trigger::Indemnity,
            Trigger::ModelledLoss,
            Trigger::IndustryIndex {
                weights: vec![0.1, 0.2 + 0.1],
            },
        ] {
            let bond = CatBond::new(trigger, tranche).unwrap();
            assert_eq!(CatBond::from_json(&bond.to_json()).unwrap(), bond);
        }
        let bond = parametric();
        assert_eq!(CatBond::from_json(&bond.to_json()).unwrap(), bond);
    }

    #[test]
    fn bad_documents_are_refused() {
        let text = parametric().to_json();
        assert!(CatBond::from_json(&text.replace("\"aggregate\"", "\"yearly\"")).is_err());
        assert!(CatBond::from_json(&text.replace("\"parametric\"", "\"wind\"")).is_err());
        let zero_term = text.replace("\"term_years\":3", "\"term_years\":0");
        let refused = parametric().term_years(0).unwrap_err();
        assert_eq!(
            CatBond::from_json(&zero_term).unwrap_err().to_string(),
            refused.to_string()
        );
        assert!(CatBond::from_json(&text.replace("[30.0,0.0]", "[30.0]")).is_err());
        assert!(
            CatBond::from_json(&text.replace("\"format_version\":1", "\"format_version\":0"))
                .is_err()
        );
    }
}
