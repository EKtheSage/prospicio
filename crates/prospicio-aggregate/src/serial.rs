//! Saving and loading reinsurance programmes: [`Tower::to_json`] and
//! [`Tower::from_json`], a versioned JSON document per tower, and a
//! reinsurer panel ([`Panel`]) on its own ([`Panel::to_json`]) or in the
//! tower's document ([`Tower::to_json_with_panel`]).
//!
//! Version 15 carries the directed edges of [`Tower::inuring_graph`] in
//! `"inures_to"` as pairs of layer names. Each stage is one depth of the
//! graph. A reader checks both the edges and the grouping. Older readers
//! refuse the document rather than deducting all earlier layers.
//!
//! The document lists the stages in inuring order, each a list of layers
//! with every term. Loading rebuilds each layer through the same validated
//! builders ([`Layer::xol`], [`Layer::surplus`], [`Layer::share`], ...), so
//! a document with an impossible term is refused, and a loaded tower equals
//! the saved one. Numbers round-trip bit for bit; a non-finite value (an
//! unlimited layer) is written as `"inf"`, as in distribution documents.
//!
//! ```json
//! {"format": "risk_rs.tower", "format_version": 1,
//!  "stages": [[{"name": "5x5", "basis": "loss", "limit": 5000000.0,
//!               "attachment": 5000000.0, "share": 1.0,
//!               "aggregate_deductible": 0.0, "aggregate_limit": 10000000.0,
//!               "premium": 0.0, "reinstatement_rates": [],
//!               "pro_rata_time": false}]]}
//! ```
//!
//! A layer with a loss corridor also has `"loss_corridor": {"lower": …,
//! "upper": …, "retained": …}`; a document without one (all those written
//! before corridors) loads with none. Contract terms are written the same
//! way, only when present: `"ceding_commission": rate`, `"sliding_scale":
//! [[commission, loss_ratio], …]`, `"profit_commission": {"share": …,
//! "allowance": …}` and `"swing": {"basic": …, "lcm": …, "minimum": …,
//! "maximum": …}` (at 100% of the layer). A carry-forward over a term is
//! `"profit_commission_carry": {"years": n}` and `"sliding_scale_carry":
//! {"deficit": …, "credit": …, "years": n}`, with `years` null without
//! limit; documents without them load with none (format version 1).
//! A deal's deductions (#485, #477) are `"brokerage": rate` or
//! `"brokerage_scale": [[rate, loss_ratio], …]`, `"deductions": [{"label":
//! …, "basis": "premium" | "loss" | "fixed", "value": …, "inside_nmbf":
//! …}, …]`, and the flags `"scales_before_annual_terms": true` and
//! `"brokerage_within_commission_range": true` (format version 3).
//! A tower with deal scales ([`Tower::deal_scale`]) has `"deals": [{"name":
//! …, "sections": [layer names], "sliding_scale": [[commission,
//! loss_ratio], …], "carry": {"deficit": …, "credit": …, "years": n},
//! "brokerage": rate | "brokerage_scale": [[rate, loss_ratio], …],
//! "brokerage_within_commission_range": true}, …]` beside the stages, each
//! key but the name and sections only when set (format version 4). A
//! deal's flat commission ([`DealScale::commission`] set to
//! [`Commission::Flat`]) is `"ceding_commission": rate` in place of
//! `"sliding_scale"`, as on a layer (format version 14); a deal holding
//! both keys is refused, since a deal has one commission.
//! A tower with a cover basis ([`Tower::cover_basis`]) has
//! `"cover_basis": "losses_occurring" | "risks_attaching"` (format version
//! 5); a document without one loads with none. A tower whose contracts
//! interlock ([`Tower::interlocking`]) has `"interlocking": true` (format
//! version 6); a document without the key loads with interlocking off.
//! A layer scoped to some labels ([`Layer::scope`]) has `"scope":
//! {"label": …, "values": […]}` (format version 7); a layer without the
//! key covers every loss. A layer with a no-claims bonus
//! ([`Layer::no_claims_bonus`]) has `"no_claims_bonus": {"share": …,
//! "years": n, "threshold": …}` (format version 8); a layer without the key
//! has none. A franchise deductible ([`Layer::franchise`]) is
//! `"franchise": true`, an nth-event cover ([`Layer::nth_event`])
//! `"nth_event": {"n": n, "threshold": …}` and a top-and-drop cover
//! ([`Layer::top_and_drop`]) `"drop_down": {"underlying": …,
//! "attachment": …}` (format version 9); a layer without the keys has none.
//! A disappearing deductible ([`Layer::disappearing`]) is
//! `"disappearing": end` (format version 10); a layer without the key has
//! none. A layer that allocates its limit pro rata
//! ([`Layer::allocation`]) has `"allocation": "pro_rata"` (format version
//! 14, with or without a panel, since a reader from before the key would
//! apply the limit in event order without an error); a layer without the
//! key, or with `"event_order"`, allocates in event order. Documents
//! written before version 14 with the key still read it.
//!
//! `null` reads as absent for every optional key, at every level of the
//! document (the tower, a stage's layer, a deal, a deduction and the
//! panel): a writer that spells an unset option as `null`, as JavaScript's
//! `JSON.stringify` does for a property set to `null`, gives the same tower
//! as one that leaves the key out. A required key (a layer's name, limit or
//! basis, a deal's sections, ...) stays required, and `null` there is
//! refused.
//!
//! # The panel
//!
//! A reinsurer panel stays a value of its own, applied to the tower's
//! result (`docs/design/reinsurer-default.md`, decision (a)), but it can
//! travel in the tower's document, so that a front end reads the programme
//! and its security from one file: [`Tower::to_json_with_panel`] writes a
//! `"panel"` key beside the stages (format version 11) and
//! [`Tower::from_json_with_panel`] reads the tower and the panel, if there
//! is one. [`Tower::from_json`] reads a version 11 document and leaves the
//! panel out. The panel's own document, [`Panel::to_json`], is
//! `{"format": "risk_rs.panel", "format_version": 1, ...}` with the keys of
//! the `"panel"` object:
//!
//! ```json
//! {"reinsurers": [{"name": "Re A", "probability": 0.02, "recovery": 0.4,
//!                  "collateral": 0.0, "correlation": 0.2}, ...],
//!  "lines": [{"reinsurer": "Re A", "layer": "5x5", "line": 0.5}, ...],
//!  "driver": [...],
//!  "setoff": {"scope": "per_layer", "counts": ["reinstatement_premium"],
//!             "unpaid_premiums": [{"layer": "5x5", "amount": 2.0}],
//!             "swing_paid": []},
//!  "factor": {"kind": "student_t", "df": 4.0}}
//! ```
//!
//! Reinsurers are listed in panel order (the order they draw in) and lines
//! in the order they were given, each naming its reinsurer; `"driver"`
//! ([`Panel::driver`]) is written only when the panel has one, and a
//! missing `"collateral"` or `"correlation"` reads as 0. `"setoff"`
//! ([`Panel::setoff`]) is written only when the panel has one: its scope
//! (`"per_layer"` or `"counterparty"`), the result's kinds it counts, and
//! its unpaid premiums and swing premiums paid by layer, in the order given;
//! a missing or `null` list reads as empty. `"factor"` ([`Panel::factor`])
//! is written only for a factor other than the Gaussian: `{"kind":
//! "student_t", "df": ...}` or `{"kind": "clayton", "theta": ...}`; a
//! missing or `null` factor, or `{"kind": "gaussian"}`, reads as the
//! Gaussian. A panel with a set-off is written at panel format version 2,
//! and a tower's document carrying one at version 12; a panel with a factor
//! other than the Gaussian, with or without a set-off, at panel version 3
//! and tower version 13. An older reader so refuses the document rather
//! than drop the set-off or the factor; without either they stay at 1 and
//! 11. A tower retains version 14 or 15 if its own terms need it with any
//! panel. This build reads a `"factor"` at any version it reads. Loading
//! rebuilds the panel through [`Panel::new`], [`Panel::line`],
//! [`Panel::driver`], the [`Setoff`] builders and [`Panel::factor`], so a
//! panel those refuse is refused, and a loaded panel equals the saved one
//! bit for bit. As with a panel built in code, whether its lines name
//! the tower's layers and sum to 1 is checked when it is applied
//! ([`Panel::apply`]), not when it is saved or loaded.

use prospicio_core::{Error, Result};
use prospicio_prob::serial::json::{self, float, num, object, to_f64};
use serde_json::{Map, Value, json};

use crate::deal::{DealScale, Deduction};
use crate::pnl::ExpenseBasis;
use crate::reinsurance::{
    Basis, Commission, DefaultFactor, Layer, LimitAllocation, LossSensitivePremium, Panel,
    Reinsurer, SETOFF_KINDS, Setoff, Tower,
};
use crate::timeline::CoverBasis;

/// Value of the `format` field.
const FORMAT: &str = "risk_rs.tower";
/// The newest format version this build reads. A document is stamped at
/// the oldest version that reads it: 15 for a graph, 14 when a layer allocates its limit
/// pro rata ([`Layer::allocation`]) or a deal has a flat commission
/// ([`DealScale::commission`]), with or without a panel, 13 with a
/// panel that has a factor
/// other than the Gaussian ([`Panel::factor`]), 12 with a panel that has a
/// set-off ([`Panel::setoff`]), 11 with a panel
/// ([`Tower::to_json_with_panel`]), 10 with a disappearing deductible, 9
/// with a franchise, nth-event or
/// top-and-drop cover, 8 with a no-claims bonus, 7 with a scoped layer, 6 with interlocking, 5 with a cover basis, 4 with a deal scale, 3 when a layer has brokerage,
/// deductions or a scale read before annual terms, 2 when a layer carries
/// deficits or credits over a term (which older readers would drop), else
/// 1.
const FORMAT_VERSION: u64 = 15;
/// Value of a panel document's `format` field.
const PANEL_FORMAT: &str = "risk_rs.panel";
/// The newest panel format version this build reads: a panel is stamped 3
/// with a factor other than the Gaussian, else 2 with a set-off, and 1
/// with neither ([`panel_version`]).
const PANEL_FORMAT_VERSION: u64 = 3;

impl Tower {
    /// The programme as a JSON document; [`from_json`](Self::from_json)
    /// reads it back to an equal tower.
    ///
    /// ```
    /// use prospicio_aggregate::{Layer, Tower};
    ///
    /// let tower = Tower::inuring(vec![
    ///     vec![Layer::surplus("surplus", 1e6, 4.0).unwrap()],
    ///     vec![Layer::xol("xl", 2e6, 1e6).unwrap()
    ///         .paid_reinstatements(1e5, vec![1.0]).unwrap()],
    /// ])
    /// .unwrap();
    /// let back = Tower::from_json(&tower.to_json()).unwrap();
    /// assert_eq!(back, tower);
    /// ```
    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.document()).expect("a JSON value serializes")
    }

    /// Whether the document needs format version 14: a layer that
    /// allocates its limit pro rata, which a reader from before the key
    /// would apply in event order without an error, or a deal with a flat
    /// commission, which such a reader would drop.
    fn needs_version_14(&self) -> bool {
        self.layers
            .iter()
            .any(|l| l.allocation == LimitAllocation::ProRata)
            || self
                .deals
                .iter()
                .any(|d| matches!(d.commission, Some(Commission::Flat(_))))
    }

    /// The programme and its reinsurer panel as one JSON document: the
    /// tower's document ([`to_json`](Self::to_json)) with the panel under
    /// `"panel"`, at format version 11 (12 when the panel has a set-off, 13
    /// when it has a factor other than the Gaussian), or at 14 or 15 when the
    /// tower's own terms need it ([`to_json`](Self::to_json)).
    /// [`from_json_with_panel`](Self::from_json_with_panel) reads both
    /// back; [`from_json`](Self::from_json) reads the tower alone. The
    /// panel is written as it is: whether its lines name this tower's
    /// layers and sum to 1 is checked when it is applied ([`Panel::apply`]).
    ///
    /// ```
    /// use prospicio_aggregate::{Layer, Panel, Reinsurer, Tower};
    ///
    /// let tower = Tower::new(vec![Layer::xol("5x5", 5.0, 5.0).unwrap()]).unwrap();
    /// let panel = Panel::new(vec![
    ///     Reinsurer::new("Re A", 0.02, 0.4).unwrap(),
    ///     Reinsurer::new("Re B", 0.01, 0.4).unwrap().collateral(2.0).unwrap(),
    /// ])
    /// .unwrap()
    /// .line("Re A", "5x5", 0.6)
    /// .unwrap()
    /// .line("Re B", "5x5", 0.4)
    /// .unwrap();
    /// let text = tower.to_json_with_panel(&panel);
    /// let (back, read) = Tower::from_json_with_panel(&text).unwrap();
    /// assert_eq!(back, tower);
    /// assert_eq!(read, Some(panel));
    /// assert_eq!(Tower::from_json(&text).unwrap(), tower);
    /// ```
    pub fn to_json_with_panel(&self, panel: &Panel) -> String {
        let mut doc = self.document();
        // The tower's own terms may need a newer version than the panel.
        let tower = doc["format_version"].as_u64().unwrap_or(1);
        doc["format_version"] = Value::from(tower.max(10 + panel_version(panel)));
        doc["panel"] = Value::Object(panel_json(panel));
        serde_json::to_string(&doc).expect("a JSON value serializes")
    }

    /// Reads a document written by
    /// [`to_json_with_panel`](Self::to_json_with_panel) or
    /// [`to_json`](Self::to_json): the tower, and its panel if the document
    /// has one. The panel is `None` when the `"panel"` key is missing or
    /// `null`: [`to_json`](Self::to_json) writes no key, and a writer that
    /// spells an absent panel as `null` (JavaScript's `JSON.stringify` of
    /// `{panel: null}`) reads the same, as `null` reads as absent for the
    /// panel's own optional keys. The nested panel has no `format` or
    /// `format_version` of its own: the tower's version 11 (12 with a
    /// set-off, 13 with a factor other than the Gaussian, or 14 or 15 when the
    /// tower's own terms need it) covers it, and such
    /// keys inside it are ignored. Fails where
    /// [`from_json`](Self::from_json) fails (another format, a
    /// `format_version` newer than 15), on a `"panel"` that is neither an
    /// object nor `null` (a number, a list, text or a boolean), and on a
    /// panel that [`Panel::new`], [`Panel::line`], [`Panel::driver`], the
    /// [`Setoff`] builders or [`Panel::factor`] refuse.
    pub fn from_json_with_panel(text: &str) -> Result<(Self, Option<Panel>)> {
        let doc = parse(text)?;
        let top = object(&doc, "document")?;
        let tower = Self::from_document(top)?;
        let panel = match top.get("panel") {
            None | Some(Value::Null) => None,
            Some(Value::Object(m)) => Some(panel_from(m)?),
            Some(_) => {
                return Err(Error::Data(
                    "the panel must be a JSON object, or null for none".into(),
                ));
            }
        };
        Ok((tower, panel))
    }

    /// The tower's document as a JSON value.
    fn document(&self) -> Value {
        let mut stages: Vec<Value> = Vec::new();
        for (layer, &stage) in self.layers.iter().zip(&self.stages) {
            if stage == stages.len() {
                stages.push(Value::Array(Vec::new()));
            }
            if let Some(Value::Array(s)) = stages.last_mut() {
                s.push(layer_json(layer));
            }
        }
        let carries = self
            .layers
            .iter()
            .any(|l| l.profit_commission_carry.is_some() || l.sliding_scale_carry.is_some());
        let deal = self.layers.iter().any(|l| {
            l.brokerage.is_some()
                || !l.deductions.is_empty()
                || l.scales_before_annual_terms
                || l.brokerage_within_commission_range
        });
        let pairs = self.inures_to();
        let mut doc = json!({
            "format": FORMAT,
            "format_version": if pairs.is_some() {
                15
            } else if self.needs_version_14() {
                14
            } else if self.layers.iter().any(|l| l.disappearing.is_some()) {
                10
            } else if self.layers.iter().any(|l| l.franchise || l.needs_event_order()) {
                9
            } else if self.layers.iter().any(|l| l.no_claims_bonus.is_some()) {
                8
            } else if self.layers.iter().any(|l| l.scope.is_some()) {
                7
            } else if self.interlocking {
                6
            } else if self.cover_basis.is_some() {
                5
            } else if !self.deals.is_empty() {
                4
            } else if deal {
                3
            } else if carries {
                2
            } else {
                1
            },
            "stages": stages,
        });
        if let Some(pairs) = pairs {
            doc["inures_to"] = json!(pairs);
        }
        if !self.deals.is_empty() {
            doc["deals"] = Value::Array(self.deals.iter().map(deal_json).collect());
        }
        if let Some(basis) = self.cover_basis {
            doc["cover_basis"] = Value::from(match basis {
                CoverBasis::LossesOccurring => "losses_occurring",
                CoverBasis::RisksAttaching => "risks_attaching",
            });
        }
        if self.interlocking {
            doc["interlocking"] = Value::Bool(true);
        }
        doc
    }

    /// Reads a document written by [`to_json`](Self::to_json). Fails on
    /// malformed JSON, another format, a newer format version, an unknown
    /// basis, or a term the layer builders refuse. A document with a panel
    /// ([`to_json_with_panel`](Self::to_json_with_panel)) gives its tower;
    /// [`from_json_with_panel`](Self::from_json_with_panel) reads the panel
    /// too.
    pub fn from_json(text: &str) -> Result<Self> {
        let doc = parse(text)?;
        Self::from_document(object(&doc, "document")?)
    }

    /// The tower of a parsed document.
    fn from_document(top: &Map<String, Value>) -> Result<Self> {
        match top.get("format").and_then(Value::as_str) {
            Some(FORMAT) => {}
            other => {
                return Err(Error::Data(format!(
                    "not a tower document: format {other:?}, expected {FORMAT:?}"
                )));
            }
        }
        let version = json::format_version(top, FORMAT_VERSION)?;
        let stages = array(top, "stages")?
            .iter()
            .map(|stage| {
                stage
                    .as_array()
                    .ok_or_else(|| Error::Data("each stage must be a list of layers".into()))?
                    .iter()
                    .map(|l| layer_from(object(l, "layer")?))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut tower = match (version, top.get("inures_to")) {
            (15, Some(input)) => {
                let edges: Vec<(String, String)> =
                    serde_json::from_value(input.clone()).map_err(|_| {
                        Error::Data("inures_to must be a list of pairs of layer names".into())
                    })?;
                let levels: Vec<_> = stages.iter().map(Vec::len).collect();
                let names: Vec<_> = stages.iter().flatten().map(|l| l.name.clone()).collect();
                let tower = Tower::inuring_graph(stages.into_iter().flatten().collect(), edges)?;
                if levels.contains(&0)
                    || !tower.layers.iter().map(|l| &l.name).eq(&names)
                    || !tower.stages.iter().copied().eq(levels
                        .iter()
                        .enumerate()
                        .flat_map(|(i, &len)| std::iter::repeat_n(i, len)))
                {
                    return Err(Error::Data(
                        "stages must match inuring graph depths and order".into(),
                    ));
                }
                tower
            }
            (15, None) => return Err(Error::Data("a version 15 tower needs inures_to".into())),
            (_, Some(_)) => {
                return Err(Error::Data(
                    "inures_to requires tower format version 15".into(),
                ));
            }
            (_, None) => Tower::inuring(stages)?,
        };
        match top.get("deals") {
            None | Some(Value::Null) => {}
            Some(Value::Array(list)) => {
                for d in list {
                    tower = tower.deal_scale(deal_from(object(d, "deal")?)?)?;
                }
            }
            Some(_) => return Err(Error::Data("deals must be a list".into())),
        }
        match top.get("cover_basis") {
            None | Some(Value::Null) => {}
            Some(Value::String(b)) if b == "losses_occurring" => {
                tower = tower.cover_basis(CoverBasis::LossesOccurring);
            }
            Some(Value::String(b)) if b == "risks_attaching" => {
                tower = tower.cover_basis(CoverBasis::RisksAttaching);
            }
            Some(other) => {
                return Err(Error::Data(format!(
                    "unknown cover basis {other}: expected \"losses_occurring\" or \"risks_attaching\""
                )));
            }
        }
        match top.get("interlocking") {
            None | Some(Value::Null) => {}
            Some(Value::Bool(on)) => tower = tower.interlocking(*on),
            Some(_) => return Err(Error::Data("interlocking must be true or false".into())),
        }
        Ok(tower)
    }
}

impl Panel {
    /// The panel as a JSON document of its own (`"format":
    /// "risk_rs.panel"`, version 1, 2 with a set-off, or 3 with a factor
    /// other than the Gaussian);
    /// [`from_json`](Self::from_json) reads it
    /// back to an equal panel. The keys are those of the `"panel"` object
    /// in a tower's document ([`Tower::to_json_with_panel`]).
    ///
    /// ```
    /// use prospicio_aggregate::{Panel, Reinsurer};
    ///
    /// let panel = Panel::new(vec![
    ///     Reinsurer::new("Re A", 0.02, 0.4).unwrap().correlation(0.2).unwrap(),
    /// ])
    /// .unwrap()
    /// .line("Re A", "5x5", 1.0)
    /// .unwrap();
    /// assert_eq!(Panel::from_json(&panel.to_json()).unwrap(), panel);
    /// ```
    pub fn to_json(&self) -> String {
        let mut doc = Map::new();
        doc.insert("format".into(), Value::from(PANEL_FORMAT));
        doc.insert("format_version".into(), Value::from(panel_version(self)));
        doc.extend(panel_json(self));
        serde_json::to_string(&doc).expect("a JSON value serializes")
    }

    /// Reads a document written by [`to_json`](Self::to_json). Fails on
    /// malformed JSON, another format, a newer format version, and a panel
    /// that [`Panel::new`], [`Panel::line`], [`Panel::driver`], the
    /// [`Setoff`] builders or [`Panel::factor`] refuse.
    pub fn from_json(text: &str) -> Result<Self> {
        let doc = parse(text)?;
        let top = object(&doc, "document")?;
        match top.get("format").and_then(Value::as_str) {
            Some(PANEL_FORMAT) => {}
            other => {
                return Err(Error::Data(format!(
                    "not a panel document: format {other:?}, expected {PANEL_FORMAT:?}"
                )));
            }
        }
        json::format_version(top, PANEL_FORMAT_VERSION)?;
        panel_from(top)
    }
}

/// The oldest panel format version that reads a panel: 3 with a factor
/// other than the Gaussian, 2 with a set-off, else 1. A tower's document
/// carrying the panel is at 10 more (13, 12 or 11), or at 14 or 15 when the
/// tower's own terms need it ([`Tower::to_json_with_panel`]). A reader
/// older than the
/// version would drop the factor or the set-off, so it refuses the
/// document instead: version 2's reader refuses any `"factor"`, and version
/// 1's would read the panel as Gaussian without a set-off.
fn panel_version(p: &Panel) -> u64 {
    if p.factor != DefaultFactor::Gaussian {
        3
    } else if p.setoff.is_some() {
        2
    } else {
        1
    }
}

fn parse(text: &str) -> Result<Value> {
    serde_json::from_str(text).map_err(|e| Error::Data(format!("not a JSON document: {e}")))
}

/// The panel's keys: its reinsurers in panel order, its lines in the order
/// given, and its driver, set-off and factor when it has them.
fn panel_json(p: &Panel) -> Map<String, Value> {
    let reinsurers: Vec<Value> = p
        .reinsurers
        .iter()
        .map(|r| {
            json!({
                "name": r.name,
                "probability": num(r.probability),
                "recovery": num(r.recovery),
                "collateral": num(r.collateral),
                "correlation": num(r.correlation),
            })
        })
        .collect();
    let lines: Vec<Value> = p
        .lines
        .iter()
        .map(|l| {
            json!({
                "reinsurer": p.reinsurers[l.reinsurer].name,
                "layer": l.layer,
                "line": num(l.line),
            })
        })
        .collect();
    let mut m = Map::new();
    m.insert("reinsurers".into(), Value::Array(reinsurers));
    m.insert("lines".into(), Value::Array(lines));
    if let Some(d) = &p.driver {
        m.insert(
            "driver".into(),
            Value::Array(d.iter().map(|&x| num(x)).collect()),
        );
    }
    if let Some(s) = &p.setoff {
        let amounts = |given: &[(String, f64)]| -> Value {
            given
                .iter()
                .map(|(layer, amount)| json!({"layer": layer, "amount": num(*amount)}))
                .collect()
        };
        let counts: Vec<&str> = SETOFF_KINDS
            .iter()
            .zip(s.counts)
            .filter_map(|(&k, on)| on.then_some(k))
            .collect();
        m.insert(
            "setoff".into(),
            json!({
                "scope": if s.counterparty { "counterparty" } else { "per_layer" },
                "counts": counts,
                "unpaid_premiums": amounts(&s.unpaid),
                "swing_paid": amounts(&s.swing_paid),
            }),
        );
    }
    match p.factor {
        DefaultFactor::Gaussian => {}
        DefaultFactor::StudentT { df } => {
            m.insert("factor".into(), json!({"kind": "student_t", "df": num(df)}));
        }
        DefaultFactor::Clayton { theta } => {
            m.insert(
                "factor".into(),
                json!({"kind": "clayton", "theta": num(theta)}),
            );
        }
    }
    m
}

/// A factor from its keys, through the [`DefaultFactor`] constructors.
fn factor_from(v: &Value) -> Result<DefaultFactor> {
    let m = object(v, "factor")?;
    match m.get("kind").and_then(Value::as_str) {
        Some("gaussian") => Ok(DefaultFactor::Gaussian),
        Some("student_t") => DefaultFactor::student_t(float(m, "df")?),
        Some("clayton") => DefaultFactor::clayton(float(m, "theta")?),
        other => Err(Error::Data(format!(
            "a factor's kind is \"gaussian\", \"student_t\" or \"clayton\", not {other:?}"
        ))),
    }
}

/// A set-off from its keys, through the [`Setoff`] builders.
fn setoff_from(v: &Value) -> Result<Setoff> {
    let m = object(v, "setoff")?;
    let mut s = match m.get("scope").and_then(Value::as_str) {
        Some("per_layer") => Setoff::per_layer(),
        Some("counterparty") => Setoff::counterparty(),
        other => {
            return Err(Error::Data(format!(
                "a set-off's scope is \"per_layer\" or \"counterparty\", not {other:?}"
            )));
        }
    };
    let list = |name: &str| -> Result<&[Value]> {
        match m.get(name) {
            None | Some(Value::Null) => Ok(&[]),
            Some(Value::Array(a)) => Ok(a),
            Some(_) => Err(Error::Data(format!("a set-off's {name} must be a list"))),
        }
    };
    for k in list("counts")? {
        let Some(kind) = k.as_str() else {
            return Err(Error::Data("a set-off's counts must be text".into()));
        };
        s = s.count(kind)?;
    }
    let amount = |a: &Value| -> Result<(String, f64)> {
        let a = object(a, "amount")?;
        let layer = a
            .get("layer")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Data("each set-off amount needs a layer as text".into()))?;
        Ok((layer.to_string(), float(a, "amount")?))
    };
    for a in list("unpaid_premiums")? {
        let (layer, x) = amount(a)?;
        s = s.unpaid_premium(&layer, x)?;
    }
    for a in list("swing_paid")? {
        let (layer, x) = amount(a)?;
        s = s.swing_paid(&layer, x)?;
    }
    Ok(s)
}

/// A panel from its keys, through the validated builders.
fn panel_from(m: &Map<String, Value>) -> Result<Panel> {
    let text = |m: &Map<String, Value>, name: &str, what: &str| -> Result<String> {
        m.get(name)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| Error::Data(format!("each {what} needs a {name} as text")))
    };
    let or_zero = |m: &Map<String, Value>, name: &str| match m.get(name) {
        None | Some(Value::Null) => Ok(0.0),
        Some(v) => to_f64(v, name),
    };
    let reinsurers = array(m, "reinsurers")?
        .iter()
        .map(|r| {
            let r = object(r, "reinsurer")?;
            Reinsurer::new(
                &text(r, "name", "reinsurer")?,
                float(r, "probability")?,
                float(r, "recovery")?,
            )?
            .collateral(or_zero(r, "collateral")?)?
            .correlation(or_zero(r, "correlation")?)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut panel = Panel::new(reinsurers)?;
    for l in array(m, "lines")? {
        let l = object(l, "line")?;
        panel = panel.line(
            &text(l, "reinsurer", "line")?,
            &text(l, "layer", "line")?,
            float(l, "line")?,
        )?;
    }
    match m.get("driver") {
        None | Some(Value::Null) => {}
        Some(Value::Array(d)) => {
            panel = panel.driver(
                d.iter()
                    .map(|x| to_f64(x, "driver"))
                    .collect::<Result<Vec<_>>>()?,
            )?;
        }
        Some(_) => return Err(Error::Data("driver must be a list".into())),
    }
    match m.get("setoff") {
        None | Some(Value::Null) => {}
        Some(v) => panel = panel.setoff(setoff_from(v)?),
    }
    match m.get("factor") {
        None | Some(Value::Null) => {}
        Some(v) => panel = panel.factor(factor_from(v)?)?,
    }
    Ok(panel)
}

fn pairs_json(anchors: &[(f64, f64)]) -> Value {
    Value::Array(
        anchors
            .iter()
            .map(|&(c, lr)| Value::Array(vec![num(c), num(lr)]))
            .collect(),
    )
}

fn pairs_from(v: &Value, name: &str) -> Result<Vec<(f64, f64)>> {
    v.as_array()
        .ok_or_else(|| Error::Data(format!("{name} must be a list")))?
        .iter()
        .map(|p| match p.as_array().map(Vec::as_slice) {
            Some([c, lr]) => Ok((to_f64(c, name)?, to_f64(lr, name)?)),
            _ => Err(Error::Data(format!(
                "{name} must list [rate, loss_ratio] pairs"
            ))),
        })
        .collect()
}

fn deal_json(d: &DealScale) -> Value {
    let mut m = Map::new();
    m.insert("name".into(), json!(d.name));
    m.insert("sections".into(), json!(d.sections));
    match &d.commission {
        Some(Commission::Flat(c)) => {
            m.insert("ceding_commission".into(), num(*c));
        }
        Some(Commission::SlidingScale(a)) => {
            m.insert("sliding_scale".into(), pairs_json(a));
        }
        None => {}
    }
    if let Some(cf) = &d.commission_carry {
        m.insert(
            "carry".into(),
            json!({"deficit": cf.deficit, "credit": cf.credit, "years": cf.years}),
        );
    }
    match &d.brokerage {
        Some(Commission::Flat(b)) => {
            m.insert("brokerage".into(), num(*b));
        }
        Some(Commission::SlidingScale(a)) => {
            m.insert("brokerage_scale".into(), pairs_json(a));
        }
        None => {}
    }
    if d.brokerage_within_commission_range {
        m.insert("brokerage_within_commission_range".into(), json!(true));
    }
    Value::Object(m)
}

fn deal_from(m: &Map<String, Value>) -> Result<DealScale> {
    let name = m
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Data("a deal's name must be a string".into()))?;
    let sections = array(m, "sections")?
        .iter()
        .map(|s| {
            s.as_str()
                .map(str::to_string)
                .ok_or_else(|| Error::Data("a deal's sections must be layer names".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut deal = DealScale::new(name, sections)?;
    let flat = m.get("ceding_commission").filter(|v| !v.is_null());
    let scale = m.get("sliding_scale").filter(|v| !v.is_null());
    if flat.is_some() && scale.is_some() {
        return Err(Error::Data(format!(
            "deal {name:?} has both a ceding_commission and a sliding_scale: a deal has one \
             commission"
        )));
    }
    if let Some(v) = scale {
        deal = deal.sliding_scale(pairs_from(v, "sliding_scale")?)?;
    }
    // A flat commission (format version 14) has no builder; it is checked
    // as `Layer::ceding_commission` checks a layer's. Before the carry,
    // which needs a commission.
    if flat.is_some() {
        let rate = float(m, "ceding_commission")?;
        if !(rate.is_finite() && (0.0..=1.0).contains(&rate)) {
            return Err(Error::InvalidParameter {
                name: "ceding_commission",
                value: rate,
                reason: "must be in [0, 1]",
            });
        }
        deal.commission = Some(Commission::Flat(rate));
    }
    match m.get("carry") {
        None | Some(Value::Null) => {}
        Some(Value::Object(cf)) => {
            let flag = |k: &str| {
                cf.get(k)
                    .and_then(Value::as_bool)
                    .ok_or_else(|| Error::Data(format!("a deal's carry needs a boolean {k}")))
            };
            deal = deal.carry_forward(flag("deficit")?, flag("credit")?, carry_years(cf)?)?;
        }
        Some(_) => return Err(Error::Data("a deal's carry must be an object".into())),
    }
    if m.get("brokerage").is_some_and(|v| !v.is_null()) {
        deal = deal.brokerage(float(m, "brokerage")?)?;
    }
    if let Some(v) = m.get("brokerage_scale").filter(|v| !v.is_null()) {
        deal = deal.brokerage_scale(pairs_from(v, "brokerage_scale")?)?;
    }
    match m.get("brokerage_within_commission_range") {
        None | Some(Value::Null | Value::Bool(false)) => {}
        Some(Value::Bool(true)) => deal = deal.brokerage_within_commission_range(),
        Some(_) => {
            return Err(Error::Data(
                "brokerage_within_commission_range must be a boolean".into(),
            ));
        }
    }
    Ok(deal)
}

fn layer_json(l: &Layer) -> Value {
    let mut m = Map::new();
    m.insert("name".into(), json!(l.name));
    match l.basis {
        Basis::Loss => {
            m.insert("basis".into(), json!("loss"));
        }
        Basis::Surplus { retention, lines } => {
            m.insert("basis".into(), json!("surplus"));
            m.insert("retention".into(), num(retention));
            m.insert("lines".into(), num(lines));
        }
    }
    m.insert("limit".into(), num(l.limit));
    m.insert("attachment".into(), num(l.attachment));
    m.insert("share".into(), num(l.share));
    m.insert("aggregate_deductible".into(), num(l.aggregate_deductible));
    m.insert("aggregate_limit".into(), num(l.aggregate_limit));
    m.insert("premium".into(), num(l.premium));
    m.insert(
        "reinstatement_rates".into(),
        Value::Array(l.reinstatement_rates.iter().map(|&r| num(r)).collect()),
    );
    m.insert("pro_rata_time".into(), json!(l.pro_rata_time));
    // Written only when not the default, so older documents read the same.
    if l.allocation == LimitAllocation::ProRata {
        m.insert("allocation".into(), json!("pro_rata"));
    }
    if let Some(c) = &l.corridor {
        m.insert(
            "loss_corridor".into(),
            json!({"lower": num(c.lower), "upper": num(c.upper), "retained": num(c.retained)}),
        );
    }
    match &l.commission {
        Some(Commission::Flat(c)) => {
            m.insert("ceding_commission".into(), num(*c));
        }
        Some(Commission::SlidingScale(anchors)) => {
            let pairs = anchors
                .iter()
                .map(|&(c, lr)| Value::Array(vec![num(c), num(lr)]))
                .collect();
            m.insert("sliding_scale".into(), Value::Array(pairs));
        }
        None => {}
    }
    if let Some(pc) = &l.profit_commission {
        m.insert(
            "profit_commission".into(),
            json!({"share": num(pc.share), "allowance": num(pc.allowance)}),
        );
    }
    if let Some(b) = &l.no_claims_bonus {
        m.insert(
            "no_claims_bonus".into(),
            json!({"share": num(b.share), "years": b.years, "threshold": num(b.threshold)}),
        );
    }
    if let Some(cf) = &l.profit_commission_carry {
        m.insert("profit_commission_carry".into(), json!({"years": cf.years}));
    }
    if let Some(cf) = &l.sliding_scale_carry {
        m.insert(
            "sliding_scale_carry".into(),
            json!({"deficit": cf.deficit, "credit": cf.credit, "years": cf.years}),
        );
    }
    if let Some(s) = &l.swing {
        m.insert(
            "swing".into(),
            json!({"basic": num(s.basic), "lcm": num(s.lcm),
                   "minimum": num(s.minimum), "maximum": num(s.maximum)}),
        );
    }
    match &l.brokerage {
        Some(Commission::Flat(b)) => {
            m.insert("brokerage".into(), num(*b));
        }
        Some(Commission::SlidingScale(anchors)) => {
            let pairs = anchors
                .iter()
                .map(|&(b, lr)| Value::Array(vec![num(b), num(lr)]))
                .collect();
            m.insert("brokerage_scale".into(), Value::Array(pairs));
        }
        None => {}
    }
    if !l.deductions.is_empty() {
        let list = l
            .deductions
            .iter()
            .map(|d| {
                json!({"label": d.label, "basis": d.basis.name(), "value": num(d.value),
                       "inside_nmbf": d.inside_nmbf})
            })
            .collect();
        m.insert("deductions".into(), Value::Array(list));
    }
    if l.scales_before_annual_terms {
        m.insert("scales_before_annual_terms".into(), json!(true));
    }
    if l.brokerage_within_commission_range {
        m.insert("brokerage_within_commission_range".into(), json!(true));
    }
    if let Some(scope) = &l.scope {
        m.insert(
            "scope".into(),
            json!({"label": scope.label, "values": scope.values}),
        );
    }
    if l.franchise {
        m.insert("franchise".into(), json!(true));
    }
    if let Some(end) = l.disappearing {
        m.insert("disappearing".into(), num(end));
    }
    if let Some(n) = &l.nth_event {
        m.insert(
            "nth_event".into(),
            json!({"n": n.n, "threshold": num(n.threshold)}),
        );
    }
    if let Some(d) = &l.drop_down {
        m.insert(
            "drop_down".into(),
            json!({"underlying": d.underlying, "attachment": num(d.attachment)}),
        );
    }
    Value::Object(m)
}

/// A carry's `years`: a positive integer, or null without limit.
fn carry_years(cf: &Map<String, Value>) -> Result<Option<u32>> {
    match cf.get("years") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| Error::Data("a carry's years must be a whole number or null".into())),
    }
}

fn layer_from(m: &Map<String, Value>) -> Result<Layer> {
    let name = m
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Data("a layer's name must be a string".into()))?;
    let mut layer = Layer::xol(name, float(m, "limit")?, float(m, "attachment")?)?;
    match m.get("basis").and_then(Value::as_str) {
        Some("loss") => {}
        Some("surplus") => {
            // The surplus builder checks the retention and lines.
            let s = Layer::surplus(name, float(m, "retention")?, float(m, "lines")?)?;
            layer.basis = s.basis;
        }
        other => {
            return Err(Error::Data(format!(
                "layer {name:?}: basis {other:?} is not \"loss\" or \"surplus\""
            )));
        }
    }
    layer = layer
        .share(float(m, "share")?)?
        .aggregate_deductible(float(m, "aggregate_deductible")?)?;
    let premium = float(m, "premium")?;
    let rates = array(m, "reinstatement_rates")?
        .iter()
        .map(|v| to_f64(v, "reinstatement_rates"))
        .collect::<Result<Vec<_>>>()?;
    if rates.is_empty() {
        if !(premium.is_finite() && premium >= 0.0) {
            return Err(Error::InvalidParameter {
                name: "premium",
                value: premium,
                reason: "must be finite and non-negative",
            });
        }
        layer.premium = premium;
    } else {
        layer = layer.paid_reinstatements(premium, rates)?;
    }
    // After paid reinstatements, which set it from the limit.
    layer = layer.aggregate_limit(float(m, "aggregate_limit")?)?;
    match m.get("pro_rata_time") {
        None | Some(Value::Null | Value::Bool(false)) => {}
        Some(Value::Bool(true)) => layer = layer.pro_rata_as_to_time()?,
        Some(_) => return Err(Error::Data("pro_rata_time must be true or false".into())),
    }
    // Absent in documents written before it, and for event order.
    match m.get("allocation") {
        None | Some(Value::Null) => {}
        Some(Value::String(a)) if a == "event_order" => {}
        Some(Value::String(a)) if a == "pro_rata" => {
            layer = layer.allocation(LimitAllocation::ProRata)?;
        }
        Some(_) => {
            return Err(Error::Data(
                "allocation must be \"event_order\" or \"pro_rata\"".into(),
            ));
        }
    }
    // Absent in documents written before corridors, and for a layer
    // without one.
    match m.get("loss_corridor") {
        None | Some(Value::Null) => {}
        Some(Value::Object(c)) => {
            layer = layer.loss_corridor(
                float(c, "lower")?,
                float(c, "upper")?,
                float(c, "retained")?,
            )?;
        }
        Some(_) => return Err(Error::Data("loss_corridor must be an object".into())),
    }
    // Contract terms, after the premium they read; absent in documents
    // written before them.
    if m.get("ceding_commission").is_some_and(|v| !v.is_null()) {
        layer = layer.ceding_commission(float(m, "ceding_commission")?)?;
    }
    match m.get("sliding_scale") {
        None | Some(Value::Null) => {}
        Some(Value::Array(pairs)) => {
            let anchors = pairs
                .iter()
                .map(|p| match p.as_array().map(Vec::as_slice) {
                    Some([c, lr]) => {
                        Ok((to_f64(c, "sliding_scale")?, to_f64(lr, "sliding_scale")?))
                    }
                    _ => Err(Error::Data(
                        "sliding_scale must list [commission, loss_ratio] pairs".into(),
                    )),
                })
                .collect::<Result<Vec<_>>>()?;
            layer = layer.sliding_scale(anchors)?;
        }
        Some(_) => return Err(Error::Data("sliding_scale must be a list".into())),
    }
    match m.get("profit_commission") {
        None | Some(Value::Null) => {}
        Some(Value::Object(pc)) => {
            layer = layer.profit_commission(float(pc, "share")?, float(pc, "allowance")?)?;
        }
        Some(_) => return Err(Error::Data("profit_commission must be an object".into())),
    }
    match m.get("no_claims_bonus") {
        None | Some(Value::Null) => {}
        Some(Value::Object(b)) => {
            let years = b
                .get("years")
                .and_then(Value::as_u64)
                .and_then(|y| u32::try_from(y).ok())
                .ok_or_else(|| {
                    Error::Data("a no-claims bonus's years must be a whole number".into())
                })?;
            layer = layer.no_claims_bonus(float(b, "share")?, years, float(b, "threshold")?)?;
        }
        Some(_) => return Err(Error::Data("no_claims_bonus must be an object".into())),
    }
    // Carry-forward over a term, after the terms it carries.
    match m.get("profit_commission_carry") {
        None | Some(Value::Null) => {}
        Some(Value::Object(cf)) => {
            layer = layer.profit_commission_carry_forward(carry_years(cf)?)?;
        }
        Some(_) => {
            return Err(Error::Data(
                "profit_commission_carry must be an object".into(),
            ));
        }
    }
    match m.get("sliding_scale_carry") {
        None | Some(Value::Null) => {}
        Some(Value::Object(cf)) => {
            let flag = |k: &str| {
                cf.get(k)
                    .and_then(Value::as_bool)
                    .ok_or_else(|| Error::Data(format!("sliding_scale_carry needs a boolean {k}")))
            };
            layer = layer.sliding_scale_carry_forward(
                flag("deficit")?,
                flag("credit")?,
                carry_years(cf)?,
            )?;
        }
        Some(_) => return Err(Error::Data("sliding_scale_carry must be an object".into())),
    }
    match m.get("swing") {
        None | Some(Value::Null) => {}
        Some(Value::Object(s)) => {
            let terms = LossSensitivePremium::new(
                float(s, "basic")?,
                float(s, "lcm")?,
                Some(float(s, "minimum")?),
                Some(float(s, "maximum")?),
            )?;
            layer = layer.swing_rated(terms)?;
        }
        Some(_) => return Err(Error::Data("swing must be an object".into())),
    }
    // A deal's deductions, after the premium and commission they read.
    if m.get("brokerage").is_some_and(|v| !v.is_null()) {
        layer = layer.brokerage(float(m, "brokerage")?)?;
    }
    match m.get("brokerage_scale") {
        None | Some(Value::Null) => {}
        Some(Value::Array(pairs)) => {
            let anchors = pairs
                .iter()
                .map(|p| match p.as_array().map(Vec::as_slice) {
                    Some([b, lr]) => Ok((
                        to_f64(b, "brokerage_scale")?,
                        to_f64(lr, "brokerage_scale")?,
                    )),
                    _ => Err(Error::Data(
                        "brokerage_scale must list [rate, loss_ratio] pairs".into(),
                    )),
                })
                .collect::<Result<Vec<_>>>()?;
            layer = layer.brokerage_scale(anchors)?;
        }
        Some(_) => return Err(Error::Data("brokerage_scale must be a list".into())),
    }
    match m.get("deductions") {
        None | Some(Value::Null) => {}
        Some(Value::Array(list)) => {
            for d in list {
                let d = object(d, "deduction")?;
                let label = d
                    .get("label")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::Data("a deduction's label must be a string".into()))?;
                let basis = match d.get("basis").and_then(Value::as_str) {
                    Some("premium") => ExpenseBasis::Premium,
                    Some("loss") => ExpenseBasis::Loss,
                    Some("fixed") => ExpenseBasis::Fixed,
                    other => {
                        return Err(Error::Data(format!(
                            "a deduction's basis must be premium, loss or fixed, not {other:?}"
                        )));
                    }
                };
                let mut deduction = Deduction::new(label, basis, float(d, "value")?)?;
                match d.get("inside_nmbf") {
                    None | Some(Value::Null | Value::Bool(true)) => {}
                    Some(Value::Bool(false)) => deduction = deduction.outside_nmbf(),
                    Some(_) => {
                        return Err(Error::Data("inside_nmbf must be a boolean".into()));
                    }
                }
                layer = layer.deduction(deduction)?;
            }
        }
        Some(_) => return Err(Error::Data("deductions must be a list".into())),
    }
    for (k, set) in [
        (
            "scales_before_annual_terms",
            Layer::scales_before_annual_terms as fn(Layer) -> Layer,
        ),
        (
            "brokerage_within_commission_range",
            Layer::brokerage_within_commission_range,
        ),
    ] {
        match m.get(k) {
            None | Some(Value::Null | Value::Bool(false)) => {}
            Some(Value::Bool(true)) => layer = set(layer),
            Some(_) => return Err(Error::Data(format!("{k} must be a boolean"))),
        }
    }
    match m.get("scope") {
        None | Some(Value::Null) => {}
        Some(Value::Object(sc)) => {
            let label = sc
                .get("label")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Data("a scope's label must be a string".into()))?;
            let values = sc
                .get("values")
                .and_then(Value::as_array)
                .and_then(|v| v.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
                .ok_or_else(|| Error::Data("a scope's values must be a list of strings".into()))?;
            layer = layer.scope(label, &values)?;
        }
        Some(_) => return Err(Error::Data("scope must be an object".into())),
    }
    match m.get("franchise") {
        None | Some(Value::Null | Value::Bool(false)) => {}
        Some(Value::Bool(true)) => layer = layer.franchise()?,
        Some(_) => return Err(Error::Data("franchise must be a boolean".into())),
    }
    match m.get("disappearing") {
        None | Some(Value::Null) => {}
        Some(v) => {
            let end = v
                .as_f64()
                .ok_or_else(|| Error::Data("disappearing must be a number".into()))?;
            layer = layer.disappearing(end)?;
        }
    }
    match m.get("nth_event") {
        None | Some(Value::Null) => {}
        Some(Value::Object(e)) => {
            let n = e
                .get("n")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| {
                    Error::Data("an nth-event cover's n must be a whole number".into())
                })?;
            layer = layer.nth_event(n, float(e, "threshold")?)?;
        }
        Some(_) => return Err(Error::Data("nth_event must be an object".into())),
    }
    match m.get("drop_down") {
        None | Some(Value::Null) => {}
        Some(Value::Object(d)) => {
            let underlying = d
                .get("underlying")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Data("a drop-down's underlying must be a string".into()))?;
            layer = layer.top_and_drop(underlying, float(d, "attachment")?)?;
        }
        Some(_) => return Err(Error::Data("drop_down must be an object".into())),
    }
    Ok(layer)
}

fn array<'a>(m: &'a Map<String, Value>, name: &str) -> Result<&'a Vec<Value>> {
    m.get(name)
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Data(format!("{name} must be a list")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LossSensitivePremium, simulate_events};
    use prospicio_prob::{Lognormal, Poisson};

    fn programme() -> Tower {
        Tower::inuring(vec![
            vec![
                Layer::quota_share("QS 30%", 0.3)
                    .unwrap()
                    .loss_corridor(1e6, 3e6, 0.5)
                    .unwrap()
                    .premium_rate(1.0, 2e7)
                    .unwrap()
                    .sliding_scale(vec![(0.35, 0.55), (0.3, 0.6), (0.2, 0.75)])
                    .unwrap()
                    .profit_commission(0.15, 0.35)
                    .unwrap()
                    .sliding_scale_carry_forward(true, true, Some(3))
                    .unwrap()
                    .profit_commission_carry_forward(None)
                    .unwrap(),
                Layer::surplus("surplus", 1e6, 4.0)
                    .unwrap()
                    .aggregate_limit(2e7)
                    .unwrap(),
            ],
            vec![
                Layer::xol("2x1", 2e6, 1e6)
                    .unwrap()
                    .share(0.6)
                    .unwrap()
                    .aggregate_deductible(5e5)
                    .unwrap()
                    .paid_reinstatements(3e5, vec![1.0, 0.5])
                    .unwrap()
                    .pro_rata_as_to_time()
                    .unwrap()
                    .ceding_commission(0.1)
                    .unwrap(),
                Layer::xol("free", 5e6, 3e6)
                    .unwrap()
                    .reinstatements(2)
                    .unwrap()
                    .swing_rated(
                        LossSensitivePremium::new(1e5, 1.25, Some(2e5), Some(2e6)).unwrap(),
                    )
                    .unwrap(),
            ],
            vec![Layer::stop_loss("SL", f64::INFINITY, 2e7).unwrap()],
        ])
        .unwrap()
    }

    #[test]
    fn round_trips_every_term() {
        let tower = programme();
        let text = tower.to_json();
        assert!(text.contains("\"inf\""));
        for key in [
            "sliding_scale",
            "profit_commission",
            "ceding_commission",
            "swing",
            "sliding_scale_carry",
            "profit_commission_carry",
        ] {
            assert!(text.contains(key), "{key}");
        }
        // A carry needs version 2; a tower without one stays version 1.
        assert!(text.contains("\"format_version\":2"));
        let plain = Tower::new(vec![Layer::xol("L", 1.0, 1.0).unwrap()]).unwrap();
        assert!(plain.to_json().contains("\"format_version\":1"));
        let back = Tower::from_json(&text).unwrap();
        assert_eq!(back, tower);
        assert_eq!(back.to_json(), text);
        // The loaded programme cedes the same, event by event.
        let events = simulate_events(
            &Poisson::new(3.0).unwrap(),
            &Lognormal::from_mean_cv(1e6, 2.0).unwrap(),
            500,
            3,
        )
        .unwrap();
        let si: Vec<f64> = (0..events.n_sims())
            .flat_map(|i| events.events(i).iter().map(|&x| 2.0 * x + 1e5))
            .collect();
        let events = events.with_sums_insured(si).unwrap().with_uniform_times();
        let a = tower.apply(&events).unwrap();
        let b = back.apply(&events).unwrap();
        for i in 0..a.n_sims() {
            assert_eq!(a.row(i).unwrap(), b.row(i).unwrap());
        }
    }

    #[test]
    fn a_deals_deductions_round_trip() {
        let layer = Layer::quota_share("QS", 1.0)
            .unwrap()
            .aggregate_limit(120.0)
            .unwrap()
            .premium_rate(1.0, 100.0)
            .unwrap()
            .sliding_scale(vec![(0.3, 0.5), (0.1, 0.9)])
            .unwrap()
            .brokerage_scale(vec![(0.01, 0.5), (0.03, 0.9)])
            .unwrap()
            .deduction(Deduction::premium("tax", 0.03).unwrap())
            .unwrap()
            .deduction(Deduction::loss("tpa", 0.02).unwrap())
            .unwrap()
            .deduction(Deduction::fixed("fronting", 1.5).unwrap().outside_nmbf())
            .unwrap()
            .scales_before_annual_terms()
            .brokerage_within_commission_range();
        let flat = Layer::xol("XL", 50.0, 50.0)
            .unwrap()
            .premium_rate(1.0, 20.0)
            .unwrap()
            .brokerage(0.1)
            .unwrap();
        let tower = Tower::new(vec![layer, flat]).unwrap();
        let text = tower.to_json();
        assert!(text.contains("\"format_version\":3"));
        for key in [
            "brokerage_scale",
            "\"brokerage\":",
            "deductions",
            "scales_before_annual_terms",
            "brokerage_within_commission_range",
            "\"inside_nmbf\":false",
        ] {
            assert!(text.contains(key), "{key}");
        }
        let back = Tower::from_json(&text).unwrap();
        assert_eq!(back, tower);
        assert_eq!(back.to_json(), text);
        let bad = text.replace("\"basis\":\"loss\"", "\"basis\":\"lots\"");
        assert!(Tower::from_json(&bad).is_err());
        let bad = text.replace(
            "\"scales_before_annual_terms\":true",
            "\"scales_before_annual_terms\":1",
        );
        assert!(Tower::from_json(&bad).is_err());
        let bad = text.replace("\"label\":\"tpa\"", "\"label\":\"tax\"");
        assert!(Tower::from_json(&bad).is_err());
    }

    #[test]
    fn a_deal_scale_round_trips() {
        let section = |name: &str, attachment: f64| {
            Layer::xol(name, 50.0, attachment)
                .unwrap()
                .premium_rate(1.0, 100.0)
                .unwrap()
        };
        let deal = crate::DealScale::new("deal", ["A", "B"])
            .unwrap()
            .sliding_scale(vec![(0.3, 0.5), (0.1, 0.9)])
            .unwrap()
            .carry_forward(true, true, Some(3))
            .unwrap()
            .brokerage_scale(vec![(0.01, 0.5), (0.03, 0.9)])
            .unwrap()
            .brokerage_within_commission_range();
        let tower = Tower::new(vec![section("A", 0.0), section("B", 50.0)])
            .unwrap()
            .deal_scale(deal)
            .unwrap();
        let text = tower.to_json();
        assert!(text.contains("\"format_version\":4") && text.contains("\"deals\":"));
        let back = Tower::from_json(&text).unwrap();
        assert_eq!(back, tower);
        assert_eq!(back.to_json(), text);
        // A flat deal brokerage, and a deal on a missing section.
        let flat = Tower::new(vec![section("A", 0.0), section("B", 50.0)])
            .unwrap()
            .deal_scale(
                crate::DealScale::new("d", ["A", "B"])
                    .unwrap()
                    .brokerage(0.02)
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(Tower::from_json(&flat.to_json()).unwrap(), flat);
        assert!(Tower::from_json(&text.replace("[\"A\",\"B\"]", "[\"A\",\"C\"]")).is_err());
        assert!(Tower::from_json(&text.replace("\"deals\":[", "\"deals\":[1,")).is_err());
    }

    #[test]
    fn the_limit_allocation_round_trips() {
        let layer = Layer::xol("L", 10.0, 5.0)
            .unwrap()
            .reinstatements(1)
            .unwrap()
            .allocation(LimitAllocation::ProRata)
            .unwrap();
        let tower = Tower::new(vec![layer]).unwrap();
        let json = tower.to_json();
        assert!(json.contains("\"allocation\":\"pro_rata\""));
        let back = Tower::from_json(&json).unwrap();
        assert_eq!(back.layers[0].allocation, LimitAllocation::ProRata);
        assert_eq!(back, tower);
        // Event order is the default and is not written; it reads back
        // from either spelling.
        let plain = Tower::new(vec![Layer::xol("L", 10.0, 5.0).unwrap()])
            .unwrap()
            .to_json();
        assert!(!plain.contains("allocation"));
        let spelled = plain.replace(
            "\"pro_rata_time\":false",
            "\"pro_rata_time\":false,\"allocation\":\"event_order\"",
        );
        assert_eq!(
            Tower::from_json(&spelled).unwrap().layers[0].allocation,
            LimitAllocation::EventOrder
        );
        let bad = plain.replace(
            "\"pro_rata_time\":false",
            "\"pro_rata_time\":false,\"allocation\":3",
        );
        assert!(Tower::from_json(&bad).is_err());
    }

    #[test]
    fn a_cover_basis_round_trips() {
        let plain = Tower::new(vec![Layer::xol("L", 10.0, 5.0).unwrap()]).unwrap();
        for basis in [CoverBasis::LossesOccurring, CoverBasis::RisksAttaching] {
            let tower = plain.clone().cover_basis(basis);
            let text = tower.to_json();
            assert!(text.contains("\"format_version\":5") && text.contains("\"cover_basis\":"));
            assert_eq!(Tower::from_json(&text).unwrap(), tower);
        }
        assert_eq!(
            Tower::from_json(&plain.to_json()).unwrap().cover_basis,
            None
        );
        let text = plain
            .clone()
            .cover_basis(CoverBasis::RisksAttaching)
            .to_json();
        let bad = text.replace("risks_attaching", "claims_made");
        assert!(Tower::from_json(&bad).is_err());
    }

    #[test]
    fn a_no_claims_bonus_round_trips() {
        let plain = Layer::xol("L", 10.0, 5.0)
            .unwrap()
            .premium_rate(0.1, 100.0)
            .unwrap();
        let bonus = plain.clone().no_claims_bonus(0.2, 3, 1.5).unwrap();
        let tower = Tower::new(vec![bonus]).unwrap();
        let text = tower.to_json();
        assert!(text.contains("\"format_version\":8") && text.contains("\"no_claims_bonus\":"));
        assert_eq!(Tower::from_json(&text).unwrap(), tower);
        let off = Tower::new(vec![plain]).unwrap().to_json();
        assert!(!off.contains("no_claims_bonus"));
        assert!(Tower::from_json(&text.replace("\"years\":3", "\"years\":0")).is_err());
        assert!(Tower::from_json(&text.replace("\"years\":3", "\"years\":1.5")).is_err());
    }

    #[test]
    fn a_disappearing_deductible_round_trips_at_version_10() {
        let d = Layer::xol("d", 300.0, 50.0)
            .unwrap()
            .disappearing(100.0)
            .unwrap();
        let t = Tower::new(vec![d]).unwrap();
        let text = t.to_json();
        assert!(text.contains("\"disappearing\":100") && text.contains("\"format_version\":10"));
        assert_eq!(Tower::from_json(&text).unwrap(), t);
    }

    #[test]
    fn franchise_nth_event_and_drop_down_round_trip() {
        let lower = Layer::xol("lower", 10.0, 10.0)
            .unwrap()
            .aggregate_limit(20.0)
            .unwrap();
        let top = Layer::xol("top", 10.0, 30.0)
            .unwrap()
            .top_and_drop("lower", 10.0)
            .unwrap();
        let f = Layer::xol("f", 5.0, 2.0).unwrap().franchise().unwrap();
        let second = Layer::xol("2nd", 10.0, 5.0)
            .unwrap()
            .nth_event(2, 5.0)
            .unwrap();
        let tower = Tower::new(vec![lower, top, f, second]).unwrap();
        let text = tower.to_json();
        assert!(text.contains("\"format_version\":9"));
        assert!(text.contains("\"franchise\":true") && text.contains("\"nth_event\":"));
        assert!(text.contains("\"drop_down\":"));
        assert_eq!(Tower::from_json(&text).unwrap(), tower);
        assert!(Tower::from_json(&text.replace("\"n\":2", "\"n\":0")).is_err());
        assert!(
            Tower::from_json(&text.replace("\"underlying\":\"lower\"", "\"underlying\":\"x\""))
                .is_err()
        );
        let plain = Tower::new(vec![Layer::xol("L", 1.0, 1.0).unwrap()])
            .unwrap()
            .to_json();
        assert!(!plain.contains("franchise") && !plain.contains("nth_event"));
    }

    #[test]
    fn a_scope_round_trips() {
        let plain = Layer::xol("L", 10.0, 5.0).unwrap();
        let scoped = plain.clone().scope("peril", &["ws", "fl"]).unwrap();
        let tower = Tower::new(vec![scoped, Layer::xol("M", 5.0, 20.0).unwrap()]).unwrap();
        let text = tower.to_json();
        assert!(text.contains("\"format_version\":7") && text.contains("\"scope\":"));
        assert_eq!(Tower::from_json(&text).unwrap(), tower);
        let off = Tower::new(vec![plain]).unwrap().to_json();
        assert!(!off.contains("scope"));
        assert!(
            Tower::from_json(&text.replace("\"values\":[\"ws\",\"fl\"]", "\"values\":[]")).is_err()
        );
        assert!(
            Tower::from_json(&text.replace("\"values\":[\"ws\",\"fl\"]", "\"values\":[1]"))
                .is_err()
        );
    }

    #[test]
    fn interlocking_round_trips() {
        let plain = Tower::new(vec![Layer::xol("L", 10.0, 5.0).unwrap()])
            .unwrap()
            .cover_basis(CoverBasis::RisksAttaching);
        let tower = plain.clone().interlocking(true);
        let text = tower.to_json();
        assert!(text.contains("\"format_version\":6") && text.contains("\"interlocking\":true"));
        assert_eq!(Tower::from_json(&text).unwrap(), tower);
        let off = plain.to_json();
        assert!(!off.contains("interlocking"));
        assert!(!Tower::from_json(&off).unwrap().interlocking);
        assert!(
            Tower::from_json(&text.replace("\"interlocking\":true", "\"interlocking\":1")).is_err()
        );
    }

    #[test]
    fn refuses_bad_documents() {
        let good = Tower::new(vec![Layer::xol("L", 1.0, 1.0).unwrap()])
            .unwrap()
            .to_json();
        assert!(Tower::from_json("not json").is_err());
        assert!(Tower::from_json(&good.replace("risk_rs.tower", "risk_rs.distribution")).is_err());
        assert!(
            Tower::from_json(&good.replace("\"format_version\":1", "\"format_version\":99"))
                .is_err()
        );
        assert!(Tower::from_json(&good.replace("\"loss\"", "\"cat\"")).is_err());
        // A term the builders refuse.
        assert!(Tower::from_json(&good.replace("\"share\":1.0", "\"share\":1.5")).is_err());
        // A document without a corridor (as all were before corridors)
        // loads with none; a corridor upside down is refused.
        assert!(!good.contains("loss_corridor"));
        assert_eq!(Tower::from_json(&good).unwrap().layers[0].corridor, None);
        let with = |c: &str| {
            good.replace(
                "\"pro_rata_time\":false",
                &format!("\"pro_rata_time\":false,\"loss_corridor\":{c}"),
            )
        };
        let ok = Tower::from_json(&with(r#"{"lower":1.0,"upper":2.0,"retained":1.0}"#)).unwrap();
        assert_eq!(ok.layers[0].corridor.unwrap().upper, 2.0);
        assert!(Tower::from_json(&with(r#"{"lower":2.0,"upper":1.0,"retained":1.0}"#)).is_err());
        assert!(Tower::from_json(&with("3")).is_err());
        // Contract terms: a sliding scale needs the premium; terms that do
        // not combine are refused; a malformed scale is refused.
        assert!(Tower::from_json(&with(r#"null,"sliding_scale":[[0.3,0.6]]"#)).is_err());
        let priced = good.replace("\"premium\":0.0", "\"premium\":1.0");
        let terms = |t: &str| {
            priced.replace(
                "\"pro_rata_time\":false",
                &format!("\"pro_rata_time\":false,{t}"),
            )
        };
        let slid = Tower::from_json(&terms(r#""sliding_scale":[[0.3,0.6],[0.2,0.7]]"#)).unwrap();
        assert!(slid.layers[0].commission.is_some());
        let swing = r#""swing":{"basic":0.0,"lcm":1.0,"minimum":0.0,"maximum":"inf"}"#;
        assert!(
            Tower::from_json(&terms(swing)).unwrap().layers[0]
                .swing
                .is_some()
        );
        assert!(
            Tower::from_json(&terms(&format!(r#""sliding_scale":[[0.3,0.6]],{swing}"#))).is_err()
        );
        assert!(Tower::from_json(&terms(r#""sliding_scale":[[0.3]]"#)).is_err());
        assert!(Tower::from_json(&terms(r#""profit_commission":{"share":0.2}"#)).is_err());
        assert!(Tower::from_json(&good.replace("\"stages\":[[", "\"stages\":[[],[")).is_err());
    }

    fn panel() -> Panel {
        Panel::new(vec![
            Reinsurer::new("Re A", 0.1 + 0.2, 1.0 / 3.0)
                .unwrap()
                .collateral(1e-300)
                .unwrap()
                .correlation(0.2)
                .unwrap(),
            Reinsurer::new("Re B", 0.0, 0.4).unwrap(),
        ])
        .unwrap()
        .line("Re B", "2x1", 0.7)
        .unwrap()
        .line("Re A", "free", 1.0)
        .unwrap()
        .line("Re A", "2x1", 0.3)
        .unwrap()
    }

    #[test]
    fn a_panel_round_trips_bit_for_bit() {
        let bits = |p: &Panel| -> Vec<u64> {
            p.reinsurers
                .iter()
                .flat_map(|r| [r.probability, r.recovery, r.collateral, r.correlation])
                .chain(p.lines.iter().map(|l| l.line))
                .chain(p.driver.iter().flatten().copied())
                .map(f64::to_bits)
                .collect()
        };
        let plain = panel();
        let text = plain.to_json();
        assert!(text.starts_with(r#"{"format":"risk_rs.panel","format_version":1,"#));
        assert!(!text.contains("driver"));
        let back = Panel::from_json(&text).unwrap();
        assert_eq!(back, plain);
        assert_eq!(bits(&back), bits(&plain));
        assert_eq!(back.to_json(), text);
        // Lines keep the order they were given in, across reinsurers.
        let layers: Vec<&str> = back.lines.iter().map(|l| l.layer.as_str()).collect();
        assert_eq!(layers, ["2x1", "free", "2x1"]);
        let driven = plain.driver(vec![0.1, -2.5, 1e300, 1.0 / 7.0]).unwrap();
        let back = Panel::from_json(&driven.to_json()).unwrap();
        assert_eq!(back, driven);
        assert_eq!(bits(&back), bits(&driven));
    }

    #[test]
    fn a_tower_carries_its_panel_at_version_11() {
        let tower = programme();
        let plain = tower.to_json();
        let text = tower.to_json_with_panel(&panel());
        assert!(text.contains("\"format_version\":11"));
        assert!(!plain.contains("panel") && plain.contains("\"format_version\":2"));
        let (back, read) = Tower::from_json_with_panel(&text).unwrap();
        assert_eq!(back, tower);
        assert_eq!(read, Some(panel()));
        assert_eq!(back.to_json_with_panel(&panel()), text);
        // The tower alone reads the same tower and leaves the panel out.
        assert_eq!(Tower::from_json(&text).unwrap(), tower);
        // A document without a panel gives none.
        assert_eq!(
            Tower::from_json_with_panel(&plain).unwrap(),
            (tower.clone(), None)
        );
        let null = plain.replacen('{', r#"{"panel":null,"#, 1);
        assert_eq!(Tower::from_json_with_panel(&null).unwrap().1, None);
        // The panel's keys are the same in both documents.
        let own: Value = serde_json::from_str(&panel().to_json()).unwrap();
        let doc: Value = serde_json::from_str(&text).unwrap();
        for key in ["reinsurers", "lines"] {
            assert_eq!(own[key], doc["panel"][key], "{key}");
        }
    }

    fn with_setoff() -> Panel {
        panel().setoff(
            Setoff::counterparty()
                .reinstatement_premiums()
                .no_claims_bonuses()
                .swing_premiums()
                .unpaid_premium("free", 0.1 + 0.2)
                .unwrap()
                .unpaid_premium("2x1", 1e-300)
                .unwrap()
                .swing_paid("2x1", 1.0 / 3.0)
                .unwrap(),
        )
    }

    #[test]
    fn a_set_off_round_trips_bit_for_bit_at_the_newer_versions() {
        let netted = with_setoff();
        let text = netted.to_json();
        assert!(text.starts_with(r#"{"format":"risk_rs.panel","format_version":2,"#));
        let back = Panel::from_json(&text).unwrap();
        assert_eq!(back, netted);
        assert_eq!(back.to_json(), text);
        let s = back.setoff.as_ref().unwrap();
        let bits: Vec<u64> = s
            .unpaid
            .iter()
            .chain(&s.swing_paid)
            .map(|(_, a)| a.to_bits())
            .collect();
        assert_eq!(
            bits,
            [0.1_f64 + 0.2, 1e-300, 1.0 / 3.0]
                .map(f64::to_bits)
                .to_vec()
        );
        // The kinds are listed in their own order, not the builders'.
        assert!(
            text.contains(
                r#""counts":["reinstatement_premium","swing_premium","no_claims_bonus"]"#
            )
        );
        let tower = programme();
        let doc = tower.to_json_with_panel(&netted);
        assert!(doc.contains("\"format_version\":12"));
        let (t, read) = Tower::from_json_with_panel(&doc).unwrap();
        assert_eq!((t, read), (tower.clone(), Some(netted.clone())));
        // A per-layer set-off counting nothing, and empty lists left out.
        let bare = panel().setoff(Setoff::per_layer());
        assert_eq!(Panel::from_json(&bare.to_json()).unwrap(), bare);
        let short = bare
            .to_json()
            .replace(r#""counts":[],"#, "")
            .replace(r#","swing_paid":[],"unpaid_premiums":[]"#, "");
        assert_ne!(short, bare.to_json());
        assert_eq!(Panel::from_json(&short).unwrap(), bare);
        // Without a set-off the versions stay 1 and 11.
        assert!(panel().to_json().contains("\"format_version\":1,"));
        assert!(
            tower
                .to_json_with_panel(&panel())
                .contains("\"format_version\":11")
        );
    }

    #[test]
    fn refuses_bad_set_offs() {
        let good = with_setoff().to_json();
        let bad = |from: &str, to: &str| {
            assert!(good.contains(from), "{from}");
            Panel::from_json(&good.replacen(from, to, 1))
        };
        assert!(bad("\"counterparty\"", "\"everything\"").is_err());
        assert!(bad("\"scope\":", "\"x\":").is_err());
        assert!(bad("\"no_claims_bonus\"", "\"premium\"").is_err());
        assert!(bad("\"no_claims_bonus\"", "1").is_err());
        assert!(bad("\"counts\":[", "\"counts\":3,\"x\":[").is_err());
        assert!(bad("\"amount\":0.30000000000000004", "\"amount\":-1.0").is_err());
        let free = r#""amount":0.30000000000000004,"layer":"free""#;
        assert!(bad(free, r#""amount":0.3,"layer":"""#).is_err());
        assert!(bad(free, r#""amount":0.3,"layer":"2x1""#).is_err());
        assert!(bad(free, r#""amount":0.3"#).is_err());
        assert!(bad(free, r#""amount":0.3,"layer":"free""#).is_ok());
        assert!(bad("\"setoff\":{", "\"setoff\":[],\"x\":{").is_err());
        // A set-off needs version 2: version 1 (an older writer) still
        // reads it, and this build reads up to version 3.
        assert!(bad("\"format_version\":2", "\"format_version\":1").is_ok());
        assert!(bad("\"format_version\":2", "\"format_version\":4").is_err());
    }

    #[test]
    fn a_factor_round_trips_bit_for_bit_at_the_newer_versions() {
        let tower = programme();
        for factor in [
            DefaultFactor::student_t(1.0 / 3.0).unwrap(),
            DefaultFactor::student_t(0.25).unwrap(),
            DefaultFactor::clayton(0.1 + 0.2).unwrap(),
            DefaultFactor::clayton(1e300).unwrap(),
        ] {
            let tailed = panel().factor(factor).unwrap();
            let text = tailed.to_json();
            // The keys are sorted, so "factor" comes before "format".
            assert!(text.starts_with(r#"{"factor":{"#), "{text}");
            assert!(text.contains(r#""format":"risk_rs.panel","format_version":3,"#));
            let back = Panel::from_json(&text).unwrap();
            assert_eq!(back, tailed);
            assert_eq!(back.to_json(), text);
            let bits = |f: DefaultFactor| match f {
                DefaultFactor::StudentT { df } => df.to_bits(),
                DefaultFactor::Clayton { theta } => theta.to_bits(),
                DefaultFactor::Gaussian => 0,
            };
            assert_eq!(bits(back.factor_model()), bits(factor));
            let doc = tower.to_json_with_panel(&tailed);
            assert!(doc.contains("\"format_version\":13"));
            let (t, read) = Tower::from_json_with_panel(&doc).unwrap();
            assert_eq!((t, read), (tower.clone(), Some(tailed.clone())));
            // With a set-off too, still at the same versions.
            let both = with_setoff().factor(factor).unwrap();
            assert!(both.to_json().contains("\"format_version\":3,"));
            assert!(
                tower
                    .to_json_with_panel(&both)
                    .contains("\"format_version\":13")
            );
            assert_eq!(Panel::from_json(&both.to_json()).unwrap(), both);
        }
        let t = panel()
            .factor(DefaultFactor::student_t(4.0).unwrap())
            .unwrap();
        assert!(
            t.to_json()
                .contains(r#""factor":{"df":4.0,"kind":"student_t"}"#)
        );
        let c = panel()
            .factor(DefaultFactor::clayton(2.0).unwrap())
            .unwrap();
        assert!(
            c.to_json()
                .contains(r#""factor":{"kind":"clayton","theta":2.0}"#)
        );
        // The Gaussian factor writes nothing, at the old versions, and reads
        // back from a missing, null or explicit factor.
        let gaussian = panel().factor(DefaultFactor::Gaussian).unwrap();
        let text = gaussian.to_json();
        assert_eq!(text, panel().to_json());
        assert!(!text.contains("factor") && text.contains("\"format_version\":1,"));
        assert!(
            tower
                .to_json_with_panel(&gaussian)
                .contains("\"format_version\":11")
        );
        for spelled in ["null", r#"{"kind":"gaussian"}"#] {
            let doc = text.replacen('{', &format!(r#"{{"factor":{spelled},"#), 1);
            assert_eq!(Panel::from_json(&doc).unwrap(), panel(), "{spelled}");
        }
    }

    #[test]
    fn refuses_bad_factors() {
        let good = panel()
            .factor(DefaultFactor::student_t(4.0).unwrap())
            .unwrap()
            .to_json();
        let bad = |from: &str, to: &str| {
            assert!(good.contains(from), "{from}");
            Panel::from_json(&good.replacen(from, to, 1))
        };
        assert!(bad("\"df\":4.0", "\"df\":0.0").is_err());
        assert!(bad("\"df\":4.0", "\"df\":0.1").is_err());
        assert!(bad("\"df\":4.0", "\"df\":0.24").is_err());
        assert!(bad("\"df\":4.0", "\"df\":1e-12").is_err());
        assert!(bad("\"df\":4.0", "\"df\":0.25").is_ok());
        assert!(bad("\"df\":4.0", "\"df\":-4.0").is_err());
        assert!(bad("\"df\":4.0", "\"df\":\"4\"").is_err());
        assert!(bad("\"df\":4.0", "\"nu\":4.0").is_err());
        assert!(bad("\"student_t\"", "\"clayton\"").is_err());
        assert!(bad("\"student_t\"", "\"gumbel\"").is_err());
        assert!(bad("\"factor\":{", "\"factor\":[],\"x\":{").is_err());
        let c = panel()
            .factor(DefaultFactor::clayton(2.0).unwrap())
            .unwrap()
            .to_json();
        for theta in ["0.0", "-1.0", "1e309"] {
            let doc = c.replacen("\"theta\":2.0", &format!("\"theta\":{theta}"), 1);
            assert!(Panel::from_json(&doc).is_err(), "{theta}");
        }
        // A factor is written at version 3; an older reader (version 2,
        // whose reader refuses any factor, or 1) refuses it for its
        // version, and this build refuses version 4.
        assert!(bad("\"format_version\":3", "\"format_version\":4").is_err());
    }

    #[test]
    fn a_panel_reads_missing_collateral_and_correlation_as_zero() {
        let text = r#"{"format":"risk_rs.panel","format_version":1,
            "reinsurers":[{"name":"Re A","probability":0.01,"recovery":0.5}],
            "lines":[{"reinsurer":"Re A","layer":"L","line":1.0}]}"#;
        let p = Panel::from_json(text).unwrap();
        let want = Panel::new(vec![Reinsurer::new("Re A", 0.01, 0.5).unwrap()])
            .unwrap()
            .line("Re A", "L", 1.0)
            .unwrap();
        assert_eq!(p, want);
    }

    #[test]
    fn refuses_bad_panels() {
        let good = panel().to_json();
        let bad = |from: &str, to: &str| {
            assert!(good.contains(from), "{from}");
            Panel::from_json(&good.replacen(from, to, 1))
        };
        assert!(Panel::from_json("[]").is_err());
        assert!(Panel::from_json(&programme().to_json()).is_err());
        assert!(bad("risk_rs.panel", "risk_rs.tower").is_err());
        assert!(bad("\"format_version\":1", "\"format_version\":4").is_err());
        assert!(bad("\"format_version\":1", "\"format_version\":0").is_err());
        assert!(bad("\"format_version\":1,", "").is_err());
        // Out of range for the builders.
        assert!(bad("\"probability\":0.0", "\"probability\":1.5").is_err());
        assert!(bad("\"recovery\":0.4", "\"recovery\":\"NaN\"").is_err());
        assert!(bad("\"correlation\":0.2", "\"correlation\":1.0").is_err());
        assert!(bad("\"collateral\":0.0", "\"collateral\":-1.0").is_err());
        assert!(bad("\"collateral\":0.0", "\"collateral\":\"inf\"").is_err());
        // Names: missing, empty, twice; a line to no reinsurer; a line twice.
        assert!(bad("\"name\":\"Re B\",", "").is_err());
        assert!(bad("\"name\":\"Re B\"", "\"name\":\"\"").is_err());
        assert!(bad("\"name\":\"Re B\"", "\"name\":\"Re A\"").is_err());
        assert!(bad("\"reinsurer\":\"Re B\"", "\"reinsurer\":\"Re C\"").is_err());
        assert!(bad("\"layer\":\"free\"", "\"layer\":\"2x1\"").is_err());
        assert!(bad("\"line\":0.7", "\"line\":0.0").is_err());
        assert!(bad("\"line\":0.7", "\"line\":1.5").is_err());
        assert!(bad("\"lines\":[", "\"lines\":3,\"x\":[").is_err());
        assert!(bad("\"reinsurers\":[", "\"reinsurers\":[],\"x\":[").is_err());
        // The driver: a list of finite values.
        assert!(good.ends_with('}'));
        let driven = |d: &str| {
            let at = good.len() - 1;
            Panel::from_json(&format!("{},\"driver\":{d}}}", &good[..at]))
        };
        assert!(driven("[1.0,2.0]").is_ok());
        assert!(driven("[1.0,\"inf\"]").is_err());
        assert!(driven("[]").is_err());
        assert!(driven("3").is_err());
        assert!(driven("[\"x\"]").is_err());
        // A factor this build does not read is refused, not ignored; a null
        // one is no factor.
        assert!(driven("null").is_ok());
        let factored = |f: &str| {
            let at = good.len() - 1;
            Panel::from_json(&format!("{},\"factor\":{f}}}", &good[..at]))
        };
        assert!(factored("null").is_ok());
        for f in [
            "{\"kind\":\"t\",\"degrees_of_freedom\":4.0}",
            "\"gaussian\"",
            "{}",
        ] {
            let err = factored(f).unwrap_err().to_string();
            assert!(err.contains("factor"), "{err}");
        }
        // In a tower's document, the panel must be an object.
        let tower = programme().to_json_with_panel(&panel());
        assert!(
            Tower::from_json_with_panel(&tower.replacen(
                "\"reinsurer\":\"Re A\"",
                "\"reinsurer\":\"Re C\"",
                1
            ))
            .is_err()
        );
        let at = tower.find("\"panel\":").unwrap();
        let no_object = format!("{}\"panel\":[],\"x\":{}", &tower[..at], &tower[at + 8..]);
        assert!(Tower::from_json_with_panel(&no_object).is_err());
        // A factor inside a tower's panel is refused too.
        let factored = format!(
            "{}\"panel\":{{\"factor\":{{\"kind\":\"t\"}},{}",
            &tower[..at],
            &tower[at + 9..]
        );
        let err = Tower::from_json_with_panel(&factored)
            .unwrap_err()
            .to_string();
        assert!(err.contains("factor"), "{err}");
        // A tower's own errors come first.
        assert!(
            Tower::from_json_with_panel(&tower.replace("risk_rs.tower", "risk_rs.panel")).is_err()
        );
    }
}
