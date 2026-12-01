//! Aggregate lane: the P&L ledger (`prospicio_aggregate::pnl`) for R's
//! `pnl.R`. R evaluates each leg on the source's values and hands the legs
//! over flat: a group index, a side, a label, a kind and `n` values each.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_aggregate::pnl::{
    Book, Expense, ExpenseBasis, Face, Group, LADDER, Layout, Ledger, Leg, LegKind, ProgramLayer,
    RatioRow, Role, RowKind, Source, derive_premium, occurrence_source, pnl_program,
    pnl_program_stated, round_premium, size_premium, snap, stack,
};

use crate::discrete::DiscreteDist;
use crate::reinsurance::{ReinsuranceTower, ReinsurerPanel};
use crate::{row_major, to_r};

/// A P&L ledger.
#[extendr]
pub(crate) struct PnlLedger {
    inner: Ledger,
}

fn kind_of(name: &str) -> Result<Option<LegKind>> {
    Ok(match name {
        "" => None,
        "premium" => Some(LegKind::Premium),
        "loss" => Some(LegKind::Loss),
        "expense" => Some(LegKind::Expense),
        "recovery" => Some(LegKind::Recovery),
        "commission" => Some(LegKind::Commission),
        other => {
            return Err(Error::Other(format!(
                "a leg's kind is premium, loss, expense, recovery or commission, not {other:?}"
            )));
        }
    })
}

fn na(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

#[extendr]
impl PnlLedger {
    /// `leg_values` holds each leg's `length(values)` values in turn;
    /// `leg_side` is "consideration" or "obligation"; `leg_group` counts
    /// from 1; an empty `margin_labels` entry means the default; a NaN
    /// `leg_step` leaves the leg on its own values.
    #[allow(clippy::too_many_arguments)]
    fn new(
        values: &[f64],
        probs: &[f64],
        group_labels: Vec<String>,
        group_roles: Vec<String>,
        margin_labels: Vec<String>,
        leg_group: &[f64],
        leg_side: Vec<String>,
        leg_label: Vec<String>,
        leg_kind: Vec<String>,
        leg_values: &[f64],
        leg_step: &[f64],
        name: &str,
        result_name: &str,
        span_label: Vec<String>,
        span_lo: &[f64],
        span_hi: &[f64],
        force_tower: bool,
    ) -> Result<Self> {
        let source = Source::new(values.to_vec(), probs.to_vec()).map_err(to_r)?;
        let n = values.len();
        let mut groups: Vec<Group> = Vec::with_capacity(group_labels.len());
        for (k, label) in group_labels.iter().enumerate() {
            let role = match group_roles[k].as_str() {
                "sell" => Role::Sell,
                "buy" => Role::Buy,
                other => {
                    return Err(Error::Other(format!(
                        "a group's role is sell or buy, not {other:?}"
                    )));
                }
            };
            let mut g = Group::new(label.clone(), role);
            if !margin_labels[k].is_empty() {
                g = g.margin_label(margin_labels[k].clone());
            }
            groups.push(g);
        }
        if leg_values.len() != leg_label.len() * n {
            return Err(Error::Other(
                "each leg needs one value per source value".into(),
            ));
        }
        for (i, label) in leg_label.iter().enumerate() {
            let gi = leg_group[i] as usize;
            if gi < 1 || gi > groups.len() {
                return Err(Error::Other(format!("leg {label:?} names no group")));
            }
            let mut leg = Leg::values(label.clone(), leg_values[i * n..(i + 1) * n].to_vec());
            if let Some(k) = kind_of(&leg_kind[i])? {
                leg = leg.kind(k);
            }
            if !leg_step[i].is_nan() {
                leg = leg.step(leg_step[i]);
            }
            let g = groups.remove(gi - 1);
            let g = if leg_side[i] == "consideration" {
                g.consideration(leg)
            } else {
                g.obligation(leg)
            };
            groups.insert(gi - 1, g);
        }
        let mut layout = Layout::new(name).result_name(result_name);
        for (k, label) in span_label.iter().enumerate() {
            layout = layout.span(label.clone(), span_lo[k] as usize, span_hi[k] as usize);
        }
        if force_tower {
            layout = layout.force_tower();
        }
        Ok(Self {
            inner: Ledger::new(&source, groups, layout).map_err(to_r)?,
        })
    }

    /// A book's ledger: expenses flattened to one term per entry, with
    /// `exp_index` (from 1) grouping the terms into legs and an empty
    /// `exp_label` leaving a leg unlabelled; `tower` is NULL or a
    /// `ReinsuranceTower`, `panel` NULL or a `ReinsurerPanel`; an empty
    /// label means the default.
    #[allow(clippy::too_many_arguments)]
    fn book(
        values: &[f64],
        probs: &[f64],
        name: &str,
        premium: f64,
        exp_index: &[f64],
        exp_basis: Vec<String>,
        exp_value: &[f64],
        exp_label: Vec<String>,
        premium_label: &str,
        loss_label: &str,
        step_label: &str,
        tower: Robj,
        face: &str,
        retro: &[f64],
        expense_at_mean: bool,
        panel: Robj,
    ) -> Result<Self> {
        let source = Source::new(values.to_vec(), probs.to_vec()).map_err(to_r)?;
        let mut book = make_book(
            name,
            premium,
            exp_index,
            &exp_basis,
            exp_value,
            &exp_label,
            [premium_label, loss_label, step_label],
            &panel,
        )?;
        if let [basic, lcm, minimum, maximum] = *retro {
            let given = |x: f64| (!x.is_nan()).then_some(x);
            book = book.retro(
                prospicio_aggregate::LossSensitivePremium::new(
                    basic,
                    lcm,
                    given(minimum),
                    given(maximum),
                )
                .map_err(to_r)?,
            );
        }
        if expense_at_mean {
            book = book.expense_at_expected_loss();
        }
        let face = face_of(face)?;
        let tower = tower_of(&tower)?;
        Ok(Self {
            inner: book
                .ledger(&source, tower.map(|t| &t.inner), face)
                .map_err(to_r)?,
        })
    }

    /// The reinsurer's ledger of one layer or deal of `tower` over the
    /// annual gross losses `(values, probs)` (`Tower::deal_ledger`).
    fn deal(values: &[f64], probs: &[f64], tower: Robj, layer: &str) -> Result<Self> {
        let source = Source::new(values.to_vec(), probs.to_vec()).map_err(to_r)?;
        let tower = tower_of(&tower)?
            .ok_or_else(|| Error::Other("tower must be a reinsurance_tower".into()))?;
        Ok(Self {
            inner: tower.inner.deal_ledger(&source, layer).map_err(to_r)?,
        })
    }

    /// A book's ledger with occurrence covers over the joint source
    /// `(gross, ceded, probs)`, the rest as `book`; `aggregate` is NULL or
    /// a `ReinsuranceTower`, `panel` NULL or a `ReinsurerPanel` (each
    /// reinsurer's line the same on every occurrence layer with a share).
    /// The R wrapper refuses a retro book, since no retro is passed here.
    #[allow(clippy::too_many_arguments)]
    fn book_occurrence(
        gross: &[f64],
        ceded: &[f64],
        probs: &[f64],
        name: &str,
        premium: f64,
        exp_index: &[f64],
        exp_basis: Vec<String>,
        exp_value: &[f64],
        exp_label: Vec<String>,
        premium_label: &str,
        loss_label: &str,
        step_label: &str,
        occurrence: Robj,
        aggregate: Robj,
        face: &str,
        expense_at_mean: bool,
        panel: Robj,
    ) -> Result<Self> {
        let joint = Source::joint(gross.to_vec(), ceded.to_vec(), probs.to_vec()).map_err(to_r)?;
        let mut book = make_book(
            name,
            premium,
            exp_index,
            &exp_basis,
            exp_value,
            &exp_label,
            [premium_label, loss_label, step_label],
            &panel,
        )?;
        if expense_at_mean {
            book = book.expense_at_expected_loss();
        }
        let face = face_of(face)?;
        let occurrence = tower_of(&occurrence)?
            .ok_or_else(|| Error::Other("occurrence must be a reinsurance_tower".into()))?;
        let aggregate = tower_of(&aggregate)?;
        Ok(Self {
            inner: book
                .occurrence_ledger(&joint, &occurrence.inner, aggregate.map(|t| &t.inner), face)
                .map_err(to_r)?,
        })
    }

    fn rows(&self) -> Vec<String> {
        self.inner.rows().iter().map(|r| r.label.clone()).collect()
    }

    fn result(&self) -> DiscreteDist {
        DiscreteDist {
            inner: self.inner.result().distribution().clone(),
        }
    }

    fn row(&self, label: &str) -> Result<DiscreteDist> {
        let r = self
            .inner
            .row(label)
            .ok_or_else(|| Error::Other(format!("no row labelled {label:?}")))?;
        if r.is_delta() {
            return Err(Error::Other(format!(
                "row {label:?} is a difference of two rows' statistics, with no distribution"
            )));
        }
        Ok(DiscreteDist {
            inner: r.distribution().clone(),
        })
    }

    fn is_stitched(&self) -> bool {
        self.inner.is_stitched()
    }

    /// A book's stitched peel of several occurrence layers (and the
    /// aggregate covers behind them), on a severity grid; `aggregate` is
    /// NULL or a `ReinsuranceTower`, `panel` NULL or a `ReinsurerPanel`
    /// (refused unless its bad debt is a fixed multiple of each layer's
    /// recovery). The R wrapper refuses a retro book.
    #[allow(clippy::too_many_arguments)]
    fn book_peel(
        frequency: Robj,
        step: f64,
        severity: &[f64],
        name: &str,
        premium: f64,
        exp_index: &[f64],
        exp_basis: Vec<String>,
        exp_value: &[f64],
        exp_label: Vec<String>,
        premium_label: &str,
        loss_label: &str,
        step_label: &str,
        occurrence: Robj,
        aggregate: Robj,
        face: &str,
        points: f64,
        panel: Robj,
    ) -> Result<Self> {
        let n = crate::aggregate::AnyCount::from_robj(&frequency)?;
        let severity = prospicio_prob::Grid::new(step, severity.to_vec()).map_err(to_r)?;
        let book = make_book(
            name,
            premium,
            exp_index,
            &exp_basis,
            exp_value,
            &exp_label,
            [premium_label, loss_label, step_label],
            &panel,
        )?;
        let face = face_of(face)?;
        let occurrence = tower_of(&occurrence)?
            .ok_or_else(|| Error::Other("occurrence must be a reinsurance_tower".into()))?;
        let aggregate = tower_of(&aggregate)?;
        Ok(Self {
            inner: book
                .occurrence_peel(
                    &n,
                    &severity,
                    &occurrence.inner,
                    aggregate.map(|t| &t.inner),
                    face,
                    points as usize,
                )
                .map_err(to_r)?,
        })
    }

    fn prob_eq_0(&self) -> f64 {
        self.inner.prob_eq_0()
    }

    fn is_tower(&self) -> bool {
        self.inner.is_tower()
    }

    /// `list(step, side, label, row, EX, SD, CV, Skew, k01, …, k99)`.
    fn sheet(&self) -> Result<List> {
        let rows = self.inner.rows();
        let mut names = vec!["step", "side", "label", "row", "EX", "SD", "CV", "Skew"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        let mut cols: Vec<Robj> = vec![
            rows.iter()
                .map(|r| r.step.clone())
                .collect::<Vec<_>>()
                .into(),
            rows.iter()
                .map(|r| r.side.name().to_string())
                .collect::<Vec<_>>()
                .into(),
            rows.iter()
                .map(|r| r.display.clone())
                .collect::<Vec<_>>()
                .into(),
            rows.iter()
                .map(|r| r.label.clone())
                .collect::<Vec<_>>()
                .into(),
            rows.iter()
                .map(|r| snap(r.mean()))
                .collect::<Vec<_>>()
                .into(),
            rows.iter().map(|r| snap(r.sd())).collect::<Vec<_>>().into(),
            rows.iter()
                .map(|r| na(r.cv().map(snap)))
                .collect::<Vec<_>>()
                .into(),
            rows.iter()
                .map(|r| na(r.skew().map(snap)))
                .collect::<Vec<_>>()
                .into(),
        ];
        // A stitched ledger has no common source, so no scenario columns.
        if !self.inner.is_stitched() {
            for q in LADDER {
                names.push(format!("k{:02.0}", q * 100.0));
                cols.push(self.inner.scenarios(q).map_err(to_r)?.into());
            }
        }
        List::from_names_and_values(names, cols)
    }

    /// `list(step, side, label, row, P01, …, P99)`.
    fn marginal(&self) -> Result<List> {
        let rows = self.inner.rows();
        let mut names = vec!["step", "side", "label", "row"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        let mut cols: Vec<Robj> = vec![
            rows.iter()
                .map(|r| r.step.clone())
                .collect::<Vec<_>>()
                .into(),
            rows.iter()
                .map(|r| r.side.name().to_string())
                .collect::<Vec<_>>()
                .into(),
            rows.iter()
                .map(|r| r.display.clone())
                .collect::<Vec<_>>()
                .into(),
            rows.iter()
                .map(|r| r.label.clone())
                .collect::<Vec<_>>()
                .into(),
        ];
        for q in LADDER {
            names.push(format!("P{:02.0}", q * 100.0));
            let col: Result<Vec<f64>> = rows
                .iter()
                .map(|r| r.quantile(q).map(snap).map_err(to_r))
                .collect();
            cols.push(col?.into());
        }
        List::from_names_and_values(names, cols)
    }

    fn card(&self) -> Result<List> {
        let card = self.inner.card().map_err(to_r)?;
        Ok(list!(
            step = card.iter().map(|r| r.step.clone()).collect::<Vec<_>>(),
            side = card.iter().map(|r| r.side.clone()).collect::<Vec<_>>(),
            EX = card.iter().map(|r| r.ex).collect::<Vec<_>>(),
            SD = card.iter().map(|r| r.sd).collect::<Vec<_>>(),
            CV = card.iter().map(|r| na(r.cv)).collect::<Vec<_>>(),
            Skew = card.iter().map(|r| na(r.skew)).collect::<Vec<_>>(),
            P01 = card.iter().map(|r| r.p01).collect::<Vec<_>>(),
            Median = card.iter().map(|r| r.median).collect::<Vec<_>>(),
            P99 = card.iter().map(|r| r.p99).collect::<Vec<_>>()
        ))
    }

    fn validation(&self) -> List {
        let v = self.inner.validation();
        list!(
            label = v.iter().map(|r| r.label.clone()).collect::<Vec<_>>(),
            EX = v.iter().map(|r| r.ex).collect::<Vec<_>>(),
            Est = v.iter().map(|r| r.est).collect::<Vec<_>>(),
            abs_err = v.iter().map(|r| r.abs_err).collect::<Vec<_>>(),
            rel_err = v.iter().map(|r| r.rel_err).collect::<Vec<_>>()
        )
    }

    fn ratios(&self) -> List {
        let r = self.inner.ratios();
        let col = |f: fn(&RatioRow) -> Option<f64>| r.iter().map(|r| na(f(r))).collect::<Vec<_>>();
        list!(
            step = r.iter().map(|r| r.step.clone()).collect::<Vec<_>>(),
            P = col(|r| Some(r.p)),
            L = col(|r| Some(r.l)),
            E = col(|r| Some(r.e)),
            M = col(|r| Some(r.m)),
            SD = col(|r| r.sd),
            LR = col(|r| r.lr),
            ER = col(|r| r.er),
            CR = col(|r| r.cr),
            E_LR = col(|r| r.e_lr),
            E_ER = col(|r| r.e_er),
            E_CR = col(|r| r.e_cr),
            P_share = col(|r| r.p_share),
            M_share = col(|r| r.m_share)
        )
    }

    /// `c(EX, SD, CV, Skew, P01, …, P99)` of the result, NA where undefined.
    fn result_stats(&self) -> Result<Vec<f64>> {
        let s = self.inner.result_stats().map_err(to_r)?;
        let mut out = vec![s.ex, s.sd, na(s.cv), na(s.skew)];
        out.extend(s.ladder);
        Ok(out)
    }

    fn legs(&self) -> List {
        let legs: Vec<_> = self
            .inner
            .rows()
            .iter()
            .filter(|r| matches!(r.kind, RowKind::Leg { .. }))
            .collect();
        list!(
            step = legs.iter().map(|r| r.step.clone()).collect::<Vec<_>>(),
            side = legs
                .iter()
                .map(|r| r.side.name().to_string())
                .collect::<Vec<_>>(),
            label = legs.iter().map(|r| r.label.clone()).collect::<Vec<_>>(),
            kind = legs
                .iter()
                .map(|r| r.leg_kind.map_or(String::new(), |k| k.name().to_string()))
                .collect::<Vec<_>>(),
            EX = legs.iter().map(|r| r.mean()).collect::<Vec<_>>(),
            SD = legs.iter().map(|r| snap(r.sd())).collect::<Vec<_>>()
        )
    }
}

/// The gross premium that leaves `technical` after the expenses (flattened
/// as in `PnlLedger::book`).
#[extendr]
fn pnl_derive_premium(
    technical: f64,
    exp_index: &[f64],
    exp_basis: Vec<String>,
    exp_value: &[f64],
    exp_label: Vec<String>,
) -> Result<f64> {
    let e = expenses(exp_index, &exp_basis, exp_value, &exp_label)?;
    derive_premium(technical, &e).map_err(to_r)
}

/// `pnl_program`'s ladder: `list(premium, technical, deposits, rates,
/// ceded_premium)`; a NaN `stated` means the ladder prices the layer, a
/// rate is NaN for a stated layer, and a non-NaN `stated_premium` prices an
/// engine that states its own premium (`net_loss` is then unused).
#[allow(clippy::too_many_arguments)]
#[extendr]
fn pnl_program_rust(
    net_loss: f64,
    net_combined_ratio: f64,
    expense_ratio: f64,
    ceded_loss: &[f64],
    share: &[f64],
    combined_ratio: &[f64],
    stated: &[f64],
    aggregate: &[f64],
    stated_premium: f64,
) -> Result<List> {
    let layers: Vec<ProgramLayer> = (0..share.len())
        .map(|j| ProgramLayer {
            ceded_loss: ceded_loss[j],
            share: share[j],
            combined_ratio: combined_ratio[j],
            stated: (!stated[j].is_nan()).then_some(stated[j]),
            aggregate: aggregate[j] != 0.0,
        })
        .collect();
    let p = if stated_premium.is_nan() {
        pnl_program(net_loss, net_combined_ratio, expense_ratio, &layers)
    } else {
        pnl_program_stated(stated_premium, expense_ratio, &layers)
    }
    .map_err(to_r)?;
    let rates: Vec<f64> = p.rates.iter().map(|r| r.unwrap_or(f64::NAN)).collect();
    Ok(list!(
        premium = p.premium,
        technical = p.technical,
        deposits = p.deposits,
        rates = rates,
        ceded_premium = p.ceded_premium
    ))
}

/// A premium sized from a loss ratio, rounded as aggregate writes one.
#[extendr]
fn size_premium_rust(expected_loss: f64, loss_ratio: f64) -> Result<f64> {
    size_premium(expected_loss, loss_ratio).map_err(to_r)
}

/// A premium rounded as aggregate writes one.
#[extendr]
fn round_premium_rust(premium: f64) -> f64 {
    round_premium(premium)
}

/// The joint source of the annual gross and occurrence-ceded loss:
/// `list(gross, ceded, probs)`.
#[extendr]
fn pnl_occurrence_source(
    frequency: Robj,
    step: f64,
    probs: &[f64],
    occurrence: Robj,
    points_a: f64,
    points_b: f64,
) -> Result<List> {
    let n = crate::aggregate::AnyCount::from_robj(&frequency)?;
    let severity = prospicio_prob::Grid::new(step, probs.to_vec()).map_err(to_r)?;
    let tower = tower_of(&occurrence)?
        .ok_or_else(|| Error::Other("occurrence must be a reinsurance_tower".into()))?;
    let (source, _) = occurrence_source(
        &n,
        &severity,
        &tower.inner,
        [points_a as usize, points_b as usize],
    )
    .map_err(to_r)?;
    Ok(list!(
        gross = source.values().to_vec(),
        ceded = source.second().unwrap_or_default().to_vec(),
        probs = source.probs().to_vec()
    ))
}

/// `stack` over a named list of ledgers: each ledger's result statistics,
/// then one row per impact (`target` less `base`), as `ledger_stack()`'s
/// `label` and a row-major `n` by 13 block of `EX`, `SD`, `CV`, `Skew`
/// and `P01` to `P99`, NA where undefined.
#[extendr]
fn pnl_stack_rust(
    ledgers: List,
    impact_labels: Vec<String>,
    impact_targets: Vec<String>,
    impact_bases: Vec<String>,
) -> Result<List> {
    let mut held: Vec<(String, &PnlLedger)> = Vec::with_capacity(ledgers.len());
    for (name, robj) in ledgers.iter() {
        let ptr = robj
            .dollar("ptr")
            .map_err(|_| Error::Other(format!("ledger {name:?} is not a pnl_ledger")))?;
        let ledger = <&PnlLedger>::try_from(&ptr)
            .map_err(|_| Error::Other(format!("ledger {name:?} is not a pnl_ledger")))?;
        held.push((name.to_string(), ledger));
    }
    let refs: Vec<(&str, &Ledger)> = held.iter().map(|(k, l)| (k.as_str(), &l.inner)).collect();
    let impacts: Vec<(&str, &str, &str)> = impact_labels
        .iter()
        .zip(&impact_targets)
        .zip(&impact_bases)
        .map(|((a, b), c)| (a.as_str(), b.as_str(), c.as_str()))
        .collect();
    let rows = stack(&refs, &impacts).map_err(to_r)?;
    let mut values = Vec::with_capacity(rows.len() * (4 + LADDER.len()));
    for (_, s) in &rows {
        values.extend([s.ex, s.sd, na(s.cv), na(s.skew)]);
        values.extend(s.ladder);
    }
    Ok(list!(
        label = rows.iter().map(|(l, _)| l.clone()).collect::<Vec<_>>(),
        values = row_major(&values, 4 + LADDER.len())
    ))
}

fn tower_of(tower: &Robj) -> Result<Option<&ReinsuranceTower>> {
    if tower.is_null() {
        return Ok(None);
    }
    <&ReinsuranceTower>::try_from(tower)
        .map(Some)
        .map_err(|_| Error::Other("tower must be a reinsurance_tower".into()))
}

fn face_of(face: &str) -> Result<Face> {
    Face::from_name(face).ok_or_else(|| crate::unknown_name("face", face, Face::NAMES))
}

/// A book from flattened expenses and a panel, NULL or a
/// `ReinsurerPanel`; an empty label means the default.
#[allow(clippy::too_many_arguments)]
fn make_book(
    name: &str,
    premium: f64,
    exp_index: &[f64],
    exp_basis: &[String],
    exp_value: &[f64],
    exp_label: &[String],
    labels: [&str; 3],
    panel: &Robj,
) -> Result<Book> {
    let mut book = Book::new(name, premium);
    if !panel.is_null() {
        let panel = <&ReinsurerPanel>::try_from(panel)
            .map_err(|_| Error::Other("panel must be a reinsurer_panel".into()))?;
        book = book.panel(panel.inner.clone());
    }
    for e in expenses(exp_index, exp_basis, exp_value, exp_label)? {
        book = book.expense(e);
    }
    let [premium_label, loss_label, step_label] = labels;
    if !premium_label.is_empty() {
        book = book.premium_label(premium_label);
    }
    if !loss_label.is_empty() {
        book = book.loss_label(loss_label);
    }
    if !step_label.is_empty() {
        book = book.step_label(step_label);
    }
    Ok(book)
}

/// Expense legs from flattened terms.
fn expenses(
    index: &[f64],
    basis: &[String],
    value: &[f64],
    label: &[String],
) -> Result<Vec<Expense>> {
    let mut out: Vec<Expense> = Vec::new();
    for (k, &i) in index.iter().enumerate() {
        let b = match basis[k].as_str() {
            "fixed" => ExpenseBasis::Fixed,
            "premium" => ExpenseBasis::Premium,
            "loss" => ExpenseBasis::Loss,
            other => {
                return Err(Error::Other(format!(
                    "an expense basis is fixed, premium or loss, not {other:?}"
                )));
            }
        };
        let i = i as usize;
        if i == out.len() + 1 {
            let mut e = Expense::new(b, value[k]);
            if !label[k].is_empty() {
                e = e.label(label[k].clone());
            }
            out.push(e);
        } else if i == out.len() && i > 0 {
            let last = out.pop().unwrap();
            out.push(last.and(b, value[k]));
        } else {
            return Err(Error::Other(
                "expense indices must run 1, 2, … in order".into(),
            ));
        }
    }
    Ok(out)
}

extendr_module! {
    mod pnl;
    impl PnlLedger;
    fn pnl_derive_premium;
    fn pnl_occurrence_source;
    fn pnl_program_rust;
    fn pnl_stack_rust;
    fn size_premium_rust;
    fn round_premium_rust;
}
