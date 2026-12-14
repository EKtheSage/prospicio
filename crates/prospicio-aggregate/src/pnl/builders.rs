//! Builders: the ledger of a book (premium less its annual loss and
//! expenses) and of the annual covers it buys, as `aggregate`'s `pnl` and
//! `xpnl` builders over an aggregate (annual) program
//! (`docs/design/pnl.md`, PR 4).
//!
//! A [`Book`] is the seller: its premium, its expenses and the labels of
//! its legs. [`Book::ledger`] lays it out over a source of annual gross
//! losses in one of three [`Face`]s:
//!
//! - [`Face::Consolidated`], `pnl`: one group, the net position. Without a
//!   tower it is premium less loss less expenses over the gross; with one,
//!   net premium (gross less the ceded premiums) less the net loss less the
//!   commission received (booked as a negative obligation) less expenses,
//!   over the net loss at each atom. A loss-basis expense books as its
//!   rate times the atom's gross loss, so the margin is the walk's net
//!   margin atom by atom ([`Book::expense_at_expected_loss`] books it at
//!   the expected gross loss instead).
//! - [`Face::Walk`], `xpnl`: the gross book, then one buy group per stage
//!   of the tower, every leg a function of the gross loss, with the
//!   running net and the covers' total impact. Without a tower it is the
//!   gross book alone as a one-step walk.
//! - [`Face::PeelTopDown`] and [`Face::PeelBottomUp`], `xpnl ... peel`:
//!   the walk with one buy group per layer (the highest first, or the
//!   lowest, within each stage) and an `All aggregate` subtotal.
//!
//! Every layer's terms are taken at the annual total, as
//! [`Tower::on_annual_grid`] does: its ceded loss after its aggregate
//! deductible, limit and corridor, at its share. Its premium (swing rated,
//! or fixed), flat commission, sliding-scale commission and profit
//! commission are legs at each atom, from the layer's own functions at its
//! annual ceded loss. Reinstatement premiums are not booked; a layer with
//! them is refused, and its legs can be written by hand with [`Leg::of`].
//! [`pnl_program`] prices the book and its covers from target combined
//! ratios.

use prospicio_core::{Error, Result};

use super::{Group, Layout, Ledger, Leg, LegKind, Marginal, Role, RowKind, Side, Source};
use crate::bivariate::{BivariateReport, JointGrid, fft_bivariate};
use crate::reinsurance::{Commission, DefaultFactor, Layer, LossSensitivePremium, Panel, Tower};
use prospicio_math::special::{bivariate_norm_cdf, norm_cdf, norm_quantile};
use prospicio_prob::{Counting, Grid};

/// What an expense is a fraction of, `aggregate`'s expense bases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpenseBasis {
    /// An amount.
    Fixed,
    /// A fraction of the gross premium.
    Premium,
    /// A fraction of the gross loss: loss adjustment expense, stochastic
    /// where the gross loss is on the source.
    Loss,
}

impl ExpenseBasis {
    /// `fixed`, `premium` or `loss`.
    pub fn name(self) -> &'static str {
        match self {
            ExpenseBasis::Fixed => "fixed",
            ExpenseBasis::Premium => "premium",
            ExpenseBasis::Loss => "loss",
        }
    }
}

/// One expense leg: one or more terms (`aggregate`'s terms joined by
/// `and`), with an optional label.
///
/// Unlabelled, a book's only expense is the leg `expense`; with several, a
/// single-basis one is `<basis> expense` and a mixed one `expense`, with
/// `(2)`, `(3)` … added to a name already taken.
#[derive(Debug, Clone, PartialEq)]
pub struct Expense {
    /// The leg's label, if given.
    pub label: Option<String>,
    /// The terms: a basis and an amount or rate.
    pub terms: Vec<(ExpenseBasis, f64)>,
}

impl Expense {
    /// An expense of one term.
    pub fn new(basis: ExpenseBasis, value: f64) -> Self {
        Self {
            label: None,
            terms: vec![(basis, value)],
        }
    }

    /// A fixed amount.
    pub fn fixed(amount: f64) -> Self {
        Self::new(ExpenseBasis::Fixed, amount)
    }

    /// A fraction of the gross premium.
    pub fn premium(rate: f64) -> Self {
        Self::new(ExpenseBasis::Premium, rate)
    }

    /// A fraction of the gross loss.
    pub fn loss(rate: f64) -> Self {
        Self::new(ExpenseBasis::Loss, rate)
    }

    /// Adds a term to the same leg.
    pub fn and(mut self, basis: ExpenseBasis, value: f64) -> Self {
        self.terms.push((basis, value));
        self
    }

    /// Labels the leg.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// `(fixed amount plus premium share, loss rate)` at gross premium
    /// `premium`.
    fn split(&self, premium: f64) -> (f64, f64) {
        let (mut scalar, mut rate) = (0.0, 0.0);
        for &(basis, v) in &self.terms {
            match basis {
                ExpenseBasis::Fixed => scalar += v,
                ExpenseBasis::Premium => scalar += v * premium,
                ExpenseBasis::Loss => rate += v,
            }
        }
        (scalar, rate)
    }

    fn default_name(&self) -> String {
        let first = self.terms[0].0;
        if self.terms.iter().all(|(b, _)| *b == first) {
            format!("{} expense", first.name())
        } else {
            "expense".into()
        }
    }
}

/// The gross premium whose own expenses leave the technical premium
/// `technical`, `aggregate`'s `derive premium`: `(T + F) / (1 − r)` with
/// `F` the fixed amounts and `r` the premium rates of every expense.
///
/// ```
/// use prospicio_aggregate::pnl::{Expense, derive_premium};
///
/// // 10% of premium and 1 fixed leave 5: (5 + 1) / 0.9.
/// let p = derive_premium(5.0, &[Expense::premium(0.1), Expense::fixed(1.0)]).unwrap();
/// assert!((p - 6.0 / 0.9).abs() < 1e-12);
/// ```
///
/// # Errors
///
/// A loss-basis term (the loss is not known in advance), premium rates
/// totalling 1 or more, or a value that is not finite.
pub fn derive_premium(technical: f64, expenses: &[Expense]) -> Result<f64> {
    let (mut fixed, mut rate) = (0.0, 0.0);
    for e in expenses {
        for &(basis, v) in &e.terms {
            if !v.is_finite() {
                return Err(Error::Data(format!(
                    "an expense term must be finite, not {v}"
                )));
            }
            match basis {
                ExpenseBasis::Fixed => fixed += v,
                ExpenseBasis::Premium => rate += v,
                ExpenseBasis::Loss => {
                    return Err(Error::Data(
                        "a premium cannot be grossed up for a loss-basis expense; use fixed or \
                         premium expenses"
                            .into(),
                    ));
                }
            }
        }
    }
    if rate >= 1.0 {
        return Err(Error::Data(format!(
            "the premium expense rates total {rate}, at or above 1; no premium covers them"
        )));
    }
    Ok((technical + fixed) / (1.0 - rate))
}

/// A premium rounded as `aggregate` writes one: to whole units above 100,
/// to cents at or below it, ties to even (Python's `round`).
///
/// ```
/// use prospicio_aggregate::pnl::round_premium;
///
/// assert_eq!(round_premium(714.12), 714.0);
/// assert_eq!(round_premium(16.285), 16.29);
/// assert_eq!(round_premium(146.5), 146.0);
/// ```
pub fn round_premium(premium: f64) -> f64 {
    if premium > 100.0 {
        premium.round_ties_even()
    } else {
        // Formatting rounds the exact binary value to cents, ties to even,
        // as Python's round(x, 2).
        format!("{premium:.2}").parse().unwrap_or(premium)
    }
}

/// The premium sized from a target loss ratio, `aggregate`'s
/// `pnl_program` without the ladder: the expected loss over `loss_ratio`,
/// rounded by [`round_premium`].
///
/// # Errors
///
/// An expected loss or loss ratio that is not positive and finite.
pub fn size_premium(expected_loss: f64, loss_ratio: f64) -> Result<f64> {
    if !(expected_loss.is_finite() && expected_loss > 0.0) {
        return Err(Error::Data(format!(
            "a premium is sized from a positive expected loss, not {expected_loss}"
        )));
    }
    if !(loss_ratio.is_finite() && loss_ratio > 0.0) {
        return Err(Error::Data(format!(
            "the loss ratio must be positive and finite, not {loss_ratio}"
        )));
    }
    Ok(round_premium(expected_loss / loss_ratio))
}

/// One layer of [`pnl_program`]: its expected ceded loss at its placed
/// share, the share, its target combined ratio (expected ceded loss over
/// ceded premium), its premium if the contract already states one (in
/// currency, at the placed share), which the ladder then keeps, and whether
/// it is on the aggregate tier (which inures behind the occurrence tier, so
/// its rate is quoted on the gross premium less the occurrence premiums).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgramLayer {
    /// Expected ceded loss, at the placed share.
    pub ceded_loss: f64,
    /// The placed share, in `(0, 1]`.
    pub share: f64,
    /// Target combined ratio: expected ceded loss over ceded premium.
    pub combined_ratio: f64,
    /// A premium the contract already states, at the placed share.
    pub stated: Option<f64>,
    /// On the aggregate tier rather than the occurrence tier.
    pub aggregate: bool,
}

impl ProgramLayer {
    /// An occurrence layer the ladder prices.
    pub fn occurrence(ceded_loss: f64, share: f64, combined_ratio: f64) -> Self {
        Self {
            ceded_loss,
            share,
            combined_ratio,
            stated: None,
            aggregate: false,
        }
    }

    /// An aggregate layer the ladder prices.
    pub fn aggregate(ceded_loss: f64, share: f64, combined_ratio: f64) -> Self {
        Self {
            aggregate: true,
            ..Self::occurrence(ceded_loss, share, combined_ratio)
        }
    }

    /// The layer with a premium its contract states (at the placed share),
    /// which the ladder keeps.
    pub fn stated(mut self, premium: f64) -> Self {
        self.stated = Some(premium);
        self
    }
}

/// What [`pnl_program`] prices: the gross premium to book and each layer's
/// deposit at 100% placement, and the same as a rate.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    /// The gross premium, rounded by [`round_premium`] (unrounded when an
    /// engine's stated premium is only grossed up, `aggregate`'s `derive
    /// premium`).
    pub premium: f64,
    /// The technical premium before expenses: the net technical premium
    /// plus the ceded premiums.
    pub technical: f64,
    /// Each layer's deposit at 100% placement (a stated premium over its
    /// share).
    pub deposits: Vec<f64>,
    /// Each ladder-priced layer's deposit respelled as a rate, to eight
    /// significant figures, `aggregate`'s `premium_style='rate'`: on the
    /// booked premium for an occurrence layer, on the booked premium less
    /// the occurrence premiums for an aggregate one (each resolved from its
    /// rate). `None` for a layer that states its premium.
    pub rates: Vec<Option<f64>>,
    /// The ceded premium of all layers, at their shares.
    pub ceded_premium: f64,
}

/// The premium ladder of `aggregate`'s `pnl_program`, as numbers: price
/// the net book at `net_combined_ratio` and each layer at its own, then
/// gross up once for a premium-basis `expense_ratio`.
///
/// With `E_net` the expected net loss and `E_j` layer `j`'s expected ceded
/// loss at share `s_j`: the net technical premium `T_net = E_net / c_net`,
/// each layer's deposit `d_j = round(E_j / c_j / s_j)` (quoted at 100%, as
/// a contract states it), the technical premium `TP = T_net + Σ s_j d_j`,
/// and the booked premium `P = round(TP / (1 − ER))`. The book's own
/// margin is then `(1 − c_net) T_net` whatever the cover costs. Layers
/// stating their own premium keep it. Each priced deposit is also given as
/// a rate ([`Program::rates`]). An engine that states its own technical
/// premium is priced by [`pnl_program_stated`]. `aggregate` writes the
/// result as DecL.
///
/// ```
/// use prospicio_aggregate::pnl::{ProgramLayer, pnl_program};
///
/// let layer = ProgramLayer::occurrence(86.0, 1.0, 0.6);
/// let p = pnl_program(406.0, 0.9, 0.25, &[layer]).unwrap();
/// assert_eq!(p.deposits, vec![143.0]); // 86 / 0.6, rounded
/// // (406 / 0.9 + 143) / (1 − 0.25) = 792.15, booked as 792.
/// assert_eq!(p.premium, 792.0);
/// assert_eq!(p.rates, vec![Some(0.18055556)]); // 143 / 792
/// ```
///
/// # Errors
///
/// A ratio that is not positive and finite, an expense ratio outside
/// `[0, 1)`, a share outside `(0, 1]`, or a rate that cannot be quoted (a
/// subject premium at or below zero).
pub fn pnl_program(
    net_loss: f64,
    net_combined_ratio: f64,
    expense_ratio: f64,
    layers: &[ProgramLayer],
) -> Result<Program> {
    positive("the net combined ratio", net_combined_ratio)?;
    positive("the expected net loss", net_loss)?;
    ladder(
        Some(net_loss / net_combined_ratio),
        None,
        expense_ratio,
        layers,
    )
}

/// The premium ladder for an engine that states its own technical premium
/// `stated` (`aggregate`'s `premium at lr` exposure): the stated premium
/// takes the net book's place, so `TP = stated + Σ s_j d_j` and `P =
/// round(TP / (1 − ER))`. With no layer to pay for, the premium is the
/// stated one grossed up and left unrounded, as `aggregate`'s `derive
/// premium`.
///
/// ```
/// use prospicio_aggregate::pnl::pnl_program_stated;
///
/// let p = pnl_program_stated(1000.0, 0.25, &[]).unwrap();
/// assert!((p.premium - 1000.0 / 0.75).abs() < 1e-12);
/// ```
///
/// # Errors
///
/// As [`pnl_program`], and a stated premium that is not positive.
pub fn pnl_program_stated(
    stated: f64,
    expense_ratio: f64,
    layers: &[ProgramLayer],
) -> Result<Program> {
    positive("the stated technical premium", stated)?;
    ladder(None, Some(stated), expense_ratio, layers)
}

fn positive(name: &str, v: f64) -> Result<()> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(Error::Data(format!(
            "{name} must be positive and finite, not {v}"
        )))
    }
}

/// A number to eight significant figures, as Python's `f"{x:.8g}"`.
fn eight_figures(x: f64) -> f64 {
    format!("{x:.7e}").parse().unwrap_or(x)
}

fn ladder(
    net_technical: Option<f64>,
    stated: Option<f64>,
    expense_ratio: f64,
    layers: &[ProgramLayer],
) -> Result<Program> {
    let mut deposits = Vec::with_capacity(layers.len());
    let mut ceded_premium = 0.0;
    for l in layers {
        if !(l.share > 0.0 && l.share <= 1.0) {
            return Err(Error::Data(format!(
                "a layer's share is in (0, 1], not {}",
                l.share
            )));
        }
        match l.stated {
            Some(p) => {
                ceded_premium += p;
                deposits.push(p / l.share);
            }
            None => {
                positive("a layer's combined ratio", l.combined_ratio)?;
                let d = round_premium(l.ceded_loss / l.combined_ratio / l.share);
                ceded_premium += l.share * d;
                deposits.push(d);
            }
        }
    }
    let expenses = [Expense::premium(expense_ratio)];
    let (technical, premium) = match (net_technical, stated) {
        (Some(t), _) => {
            let technical = t + ceded_premium;
            (
                technical,
                round_premium(derive_premium(technical, &expenses)?),
            )
        }
        (None, Some(s)) if ceded_premium == 0.0 => (s, derive_premium(s, &expenses)?),
        (None, Some(s)) => {
            let technical = s + ceded_premium;
            (
                technical,
                round_premium(derive_premium(technical, &expenses)?),
            )
        }
        (None, None) => unreachable!("the ladder needs a net or a stated premium"),
    };
    // The rate respelling: occurrence rates on the booked premium, then
    // aggregate rates on it less the occurrence premiums as they resolve.
    let mut rates = vec![None; layers.len()];
    let mut base = premium;
    for tier in [false, true] {
        let mut resolved = 0.0;
        for (j, l) in layers.iter().enumerate() {
            if l.aggregate != tier {
                continue;
            }
            match l.stated {
                Some(p) => resolved += p,
                None => {
                    if base <= 0.0 {
                        return Err(Error::Data(format!(
                            "layer {} cannot be quoted as a rate: its subject premium is {base}",
                            j + 1
                        )));
                    }
                    let rate = eight_figures(deposits[j] / base);
                    resolved += l.share * rate * base;
                    rates[j] = Some(rate);
                }
            }
        }
        base -= resolved;
    }
    Ok(Program {
        premium,
        technical,
        deposits,
        rates,
        ceded_premium,
    })
}

/// How [`Book::ledger`] lays the book and its covers out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Face {
    /// One group, the net position (`aggregate`'s `pnl`).
    Consolidated,
    /// The gross book, then one group per stage of the tower (`xpnl`).
    Walk,
    /// The gross book, then one group per layer, the highest first within
    /// each stage (`xpnl ... peel top-down`).
    PeelTopDown,
    /// The gross book, then one group per layer, the lowest first within
    /// each stage (`xpnl ... peel bottom-up`).
    PeelBottomUp,
}

impl Face {
    /// Every name the Python, R and Excel front ends accept, with its
    /// face, the canonical name of each first (#956). `top-down` and
    /// `bottom-up` are Excel's short names for the peel faces.
    pub const NAMES: &'static [(&'static str, Self)] = &[
        ("consolidated", Self::Consolidated),
        ("walk", Self::Walk),
        ("peel-top-down", Self::PeelTopDown),
        ("top-down", Self::PeelTopDown),
        ("peel-bottom-up", Self::PeelBottomUp),
        ("bottom-up", Self::PeelBottomUp),
    ];

    /// The face named `name` ([`NAMES`](Self::NAMES)), or `None`. The text
    /// is read in any case, with `_` or a space for `-`, as Excel has
    /// always read it.
    pub fn from_name(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase().replace(['_', ' '], "-");
        Self::NAMES.iter().find(|(n, _)| *n == key).map(|&(_, f)| f)
    }

    /// The canonical name, such as `"peel-top-down"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Consolidated => "consolidated",
            Self::Walk => "walk",
            Self::PeelTopDown => "peel-top-down",
            Self::PeelBottomUp => "peel-bottom-up",
        }
    }
}

/// The seller's book: a premium, expenses and the labels of its legs.
///
/// ```
/// use prospicio_aggregate::pnl::{Book, Expense, Face, Source};
/// use prospicio_aggregate::{Layer, Tower};
///
/// // Example 1's loss, 10 of premium, a 10% premium expense and an
/// // aggregate cover of 3 xs 5 bought for 1 with a 10% ceding commission.
/// let gross = Source::new(
///     vec![2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
///     vec![0.25, 0.3, 0.09, 0.2, 0.12, 0.04],
/// )
/// .unwrap();
/// let cover = Layer::stop_loss("agg 3 xs 5", 3.0, 5.0).unwrap()
///     .deposit_premium(1.0).unwrap()
///     .ceding_commission(0.1).unwrap();
/// let tower = Tower::new(vec![cover]).unwrap();
/// let book = Book::new("Ex3", 10.0).expense(Expense::premium(0.1));
/// let walk = book.ledger(&gross, Some(&tower), Face::Walk).unwrap();
/// let net = book.ledger(&gross, Some(&tower), Face::Consolidated).unwrap();
/// assert!((walk.result().mean() - 4.54).abs() < 1e-12);
/// assert!((net.result().mean() - 4.54).abs() < 1e-12);
/// assert!((walk.row("agg 3 xs 5 recovery").unwrap().mean() - 0.24).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Book {
    name: String,
    premium: f64,
    premium_label: Option<String>,
    loss_label: Option<String>,
    step_label: Option<String>,
    expenses: Vec<Expense>,
    retro: Option<LossSensitivePremium>,
    expense_at_mean: bool,
    panel: Option<Panel>,
}

impl Book {
    /// A book named `name` (the ledger's name) with gross premium
    /// `premium`.
    pub fn new(name: impl Into<String>, premium: f64) -> Self {
        Self {
            name: name.into(),
            premium,
            premium_label: None,
            loss_label: None,
            step_label: None,
            expenses: Vec::new(),
            retro: None,
            expense_at_mean: false,
            panel: None,
        }
    }

    /// The premium leg's label, `Premium` by default (`<label> (net)` on
    /// the consolidated face with a tower, else `net premium`).
    pub fn premium_label(mut self, label: impl Into<String>) -> Self {
        self.premium_label = Some(label.into());
        self
    }

    /// The loss leg's label, `Loss` by default (`<label> (net)` on the
    /// consolidated face with a tower); it also labels the gross book's
    /// margin on a walk, `Gross` by default.
    pub fn loss_label(mut self, label: impl Into<String>) -> Self {
        self.loss_label = Some(label.into());
        self
    }

    /// The gross book's step on a walk, `Gross` by default.
    pub fn step_label(mut self, label: impl Into<String>) -> Self {
        self.step_label = Some(label.into());
        self
    }

    /// Adds an expense leg.
    pub fn expense(mut self, expense: Expense) -> Self {
        self.expenses.push(expense);
        self
    }

    /// Books a loss-basis expense on the consolidated face at the expected
    /// gross loss, `rate × E[gross]`, as `aggregate`'s guaranteed-cost and
    /// occurrence builders do, rather than at each atom's gross loss (the
    /// default, as its reinstatement builder). The mean is the same; the
    /// default makes the consolidated margin the walk's net margin atom by
    /// atom.
    pub fn expense_at_expected_loss(mut self) -> Self {
        self.expense_at_mean = true;
        self
    }

    /// Rates the book retrospectively, `aggregate`'s `retro <collar>
    /// premium`: the premium is `terms` at the year's gross loss, and the
    /// gross premium given to [`Book::new`] (the collar's basic premium in
    /// `aggregate`) is what premium-basis expenses are taken on. A
    /// retrospectively rated book buys no cover in these builders.
    pub fn retro(mut self, terms: LossSensitivePremium) -> Self {
        self.retro = Some(terms);
        self
    }

    /// Places the annual covers with `panel`, so the ledger books the
    /// panel's expected credit loss as a `reinsurance bad debt` row
    /// (`docs/design/pnl.md`, decision 9). At each atom `k` of the gross
    /// source, reinsurer `r`'s exposure after collateral is
    /// `(E_rk - C_r)^+`, `E_rk` the sum of its lines on the layers' ceded
    /// losses at that atom, exactly as [`Panel::apply`] takes it; the row is
    /// `sum over r of (1 - R_r) (E_rk - C_r)^+ pbar_rk`, where `pbar_rk` is
    /// the reinsurer's probability of default given the year's gross loss
    /// rank `U` in the atom's interval `(F(G_k-), F(G_k)]`: the average of
    /// `Phi((Phi^-1(p_r) + sqrt(rho_r) Phi^-1(U)) / sqrt(1 - rho_r))` over
    /// that interval, in closed form, so its mean over the atoms is `p_r`
    /// and the row's mean is the panel's expected credit loss on the
    /// source. On the consolidated face it is an obligation of the net
    /// position. On a walk or a peel it is split over the covers by
    /// `reinsurer-default.md` decision (f), reinsurer `r`'s credit loss
    /// going to layer `l` in proportion to `s_rl X_lk / E_rk`, its
    /// collateral netted once across the whole tower: each cover the panel
    /// places gets a `<cover> bad debt` leg in its own group, booked
    /// negative (a contra-recovery, kind [`LegKind::Loss`]), and the legs
    /// sum to the consolidated row at every atom. A layer's share does not
    /// depend on the order of a peel. Without a panel the ledger is
    /// unchanged.
    ///
    /// [`Book::occurrence_ledger`] takes a panel too: the joint source
    /// carries the occurrence tier's total cession, so a reinsurer's line
    /// must be the same on each of its layers, and the tier's group gets
    /// the tier's share. [`Book::occurrence_peel`], whose rows are each
    /// their own marginal, takes one only where each layer's bad debt is a
    /// fixed multiple of its recovery and each row stays exact (no
    /// collateral and no correlation on a reinsurer that can default,
    /// behind an aggregate tower no line on the occurrence layers, and with
    /// bad debt on an occurrence layer every occurrence layer a fixed share
    /// of each claim). The ledgers rank the years by the gross loss, so a
    /// panel with a [`Panel::driver`] is refused; a panel with a
    /// [`Panel::setoff`] is refused too, since the ledgers' bad debt reads
    /// no premiums; a panel with a Student t or Clayton
    /// [`Panel::factor`] is refused, since the ledgers average the Gaussian
    /// factor over each atom's ranks; and a book with a panel needs a tower.
    /// The bad debt rows' labels, `reinsurance bad debt` and
    /// `<layer> bad debt`, are the panel's: a book that labels its premium,
    /// loss or an expense so is refused on every face.
    pub fn panel(mut self, panel: Panel) -> Self {
        self.panel = Some(panel);
        self
    }

    /// The gross premium.
    pub fn gross_premium(&self) -> f64 {
        self.premium
    }

    /// The ledger of the book over the annual gross losses `gross`, with
    /// the annual covers of `tower` if given, laid out as `face`.
    ///
    /// # Errors
    ///
    /// A premium or expense that is not finite, an expense with no term, a
    /// peel without a tower, a layer that needs each event (a surplus
    /// treaty, or reinstatements pro rata as to time), a layer with
    /// loss-sensitive terms, or a ledger the kernel refuses.
    pub fn ledger(&self, gross: &Source, tower: Option<&Tower>, face: Face) -> Result<Ledger> {
        self.validate()?;
        match tower {
            None if self.panel.is_some() => Err(Error::Data(
                "a panel needs a tower: there are no covers for its reinsurers to default on"
                    .into(),
            )),
            None => self.plain(gross, face),
            Some(_) if self.retro.is_some() => Err(Error::Data(
                "a retrospectively rated book buys no cover here: retro rating varies the gross \
                 premium with the gross loss, as aggregate's retro"
                    .into(),
            )),
            Some(t) => {
                check_tower(t)?;
                self.covered(gross, None, Some(t), face)
            }
        }
    }

    /// The ledger of the book with occurrence covers over the joint source
    /// `joint` of the annual gross loss and the annual loss ceded by the
    /// `occurrence` tower ([`occurrence_source`]), then the aggregate
    /// covers of `aggregate`, if given, on the net of the occurrence
    /// covers, as `aggregate`'s `xpnl` and `pnl` over its `occ_bivariate`.
    ///
    /// The ceded aggregate is not a function of the gross aggregate (the
    /// claim count decouples them), so the walk needs the joint: the
    /// occurrence tier is one group (the joint's second coordinate is its
    /// total cession) and each aggregate cover recovers its cession of
    /// `max(gross − ceded, 0)`. On the walk the occurrence covers are one
    /// group named after the first layer; a peel needs exactly one
    /// occurrence layer, as `aggregate`'s per-atom peel (its stitched
    /// route for several is not built). The consolidated face is over the
    /// net loss at each atom.
    ///
    /// An occurrence tier of one layer may carry annual terms and paid
    /// reinstatements, applied to the joint's second coordinate, its
    /// unlimited annual cession `R`: the recovery is `share ×
    /// after_terms(R / share)` and the premium the deposit plus the
    /// reinstatement premium on that layer loss, `aggregate`'s `A(R)` and
    /// `D + h(R)`, so the cover's premium varies with the year.
    ///
    /// # Errors
    ///
    /// As [`Book::ledger`], and a source that is not joint, annual terms or
    /// reinstatements on an occurrence tier of several layers, loss-sensitive
    /// terms on an occurrence layer, a peel through more than one
    /// occurrence layer, a negative or non-finite annual cession, or a
    /// [`Book::panel`] whose reinsurer writes different lines on two
    /// occurrence layers or has a line on a name both towers use.
    pub fn occurrence_ledger(
        &self,
        joint: &Source,
        occurrence: &Tower,
        aggregate: Option<&Tower>,
        face: Face,
    ) -> Result<Ledger> {
        self.validate()?;
        if self.retro.is_some() {
            return Err(Error::Data(
                "a retrospectively rated book buys no cover here".into(),
            ));
        }
        if joint.second().is_none() {
            return Err(Error::Data(
                "occurrence covers need the joint source of the gross and ceded loss \
                 (occurrence_source)"
                    .into(),
            ));
        }
        // The tier's cession is what the reinsurers owe: a negative one
        // would book a negative exposure, and a credit loss of the wrong
        // sign, on the panel's lines.
        if let Some(&c) = joint
            .second()
            .unwrap_or_default()
            .iter()
            .find(|c| !(c.is_finite() && **c >= 0.0))
        {
            return Err(Error::Data(format!(
                "the occurrence tier's annual cession must be finite and non-negative, not {c}"
            )));
        }
        check_events(occurrence)?;
        check_occurrence(occurrence)?;
        if let Some(t) = aggregate {
            check_tower(t)?;
        }
        self.covered(joint, Some(occurrence), aggregate, face)
    }

    /// The book with several occurrence layers peeled one by one, and the
    /// aggregate covers of `aggregate` behind them, `aggregate`'s stitched
    /// peel (`xpnl ... peel` with two or more occurrence layers). The
    /// occurrence tier's total cession is all a joint source carries, so
    /// every row is its own exact marginal ([`Ledger::stitched`]): an
    /// occurrence layer's recovery, each running net through the
    /// occurrence layers and the tier's total are each the compound of a
    /// per-claim map of `severity` (the layer's cession of one claim from
    /// the whole tower, split linearly onto the grid) under `frequency`, by
    /// FFT on `2 × points` points kept to `points`; an aggregate layer's
    /// recovery and running net are pushforwards of the net-of-occurrence
    /// aggregate through its annual terms; premiums and commissions are
    /// constants. The mean column foots; the other statistics and the card
    /// are each row's own; there are no scenario columns; the `Impact` row
    /// is the differences of the grand and gross results' statistics; a
    /// loss-basis expense is constant at the expected gross loss.
    ///
    /// With a [`Book::panel`] each layer's bad debt is `beta_l` times its
    /// recovery, each row of a recovery less its bad debt exact: with bad
    /// debt on an occurrence layer every occurrence layer must cede a fixed
    /// share `kappa_l` of each claim, and its recovery, the running nets
    /// and the tier's total are then the gross aggregate's atoms times
    /// `kappa_l`, `1 - sum of (1 - beta_l) kappa_l` and `sum of (1 - beta_l)
    /// kappa_l`, with its masses; with bad debt on an aggregate layer the
    /// aggregate rows are their values at each atom of the occurrence net,
    /// with its masses, not moved onto the grid. Each row's mean then foots
    /// against the rows it nets, tail mass lost on the grid included.
    ///
    /// # Errors
    ///
    /// A face that is not a peel, a retro book, no occurrence layer with a
    /// share, occurrence layers with annual terms, reinstatements or
    /// loss-sensitive terms, aggregate layers with loss-sensitive terms or
    /// reinstatements, `points` of 0, a severity grid longer than
    /// `points`, or a [`Book::panel`] whose bad debt is not a fixed multiple
    /// of each layer's recovery (a reinsurer that can default with
    /// collateral or a correlation, or a line on an occurrence layer in
    /// front of an aggregate tower), whose bad debt on an occurrence layer
    /// comes with an occurrence layer that does not cede a fixed share of
    /// each claim, or whose bad debt row's label the book uses.
    pub fn occurrence_peel<N: Counting + ?Sized>(
        &self,
        frequency: &N,
        severity: &Grid,
        occurrence: &Tower,
        aggregate: Option<&Tower>,
        face: Face,
        points: usize,
    ) -> Result<Ledger> {
        crate::compound::require_zero_origin(severity)?;
        self.validate()?;
        if !matches!(face, Face::PeelTopDown | Face::PeelBottomUp) {
            return Err(Error::Data(
                "the stitched route peels: give Face::PeelTopDown or Face::PeelBottomUp".into(),
            ));
        }
        if self.retro.is_some() {
            return Err(Error::Data(
                "a retrospectively rated book buys no cover here".into(),
            ));
        }
        if points == 0 || severity.len() > points {
            return Err(Error::Data(format!(
                "points must be at least the severity grid's {} points",
                severity.len()
            )));
        }
        check_events(occurrence)?;
        check_occurrence(occurrence)?;
        if annual_occurrence(occurrence).is_some() {
            return Err(Error::Data(
                "the stitched peel's occurrence layers have fixed terms: no annual terms or \
                 reinstatements"
                    .into(),
            ));
        }
        if let Some(t) = aggregate {
            check_tower(t)?;
            if let Some(d) = t.deals.iter().find(|d| d.commission.is_some()) {
                return Err(Error::Data(format!(
                    "deal {:?} has a sliding-scale commission; the stitched peel is guaranteed \
                     cost, as aggregate's",
                    d.name
                )));
            }
            if let Some(l) = t.layers.iter().find(|l| {
                l.swing.is_some()
                    || matches!(l.commission, Some(Commission::SlidingScale(_)))
                    || l.profit_commission.is_some()
                    || l.no_claims_bonus.is_some()
            }) {
                return Err(Error::Data(format!(
                    "aggregate layer {:?} has loss-sensitive terms; the stitched peel is \
                     guaranteed cost, as aggregate's",
                    l.name
                )));
            }
        }
        let occ_covers = agg_covers(occurrence, face);
        if occ_covers.is_empty() {
            return Err(Error::Data(
                "every occurrence layer has a zero share; there is no cover to peel".into(),
            ));
        }
        let agg_steps = aggregate.map(|t| agg_covers(t, face)).unwrap_or_default();
        // Each layer's bad debt as a multiple of its recovery, and whether
        // the panel places it: the occurrence layers', then the aggregate's.
        let (occ_beta, agg_beta, occ_lined, agg_lined) =
            stitched_bad_debt(self.panel.as_ref(), occurrence, aggregate)?;
        if self.panel.is_some() {
            self.check_debt_labels(std::iter::once(occurrence).chain(aggregate))?;
        }
        let h = severity.step();
        let xs: Vec<f64> = (0..points).map(|k| k as f64 * h).collect();
        // Each occurrence layer's cession of a claim at each severity point.
        let per_claim: Vec<Vec<f64>> = (0..severity.len())
            .map(|k| {
                occurrence
                    .year(&[k as f64 * h], None, None)
                    .into_iter()
                    .map(|(c, _)| c)
                    .collect()
            })
            .collect();
        let compound = |f: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let mut moved = vec![0.0; points];
            for (k, &p) in severity.probs().iter().enumerate() {
                spread(&mut moved, f(k) / h, p);
            }
            let mut out = crate::fft::compound_buffer(frequency, &moved, 2 * points);
            out.truncate(points);
            out
        };
        let pushforward = |subject: &[f64], f: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let mut out = vec![0.0; points];
            for (k, &p) in subject.iter().enumerate() {
                spread(&mut out, f(k) / h, p);
            }
            out
        };
        let on_grid = |probs: Vec<f64>| Atoms {
            values: xs.clone(),
            probs,
        };
        let gross = on_grid(compound(&|k| k as f64 * h));
        let gross_mean = mean_of(&gross.values, &gross.probs);
        // With bad debt on an occurrence layer, every occurrence layer
        // cedes a fixed share of each claim, so each occurrence row is the
        // gross aggregate scaled, atom by atom (stitched_shares).
        let shares = if occ_beta.iter().any(|&b| b != 0.0) {
            Some(stitched_shares(
                severity,
                &per_claim,
                occurrence,
                &occ_covers,
            )?)
        } else {
            None
        };
        // (label, premium, commission, recovery, running net) per step, the
        // running net that of the recoveries less their bad debt; each
        // step's bad debt multiple, and whether the panel places it.
        let mut covers: Vec<PeelStep> = Vec::new();
        let mut betas: Vec<(f64, bool)> = Vec::new();
        let mut taken: Vec<usize> = Vec::new();
        for (label, idx) in &occ_covers {
            let i = idx[0];
            taken.push(i);
            let l = &occurrence.layers[i];
            let (recovery, net) = match &shares {
                Some(kappa) => {
                    let kept: f64 = taken.iter().map(|&j| (1.0 - occ_beta[j]) * kappa[j]).sum();
                    (gross.scaled(kappa[i]), gross.scaled(1.0 - kept))
                }
                None => (
                    on_grid(compound(&|k| per_claim[k][i])),
                    on_grid(compound(&|k| {
                        k as f64 * h
                            - taken
                                .iter()
                                .map(|&j| (1.0 - occ_beta[j]) * per_claim[k][j])
                                .sum::<f64>()
                    })),
                ),
            };
            covers.push((label.clone(), l.premium, flat_commission(l), recovery, net));
            betas.push((occ_beta[i], occ_lined[i]));
        }
        let n_occ = covers.len();
        let mut spans: Vec<(&str, usize, usize, Option<Atoms>)> = Vec::new();
        // A span's recoveries less their bad debt.
        let occ_total = (n_occ >= 2).then(|| match &shares {
            Some(kappa) => {
                gross.scaled(taken.iter().map(|&j| (1.0 - occ_beta[j]) * kappa[j]).sum())
            }
            None => on_grid(compound(&|k| {
                taken
                    .iter()
                    .map(|&j| (1.0 - occ_beta[j]) * per_claim[k][j])
                    .sum::<f64>()
            })),
        });
        spans.push(("All occurrence", 1, 1 + n_occ, occ_total));
        // The occurrence tier's net, with no bad debt on it behind an
        // aggregate tower (stitched_bad_debt), so on the grid.
        let subject = covers[n_occ - 1].4.probs.clone();
        if let Some(t) = aggregate {
            let ceded = ceded_at(t, &xs);
            // With bad debt on an aggregate layer, each aggregate row is a
            // function of the occurrence net, atom by atom: its values at
            // the net's atoms, with their masses, are exact, where moving
            // them onto the grid would split a value between two points.
            let exact = agg_beta.iter().any(|&b| b != 0.0);
            let rows = |f: &dyn Fn(usize) -> f64| -> Atoms {
                if exact {
                    Atoms {
                        values: (0..points).map(f).collect(),
                        probs: subject.clone(),
                    }
                } else {
                    on_grid(pushforward(&subject, f))
                }
            };
            let mut taken: Vec<usize> = Vec::new();
            for (label, idx) in &agg_steps {
                let i = idx[0];
                taken.push(i);
                let l = &t.layers[i];
                let recovery = rows(&|k| ceded[k][i]);
                let net = rows(&|k| {
                    xs[k]
                        - taken
                            .iter()
                            .map(|&j| (1.0 - agg_beta[j]) * ceded[k][j])
                            .sum::<f64>()
                });
                covers.push((label.clone(), l.premium, flat_commission(l), recovery, net));
                betas.push((agg_beta[i], agg_lined[i]));
            }
            let agg_total = (agg_steps.len() >= 2).then(|| {
                rows(&|k| {
                    taken
                        .iter()
                        .map(|&j| (1.0 - agg_beta[j]) * ceded[k][j])
                        .sum::<f64>()
                })
            });
            spans.push(("All aggregate", 1 + n_occ, covers.len() + 1, agg_total));
        }
        // The plan's groups: constant legs with the right labels and kinds.
        let step = self.step_label.clone().unwrap_or_else(|| "Gross".into());
        let (prem, loss) = (self.prem_key(), self.loss_key());
        let expense_legs = self.expense_legs(Some(&[gross_mean]), &[prem.clone(), loss.clone()]);
        let mut expenses = Vec::with_capacity(expense_legs.len());
        for leg in &expense_legs {
            expenses.push(leg.evaluate(&[0.0], None)?[0]);
        }
        let e_total: f64 = expenses.iter().sum();
        let mut gross_group = Group::sell(step)
            .consideration(Leg::constant(prem, self.premium).kind(LegKind::Premium))
            .obligation(Leg::constant(loss, 0.0).kind(LegKind::Loss))
            .margin_label(self.margin_key());
        for leg in expense_legs {
            gross_group = gross_group.obligation(leg);
        }
        let mut groups = vec![gross_group];
        let mut used = Vec::new();
        for ((label, premium, comm, _, _), &(_, lined)) in covers.iter().zip(&betas) {
            let mut g = cover_group(
                label.clone(),
                Flows {
                    premium: vec![*premium],
                    premium_varies: false,
                    recovery: vec![0.0],
                    flat: *comm,
                    sliding: None,
                    profit: None,
                    bonus: None,
                },
                &mut used,
            );
            if lined {
                g = g.obligation(bad_debt_leg(label, &[0.0]));
            }
            groups.push(g);
        }
        let mut layout = Layout::new(self.name.clone()).result_name("margin");
        for (label, lo, hi, _) in &spans {
            layout = layout.span(*label, *lo, *hi);
        }
        let p = self.premium;
        let running: Vec<f64> = covers
            .iter()
            .scan(0.0, |acc, c| {
                *acc += c.2 - c.1;
                Some(*acc)
            })
            .collect();
        let pc_total: f64 = covers.iter().map(|c| c.1).sum();
        let comm_total: f64 = covers.iter().map(|c| c.2).sum();
        let final_net = &covers[covers.len() - 1].4;
        let affine = |a: &Atoms, sign: f64, shift: f64| Marginal::Affine {
            values: a.values.clone(),
            probs: a.probs.clone(),
            sign,
            shift,
        };
        // `sign × scale × X + shift`: a recovery less its bad debt, or the
        // bad debt itself, each atom's value scaled.
        let scaled = |a: &Atoms, scale: f64, sign: f64, shift: f64| {
            if scale == 1.0 {
                affine(a, sign, shift)
            } else if scale == 0.0 {
                Marginal::Constant(shift)
            } else {
                affine(&a.scaled(scale), sign, shift)
            }
        };
        let span_rec = |k: usize| -> Result<&Atoms> {
            spans
                .get(k)
                .and_then(|s| s.3.as_ref())
                .ok_or_else(|| Error::Data("a subtotal of a single step".into()))
        };
        let span_pc_comm = |k: usize| -> (f64, f64) {
            let (lo, hi) = (spans[k].1, spans[k].2);
            let block = &covers[lo - 1..hi - 1];
            (
                block.iter().map(|c| c.1).sum(),
                block.iter().map(|c| c.2).sum(),
            )
        };
        Ledger::stitched(groups, layout, |kind| {
            Ok(match *kind {
                RowKind::Leg {
                    group: 0,
                    side,
                    index,
                } => match (side, index) {
                    (Side::Consideration, _) => Marginal::Constant(p),
                    (_, 0) => affine(&gross, -1.0, 0.0),
                    (_, i) => Marginal::Constant(-expenses[i - 1]),
                },
                RowKind::Leg { group, side, index } => {
                    let c = &covers[group - 1];
                    let (beta, lined) = betas[group - 1];
                    // The bad debt leg follows the recovery and the flat
                    // commission (cover_group books that only when it is
                    // not 0).
                    let debt_at = 1 + usize::from(c.2 != 0.0);
                    match (side, index) {
                        (Side::Consideration, _) => Marginal::Constant(-c.1),
                        (_, 0) => affine(&c.3, 1.0, 0.0),
                        (_, i) if lined && i == debt_at => scaled(&c.3, beta, -1.0, 0.0),
                        _ => Marginal::Constant(c.2),
                    }
                }
                RowKind::GroupTotal { group: 0, .. } => affine(&gross, -1.0, -e_total),
                RowKind::GroupTotal { group, .. } => {
                    let c = &covers[group - 1];
                    scaled(&c.3, 1.0 - betas[group - 1].0, 1.0, c.2)
                }
                RowKind::GroupResult(0) => affine(&gross, -1.0, p - e_total),
                RowKind::GroupResult(group) => {
                    let c = &covers[group - 1];
                    scaled(&c.3, 1.0 - betas[group - 1].0, 1.0, c.2 - c.1)
                }
                RowKind::RunningNet(group) => {
                    affine(&covers[group - 1].4, -1.0, p - e_total + running[group - 1])
                }
                RowKind::SpanTotal { span, side } => {
                    let (pc, comm) = span_pc_comm(span);
                    match side {
                        Side::Consideration => Marginal::Constant(-pc),
                        _ => affine(span_rec(span)?, 1.0, comm),
                    }
                }
                RowKind::SpanResult(span) => {
                    let (pc, comm) = span_pc_comm(span);
                    affine(span_rec(span)?, 1.0, comm - pc)
                }
                RowKind::NetTotal { span, side } => {
                    let hi = spans[span].2;
                    let block = &covers[..hi - 1];
                    match side {
                        Side::Consideration => {
                            Marginal::Constant(p - block.iter().map(|c| c.1).sum::<f64>())
                        }
                        _ => affine(
                            &covers[hi - 2].4,
                            -1.0,
                            block.iter().map(|c| c.2).sum::<f64>() - e_total,
                        ),
                    }
                }
                RowKind::NetResult(span) => {
                    let hi = spans[span].2;
                    affine(&covers[hi - 2].4, -1.0, p - e_total + running[hi - 2])
                }
                RowKind::GrandTotal(Side::Consideration) => Marginal::Constant(p - pc_total),
                RowKind::GrandTotal(_) => affine(final_net, -1.0, comm_total - e_total),
                RowKind::GrandResult => {
                    affine(final_net, -1.0, p - pc_total + comm_total - e_total)
                }
                RowKind::TotalImpact => Marginal::Constant(0.0),
            })
        })
    }

    fn validate(&self) -> Result<()> {
        if !self.premium.is_finite() {
            return Err(Error::Data(format!(
                "the premium must be finite, not {}",
                self.premium
            )));
        }
        for e in &self.expenses {
            if e.terms.is_empty() {
                return Err(Error::Data("an expense needs at least one term".into()));
            }
            if let Some((_, v)) = e.terms.iter().find(|(_, v)| !v.is_finite()) {
                return Err(Error::Data(format!(
                    "an expense term must be finite, not {v}"
                )));
            }
        }
        Ok(())
    }

    /// With a panel, the book's own labels (premium, loss and expenses)
    /// may not be a bad debt row's: `reinsurance bad debt`, or `<layer>
    /// bad debt` for a layer of `towers`. Refused on every face alike,
    /// though only the walk and the peels book the latter.
    fn check_debt_labels<'a>(&self, towers: impl Iterator<Item = &'a Tower>) -> Result<()> {
        let mut reserved = vec![BAD_DEBT.to_string()];
        for t in towers {
            reserved.extend(t.layers.iter().map(|l| format!("{} bad debt", l.name)));
        }
        let own = [self.prem_key(), self.loss_key()]
            .into_iter()
            .chain(self.expenses.iter().filter_map(|e| e.label.clone()));
        for label in own {
            if reserved.contains(&label) {
                return Err(Error::Data(format!(
                    "the book has a row labelled {label:?}, the label of a bad debt row of its \
                     panel; label it otherwise"
                )));
            }
        }
        Ok(())
    }

    fn prem_key(&self) -> String {
        self.premium_label
            .clone()
            .unwrap_or_else(|| "Premium".into())
    }

    fn loss_key(&self) -> String {
        self.loss_label.clone().unwrap_or_else(|| "Loss".into())
    }

    fn margin_key(&self) -> String {
        self.loss_label.clone().unwrap_or_else(|| "Gross".into())
    }

    /// One obligation leg per expense, `aggregate`'s `_expense_legs`: a
    /// loss-basis term is `rate × x` at the source's value, or at `gross[k]`
    /// at each atom when the source is the net loss (the consolidated
    /// face). Zero legs are left out.
    fn expense_legs(&self, gross: Option<&[f64]>, taken: &[String]) -> Vec<Leg> {
        let mut used: Vec<String> = taken.to_vec();
        let lone_unlabelled = self.expenses.len() == 1 && self.expenses[0].label.is_none();
        let mut legs = Vec::new();
        for e in &self.expenses {
            let name = match &e.label {
                Some(l) => l.clone(),
                None if lone_unlabelled => "expense".into(),
                None => e.default_name(),
            };
            let (mut key, mut n) = (name.clone(), 2);
            while used.contains(&key) {
                key = format!("{name} ({n})");
                n += 1;
            }
            used.push(key.clone());
            let (scalar, rate) = e.split(self.premium);
            let leg = match gross {
                _ if rate == 0.0 && scalar == 0.0 => continue,
                _ if rate == 0.0 => Leg::constant(key, scalar),
                None => Leg::of(key, move |x| rate * x + scalar),
                Some(g) => Leg::values(key, g.iter().map(|x| rate * x + scalar).collect()),
            };
            legs.push(leg.kind(LegKind::Expense));
        }
        legs
    }

    /// The gross premium leg: fixed, or the retro premium at the gross loss.
    fn premium_leg(&self, label: String) -> Leg {
        match self.retro {
            Some(terms) => Leg::of(label, move |x| terms.premium(x)),
            None => Leg::constant(label, self.premium),
        }
        .kind(LegKind::Premium)
    }

    /// The gross book's group.
    fn gross_group(&self, label: String) -> Group {
        let (prem, loss) = (self.prem_key(), self.loss_key());
        let mut g = Group::sell(label)
            .consideration(self.premium_leg(prem.clone()))
            .obligation(Leg::of(loss.clone(), |x| x).kind(LegKind::Loss))
            .margin_label(self.margin_key());
        for leg in self.expense_legs(None, &[prem, loss]) {
            g = g.obligation(leg);
        }
        g
    }

    fn plain(&self, gross: &Source, face: Face) -> Result<Ledger> {
        match face {
            Face::Consolidated => {
                let (prem, loss) = (self.prem_key(), self.loss_key());
                let mut obligation = vec![Leg::of(loss.clone(), |x| x).kind(LegKind::Loss)];
                obligation.extend(self.expense_legs(None, &[prem.clone(), loss]));
                Ledger::single(
                    gross,
                    self.name.clone(),
                    Role::Sell,
                    vec![self.premium_leg(prem)],
                    obligation,
                    "margin",
                )
            }
            Face::Walk => {
                let step = self.step_label.clone().unwrap_or_else(|| "Gross".into());
                Ledger::new(
                    gross,
                    vec![self.gross_group(step)],
                    Layout::new(self.name.clone())
                        .result_name("margin")
                        .force_tower(),
                )
            }
            Face::PeelTopDown | Face::PeelBottomUp => Err(Error::Data(
                "a peel needs a tower: there are no layers to peel".into(),
            )),
        }
    }

    /// The book with occurrence covers (on a joint source) and aggregate
    /// covers, laid out as `face`.
    fn covered(
        &self,
        source: &Source,
        occ: Option<&Tower>,
        agg: Option<&Tower>,
        face: Face,
    ) -> Result<Ledger> {
        let xs = source.values();
        // The occurrence tier's cash flows from the joint's unlimited annual
        // cession: its recovery after any annual terms, and its premium with
        // any reinstatement premium.
        let occ_flows = occ.map(|t| occurrence_flows(t, source.second().unwrap_or_default()));
        let occ_ceded: Vec<f64> = match &occ_flows {
            Some(f) => f.recovery.clone(),
            None => vec![0.0; xs.len()],
        };
        // The aggregate covers' subject: the gross, or its net of the
        // occurrence covers (clipped at 0 off the support, as aggregate).
        let subject: Vec<f64> = match occ {
            Some(_) => xs
                .iter()
                .zip(&occ_ceded)
                .map(|(l, c)| (l - c).max(0.0))
                .collect(),
            None => xs.to_vec(),
        };
        let agg_ceded = agg.map(|t| ceded_at(t, &subject));
        // Each deal's ceding commission at each atom, on its sections' keys.
        let deal_commissions = agg
            .map(|t| deal_commissions(t, &subject))
            .unwrap_or_default();
        // The panel's expected credit loss at each atom, ranked on the
        // gross loss, split over the cession columns: the aggregate layers,
        // then the occurrence tier's total.
        let n_agg = agg.map_or(0, |t| t.layers.len());
        let debt = match &self.panel {
            Some(p) => {
                self.check_debt_labels(occ.into_iter().chain(agg))?;
                let lines = ledger_lines(p, occ, agg)?;
                let ceded: Vec<Vec<f64>> = (0..xs.len())
                    .map(|k| {
                        let mut row = agg_ceded.as_ref().map_or(Vec::new(), |c| c[k].clone());
                        if occ.is_some() {
                            row.push(occ_ceded[k]);
                        }
                        row
                    })
                    .collect();
                let by_column = bad_debt(p, &lines, &ceded, xs, source.probs());
                Some((lines, by_column))
            }
            None => None,
        };
        // A cover's credit loss at each atom: the sum of its columns'.
        let debt_of = |idx: &[usize]| -> Option<Vec<f64>> {
            let (lines, by_column) = debt.as_ref()?;
            placed(lines, idx).then(|| {
                by_column
                    .iter()
                    .map(|row| idx.iter().map(|&i| row[i]).sum())
                    .collect()
            })
        };
        if face == Face::Consolidated {
            let bad_debt = debt.as_ref().map(|(_, by_column)| {
                by_column
                    .iter()
                    .map(|row| row.iter().sum::<f64>())
                    .collect()
            });
            let net: Vec<f64> = (0..xs.len())
                .map(|k| {
                    let a: f64 = agg_ceded.as_ref().map_or(0.0, |c| c[k].iter().sum());
                    xs[k] - occ_ceded[k] - a
                })
                .collect();
            let mut covers = Vec::new();
            if let Some(f) = occ_flows {
                covers.push(f);
            }
            if let (Some(t), Some(ceded)) = (agg, &agg_ceded) {
                let all: Vec<usize> = (0..t.layers.len()).collect();
                let mut f = Flows::of(t, &all, ceded);
                for (_, _, v) in &deal_commissions {
                    let sliding = f.sliding.get_or_insert_with(|| vec![0.0; v.len()]);
                    for (s, c) in sliding.iter_mut().zip(v) {
                        *s += c;
                    }
                }
                covers.push(f);
            }
            return self.consolidated(source, net, &covers, bad_debt);
        }
        let mut taken: Vec<String> = Vec::new();
        let step = self.step_label.clone().unwrap_or_else(|| "Gross".into());
        let mut groups = vec![self.gross_group(step)];
        let mut spans = Vec::new();
        if let Some(t) = occ {
            let idx: Vec<usize> = (0..t.layers.len())
                .filter(|&i| t.layers[i].share != 0.0)
                .collect();
            if idx.is_empty() {
                return Err(Error::Data(
                    "every occurrence layer has a zero share; there is no cover to walk through"
                        .into(),
                ));
            }
            if face != Face::Walk && idx.len() > 1 {
                return Err(Error::Data(
                    "a peel through several occurrence layers needs each layer's own cession, \
                     which the joint source does not carry; walk the occurrence tier, or peel \
                     with occurrence_peel (every row its own marginal)"
                        .into(),
                ));
            }
            let flows = occ_flows.ok_or_else(|| Error::Data("no occurrence flows".into()))?;
            let label = t.layers[idx[0]].name.clone();
            let mut g = cover_group(label.clone(), flows, &mut taken);
            if let Some(v) = debt_of(&[n_agg]) {
                g = g.obligation(bad_debt_leg(&label, &v));
            }
            groups.push(g);
            spans.push(("All occurrence", 1, 2));
        }
        if let (Some(t), Some(ceded)) = (agg, &agg_ceded) {
            let covers = agg_covers(t, face);
            if covers.is_empty() {
                return Err(Error::Data(
                    "every layer of the tower has a zero share; there is no cover to walk through"
                        .into(),
                ));
            }
            let first = groups.len();
            // A deal's commission is booked with the cover that buys the
            // last of its sections, when the deal is whole.
            let mut last = vec![None; deal_commissions.len()];
            for (c, (_, idx)) in covers.iter().enumerate() {
                for (d, (_, sections, _)) in deal_commissions.iter().enumerate() {
                    if idx.iter().any(|i| sections.contains(i)) {
                        last[d] = Some(c);
                    }
                }
            }
            for (c, (label, idx)) in covers.iter().enumerate() {
                let mut g = cover_group(label.clone(), Flows::of(t, idx, ceded), &mut taken);
                for (d, (name, _, v)) in deal_commissions.iter().enumerate() {
                    if last[d] == Some(c) {
                        let key = free_label(&format!("{name} commission"), label, &mut taken);
                        g = g.obligation(Leg::values(key, v.clone()).kind(LegKind::Commission));
                    }
                }
                if let Some(v) = debt_of(idx) {
                    g = g.obligation(bad_debt_leg(label, &v));
                }
                groups.push(g);
            }
            spans.push(("All aggregate", first, first + covers.len()));
        }
        let mut layout = Layout::new(self.name.clone()).result_name("margin");
        for (label, lo, hi) in spans {
            layout = layout.span(label, lo, hi);
        }
        Ledger::new(source, groups, layout)
    }

    /// One group, the net position over the net loss `net` at each atom of
    /// `source`, after the covers' cash flows `covers`.
    fn consolidated(
        &self,
        source: &Source,
        net: Vec<f64>,
        covers: &[Flows],
        bad_debt: Option<Vec<f64>>,
    ) -> Result<Ledger> {
        let n = net.len();
        let net_source = Source::new(net, source.probs().to_vec())?;
        let mut ceded_premium = vec![0.0; n];
        let mut commission = vec![0.0; n];
        let (mut premium_varies, mut commission_varies) = (false, false);
        for f in covers {
            premium_varies |= f.premium_varies;
            for k in 0..n {
                ceded_premium[k] += f.premium[k];
                commission[k] += f.flat;
            }
            for v in [&f.sliding, &f.profit, &f.bonus].into_iter().flatten() {
                commission_varies = true;
                for k in 0..n {
                    commission[k] += v[k];
                }
            }
        }
        let prem = match &self.premium_label {
            Some(l) => format!("{l} (net)"),
            None => "net premium".into(),
        };
        let loss = format!("{} (net)", self.loss_key());
        let mut obligation = vec![Leg::of(loss.clone(), |x| x).kind(LegKind::Loss)];
        // Received: a negative obligation books positive.
        if commission_varies {
            obligation.push(
                Leg::values("commission", commission.iter().map(|c| -c).collect())
                    .kind(LegKind::Commission),
            );
        } else if commission[0] != 0.0 {
            obligation.push(Leg::constant("commission", -commission[0]).kind(LegKind::Commission));
        }
        // A loss-basis expense on each atom's gross loss (the consolidated
        // margin is then the walk's net margin atom by atom), or at its mean.
        let at_mean: Vec<f64>;
        let gross = if self.expense_at_mean {
            let m: f64 = source
                .values()
                .iter()
                .zip(source.probs())
                .map(|(x, p)| x * p)
                .sum();
            at_mean = vec![m; source.values().len()];
            &at_mean[..]
        } else {
            source.values()
        };
        let mut taken = vec![prem.clone(), loss, "commission".into()];
        if let Some(v) = bad_debt {
            obligation.push(Leg::values(BAD_DEBT, v).kind(LegKind::Loss));
            taken.push(BAD_DEBT.into());
        }
        obligation.extend(self.expense_legs(Some(gross), &taken));
        let net_premium = if premium_varies {
            Leg::values(
                prem,
                ceded_premium.iter().map(|c| self.premium - c).collect(),
            )
        } else {
            Leg::constant(prem, self.premium - ceded_premium[0])
        };
        Ledger::single(
            &net_source,
            self.name.clone(),
            Role::Sell,
            vec![net_premium.kind(LegKind::Premium)],
            obligation,
            "margin",
        )
    }
}

/// The label of the panel's bad debt: its row on the consolidated face, and
/// the suffix of each cover's leg on a walk or a peel.
const BAD_DEBT: &str = "reinsurance bad debt";

/// The panel's tolerance on a named layer's lines summing to 1, as
/// `Panel::apply` takes it.
const LINES_TOLERANCE: f64 = 1e-9;

/// Each reinsurer's lines on the covers whose layers are named `names`, in
/// order: `(i, s)`, `i` an index into `names`, every layer sharing the
/// line's name taking it, as a tower's result keys same-named layers as one
/// component. The first `first` names are one tower's and the rest
/// another's: a line on a name both towers use is refused, since it would
/// not say which layer it places.
///
/// # Errors
///
/// A panel with a [`Panel::driver`] (the ledger ranks the atoms on the
/// gross loss) or a [`Panel::setoff`] (the ledger's bad debt reads no
/// premiums from the covers), a line on a layer no cover has, a named layer whose lines
/// do not sum to 1, or a line on a name both towers use.
fn panel_lines(panel: &Panel, names: &[&str], first: usize) -> Result<Vec<Vec<(usize, f64)>>> {
    if panel.driver.is_some() {
        return Err(Error::Data(
            "the ledger ranks the years by the gross loss: a panel with a driver (one value per \
             simulated year) does not apply to a source's atoms"
                .into(),
        ));
    }
    if panel.setoff.is_some() {
        return Err(Error::Data(
            "the ledger's bad debt has no set-off: a panel with a set-off (Panel::setoff) \
             applies to a tower's result with Panel::apply"
                .into(),
        ));
    }
    if panel.factor != DefaultFactor::Gaussian {
        return Err(Error::Data(format!(
            "the ledger's bad debt averages the Gaussian factor over each atom's ranks: a \
             panel with a {} factor (Panel::factor) applies to a tower's result with \
             Panel::apply",
            panel.factor.describe()
        )));
    }
    let mut distinct: Vec<&str> = Vec::new();
    for &m in names {
        if !distinct.contains(&m) {
            distinct.push(m);
        }
    }
    let (one, other) = names.split_at(first);
    let mut totals = vec![0.0; distinct.len()];
    let mut lines = vec![Vec::new(); panel.reinsurers.len()];
    for line in &panel.lines {
        let Some(d) = distinct.iter().position(|&m| m == line.layer) else {
            return Err(Error::Data(format!(
                "the panel has a line on {:?}, which is not a layer of the ledger's covers",
                line.layer
            )));
        };
        if one.contains(&distinct[d]) && other.contains(&distinct[d]) {
            return Err(Error::Data(format!(
                "the panel has a line on {:?}, the name of an aggregate layer and of an \
                 occurrence layer: name them apart",
                line.layer
            )));
        }
        totals[d] += line.line;
        for (i, _) in names.iter().enumerate().filter(|(_, m)| **m == line.layer) {
            lines[line.reinsurer].push((i, line.line));
        }
    }
    for (d, &total) in totals.iter().enumerate() {
        if total != 0.0 && (total - 1.0).abs() > LINES_TOLERANCE {
            return Err(Error::Data(format!(
                "the lines on {:?} sum to {total}: a named layer's lines must sum to 1",
                distinct[d]
            )));
        }
    }
    // As `Panel::apply` does: lines that sum to 1 only to 1e-9 are divided
    // by their sum, and lines that sum to exactly 1 are used as written.
    for lines in &mut lines {
        for (i, s) in lines.iter_mut() {
            let d = distinct
                .iter()
                .position(|&m| m == names[*i])
                .expect("a line's layer is a distinct name");
            if totals[d] != 1.0 {
                *s /= totals[d];
            }
        }
    }
    Ok(lines)
}

/// Each reinsurer's lines on the cession columns of a per-atom ledger: the
/// layers of the aggregate tower `agg`, by index, then the occurrence tier
/// `occ` as one column (index `agg`'s layer count), whose cession the joint
/// source carries only in total. A reinsurer's exposure on that column is
/// its line on the tier's total, so its line must be the same on every
/// occurrence layer with a share, exactly.
///
/// # Errors
///
/// As [`panel_lines`], and a reinsurer whose lines differ at all between
/// two occurrence layers with a share.
fn ledger_lines(
    panel: &Panel,
    occ: Option<&Tower>,
    agg: Option<&Tower>,
) -> Result<Vec<Vec<(usize, f64)>>> {
    let mut names: Vec<&str> = agg.map_or(Vec::new(), |t| {
        t.layers.iter().map(|l| l.name.as_str()).collect()
    });
    let n_agg = names.len();
    if let Some(t) = occ {
        names.extend(t.layers.iter().map(|l| l.name.as_str()));
    }
    let lines = panel_lines(panel, &names, n_agg)?;
    let Some(t) = occ else {
        return Ok(lines);
    };
    let live: Vec<usize> = (0..t.layers.len())
        .filter(|&j| t.layers[j].share != 0.0)
        .collect();
    let mut out = Vec::with_capacity(lines.len());
    for (r, lines) in lines.into_iter().enumerate() {
        let on = |j: usize| -> f64 {
            lines
                .iter()
                .filter(|&&(i, _)| i == n_agg + j)
                .map(|&(_, s)| s)
                .sum()
        };
        // Exactly the same: the tier's columns are one total, so any
        // difference, however small, would put a layer's cession on the
        // wrong line (a line of 0 against one of 1e-10 on a cession of 1e12
        // is a credit loss of 100 against 0).
        let s = live.first().map_or(0.0, |&j| on(j));
        if let Some(&j) = live.iter().find(|&&j| on(j) != s) {
            return Err(Error::Data(format!(
                "reinsurer {:?} writes {} of occurrence layer {:?} and {s} of {:?}: the joint \
                 source carries the occurrence tier's total cession, so a reinsurer's line must \
                 be the same on every occurrence layer (occurrence_peel takes each layer's own)",
                panel.reinsurers[r].name,
                on(j),
                t.layers[j].name,
                t.layers[live[0]].name
            )));
        }
        let mut kept: Vec<(usize, f64)> = lines.into_iter().filter(|&(i, _)| i < n_agg).collect();
        if s > 0.0 {
            kept.push((n_agg, s));
        }
        out.push(kept);
    }
    Ok(out)
}

/// Whether any reinsurer has a line on one of the columns `idx`.
fn placed(lines: &[Vec<(usize, f64)>], idx: &[usize]) -> bool {
    lines
        .iter()
        .any(|l| l.iter().any(|(i, s)| *s > 0.0 && idx.contains(i)))
}

/// The panel's expected credit loss at each atom, split over the cession
/// columns: `ceded[k][i]` is column `i`'s ceded loss at atom `k` of the
/// gross losses `gross` (masses `probs`), and `lines` each reinsurer's
/// lines on the columns ([`panel_lines`]). Reinsurer `r`'s exposure is
/// `E_rk`, the sum of `s x_ki` over its lines, with its collateral `C_r`
/// netted once across all of them; its expected credit loss is `c_rk = (1
/// - R_r) (E_rk - C_r)^+ pbar_rk`, `pbar_rk` its probability of default
/// averaged over the atom's interval of gross-loss ranks; column `i` gets
/// `c_rk s x_ki / E_rk` (`reinsurer-default.md` decision (f)), so an
/// atom's columns sum to the panel's credit loss there, exactly as
/// [`Panel::apply`] splits a simulated year's.
fn bad_debt(
    panel: &Panel,
    lines: &[Vec<(usize, f64)>],
    ceded: &[Vec<f64>],
    gross: &[f64],
    probs: &[f64],
) -> Vec<Vec<f64>> {
    let bounds = rank_bounds(gross, probs);
    let quantiles: Vec<f64> = panel
        .reinsurers
        .iter()
        .map(|r| norm_quantile(r.probability))
        .collect();
    ceded
        .iter()
        .zip(&bounds)
        .map(|(x, &(lo, hi))| {
            let mut out = vec![0.0; x.len()];
            for ((re, &q), lines) in panel.reinsurers.iter().zip(&quantiles).zip(lines) {
                let e: f64 = lines.iter().map(|&(i, s)| s * x[i]).sum();
                let uncovered = (e - re.collateral).max(0.0);
                if uncovered <= 0.0 {
                    continue;
                }
                let credit = (1.0 - re.recovery)
                    * uncovered
                    * default_given_rank(re.probability, q, re.correlation, lo, hi);
                if credit == 0.0 {
                    continue;
                }
                for &(i, s) in lines {
                    out[i] += credit * (s * x[i] / e);
                }
            }
            out
        })
        .collect()
}

/// A cover's bad debt leg, `<label> bad debt`: a negative obligation of its
/// buy group (a contra-recovery, booked negative) of kind
/// [`LegKind::Loss`], from the credit loss `values` at each atom.
fn bad_debt_leg(label: &str, values: &[f64]) -> Leg {
    Leg::values(
        format!("{label} bad debt"),
        values.iter().map(|c| -c).collect(),
    )
    .kind(LegKind::Loss)
}

/// Each layer's bad debt on the stitched peel as a fixed multiple `beta`
/// of its recovery, and whether the panel places it: the layers of
/// `occurrence`, then those of `aggregate`. Every row of the stitched peel
/// is its own marginal, so the bad debt is booked only where it is a linear
/// map of a layer's recovery: when every reinsurer whose credit loss can
/// be above 0 (a line that is not 0, a probability of default above 0 and
/// a recovery below 1) has no collateral and a probability of default that
/// does not move with the gross loss (no correlation, or a certain
/// default). Then reinsurer `r`'s credit loss is `(1 - R_r) p_r
/// E_r`, and decision (f) gives layer `l` the multiple `beta_l = sum over r
/// of (1 - R_r) p_r s_rl` of its recovery. Behind an aggregate tower the
/// occurrence layers carry none, since the aggregate running nets would
/// then need the joint of the occurrence net and its bad debt.
///
/// # Errors
///
/// As [`panel_lines`], and a panel whose bad debt is not such a multiple.
#[allow(clippy::type_complexity)]
fn stitched_bad_debt(
    panel: Option<&Panel>,
    occurrence: &Tower,
    aggregate: Option<&Tower>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<bool>, Vec<bool>)> {
    let n_occ = occurrence.layers.len();
    let n_agg = aggregate.map_or(0, |t| t.layers.len());
    let Some(panel) = panel else {
        return Ok((
            vec![0.0; n_occ],
            vec![0.0; n_agg],
            vec![false; n_occ],
            vec![false; n_agg],
        ));
    };
    let mut names: Vec<&str> = occurrence.layers.iter().map(|l| l.name.as_str()).collect();
    if let Some(t) = aggregate {
        names.extend(t.layers.iter().map(|l| l.name.as_str()));
    }
    let lines = panel_lines(panel, &names, n_occ)?;
    let mut beta = vec![0.0; names.len()];
    let mut lined = vec![false; names.len()];
    for (re, lines) in panel.reinsurers.iter().zip(&lines) {
        let mut net_lines = vec![0.0; names.len()];
        for &(i, s) in lines {
            lined[i] |= s > 0.0;
            net_lines[i] += s;
        }
        // A reinsurer whose credit loss is 0 at every atom (it cannot
        // default, recovers everything, or writes nothing) adds no bad
        // debt, whatever its collateral or correlation.
        if re.probability == 0.0 || re.recovery == 1.0 || net_lines.iter().all(|&s| s == 0.0) {
            continue;
        }
        if re.collateral != 0.0 || (re.correlation != 0.0 && re.probability != 1.0) {
            return Err(Error::Data(format!(
                "reinsurer {:?} has collateral or a correlation: its bad debt on the stitched \
                 peel would need the joint of the layers' recoveries and the gross loss, which \
                 no row carries; book it with occurrence_ledger over the joint source",
                re.name
            )));
        }
        for &(i, s) in lines {
            beta[i] += (1.0 - re.recovery) * re.probability * s;
        }
    }
    if aggregate.is_some() && beta[..n_occ].iter().any(|&b| b != 0.0) {
        return Err(Error::Data(
            "an occurrence layer's bad debt on the stitched peel would make the aggregate \
             covers' running nets depend on two marginals at once; book it with \
             occurrence_ledger over the joint source"
                .into(),
        ));
    }
    let agg_beta = beta.split_off(n_occ);
    let agg_lined = lined.split_off(n_occ);
    Ok((beta, agg_beta, lined, agg_lined))
}

/// Each atom's interval of ranks `(F(x-), F(x)]` of `values` under the
/// masses `probs`: atoms with equal values share one interval, as ties
/// broken at random share their ranks (`reinsurer-default.md` decision
/// (h)).
fn rank_bounds(values: &[f64], probs: &[f64]) -> Vec<(f64, f64)> {
    let n = values.len();
    let total: f64 = probs.iter().sum();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut out = vec![(0.0, 0.0); n];
    let (mut i, mut below) = (0, 0.0);
    while i < n {
        let mut j = i;
        let mut mass = 0.0;
        while j < n && values[order[j]] == values[order[i]] {
            mass += probs[order[j]];
            j += 1;
        }
        let lo = below / total;
        below += mass;
        let hi = if j == n { 1.0 } else { below / total };
        for &k in &order[i..j] {
            out[k] = (lo, hi);
        }
        i = j;
    }
    out
}

/// The average over `U` in `(lo, hi]` of the one-factor probability of
/// default `Phi((q + sqrt(rho) Phi^-1(U)) / sqrt(1 - rho))`, `q =
/// Phi^-1(p)`, as [`Panel::apply`] draws it: `P(a < X <= b, Y <= q) / (hi
/// - lo)` with `(X, Y)` standard bivariate normal at correlation
/// `-sqrt(rho)`, `a = Phi^-1(lo)` and `b = Phi^-1(hi)`, so the averages
/// over a partition of `[0, 1]` weighted by width sum to `p`. An interval
/// narrower than `1e-12` takes the value at its midpoint.
fn default_given_rank(p: f64, q: f64, rho: f64, lo: f64, hi: f64) -> f64 {
    if p == 0.0 || p == 1.0 || rho == 0.0 {
        return p;
    }
    let s = rho.sqrt();
    if hi - lo <= 1e-12 {
        let u = 0.5 * (lo + hi);
        return if u <= 0.0 {
            0.0
        } else if u >= 1.0 {
            1.0
        } else {
            norm_cdf((q + s * norm_quantile(u)) / (1.0 - rho).sqrt())
        };
    }
    let joint = |u: f64| {
        if u <= 0.0 {
            0.0
        } else if u >= 1.0 {
            p
        } else {
            bivariate_norm_cdf(norm_quantile(u), q, -s)
        }
    };
    ((joint(hi) - joint(lo)) / (hi - lo)).clamp(0.0, 1.0)
}

/// A stitched peel's step: its label, premium, commission, recovery and
/// running net.
type PeelStep = (String, f64, f64, Atoms, Atoms);

/// A stitched row's atoms: values (the grid's points, or exact values off
/// it) and their masses.
#[derive(Clone)]
struct Atoms {
    values: Vec<f64>,
    probs: Vec<f64>,
}

impl Atoms {
    /// The same masses at each value times `scale`.
    fn scaled(&self, scale: f64) -> Atoms {
        Atoms {
            values: self.values.iter().map(|x| x * scale).collect(),
            probs: self.probs.clone(),
        }
    }
}

/// Each occurrence layer's fixed share `kappa_l` of a claim on the stitched
/// peel when one of them carries bad debt: its cession of a claim `x` must
/// be `kappa_l x` at every point of the severity's support (to `1e-12` of
/// `x`), a quota share over the claims the severity can produce. Then its
/// annual recovery is `kappa_l` times the gross aggregate, and the running
/// net after the layers `T` is `1 - sum over T of (1 - beta_l) kappa_l`
/// times it: each such row is the gross aggregate's atoms scaled, exact,
/// with the gross aggregate's masses, so every row loses the same tail mass
/// on the grid and the mean column foots. Any other layer would make a
/// running net the sum of the plain net and the bad debt, two marginals
/// whose joint no row carries, and compounding the net's per-claim values
/// on the grid would split each between two grid points.
///
/// # Errors
///
/// An occurrence layer with a share whose cession is not such a fixed
/// share of each claim.
fn stitched_shares(
    severity: &Grid,
    per_claim: &[Vec<f64>],
    occurrence: &Tower,
    covers: &[(String, Vec<usize>)],
) -> Result<Vec<f64>> {
    let h = severity.step();
    let support: Vec<usize> = (0..severity.len())
        .filter(|&k| severity.probs()[k] > 0.0)
        .collect();
    let top = support.last().copied().unwrap_or(0);
    let mut kappa = vec![0.0; occurrence.layers.len()];
    for (_, idx) in covers {
        let i = idx[0];
        let k_top = if top == 0 {
            0.0
        } else {
            per_claim[top][i] / (top as f64 * h)
        };
        if let Some(&k) = support.iter().find(|&&k| {
            let x = k as f64 * h;
            (per_claim[k][i] - k_top * x).abs() > 1e-12 * x
        }) {
            return Err(Error::Data(format!(
                "occurrence layer {:?} cedes {} of a claim of {} and {} of one of {}: with bad \
                 debt on an occurrence layer, the stitched peel needs every occurrence layer to \
                 cede a fixed share of each claim, since a running net would otherwise be the \
                 plain net plus the bad debt, whose joint no row carries; walk the occurrence \
                 tier with occurrence_ledger over the joint source",
                occurrence.layers[i].name,
                per_claim[k][i],
                k as f64 * h,
                per_claim[top][i],
                top as f64 * h
            )));
        }
        kappa[i] = k_top;
    }
    Ok(kappa)
}

/// `mass` split linearly between the grid points around index `u`
/// (`aggregate`'s linear `_rebucket_to_grid`), kept within the grid.
fn spread(out: &mut [f64], u: f64, mass: f64) {
    let n = out.len();
    let j = u.floor().max(0.0);
    let w = (u - j).clamp(0.0, 1.0);
    let j = (j as usize).min(n - 1);
    out[j] += mass * (1.0 - w);
    if w > 0.0 {
        out[(j + 1).min(n - 1)] += mass * w;
    }
}

/// The mean of masses `probs` at `values`, normalized.
fn mean_of(values: &[f64], probs: &[f64]) -> f64 {
    let total: f64 = probs.iter().sum();
    values.iter().zip(probs).map(|(x, p)| x * p).sum::<f64>() / total
}

/// `(label, layers)` of each aggregate cover group: one per stage on a
/// walk (named after its first layer), one per layer on a peel, the highest
/// or the lowest first within each stage. Zero shares are left out.
fn agg_covers(tower: &Tower, face: Face) -> Vec<(String, Vec<usize>)> {
    let mut covers: Vec<(String, Vec<usize>)> = Vec::new();
    let mut start = 0;
    while start < tower.layers.len() {
        let stage = tower.stages[start];
        let end = start
            + tower.stages[start..]
                .iter()
                .take_while(|&&s| s == stage)
                .count();
        let idx: Vec<usize> = (start..end)
            .filter(|&i| tower.layers[i].share != 0.0)
            .collect();
        match face {
            Face::Walk if !idx.is_empty() => {
                covers.push((tower.layers[idx[0]].name.clone(), idx));
            }
            Face::PeelTopDown => {
                covers.extend(
                    idx.iter()
                        .rev()
                        .map(|&i| (tower.layers[i].name.clone(), vec![i])),
                );
            }
            Face::PeelBottomUp => {
                covers.extend(idx.iter().map(|&i| (tower.layers[i].name.clone(), vec![i])));
            }
            _ => {}
        }
        start = end;
    }
    covers
}

/// A cover's cash flows at each atom: its premium (swing rated, or fixed),
/// its recovery, its flat commission, and its sliding-scale and profit
/// commissions when it has them.
struct Flows {
    premium: Vec<f64>,
    premium_varies: bool,
    recovery: Vec<f64>,
    flat: f64,
    sliding: Option<Vec<f64>>,
    profit: Option<Vec<f64>>,
    /// The no-claims bonus at each atom, when a layer has one (#592).
    bonus: Option<Vec<f64>>,
}

impl Flows {
    /// Fixed terms only, with the cover's total recovery at each atom.
    fn fixed(layers: &[&Layer], recovery: Vec<f64>) -> Self {
        let premium: f64 = layers.iter().map(|l| l.premium).sum();
        Self {
            premium: vec![premium; recovery.len()],
            premium_varies: false,
            recovery,
            flat: layers.iter().map(|l| flat_commission(l)).sum(),
            sliding: None,
            profit: None,
            bonus: None,
        }
    }

    /// The layers `idx` of `tower`, `ceded[k][i]` layer `i`'s ceded loss at
    /// atom `k`: each term at the layer's own annual ceded loss.
    fn of(tower: &Tower, idx: &[usize], ceded: &[Vec<f64>]) -> Self {
        let layers: Vec<&Layer> = idx.iter().map(|&i| &tower.layers[i]).collect();
        let at = |f: &dyn Fn(&Layer, f64) -> f64| -> Vec<f64> {
            ceded
                .iter()
                .map(|c| idx.iter().zip(&layers).map(|(&i, l)| f(l, c[i])).sum())
                .collect()
        };
        let sliding = layers
            .iter()
            .any(|l| matches!(l.commission, Some(Commission::SlidingScale(_))));
        let profit = layers.iter().any(|l| l.profit_commission.is_some());
        Self {
            premium: at(&|l, c| l.premium_for(c)),
            premium_varies: layers.iter().any(|l| l.swing.is_some()),
            recovery: at(&|_, c| c),
            flat: layers.iter().map(|l| flat_commission(l)).sum(),
            sliding: sliding.then(|| {
                at(&|l, c| match l.commission {
                    Some(Commission::SlidingScale(_)) => l.ceding_commission_for(c),
                    _ => 0.0,
                })
            }),
            profit: profit.then(|| at(&|l, c| l.profit_commission_for(c))),
            bonus: layers
                .iter()
                .any(|l| l.no_claims_bonus.is_some())
                .then(|| at(&|l, c| l.no_claims_bonus_for(c))),
        }
    }
}

/// `name`, or `<label> name` when another group took it.
fn free_label(name: &str, label: &str, taken: &mut Vec<String>) -> String {
    let key = if taken.iter().any(|t| t == name) {
        format!("{label} {name}")
    } else {
        name.to_string()
    };
    taken.push(key.clone());
    key
}

/// A cover's buy group: its premium, its recovery and its commissions at
/// each atom, labelled as `aggregate`'s (a sliding-scale or profit
/// commission is `sliding commission` or `profit commission`, prefixed by
/// the cover's label when another cover took that name).
fn cover_group(label: String, f: Flows, taken: &mut Vec<String>) -> Group {
    let premium = if f.premium_varies {
        Leg::values(format!("{label} premium"), f.premium)
    } else {
        Leg::constant(format!("{label} premium"), f.premium[0])
    };
    let mut g = Group::buy(label.clone())
        .consideration(premium.kind(LegKind::Premium))
        .obligation(Leg::values(format!("{label} recovery"), f.recovery).kind(LegKind::Recovery));
    if let Some(v) = f.sliding {
        let key = free_label("sliding commission", &label, taken);
        g = g.obligation(Leg::values(key, v).kind(LegKind::Commission));
    }
    if let Some(v) = f.profit {
        let key = free_label("profit commission", &label, taken);
        g = g.obligation(Leg::values(key, v).kind(LegKind::Commission));
    }
    if let Some(v) = f.bonus {
        let key = free_label("no-claims bonus", &label, taken);
        g = g.obligation(Leg::values(key, v).kind(LegKind::Commission));
    }
    if f.flat != 0.0 {
        g = g.obligation(
            Leg::constant(format!("{label} commission"), f.flat).kind(LegKind::Commission),
        );
    }
    g
}

/// Whether an occurrence tier is one layer with annual terms or paid
/// reinstatements, applied to the joint's unlimited annual cession.
fn annual_occurrence(tower: &Tower) -> Option<&Layer> {
    match tower.layers.as_slice() {
        [l] if l.has_annual_terms() || !l.reinstatement_rates.is_empty() => Some(l),
        _ => None,
    }
}

/// The occurrence tier's cash flows at each atom, `ceded` the joint's
/// unlimited annual cession (at the placed share): with one layer carrying
/// annual terms, its recovery `share × after_terms(R / share)` and its
/// premium plus the reinstatement premium on that layer loss
/// (`aggregate`'s `A(R)` and `D + h(R)`); otherwise the cession itself and
/// the fixed premium.
fn occurrence_flows(tower: &Tower, ceded: &[f64]) -> Flows {
    let Some(l) = annual_occurrence(tower) else {
        let live: Vec<&Layer> = tower.layers.iter().filter(|l| l.share != 0.0).collect();
        return Flows::fixed(&live, ceded.to_vec());
    };
    let loss: Vec<f64> = ceded
        .iter()
        .map(|&r| {
            if l.share > 0.0 {
                l.after_terms(r / l.share)
            } else {
                0.0
            }
        })
        .collect();
    let premium: Vec<f64> = loss
        .iter()
        .map(|&x| l.premium + l.reinstatement_premium_on(x))
        .collect();
    Flows {
        premium,
        premium_varies: !l.reinstatement_rates.is_empty(),
        recovery: loss.iter().map(|x| l.share * x).collect(),
        flat: flat_commission(l),
        sliding: None,
        profit: None,
        bonus: None,
    }
}

/// The tower each claim is ceded to: a single layer's annual terms and
/// reinstatements stripped, as they apply to the year's total.
fn per_claim(tower: &Tower) -> Result<Tower> {
    match annual_occurrence(tower) {
        Some(l) => {
            let mut l = l.clone();
            l.aggregate_deductible = 0.0;
            l.aggregate_limit = f64::INFINITY;
            l.corridor = None;
            l.reinstatement_rates = Vec::new();
            Tower::new(vec![l])
        }
        None => Ok(tower.clone()),
    }
}

/// Refuses an occurrence tier the joint cannot carry: annual terms or
/// reinstatements on a tier of several layers (the joint carries the
/// tier's total cession), or loss-sensitive terms.
fn check_occurrence(tower: &Tower) -> Result<()> {
    if let Some(d) = tower.deals.first() {
        return Err(Error::Data(format!(
            "deal {:?} reads the loss ratio of several layers together; as in aggregate, \
             loss-sensitive terms go on an aggregate cover",
            d.name
        )));
    }
    if annual_occurrence(tower).is_some() {
        let l = &tower.layers[0];
        if l.pro_rata_time {
            return Err(Error::Data(format!(
                "occurrence layer {:?} has reinstatements pro rata as to time; the joint carries \
                 no event times",
                l.name
            )));
        }
    }
    for l in &tower.layers {
        let annual = l.has_annual_terms() || !l.reinstatement_rates.is_empty();
        if annual && tower.layers.len() > 1 {
            return Err(Error::Data(format!(
                "occurrence layer {:?} has annual terms or reinstatements on a tier of several \
                 layers; the joint source carries the tier's total cession, so only a tier of \
                 one layer may have them",
                l.name
            )));
        }
        let variable = l.swing.is_some()
            || matches!(l.commission, Some(Commission::SlidingScale(_)))
            || matches!(l.brokerage, Some(Commission::SlidingScale(_)))
            || l.profit_commission.is_some()
            || l.no_claims_bonus.is_some();
        if variable {
            return Err(Error::Data(format!(
                "occurrence layer {:?} has loss-sensitive terms; as in aggregate, they go on an \
                 aggregate cover",
                l.name
            )));
        }
    }
    Ok(())
}

/// Joint amounts for one event, before annual terms. The ledger books
/// placed amounts. The distribution applies annual terms before the share.
pub(crate) fn occurrence_pairs(
    severity: &Grid,
    occurrence: &Tower,
    joint_losses: bool,
) -> Result<JointGrid> {
    check_events(occurrence)?;
    check_occurrence(occurrence)?;
    let mut claims = per_claim(occurrence)?;
    if joint_losses && annual_occurrence(occurrence).is_some() {
        // A single layer's deductible and limit act at full share.
        claims.layers[0].share = 1.0;
    }
    crate::compound::require_zero_origin(severity)?;
    let h = severity.step();
    let cession: Vec<f64> = (0..severity.len())
        .map(|k| {
            claims
                .year(&[severity.x(k)], None, None)
                .iter()
                .map(|(c, _)| c)
                .sum()
        })
        .collect();
    // The ledger needs only gross and ceded and can carry a negative
    // retention. A joint loss grid has a net axis starting at zero.
    let cols = if joint_losses {
        severity.len()
    } else {
        cession
            .iter()
            .map(|c| (c / h).floor() as usize + 2)
            .max()
            .unwrap_or(1)
    };
    let mut probs = vec![0.0; severity.len() * cols];
    for (k, (&p, &c)) in severity.probs().iter().zip(&cession).enumerate() {
        if p == 0.0 {
            continue;
        }
        let mut u = c / h;
        if joint_losses {
            let nearest = u.round();
            if (u - nearest).abs() <= 1e-9 * nearest.max(1.0) {
                u = nearest;
            }
            if !u.is_finite() || u > k as f64 {
                return Err(Error::Data("the joint net loss grid requires ceded loss no greater than gross for every claim".into()));
            }
        }
        let j = u.floor();
        let w = u - j;
        let j = j as usize;
        probs[k * cols + j] += p * (1.0 - w);
        if w > 0.0 {
            probs[k * cols + j + 1] += p * w;
        }
    }
    JointGrid::new([h, h], [severity.len(), cols], probs)
}

/// The joint source of the annual gross loss and the annual loss ceded by
/// the per-occurrence covers of `occurrence`, `aggregate`'s
/// `occ_bivariate(views=('gross', 'ceded'))`: each claim `X` on the
/// severity's grid goes to `(X, c(X))`, `c` the tower's cession of one
/// event (inuring stages applied per event), split linearly between the
/// two grid points around it when it falls between them; the pairs are
/// compounded by [`fft_bivariate`](crate::bivariate::fft_bivariate) on
/// `points` points per axis, cells below `1e-15` of the total mass are
/// dropped as round-off (`aggregate`'s floor), and the rest are the atoms.
/// A tier of one layer with annual terms or reinstatements cedes each
/// claim without them: the second coordinate is then the unlimited annual
/// cession, which [`Book::occurrence_ledger`] caps.
///
/// ```
/// use prospicio_aggregate::pnl::occurrence_source;
/// use prospicio_aggregate::{Layer, Tower};
/// use prospicio_prob::{Grid, Poisson};
///
/// // Claims of 1, 2 or 4; a cover of 2 xs 2 on each.
/// let severity = Grid::new(1.0, vec![0.0, 0.5, 0.3, 0.0, 0.2]).unwrap();
/// let cover = Tower::new(vec![Layer::xol("occ 2 xs 2", 2.0, 2.0).unwrap()]).unwrap();
/// let (joint, _) =
///     occurrence_source(&Poisson::new(2.0).unwrap(), &severity, &cover, [64, 32]).unwrap();
/// let ceded = joint.second().unwrap();
/// let mean: f64 = ceded.iter().zip(joint.probs()).map(|(c, p)| c * p).sum();
/// assert!((mean - 0.8).abs() < 1e-12); // 2 claims × 0.2 × 2
/// ```
///
/// # Errors
///
/// Annual terms or reinstatements on a tier of several layers, a layer that
/// needs each event's sum insured or time, loss-sensitive terms, or what
/// [`fft_bivariate`](crate::bivariate::fft_bivariate) refuses.
pub fn occurrence_source<N: Counting + ?Sized>(
    frequency: &N,
    severity: &Grid,
    occurrence: &Tower,
    points: [usize; 2],
) -> Result<(Source, BivariateReport)> {
    let h = severity.step();
    let pairs = occurrence_pairs(severity, occurrence, false)?;
    let (joint, report) = fft_bivariate(frequency, &pairs, points)?;
    let total: f64 = joint.probs().iter().map(|p| p.abs()).sum();
    let floor = 1e-15 * total;
    let [na, nb] = joint.shape();
    let (mut xs, mut ys, mut ps) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..na {
        for j in 0..nb {
            let p = joint.prob(i, j);
            if p >= floor && p > 0.0 {
                xs.push(i as f64 * h);
                ys.push(j as f64 * h);
                ps.push(p);
            }
        }
    }
    Ok((Source::joint(xs, ys, ps)?, report))
}

/// Each layer's ceded loss at each annual total.
fn ceded_at(tower: &Tower, totals: &[f64]) -> Vec<Vec<f64>> {
    totals
        .iter()
        .map(|&x| {
            tower
                .year(&[x], None, None)
                .into_iter()
                .map(|(c, _)| c)
                .collect()
        })
        .collect()
}

/// Each deal with a ceding commission: its name, its sections and its
/// commission at each annual total, read on the sections' scale keys
/// together for the year alone. Brokerage stays out of the cedant's ledger.
fn deal_commissions(tower: &Tower, totals: &[f64]) -> Vec<(String, Vec<usize>, Vec<f64>)> {
    let keys: Vec<Vec<f64>> = totals.iter().map(|&x| tower.year_keyed(&[x]).1).collect();
    tower
        .deals
        .iter()
        .zip(tower.deal_sections())
        .enumerate()
        .filter(|(_, (d, _))| d.commission.is_some())
        .map(|(j, (d, sections))| {
            let v = keys
                .iter()
                .map(|k| {
                    let key = sections.iter().map(|&i| k[i]).sum();
                    tower.deal_terms_at(j, &sections, key).0
                })
                .collect();
            (d.name.clone(), sections, v)
        })
        .collect()
}

/// A layer's flat ceding commission on its premium.
fn flat_commission(layer: &Layer) -> f64 {
    match &layer.commission {
        Some(Commission::Flat(rate)) => rate * layer.premium,
        _ => 0.0,
    }
}

/// Refuses a layer that needs each event's sum insured or time.
fn check_events(tower: &Tower) -> Result<()> {
    tower.refuse_scope("an annual loss")?;
    tower.refuse_lookback("a ledger, a single year,")?;
    tower.refuse_event_order("an annual loss")?;
    for l in &tower.layers {
        if l.needs_sums_insured() || l.needs_times() {
            return Err(Error::Data(format!(
                "layer {:?} works event by event (a surplus treaty, or reinstatements pro rata \
                 as to time); an annual loss has no events",
                l.name
            )));
        }
    }
    Ok(())
}

/// Refuses an annual cover the builders cannot book: one that needs each
/// event, or paid reinstatements, which belong to an occurrence cover
/// ([`Book::occurrence_ledger`]).
fn check_tower(tower: &Tower) -> Result<()> {
    check_events(tower)?;
    tower.check_scales_on_ceded("the ledger's annual source")?;
    if let Some(l) = tower
        .layers
        .iter()
        .find(|l| !l.reinstatement_rates.is_empty())
    {
        return Err(Error::Data(format!(
            "layer {:?} has paid reinstatements, which apply to an occurrence cover: book it \
             with occurrence_ledger over the joint source",
            l.name
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
