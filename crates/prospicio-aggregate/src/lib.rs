//! Aggregate loss and reinsurance.
//!
//! The collective (frequency-severity) model with closed-form layer
//! moments, compound distributions by Panjer's recursion, FFT and Monte
//! Carlo, and reinsurance layers and towers applied to simulated events
//! or, exactly, to the aggregate grid. See
//! `docs/design/aggregate.md`.
//!
//! This crate holds no numerics of its own beyond the aggregation
//! algorithms: distributions, grids and risk measures come from `prospicio-prob`.
//!
//! # Independence
//!
//! Panjer's recursion and the FFT ([`panjer()`], [`fft()`]) assume the
//! collective model: the claim count independent of the severities and the
//! severities independent and identically distributed. Units combined on a
//! grid, a portfolio's total as the product of its units' transforms, are
//! independent of each other too. Dependence takes another tool:
//! [`fft_bivariate`] or the clash model ([`Clash`]) for two lines hit by the
//! same events or sharing a count, one mixed count on a severity mixture for
//! components that share a mixing variable, and
//! `PredictiveDistribution::reorder_groups` (or `reorder_groups_by_copula`)
//! for a rank correlation or a copula between units' simulated totals.
//! Monte Carlo on an [`EventSet`] keeps whatever dependence its events carry.

pub mod attritional;
pub mod bivariate;
pub mod cat;
pub mod collective;
pub mod compound;
pub mod deal;
pub mod dfa;
pub mod exact;
pub mod fft;
pub mod grid_reinsurance;
pub mod hawkes;
mod joint_reinsurance;
pub mod layer_statistics;
pub mod moments;
pub mod monte_carlo;
pub mod panjer;
pub mod per_risk;
pub mod picks;
pub mod pml;
pub mod pnl;
pub mod reinsurance;
pub mod renewal;
pub mod ruin;
pub mod serial;
pub mod sizing;
pub mod solvency2;
pub mod structural;
pub mod term;
pub mod timeline;
pub mod trials;
pub mod ylt;

pub use attritional::{AttritionalClass, attritional_losses};
pub use bivariate::{BivariateReport, Clash, JointGrid, fft_bivariate};
pub use cat::{EltBucketing, EltGridReport, EventLossTable, UnitEventLossTables};
pub use collective::CollectiveModel;
pub use compound::{CompoundMethod, CompoundReport};
pub use deal::{DealColumn, DealColumns, DealScale, Deduction};
pub use exact::ExactCompound;
pub use fft::{fft, fft_on, fft_with_moments, fft_with_source};
pub use grid_reinsurance::{AnnualGrids, TowerGrids, TowerPrice, ViewPrice};
pub use hawkes::{Hawkes, HawkesFit};
pub use joint_reinsurance::JointLosses;
pub use layer_statistics::{
    AggregateLayerStatistics, CessionStatistics, LayerStatistics, aggregate_layer_statistics,
    occurrence_cession_statistics, occurrence_layer_statistics,
};
pub use moments::{Approximation, ApproximationKind, CompoundMoments, compound_moments};
pub use monte_carlo::{
    EventSet, GroupLabels, PartialYears, TailMixture, simulate_events, simulate_events_observed,
    simulate_events_weighted,
};
pub use panjer::panjer;
pub use per_risk::{PerRiskEvents, PerRiskInuring, per_risk_inuring, per_risk_inuring_events};
pub use picks::{PickedLayer, Picks, layer_loss_picks};
pub use pml::{
    OccurrencePml, OccurrenceView, occurrence_exceedance, occurrence_pml,
    program_occurrence_exceedance, program_occurrence_pml,
};
pub use reinsurance::{
    Basis, CarryForward, Commission, Corridor, DefaultFactor, Layer, LimitAllocation,
    LossSensitivePremium, NoClaimsBonus, Panel, Payout, ProfitCommission, Reinsurer, Setoff, Tower,
};
pub use renewal::{RenewalCount, Wait, WaitGrid, renewal_count};
pub use ruin::{
    FiniteRuin, RenewalRuin, Ruin, SeverityPart, finite_horizon, finite_horizon_poisson,
    pollaczeck_khinchine, wiener_hopf,
};
pub use sizing::{
    AuditSettings, GridAudit, GridCell, GridSize, LatticeBucket, ScoreTerms, Sizing, SizingMethod,
    VALIDATION_EPS, Validation, ValidationFlag, audit_grid, audit_portfolio_grid,
    audit_signed_grid, dyadic_lattice_step, fft_auto, fft_signed_auto, lattice_bucket,
    lattice_candidates, recommend_grid, recommend_portfolio_grid, recommend_signed_grid,
    round_bucket, validate_grid, validate_signed_grid,
};
pub use structural::{StructuralPanel, StructuralReinsurer};
pub use trials::TrialStatistics;
pub use ylt::YearLossTable;

/// Version of this crate as compiled into the running program.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
