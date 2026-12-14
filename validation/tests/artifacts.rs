//! Frozen files of every saved-artifact format and version (#840).
//!
//! Each file under `validation/reference/artifacts/` was written once by the
//! build that added it and is never rewritten. The test reads every file
//! with today's reader and checks that
//!
//! - it loads, and its `format_version` is the one in its name;
//! - today's writer gives the same document back (as JSON values), so a key
//!   renamed or dropped in either the reader or the writer fails here,
//!   naming the file;
//! - what it holds is what the file was made from: towers and distributions
//!   equal the builders below, and fitted models predict as a refit does.
//!
//! A new format version adds a builder to the matching list and runs
//!
//! ```sh
//! cargo test -p prospicio-validation --test validation artifacts::write_missing_artifacts -- --ignored
//! ```
//!
//! which writes only the files that do not exist yet. Never delete and
//! rewrite an existing file: that would hide the change it exists to catch.

use std::path::PathBuf;

use prospicio_aggregate::cat::EventLossTable;
use prospicio_aggregate::ylt::YearLossTable;
use prospicio_aggregate::{
    Commission, DealScale, EventSet, Layer, LimitAllocation, LossSensitivePremium, Tower,
    UnitEventLossTables,
};
use prospicio_bayes::glm::{BayesGlm, BayesGlmFit};
use prospicio_bayes::glmm::{BayesGlmm, BayesGlmmFit};
use prospicio_bayes::nuts::{PosteriorDraws, Sampler};
use prospicio_glm::gam::{Gam, GamFit, PSpline};
use prospicio_glm::glmm::Grouping;
use prospicio_glm::net::{ElasticNet, ElasticNetFit};
use prospicio_glm::{Glm, GlmFit};
use prospicio_models::{Design, Family, Fitted, Link, Model};
use prospicio_nn::{
    AttentionCann, AttentionCannFit, Cann, CannFit, Head, TabularNet, TabularNetFit, Target,
};
use prospicio_prob::copula::{
    Archimedean, Copula, GaussianCopula, NestedArchimedeanCopula, NestedNode, StudentTCopula,
};
use prospicio_prob::copula_serial::AnyCopula;
use prospicio_prob::count_families::{
    CompoundPoisson, CountDist, MixedPoisson, Mixing, ZeroModified,
};
use prospicio_prob::rvine::RVineCopula;
use prospicio_prob::vine::{PairCopula, PairFamily, VineCopula, VineKind};
use prospicio_prob::{
    Counting, Dist, Distribution, Gamma, Kappa, Kumaraswamy, Lognormal, Mixture, NegativeBinomial,
    Pareto, PredictiveDistribution, Provenance, SeverityDist,
};
use prospicio_reserving::ifrs17::paa::{PaaGroup, PaaOptions};
use prospicio_reserving::{
    ChainLadder, ChainLadderFit, DevelopmentColumn, Grain, Long, Month, Triangle,
};
use prospicio_pricing::cashflow::{
    Adjustment, AdjustmentBase, Base, Buffer, CashflowTerms, Dates, FeeBasis,
    Funding, FundingRule, FundingSource, Interest, InterestBasis, MonthlyPatterns,
    ObligationReference, Operating, PerformanceFee, PremiumFlow, Requirement, Term, Timing,
};
use prospicio_pricing::ils::{CatBond, Tranche, TrancheBasis, Trigger};
use prospicio_pricing::payout::PaymentPattern;
use prospicio_pricing::returns::TieredFee;
use serde_json::Value;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("reference/artifacts")
}

fn version_of(text: &str) -> u64 {
    let doc: Value = serde_json::from_str(text).unwrap();
    doc["format_version"].as_u64().unwrap()
}

/// One tower per format version, each needing exactly that version when
/// its file was written. The version 1 tower has a layer that allocates
/// its limit pro rata, which today's writer stamps 14 (#1329): its file
/// keeps version 1, and [`TODAY`] gives the stamp of its rewrite.
fn towers() -> Vec<(u64, Tower)> {
    let xol = |name: &str| Layer::xol(name, 10.0, 5.0).unwrap();
    let rated = |name: &str, attachment: f64| {
        Layer::xol(name, 50.0, attachment)
            .unwrap()
            .premium_rate(1.0, 100.0)
            .unwrap()
    };
    vec![
        (
            1,
            Tower::inuring(vec![
                vec![
                    Layer::quota_share("QS", 0.3)
                        .unwrap()
                        .loss_corridor(1e6, 3e6, 0.5)
                        .unwrap()
                        .premium_rate(1.0, 2e7)
                        .unwrap()
                        .sliding_scale(vec![(0.35, 0.55), (0.3, 0.6), (0.2, 0.75)])
                        .unwrap()
                        .profit_commission(0.15, 0.35)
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
                    Layer::xol("pro rata", 10.0, 5.0)
                        .unwrap()
                        .reinstatements(1)
                        .unwrap()
                        .allocation(LimitAllocation::ProRata)
                        .unwrap(),
                ],
                vec![Layer::stop_loss("SL", f64::INFINITY, 2e7).unwrap()],
            ])
            .unwrap(),
        ),
        (
            2,
            Tower::new(vec![
                Layer::quota_share("QS", 0.3)
                    .unwrap()
                    .premium_rate(1.0, 2e7)
                    .unwrap()
                    .sliding_scale(vec![(0.35, 0.55), (0.2, 0.75)])
                    .unwrap()
                    .profit_commission(0.15, 0.35)
                    .unwrap()
                    .sliding_scale_carry_forward(true, true, Some(3))
                    .unwrap()
                    .profit_commission_carry_forward(None)
                    .unwrap(),
            ])
            .unwrap(),
        ),
        (
            3,
            Tower::new(vec![
                Layer::quota_share("QS", 1.0)
                    .unwrap()
                    .aggregate_limit(120.0)
                    .unwrap()
                    .premium_rate(1.0, 100.0)
                    .unwrap()
                    .sliding_scale(vec![(0.3, 0.5), (0.1, 0.9)])
                    .unwrap()
                    .brokerage_scale(vec![(0.01, 0.5), (0.03, 0.9)])
                    .unwrap()
                    .deduction(prospicio_aggregate::Deduction::premium("tax", 0.03).unwrap())
                    .unwrap()
                    .deduction(prospicio_aggregate::Deduction::loss("tpa", 0.02).unwrap())
                    .unwrap()
                    .deduction(
                        prospicio_aggregate::Deduction::fixed("fronting", 1.5)
                            .unwrap()
                            .outside_nmbf(),
                    )
                    .unwrap()
                    .scales_before_annual_terms()
                    .brokerage_within_commission_range(),
                Layer::xol("XL", 50.0, 50.0)
                    .unwrap()
                    .premium_rate(1.0, 20.0)
                    .unwrap()
                    .brokerage(0.1)
                    .unwrap(),
            ])
            .unwrap(),
        ),
        (
            4,
            Tower::new(vec![rated("A", 0.0), rated("B", 50.0)])
                .unwrap()
                .deal_scale(
                    prospicio_aggregate::DealScale::new("deal", ["A", "B"])
                        .unwrap()
                        .sliding_scale(vec![(0.3, 0.5), (0.1, 0.9)])
                        .unwrap()
                        .carry_forward(true, true, Some(3))
                        .unwrap()
                        .brokerage_scale(vec![(0.01, 0.5), (0.03, 0.9)])
                        .unwrap()
                        .brokerage_within_commission_range(),
                )
                .unwrap(),
        ),
        (
            5,
            Tower::new(vec![xol("L")])
                .unwrap()
                .cover_basis(prospicio_aggregate::timeline::CoverBasis::LossesOccurring),
        ),
        (
            6,
            Tower::new(vec![xol("L")])
                .unwrap()
                .cover_basis(prospicio_aggregate::timeline::CoverBasis::RisksAttaching)
                .interlocking(true),
        ),
        (
            7,
            Tower::new(vec![
                xol("L").scope("peril", &["ws", "fl"]).unwrap(),
                Layer::xol("M", 5.0, 20.0).unwrap(),
            ])
            .unwrap(),
        ),
        (
            8,
            Tower::new(vec![
                Layer::xol("L", 10.0, 5.0)
                    .unwrap()
                    .premium_rate(0.1, 100.0)
                    .unwrap()
                    .no_claims_bonus(0.2, 3, 1.5)
                    .unwrap(),
            ])
            .unwrap(),
        ),
        (
            9,
            Tower::new(vec![
                Layer::xol("lower", 10.0, 10.0)
                    .unwrap()
                    .aggregate_limit(20.0)
                    .unwrap(),
                Layer::xol("top", 10.0, 30.0)
                    .unwrap()
                    .top_and_drop("lower", 10.0)
                    .unwrap(),
                Layer::xol("f", 5.0, 2.0).unwrap().franchise().unwrap(),
                Layer::xol("2nd", 10.0, 5.0)
                    .unwrap()
                    .nth_event(2, 5.0)
                    .unwrap(),
            ])
            .unwrap(),
        ),
        (
            10,
            Tower::new(vec![
                Layer::xol("d", 300.0, 50.0)
                    .unwrap()
                    .disappearing(100.0)
                    .unwrap(),
            ])
            .unwrap(),
        ),
        (
            15,
            Tower::inuring_graph(
                vec![
                    Layer::quota_share("X", 0.25).unwrap(),
                    Layer::quota_share("Y", 0.125).unwrap(),
                    Layer::quota_share("A", 0.125).unwrap(),
                    Layer::quota_share("B", 0.25).unwrap(),
                ],
                vec![("X".into(), "A".into()), ("Y".into(), "B".into())],
            )
            .unwrap(),
        ),
    ]
}

/// The frozen tower files that today's writer stamps at a newer version
/// than their own, with that version: `tower_v1.json` was written before
/// version 14 stamped a pro rata limit allocation (#1329). Its document is
/// otherwise the same, and it still reads to the tower it was made from.
const TODAY: [(&str, u64); 1] = [("tower_v1.json", 14)];

/// The version today's writer stamps on the tower of `file`, frozen at
/// `version`.
fn stamped_today(file: &str, version: u64) -> u64 {
    TODAY
        .iter()
        .find(|(f, _)| *f == file)
        .map_or(version, |&(_, v)| v)
}

/// Towers of format version 14 (#1329, #1330), one file per term that
/// needs it, `tower_v14_<label>.json`.
fn towers_v14() -> Vec<(&'static str, Tower)> {
    let rated = |name: &str, attachment: f64| {
        Layer::xol(name, 50.0, attachment)
            .unwrap()
            .premium_rate(1.0, 100.0)
            .unwrap()
    };
    let mut flat = DealScale::new("deal", ["A", "B"]).unwrap();
    flat.commission = Some(Commission::Flat(0.2));
    vec![
        (
            "pro_rata",
            Tower::new(vec![
                Layer::xol("pro rata", 10.0, 5.0)
                    .unwrap()
                    .reinstatements(1)
                    .unwrap()
                    .allocation(LimitAllocation::ProRata)
                    .unwrap(),
            ])
            .unwrap(),
        ),
        (
            "flat_commission",
            Tower::new(vec![rated("A", 0.0), rated("B", 50.0)])
                .unwrap()
                .deal_scale(flat)
                .unwrap(),
        ),
    ]
}

/// Distributions of `risk_rs.distribution` version 1: a family, a
/// spliced and a plain mixture of families, and a Kumaraswamy and a kappa,
/// families that joined the format at version 1 (#1337, #1338): a new
/// family is a new `family` string and not a new format version.
fn distributions() -> Vec<(&'static str, Dist)> {
    let ln = Lognormal::from_mean_cv(1000.0, 0.5).unwrap();
    let sev = |d: Dist| SeverityDist::try_from(d).unwrap();
    vec![
        ("gamma", Gamma::new(2.0, 500.0).unwrap().into()),
        (
            "kumaraswamy",
            Kumaraswamy::new(0.75, 3.5, 5000.0).unwrap().into(),
        ),
        ("kappa", Kappa::new(-2.5, 1.5, -0.2, 0.5).unwrap().into()),
        (
            "mixture",
            Dist::Mixture(std::sync::Arc::new(
                Mixture::from_dists(vec![
                    (0.7, sev(ln.into())),
                    (0.3, sev(Pareto::new(1e5, 2.0).unwrap().into())),
                ])
                .unwrap(),
            )),
        ),
    ]
}

/// Counts of `risk_rs.count_distribution` version 1: a mixed Poisson with a
/// shift, and a nested zero-modified compound Poisson.
fn counts() -> Vec<(&'static str, CountDist)> {
    let nb = CountDist::NegativeBinomial(NegativeBinomial::new(2.0, 3.0).unwrap());
    let compound = CompoundPoisson::new(1.5, nb).unwrap();
    vec![
        (
            "mixed_poisson",
            CountDist::MixedPoisson(
                MixedPoisson::new(10.0, Mixing::InverseGaussian { cv: 0.5 }, 0.25).unwrap(),
            ),
        ),
        (
            "zero_modified_compound",
            CountDist::ZeroModified(Box::new(
                ZeroModified::new(CountDist::CompoundPoisson(Box::new(compound)), 0.1).unwrap(),
            )),
        ),
    ]
}

/// A provenance record of `risk_rs.provenance` version 1 with every field:
/// two parameters of the same name, a random number seed above 2^53,
/// samplers, two crate versions and an input hash. Built field by field, so
/// neither this build's crate version nor its sampler table enters it.
fn provenance() -> Provenance {
    Provenance {
        model: "collective".into(),
        parameters: vec![
            ("layer".into(), "1m xs 1m".into()),
            ("layer".into(), "2m xs 2m".into()),
            ("note".into(), "a \"quoted\" value".into()),
        ],
        seed: Some(18_446_744_073_709_551_557),
        stream_scheme: Some("chacha20/sim-index/v1".into()),
        samplers: Some(vec![("gamma".into(), "marsaglia-tsang/2026-10".into())]),
        versions: vec![
            ("prospicio-prob".into(), "0.6.0".into()),
            ("prospicio-aggregate".into(), "0.6.0".into()),
        ],
        input_hash: Some(
            "blake3:ed7cae0b254756dbb56c21f9e069020938edd8bd1ddab977a75662dac9e53380".into(),
        ),
        build: None,
    }
}

/// A payment pattern of `risk_rs.payment_pattern` version 1, its shares
/// summing to 1 only within rounding.
fn payment_pattern() -> PaymentPattern {
    PaymentPattern::new(vec![0.5, 1.5, 2.5, 3.5], vec![0.3, 0.3, 0.3, 0.1]).unwrap()
}

/// Monthly patterns of `risk_rs.monthly_patterns` version 1.
fn monthly_patterns() -> MonthlyPatterns {
    let ramp = |over: f64| (1..=8).map(|t| (f64::from(t) / over).min(1.0)).collect();
    MonthlyPatterns::new(vec![1.0; 8], ramp(3.0), ramp(7.0)).unwrap()
}

/// Cash flow terms of `risk_rs.cashflow_terms` version 1 with every
/// optional part set and every rule away from its default: a limit switch,
/// adjustments, funding on listed months by the rise in the obligation, a
/// release on an interval, interest, opening capital, a buffer and a fee.
fn cashflow_terms() -> CashflowTerms {
    let mut t = CashflowTerms::new(
        100.0,
        5,
        monthly_patterns(),
        Requirement::new(vec![
            Term::new(Base::UnearnedPremium, 0.3),
            Term::new(Base::Outstanding, 1.0 / 3.0),
        ])
        .with_floor(2.5)
        .with_limit(1.2, 1.5),
    )
    .unwrap();
    t.commutation_requirement = Requirement::new(vec![Term::new(Base::Fixed, 7.0)]);
    t.premium_flow = PremiumFlow {
        collected_rate: 0.9,
        deduct_commission: true,
        lag: 1,
        adjustments: vec![Adjustment {
            month: 3,
            written_rate: 0.3,
            less_commission: true,
            base: AdjustmentBase::ToDate,
        }],
    };
    t.funding = Funding {
        dates: Dates::Months(vec![0, 2, 4]),
        rule: FundingRule::ObligationIncrease {
            premium_offset: 0.7,
            reference: ObligationReference::RunningMax,
        },
        source: FundingSource::OperatingFirst,
    };
    t.collateral_release = Timing::At(Dates::quarterly());
    t.interest = Interest {
        annual_yield: 0.035,
        basis: InterestBasis::Closing,
    };
    t.operating = Operating {
        opening_fixed: 5.0,
        opening_share: 0.1,
        expense_rate: 0.01,
        buffer: Buffer {
            months: 2,
            paid: true,
            expenses: false,
        },
        release: Timing::AtCommutation,
        fee: Some(PerformanceFee {
            tiers: TieredFee::new(vec![0.0, 0.1], vec![0.1, 0.2]).unwrap(),
            basis: FeeBasis::ProfitOverCapital,
        }),
    };
    t
}

/// A cat bond of `risk_rs.cat_bond` version 1: a parametric trigger, an
/// annual aggregate tranche, a principal and a term of three years.
fn cat_bond() -> CatBond {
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

/// An event set of `risk_rs.event_set` version 1 with every part: sums
/// insured, times, two label dimensions, an aggregate part by label,
/// samplers, an input hash and a random number seed above 2^53. Built from
/// literals, so neither this build's sampler table nor its crate version
/// enters it.
fn event_set_v1() -> EventSet {
    let attritional = PredictiveDistribution::from_draws(
        vec!["peril".into()],
        vec![vec!["flood".into()], vec!["wind".into()]],
        vec![10.0, 0.5, 40.0, 0.0, 30.0, 2.25],
        Provenance::new("attritional"),
    )
    .unwrap();
    EventSet::from_years(
        vec![vec![1.5, 1e-310], vec![], vec![7.0, 2.0, f64::MAX / 4.0]],
        18_446_744_073_709_551_557,
    )
    .unwrap()
    .with_sums_insured(vec![2.0, 1.0, 10.0, 3.0, f64::MAX])
    .unwrap()
    .with_times(vec![0.1, 0.9, 0.0, 0.5, 1.0])
    .unwrap()
    .with_labels(vec![
        (
            "peril".into(),
            ["wind", "flood", "wind", "wind", "flood"].map(String::from).to_vec(),
        ),
        (
            "region".into(),
            ["north", "south", "north", "south", "north"].map(String::from).to_vec(),
        ),
    ])
    .unwrap()
    .with_aggregate_part(&attritional)
    .unwrap()
    .with_samplers(Some(vec![(
        "gamma".into(),
        "marsaglia-tsang/2026-10".into(),
    )]))
    .with_input_hash(Some("blake3:ab".into()))
}

/// An event set of `risk_rs.event_set` version 2: simulated by the build
/// that wrote the file, so it records that build's stream scheme and crate
/// versions, with times and a random number seed of 2^53 + 1, which the
/// file holds as a string. Only the writer uses it: the test checks the
/// file by its own values, since a simulation today records today's
/// versions.
fn event_set_v2() -> EventSet {
    let freq = prospicio_prob::Poisson::new(1.5).unwrap();
    let sev = Lognormal::from_mean_cv(100.0, 1.0).unwrap();
    prospicio_aggregate::simulate_events(&freq, &sev, 3, (1 << 53) + 1)
        .unwrap()
        .with_uniform_times()
        .with_input_hash(Some("blake3:cd".into()))
}

/// An event set of `risk_rs.event_set` version 3 (#1383): two years of
/// losses labelled by class, with times, an aggregate part, occurrence ids
/// (one shared by two classes, one `null`) and a random number seed of
/// 2^53 + 1. Built by hand, so it records no stream scheme or versions.
fn event_set_v3() -> EventSet {
    EventSet::from_years(vec![vec![60.0, 40.0, 0.1 + 0.2], vec![7.0]], (1 << 53) + 1)
        .unwrap()
        .with_times(vec![0.25, 0.25, 0.5, 1.0 / 3.0])
        .unwrap()
        .with_labels(vec![(
            "class".into(),
            vec![
                "property".into(),
                "marine".into(),
                "property".into(),
                "marine".into(),
            ],
        )])
        .unwrap()
        .with_aggregate_part(
            &PredictiveDistribution::from_draws(
                vec!["class".into()],
                vec![vec!["property".into()]],
                vec![2.5, 4.0],
                Provenance::new("attritional"),
            )
            .unwrap(),
        )
        .unwrap()
        .with_occurrence_ids(vec![Some(17), Some(17), None, Some(17)])
        .unwrap()
        .with_input_hash(Some("blake3:ef".into()))
}

/// A year loss table of `risk_rs.year_loss_table` version 2 (#1383): the
/// version 1 table with occurrence ids, two rows of one year sharing one,
/// one `null`, one close below 2^53.
fn year_loss_table_v2() -> YearLossTable {
    year_loss_table()
        .with_occurrence_ids(vec![Some(4), None, Some(4), Some((1 << 53) - 1)])
        .unwrap()
}

/// An event loss table of `risk_rs.event_loss_table` version 1: rows with
/// and without secondary uncertainty, the deviations split unevenly.
fn event_loss_table() -> EventLossTable {
    EventLossTable::new(
        &[0.01, 0.05, 0.1 + 0.2],
        &[800.0, 200.0, 1000.0 / 3.0],
        &[200.0, 0.0, 30.0],
        &[100.0, 0.0, 12.5],
        &[2000.0, 500.0, 1500.0],
    )
    .unwrap()
}

/// Tables of two units of `risk_rs.unit_event_loss_tables` version 1, one
/// event on both units.
fn unit_event_loss_tables() -> UnitEventLossTables {
    UnitEventLossTables::new(
        &["1", "2", "1", "3"],
        &["A", "A", "B", "B"],
        &[0.01, 0.05, 0.01, 0.02],
        &[800.0, 200.0, 300.0, 100.0],
        &[200.0, 0.0, 50.0, 30.0],
        &[100.0, 0.0, 40.0, 0.0],
        &[2000.0, 500.0, 1000.0, 400.0],
    )
    .unwrap()
}

/// A year loss table of `risk_rs.year_loss_table` version 1 with every
/// optional part: slots (one above 2^53), times, labels in two dimensions,
/// more years than the largest year with a loss, and a source hash.
fn year_loss_table() -> YearLossTable {
    YearLossTable::new(&[2, 1, 2, 4], &[5.0, 1.0, 0.1 + 0.2, 7.0])
        .unwrap()
        .with_slots(vec![9, 1, 3, (1 << 53) + 1])
        .unwrap()
        .with_times(vec![0.5, 0.25, 0.75, 1.0 / 3.0])
        .unwrap()
        .with_labels(vec![
            (
                "peril".into(),
                vec!["wind".into(), "quake".into(), "wind".into(), "flood".into()],
            ),
            (
                "class".into(),
                vec![
                    "property".into(),
                    "property".into(),
                    "marine".into(),
                    "property".into(),
                ],
            ),
        ])
        .unwrap()
        .with_n_years(10)
        .unwrap()
        .with_source_hash("blake3:ed7cae0b254756dbb56c21f9e069020938edd8bd1ddab977a75662dac9e53380")
}

/// Copulas of `risk_rs.copula` version 1: a Gaussian and a Student t copula
/// (each saved by its Cholesky factor), a nested Archimedean copula, a
/// 4-dimensional C-vine with a Student t, a rotated Clayton, a Frank and an
/// independence pair, and a 5-dimensional R-vine truncated after two trees
/// whose first tree is neither a star nor a path (1-2, 2-3, 2-4, 4-5).
fn copulas() -> Vec<(&'static str, AnyCopula)> {
    let pair = |f, p, r| PairCopula::new(f, p, r).unwrap();
    let vine = VineCopula::new(
        VineKind::Canonical,
        vec![1, 3, 0, 2],
        vec![
            vec![
                PairCopula::student(0.5, 4.0).unwrap(),
                pair(PairFamily::Clayton, 1.2, 180),
                pair(PairFamily::Frank, 3.0, 0),
            ],
            vec![
                PairCopula::independence(),
                pair(PairFamily::Clayton, 0.9, 90),
            ],
            vec![pair(PairFamily::Frank, -2.0, 0)],
        ],
    )
    .unwrap();
    let r_vine = RVineCopula::new(
        vec![
            vec![2, 2, 4, 5, 5],
            vec![3, 4, 5, 4, 0],
            vec![4, 5, 2, 0, 0],
            vec![5, 3, 0, 0, 0],
            vec![1, 0, 0, 0, 0],
        ],
        vec![
            vec![
                pair(PairFamily::Gumbel, 1.6, 0),
                PairCopula::student(0.3, 6.0).unwrap(),
                pair(PairFamily::Clayton, 0.8, 270),
                pair(PairFamily::Gaussian, 0.4, 0),
            ],
            vec![
                pair(PairFamily::Frank, 1.9, 0),
                pair(PairFamily::Joe, 1.4, 180),
                PairCopula::independence(),
            ],
        ],
    )
    .unwrap();
    let r = [
        1.0, 0.45, 0.2, -0.1, 0.45, 1.0, 0.35, 0.15, 0.2, 0.35, 1.0, 0.3, -0.1, 0.15, 0.3, 1.0,
    ];
    vec![
        ("gaussian", GaussianCopula::new(&r, 4).unwrap().into()),
        ("student_t", StudentTCopula::new(&r, 4, 5.5).unwrap().into()),
        (
            "nested_archimedean",
            NestedArchimedeanCopula::new(
                Archimedean::Gumbel,
                NestedNode::new(
                    1.5,
                    vec![0],
                    vec![NestedNode::new(
                        2.5,
                        vec![1],
                        vec![NestedNode::new(4.0, vec![2, 3], vec![])],
                    )],
                ),
            )
            .unwrap()
            .into(),
        ),
        ("vine", vine.into()),
        ("r_vine", r_vine.into()),
    ]
}

/// A small design and responses shared by the fitted models.
fn data() -> (Design, Vec<f64>) {
    let n = 60;
    let x: Vec<f64> = (0..n).map(|i| (i % 12) as f64).collect();
    let b: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 3 == 1))).collect();
    let y: Vec<f64> = x
        .iter()
        .zip(&b)
        .enumerate()
        .map(|(i, (v, b))| 2.0 + v.sin() + 0.5 * b + 0.1 * ((i * 7) % 5) as f64)
        .collect();
    let d = Design::new(
        vec!["(Intercept)".into(), "x".into(), "b".into()],
        vec![vec![1.0; n], x, b],
    )
    .unwrap();
    (d, y)
}

/// A fitted model saved as a frozen file: its name, its document, and how
/// to load one and predict on [`data`]'s design.
struct Fit {
    name: &'static str,
    version: u64,
    make: fn() -> String,
    predict: fn(&str, &Design) -> Vec<f64>,
}

fn net_spec() -> ElasticNet {
    let mut spec = ElasticNet::new(Family::Gaussian, Link::Identity, 0.5, 0.05);
    spec.penalty_factor = Some(vec![0.0, 1.0, 2.0]);
    spec
}

fn cann() -> Cann {
    let mut spec = Cann::new(Family::Gamma, Link::Log);
    spec.hidden = vec![4];
    spec.epochs = 3;
    spec
}

fn attention() -> AttentionCann {
    let mut spec = AttentionCann::new(Family::Gamma, Link::Log);
    spec.d_model = 4;
    spec.heads = 2;
    spec.layers = 1;
    spec.feed_forward = 6;
    spec.epochs = 2;
    spec
}

fn tabular() -> TabularNet {
    let mut spec = TabularNet::new()
        .hidden(&[4])
        .head(Head::new("y", Family::Gamma));
    spec.epochs = 3;
    spec
}

/// A saved Bayesian document as a frozen file: its format name, its
/// version and how to write one. NUTS draws differ in the last bits from
/// one platform to another, so a frozen fit is checked by its own values,
/// never against a refit.
struct BayesDocument {
    name: &'static str,
    version: u64,
    make: fn() -> String,
}

/// Counts in five groups and a covariate, for the Bayesian GLMM.
fn grouped() -> (Design, Vec<Grouping>, Vec<f64>) {
    let n = 40;
    let x: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 / 10.0 - 0.5).collect();
    let g: Vec<String> = (0..n).map(|i| format!("g{}", i % 5)).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| (1.0 + ((i * 13) % 7) as f64 + (i % 5) as f64 * 0.5).round())
        .collect();
    let d = Design::new(
        vec!["(Intercept)".into(), "x".into()],
        vec![vec![1.0; n], x],
    )
    .unwrap();
    (d, vec![Grouping::new("g", g)], y)
}

/// A short NUTS run with the given random number seed.
fn short_sampler(seed: u64) -> Sampler {
    Sampler {
        chains: 2,
        tune: 60,
        draws: 20,
        seed,
        ..Sampler::default()
    }
}

/// Draws of two chains, one with a divergence and a non-finite draw.
fn posterior_draws() -> String {
    PosteriorDraws::from_chains(
        vec!["mu".into(), "sigma".into()],
        vec![vec![0.1, 1.0, 0.2, 1.1], vec![0.0, 0.9, f64::NAN, 1.2]],
        vec![1, 0],
    )
    .unwrap()
    .to_json()
}

fn bayes_glm_fit(seed: u64) -> String {
    let (d, y) = data();
    BayesGlm::new(Family::Gamma, Link::Log)
        .sampler(short_sampler(seed))
        .fit(&d, &y)
        .unwrap()
        .to_json()
}

fn bayes_glmm_fit(seed: u64) -> String {
    let (d, groups, y) = grouped();
    BayesGlmm::new(Family::Poisson)
        .sampler(short_sampler(seed))
        .fit(&d, &groups, &y)
        .unwrap()
        .to_json()
}

fn bayes_documents() -> Vec<BayesDocument> {
    vec![
        BayesDocument {
            name: "posterior_draws",
            version: 1,
            make: posterior_draws,
        },
        BayesDocument {
            name: "bayes_glm_fit",
            version: 1,
            make: || bayes_glm_fit(7),
        },
        BayesDocument {
            name: "bayes_glmm_fit",
            version: 1,
            make: || bayes_glmm_fit(3),
        },
        // Version 2 writes the random number seed as a string (#1322):
        // 2^53 + 1, which a double cannot hold, for the fits.
        BayesDocument {
            name: "posterior_draws",
            version: 2,
            make: posterior_draws,
        },
        BayesDocument {
            name: "bayes_glm_fit",
            version: 2,
            make: || bayes_glm_fit((1 << 53) + 1),
        },
        BayesDocument {
            name: "bayes_glmm_fit",
            version: 2,
            make: || bayes_glmm_fit((1 << 53) + 1),
        },
    ]
}

/// Today's writer's document as a version 1 writer of the Bayesian and
/// network formats wrote it: the stamp put back, and every random number
/// seed (a string since version 2, #1322) as a JSON number. Only those may
/// differ from a frozen version 1 file.
fn as_version_1(rewritten: &str) -> String {
    fn seeds_as_numbers(v: &mut Value) {
        match v {
            Value::Object(o) => {
                for (key, value) in o.iter_mut() {
                    match value {
                        Value::String(s) if key == "seed" => {
                            *value = Value::from(s.parse::<u64>().unwrap());
                        }
                        _ => seeds_as_numbers(value),
                    }
                }
            }
            Value::Array(a) => a.iter_mut().for_each(seeds_as_numbers),
            _ => {}
        }
    }
    let mut doc: Value = serde_json::from_str(rewritten).unwrap();
    assert_eq!(doc["format_version"], 2, "today's writer stamps version 2");
    doc["format_version"] = Value::from(1);
    seeds_as_numbers(&mut doc);
    doc.to_string()
}

/// Reads a Bayesian document and writes it again with today's writer.
fn rewrite_bayes(name: &str, text: &str) -> String {
    match name {
        "posterior_draws" => PosteriorDraws::from_json(text).unwrap().to_json(),
        "bayes_glm_fit" => BayesGlmFit::from_json(text).unwrap().to_json(),
        "bayes_glmm_fit" => BayesGlmmFit::from_json(text).unwrap().to_json(),
        other => panic!("no reader for {other}"),
    }
}

fn fits() -> Vec<Fit> {
    vec![
        Fit {
            name: "glm_fit",
            version: 1,
            make: || {
                let (d, y) = data();
                Glm::new(Family::Gamma, Link::Log)
                    .fit(&d, &y)
                    .unwrap()
                    .to_json()
            },
            predict: |text, d| GlmFit::from_json(text).unwrap().predict(d).unwrap(),
        },
        Fit {
            name: "gam_fit",
            version: 1,
            make: || {
                let (d, y) = data();
                Gam::new(
                    Glm::new(Family::Gamma, Link::Log),
                    vec![PSpline::new("x").n_basis(6)],
                )
                .fit(&d, &y)
                .unwrap()
                .to_json()
            },
            predict: |text, d| GamFit::from_json(text).unwrap().predict(d).unwrap(),
        },
        Fit {
            name: "gam_fit",
            version: 2,
            make: || {
                let (d, y) = data();
                Gam::new(
                    Glm::new(Family::Gamma, Link::Log),
                    vec![PSpline::cyclic("x").n_basis(6).period(0.0, 12.0)],
                )
                .fit(&d, &y)
                .unwrap()
                .to_json()
            },
            predict: |text, d| GamFit::from_json(text).unwrap().predict(d).unwrap(),
        },
        Fit {
            name: "elastic_net_fit",
            version: 1,
            make: || {
                let (d, y) = data();
                net_spec().fit(&d, &y).unwrap().to_json()
            },
            predict: |text, d| ElasticNetFit::from_json(text).unwrap().predict(d).unwrap(),
        },
        Fit {
            name: "elastic_net_fit",
            version: 2,
            make: || {
                let (d, y) = data();
                net_spec()
                    .lower_limits(vec![f64::NEG_INFINITY, 0.0, -1.0])
                    .upper_limits(vec![f64::INFINITY, f64::INFINITY, 0.5])
                    .fit(&d, &y)
                    .unwrap()
                    .relax(&d, &y, 0.25)
                    .unwrap()
                    .to_json()
            },
            predict: |text, d| ElasticNetFit::from_json(text).unwrap().predict(d).unwrap(),
        },
        Fit {
            name: "cann_fit",
            version: 1,
            make: || {
                let (d, y) = data();
                cann().fit(&d, &y).unwrap().to_json()
            },
            predict: |text, d| CannFit::from_json(text).unwrap().predict(d).unwrap(),
        },
        Fit {
            name: "attention_cann_fit",
            version: 1,
            make: || {
                let (d, y) = data();
                attention().fit(&d, &y).unwrap().to_json()
            },
            predict: |text, d| {
                AttentionCannFit::from_json(text)
                    .unwrap()
                    .predict(d)
                    .unwrap()
            },
        },
        Fit {
            name: "tabular_net_fit",
            version: 1,
            make: || {
                let (d, y) = data();
                tabular()
                    .fit_heads(&d, &[Target::new(&y)])
                    .unwrap()
                    .to_json()
            },
            predict: |text, d| {
                TabularNetFit::from_json(text)
                    .unwrap()
                    .predict_head(0, d, None)
                    .unwrap()
            },
        },
        // Version 2 of the networks writes the random number seed as a
        // string (#1322); the CANN's is 2^53 + 1, which a double cannot
        // hold.
        Fit {
            name: "cann_fit",
            version: 2,
            make: || {
                let (d, y) = data();
                let mut spec = cann();
                spec.seed = (1 << 53) + 1;
                spec.fit(&d, &y).unwrap().to_json()
            },
            predict: |text, d| CannFit::from_json(text).unwrap().predict(d).unwrap(),
        },
        Fit {
            name: "attention_cann_fit",
            version: 2,
            make: || {
                let (d, y) = data();
                attention().fit(&d, &y).unwrap().to_json()
            },
            predict: |text, d| {
                AttentionCannFit::from_json(text)
                    .unwrap()
                    .predict(d)
                    .unwrap()
            },
        },
        Fit {
            name: "tabular_net_fit",
            version: 2,
            make: || {
                let (d, y) = data();
                tabular()
                    .fit_heads(&d, &[Target::new(&y)])
                    .unwrap()
                    .to_json()
            },
            predict: |text, d| {
                TabularNetFit::from_json(text)
                    .unwrap()
                    .predict_head(0, d, None)
                    .unwrap()
            },
        },
    ]
}

/// Today's writer gives the frozen document back, value for value, except
/// the version of the writing crate in a model's provenance, at the top or
/// in a nested fit (the Laplace fit inside a Bayesian GLMM): a writer
/// stamps its own (`prospicio_models::artifact::provenance`), so it moves
/// with every release while the crate names and everything else stay.
fn same_document(file: &str, frozen: &str, rewritten: &str) {
    fn blank_versions(v: &mut Value) {
        match v {
            Value::Object(o) => {
                if let Some(Value::Array(versions)) = o
                    .get_mut("provenance")
                    .and_then(|p| p.get_mut("versions"))
                {
                    for pair in versions.iter_mut() {
                        if let Some(version) = pair.get_mut(1) {
                            *version = Value::Null;
                        }
                    }
                }
                o.values_mut().for_each(blank_versions);
            }
            Value::Array(a) => a.iter_mut().for_each(blank_versions),
            _ => {}
        }
    }
    let (mut a, mut b): (Value, Value) = (
        serde_json::from_str(frozen).unwrap(),
        serde_json::from_str(rewritten).unwrap(),
    );
    blank_versions(&mut a);
    blank_versions(&mut b);
    assert_eq!(
        a, b,
        "{file}: today's reader and writer do not give the frozen document back"
    );
}

fn read(file: &str) -> String {
    let path = dir().join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}; run the ignored write_missing_artifacts once",
            path.display()
        )
    })
}

#[test]
fn every_frozen_tower_loads_as_it_was_written() {
    let towers = towers();
    assert_eq!(towers.len(), 11, "tower versions 1 to 10 and 15");
    for (version, built) in towers {
        let file = format!("tower_v{version}.json");
        let text = read(&file);
        assert_eq!(version_of(&text), version, "{file}");
        let tower = Tower::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(tower, built, "{file}: not the tower it was written from");
        let rewritten = tower.to_json();
        let today = stamped_today(&file, version);
        assert_eq!(version_of(&rewritten), today, "{file}: today's stamp");
        // Only the stamp may differ from the frozen document.
        let rewritten = rewritten.replacen(
            &format!("\"format_version\":{today}"),
            &format!("\"format_version\":{version}"),
            1,
        );
        same_document(&file, &text, &rewritten);
    }
    for (label, built) in towers_v14() {
        let file = format!("tower_v14_{label}.json");
        let text = read(&file);
        assert_eq!(version_of(&text), 14, "{file}");
        let tower = Tower::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(tower, built, "{file}: not the tower it was written from");
        same_document(&file, &text, &tower.to_json());
    }
}

#[test]
fn every_frozen_distribution_loads_as_it_was_written() {
    for (name, built) in distributions() {
        let file = format!("distribution_v1_{name}.json");
        let text = read(&file);
        assert_eq!(version_of(&text), 1, "{file}");
        let d = Dist::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(d.family(), built.family(), "{file}");
        assert_eq!(d.mean().to_bits(), built.mean().to_bits(), "{file}");
        for p in [0.1, 0.5, 0.9] {
            let (a, b) = (d.quantile(p).unwrap(), built.quantile(p).unwrap());
            assert_eq!(a.to_bits(), b.to_bits(), "{file} at {p}");
        }
        same_document(&file, &text, &d.to_json().unwrap());
    }
}

#[test]
fn every_frozen_count_loads_as_it_was_written() {
    for (name, built) in counts() {
        let file = format!("count_distribution_v1_{name}.json");
        let text = read(&file);
        assert_eq!(version_of(&text), 1, "{file}");
        let n = CountDist::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(n, built, "{file}: not the count it was written from");
        for k in [0, 1, 2, 10] {
            assert_eq!(n.pmf(k).to_bits(), built.pmf(k).to_bits(), "{file} at {k}");
        }
        same_document(&file, &text, &n.to_json().unwrap());
    }
}

#[test]
fn every_frozen_copula_loads_as_it_was_written() {
    for (name, built) in copulas() {
        let file = format!("copula_v1_{name}.json");
        let text = read(&file);
        assert_eq!(version_of(&text), 1, "{file}");
        let c = AnyCopula::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(c, built, "{file}: not the copula it was written from");
        let draw = |c: &AnyCopula| {
            let mut u = vec![0.0; c.dim()];
            c.sample(&mut prospicio_core::StreamRng::new(11, 3), &mut u);
            u.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(draw(&c), draw(&built), "{file}");
        same_document(&file, &text, &c.to_json().unwrap());
    }
}

#[test]
fn the_frozen_provenance_loads_as_it_was_written() {
    let file = "provenance_v1.json";
    let text = read(file);
    assert_eq!(version_of(&text), 1, "{file}");
    let p = Provenance::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(
        p,
        provenance(),
        "{file}: not the record it was written from"
    );
    same_document(file, &text, &p.to_json());
}

/// The frozen version 1 event set reads back as the set it was written
/// from, and today's writer and reader keep it equal. The writer may stamp
/// a newer version, so the document itself is not compared.
#[test]
fn the_frozen_event_set_v1_loads_as_it_was_written() {
    let file = "event_set_v1.json";
    let text = read(file);
    assert_eq!(version_of(&text), 1, "{file}");
    let e = EventSet::from_json(&text).unwrap_or_else(|err| panic!("{file}: {err}"));
    assert_eq!(e, event_set_v1(), "{file}: not the event set it was written from");
    assert_eq!(
        EventSet::from_json(&e.to_json()).unwrap(),
        e,
        "{file}: today's writer and reader do not keep it"
    );
}

/// The frozen version 2 event set reads with the stream scheme, versions
/// and random number seed it was written with, and today's writer gives
/// the document back.
#[test]
fn the_frozen_event_set_v2_loads_as_it_was_written() {
    let file = "event_set_v2.json";
    let text = read(file);
    assert_eq!(version_of(&text), 2, "{file}");
    let e = EventSet::from_json(&text).unwrap_or_else(|err| panic!("{file}: {err}"));
    assert_eq!(e.seed(), 9_007_199_254_740_993, "{file}");
    assert_eq!(e.stream_scheme(), Some("chacha20/sim-index/v1"), "{file}");
    let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
    assert_eq!(
        e.versions(),
        Some(&[pair("prospicio-prob", "0.6.0"), pair("prospicio-aggregate", "0.6.0")][..]),
        "{file}"
    );
    assert_eq!(e.input_hash(), Some("blake3:cd"), "{file}");
    assert!(e.has_times() && e.samplers().is_some(), "{file}");
    same_document(file, &text, &e.to_json());
}

/// The frozen version 3 event set (#1383) reads with its occurrence ids,
/// the `null` one kept, and today's writer gives the document back.
#[test]
fn the_frozen_event_set_v3_loads_as_it_was_written() {
    let file = "event_set_v3.json";
    let text = read(file);
    assert_eq!(version_of(&text), 3, "{file}");
    let e = EventSet::from_json(&text).unwrap_or_else(|err| panic!("{file}: {err}"));
    assert_eq!(e, event_set_v3(), "{file}: not the set it was written from");
    assert_eq!(
        e.occurrence_ids(0).unwrap(),
        [Some(17), Some(17), None],
        "{file}"
    );
    assert_eq!(e.occurrence_losses(0).as_ref(), [100.0, 0.1 + 0.2], "{file}");
    same_document(file, &text, &e.to_json());
}

#[test]
fn every_frozen_pricing_input_loads_as_it_was_written() {
    let file = "payment_pattern_v1.json";
    let text = read(file);
    assert_eq!(version_of(&text), 1, "{file}");
    let p = PaymentPattern::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(p, payment_pattern(), "{file}: not the pattern it was written from");
    same_document(file, &text, &p.to_json());

    let file = "monthly_patterns_v1.json";
    let text = read(file);
    assert_eq!(version_of(&text), 1, "{file}");
    let m = MonthlyPatterns::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(m, monthly_patterns(), "{file}: not the patterns it was written from");
    same_document(file, &text, &m.to_json());

    let file = "cashflow_terms_v1.json";
    let text = read(file);
    assert_eq!(version_of(&text), 1, "{file}");
    let t = CashflowTerms::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(t, cashflow_terms(), "{file}: not the terms they were written from");
    same_document(file, &text, &t.to_json());

    let file = "cat_bond_v1.json";
    let text = read(file);
    assert_eq!(version_of(&text), 1, "{file}");
    let b = CatBond::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(b, cat_bond(), "{file}: not the bond it was written from");
    same_document(file, &text, &b.to_json());
}

#[test]
fn the_frozen_loss_tables_load_as_they_were_written() {
    let file = "event_loss_table_v1.json";
    let text = read(file);
    assert_eq!(version_of(&text), 1, "{file}");
    let t = EventLossTable::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(
        t,
        event_loss_table(),
        "{file}: not the table it was written from"
    );
    same_document(file, &text, &t.to_json());

    let file = "unit_event_loss_tables_v1.json";
    let text = read(file);
    assert_eq!(version_of(&text), 1, "{file}");
    let t = UnitEventLossTables::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(
        t,
        unit_event_loss_tables(),
        "{file}: not the tables they were written from"
    );
    same_document(file, &text, &t.to_json());

    let file = "year_loss_table_v1.json";
    let text = read(file);
    assert_eq!(version_of(&text), 1, "{file}");
    let t = YearLossTable::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(
        t,
        year_loss_table(),
        "{file}: not the table it was written from"
    );
    same_document(file, &text, &t.to_json());

    let file = "year_loss_table_v2.json";
    let text = read(file);
    assert_eq!(version_of(&text), 2, "{file}");
    let t = YearLossTable::from_json(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert_eq!(
        t,
        year_loss_table_v2(),
        "{file}: not the table it was written from"
    );
    same_document(file, &text, &t.to_json());
}

#[test]
fn every_frozen_model_loads_and_predicts_as_a_refit() {
    let (d, _) = data();
    for fit in fits() {
        let file = format!("{}_v{}.json", fit.name, fit.version);
        let text = read(&file);
        assert_eq!(version_of(&text), fit.version, "{file}");
        let frozen = (fit.predict)(&text, &d);
        assert_eq!(frozen.len(), d.n_rows(), "{file}");
        assert!(frozen.iter().all(|v| v.is_finite()), "{file}");
        // A refit today predicts as the frozen fit did, within the
        // round-off of another platform (the networks train in f32).
        let refit = (fit.predict)(&(fit.make)(), &d);
        for (i, (a, b)) in frozen.iter().zip(&refit).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "{file} row {i}: frozen {a}, refit {b}"
            );
        }
        // Read back and written again, the document is unchanged.
        let rewritten = match fit.name {
            "glm_fit" => GlmFit::from_json(&text).unwrap().to_json(),
            "gam_fit" => GamFit::from_json(&text).unwrap().to_json(),
            "elastic_net_fit" => ElasticNetFit::from_json(&text).unwrap().to_json(),
            "cann_fit" => CannFit::from_json(&text).unwrap().to_json(),
            "attention_cann_fit" => AttentionCannFit::from_json(&text).unwrap().to_json(),
            "tabular_net_fit" => TabularNetFit::from_json(&text).unwrap().to_json(),
            other => panic!("no reader for {other}"),
        };
        // Today's network writer stamps version 2 (#1322).
        let networks = ["cann_fit", "attention_cann_fit", "tabular_net_fit"];
        let rewritten = if fit.version == 1 && networks.contains(&fit.name) {
            as_version_1(&rewritten)
        } else {
            rewritten
        };
        same_document(&file, &text, &rewritten);
    }
    let text = read("cann_fit_v2.json");
    assert!(text.contains("\"seed\": \"9007199254740993\""), "cann_fit_v2.json");
}

#[test]
fn every_frozen_bayesian_document_loads_as_it_was_written() {
    for doc in bayes_documents() {
        let file = format!("{}_v{}.json", doc.name, doc.version);
        let text = read(&file);
        assert_eq!(version_of(&text), doc.version, "{file}");
        let mut rewritten = rewrite_bayes(doc.name, &text);
        if doc.version == 1 {
            rewritten = as_version_1(&rewritten);
        }
        same_document(&file, &text, &rewritten);
    }
    // The version 2 fits keep a random number seed above 2^53 exactly.
    for name in ["bayes_glm_fit", "bayes_glmm_fit"] {
        let text = read(&format!("{name}_v2.json"));
        assert!(text.contains("\"seed\": \"9007199254740993\""), "{name}");
    }
    // A loaded fit predicts from its draws.
    let (d, _) = data();
    let fit = BayesGlmFit::from_json(&read("bayes_glm_fit_v1.json")).unwrap();
    assert!(fit.predict(&d).unwrap().iter().all(|v| v.is_finite()));
    let (d, groups, _) = grouped();
    let fit = BayesGlmmFit::from_json(&read("bayes_glmm_fit_v1.json")).unwrap();
    let mu = fit.predict(&d, &groups).unwrap();
    assert!(mu.len() == d.n_rows() && mu.iter().all(|v| v.is_finite()));
}

#[test]
fn format_version_0_is_refused_by_every_reader() {
    let zero = |file: &str| {
        let mut doc: Value = serde_json::from_str(&read(file)).unwrap();
        doc["format_version"] = Value::from(0);
        doc.to_string()
    };
    assert!(Tower::from_json(&zero("tower_v1.json")).is_err());
    assert!(Dist::from_json(&zero("distribution_v1_gamma.json")).is_err());
    assert!(CountDist::from_json(&zero("count_distribution_v1_mixed_poisson.json")).is_err());
    assert!(AnyCopula::from_json(&zero("copula_v1_gaussian.json")).is_err());
    assert!(Provenance::from_json(&zero("provenance_v1.json")).is_err());
    assert!(GlmFit::from_json(&zero("glm_fit_v1.json")).is_err());
    assert!(CannFit::from_json(&zero("cann_fit_v1.json")).is_err());
    assert!(PosteriorDraws::from_json(&zero("posterior_draws_v1.json")).is_err());
    assert!(BayesGlmFit::from_json(&zero("bayes_glm_fit_v1.json")).is_err());
    assert!(BayesGlmmFit::from_json(&zero("bayes_glmm_fit_v1.json")).is_err());
    assert!(PaymentPattern::from_json(&zero("payment_pattern_v1.json")).is_err());
    assert!(MonthlyPatterns::from_json(&zero("monthly_patterns_v1.json")).is_err());
    assert!(CashflowTerms::from_json(&zero("cashflow_terms_v1.json")).is_err());
    assert!(CatBond::from_json(&zero("cat_bond_v1.json")).is_err());
    assert!(EventLossTable::from_json(&zero("event_loss_table_v1.json")).is_err());
    assert!(UnitEventLossTables::from_json(&zero("unit_event_loss_tables_v1.json")).is_err());
    assert!(YearLossTable::from_json(&zero("year_loss_table_v1.json")).is_err());
    assert!(YearLossTable::from_json(&zero("year_loss_table_v2.json")).is_err());
    assert!(EventSet::from_json(&zero("event_set_v3.json")).is_err());

    // The readers with no frozen file (#1331): today's writer's document
    // reads back at its version and is refused at version 0 by the shared
    // rule, whose message names the version.
    fn refused<T, E: std::fmt::Display>(text: String, read: impl Fn(&str) -> Result<T, E>) {
        let mut doc: Value = serde_json::from_str(&text).unwrap();
        assert!(read(&text).is_ok(), "{text}");
        doc["format_version"] = Value::from(0);
        let err = read(&doc.to_string()).err().expect("version 0 is refused");
        let msg = err.to_string();
        assert!(msg.contains("format_version 0; this build reads 1 to"), "{msg}");
    }
    let events = EventSet::from_years(vec![vec![1.0, 2.0], vec![], vec![3.0]], 7).unwrap();
    refused(events.to_json(), EventSet::from_json);
    let origin = [2020, 2020, 2021].map(Month::january);
    let triangle = Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&[12, 24, 12]),
        values: &[("paid", &[100.0, 150.0, 110.0])],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap();
    refused(triangle.to_json(), Triangle::from_json);
    let fit = ChainLadder::default().fit(&triangle, "paid").unwrap();
    refused(fit.to_json(), ChainLadderFit::from_json);
    let group = PaaGroup::recognise(1_000.0, 100.0, PaaOptions::evenly(2)).unwrap();
    refused(group.to_json(), PaaGroup::from_json);
    let predictive = PredictiveDistribution::from_draws(
        vec!["class".into()],
        vec![vec!["motor".into()], vec!["home".into()]],
        vec![6.0, 9.0, 3.0, 1.0],
        Provenance::new("example"),
    )
    .unwrap();
    refused(predictive.to_json(), PredictiveDistribution::from_json);
}

/// Writes the frozen files that do not exist yet; never rewrites one.
#[test]
#[ignore = "run by hand to add a new format version's file"]
fn write_missing_artifacts() {
    std::fs::create_dir_all(dir()).unwrap();
    // An existing file is checked by the tests above, which also allow
    // today's newer stamp (`TODAY`), so the version is asserted only for a
    // file about to be written.
    let write = |file: String, text: String, version: u64| {
        let path = dir().join(&file);
        if !path.exists() {
            assert_eq!(
                version_of(&text),
                version,
                "{file}: the writer stamps another version"
            );
            let pretty =
                serde_json::to_string_pretty(&serde_json::from_str::<Value>(&text).unwrap())
                    .unwrap();
            std::fs::write(&path, pretty + "\n").unwrap();
            println!("wrote {file}");
        }
    };
    for (version, tower) in towers() {
        write(format!("tower_v{version}.json"), tower.to_json(), version);
    }
    for (label, tower) in towers_v14() {
        write(format!("tower_v14_{label}.json"), tower.to_json(), 14);
    }
    for (name, d) in distributions() {
        write(
            format!("distribution_v1_{name}.json"),
            d.to_json().unwrap(),
            1,
        );
    }
    for (name, n) in counts() {
        write(
            format!("count_distribution_v1_{name}.json"),
            n.to_json().unwrap(),
            1,
        );
    }
    for (name, c) in copulas() {
        write(format!("copula_v1_{name}.json"), c.to_json().unwrap(), 1);
    }
    write("provenance_v1.json".into(), provenance().to_json(), 1);
    // Today's writer stamps version 2, so `event_set_v1()` can no longer
    // write the version 1 file; it stays to check the frozen one.
    write("event_set_v2.json".into(), event_set_v2().to_json(), 2);
    write("event_set_v3.json".into(), event_set_v3().to_json(), 3);
    write(
        "payment_pattern_v1.json".into(),
        payment_pattern().to_json(),
        1,
    );
    write(
        "monthly_patterns_v1.json".into(),
        monthly_patterns().to_json(),
        1,
    );
    write("cashflow_terms_v1.json".into(), cashflow_terms().to_json(), 1);
    write("cat_bond_v1.json".into(), cat_bond().to_json(), 1);
    write(
        "event_loss_table_v1.json".into(),
        event_loss_table().to_json(),
        1,
    );
    write(
        "unit_event_loss_tables_v1.json".into(),
        unit_event_loss_tables().to_json(),
        1,
    );
    write(
        "year_loss_table_v1.json".into(),
        year_loss_table().to_json(),
        1,
    );
    write(
        "year_loss_table_v2.json".into(),
        year_loss_table_v2().to_json(),
        2,
    );
    for fit in fits() {
        write(
            format!("{}_v{}.json", fit.name, fit.version),
            (fit.make)(),
            fit.version,
        );
    }
    for doc in bayes_documents() {
        write(
            format!("{}_v{}.json", doc.name, doc.version),
            (doc.make)(),
            doc.version,
        );
    }
}
