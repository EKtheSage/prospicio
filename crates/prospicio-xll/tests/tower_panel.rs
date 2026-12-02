//! Simulated-year reinsurance towers and counterparty default panels on a
//! sheet (`PRO.CAP.TOWER.APPLY`, `PRO.CAP.TOWER.SIM`, `PRO.CAP.PANEL.APPLY`,
//! `PRO.CAP.PANEL.REINSURERS`; `docs/design/xll.md` decision 69, #1223).
//!
//! Every test drives the public catalogue entry points (`call` and
//! `jobs::submit`) and checks bit-for-bit parity with `prospicio_aggregate`
//! (`Tower::apply`, `Tower::apply_annual`, `simulate_events`, `Panel::apply`,
//! `Panel::by_reinsurer`) and `prospicio_prob::statistics`.

use std::sync::mpsc;
use std::time::Duration;

use crate::common;

use common::{n, num, t, text};
use prospicio_aggregate::ylt::{Expansion, YearLossTable};
use prospicio_aggregate::{
    DefaultFactor, Layer, Panel, Reinsurer, Setoff, Tower, simulate_events,
};
use prospicio_prob::statistics::{QuantileMethod, TvarMethod, sample_moments};
use prospicio_prob::{Empirical, Lognormal, Poisson, PredictiveDistribution};
use prospicio_xll::call;
use prospicio_xll::jobs::submit;
use prospicio_xll::sheet::{Grid, Value};

fn none() -> Grid {
    Grid::missing()
}

fn s(x: &str) -> Value {
    Value::from(x)
}

fn v(x: f64) -> Value {
    Value::Number(x)
}

fn rows(mut cells: Vec<Vec<Value>>) -> Grid {
    let width = cells.iter().map(Vec::len).max().unwrap_or(0);
    for row in &mut cells {
        row.resize(width, Value::Empty);
    }
    Grid::from_rows(cells)
}

fn is_error(g: &Grid) -> bool {
    matches!(g.as_scalar(), Some(Value::Text(msg)) if msg.starts_with("#PROSPICIO!"))
}

fn assert_years_match_pd(sheet: &Grid, pd: &PredictiveDistribution, expected_headers: &[&str]) {
    assert_eq!(sheet.rows, pd.n_sims() + 1, "one header plus one row per year");
    assert_eq!(
        sheet.columns,
        pd.n_components() + 1,
        "Year column plus one column per component"
    );
    assert_eq!(sheet.get(0, 0), &s("Year"));
    for (j, &h) in expected_headers.iter().enumerate() {
        assert_eq!(
            sheet.get(0, j + 1),
            &s(h),
            "header column {} mismatch",
            j + 1
        );
    }
    for i in 0..pd.n_sims() {
        assert_eq!(num(sheet.get(i + 1, 0)), (i + 1) as f64);
        let row = pd.row(i).unwrap();
        for (j, &expected) in row.iter().enumerate() {
            assert_eq!(
                num(sheet.get(i + 1, j + 1)).to_bits(),
                expected.to_bits(),
                "year {} col {} ({}) bit mismatch",
                i + 1,
                j + 1,
                expected_headers[j]
            );
        }
    }
}

fn assert_summary_matches_pd(
    sheet: &Grid,
    pd: &PredictiveDistribution,
    dim1_header: &str,
    probs: &[f64],
    q: QuantileMethod,
    tvar: TvarMethod,
) {
    assert_eq!(sheet.rows, pd.n_components() + 1);
    assert_eq!(sheet.columns, 7 + 2 * probs.len());
    assert_eq!(sheet.get(0, 0), &s("Kind"));
    assert_eq!(sheet.get(0, 1), &s(dim1_header));
    assert_eq!(sheet.get(0, 2), &s("Mean"));
    assert_eq!(sheet.get(0, 3), &s("SD"));
    assert_eq!(sheet.get(0, 4), &s("CV"));
    assert_eq!(sheet.get(0, 5), &s("Min"));
    assert_eq!(sheet.get(0, 6), &s("Max"));

    for (idx, key) in pd.components().iter().enumerate() {
        let r = idx + 1;
        assert_eq!(sheet.get(r, 0), &s(&key[0].to_string()));
        assert_eq!(sheet.get(r, 1), &s(&key[1].to_string()));
        let marginal = pd.marginal(key).unwrap();
        let draws = Empirical::draws(&marginal);
        let m = sample_moments(draws).unwrap();
        let mut sorted = draws.to_vec();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(num(sheet.get(r, 2)).to_bits(), m.mean.to_bits());
        assert_eq!(num(sheet.get(r, 3)).to_bits(), m.sd.to_bits());
        if m.cv.is_finite() {
            assert_eq!(num(sheet.get(r, 4)).to_bits(), m.cv.to_bits());
        } else {
            assert_eq!(sheet.get(r, 4), &Value::Empty);
        }
        assert_eq!(num(sheet.get(r, 5)).to_bits(), sorted[0].to_bits());
        assert_eq!(
            num(sheet.get(r, 6)).to_bits(),
            sorted[sorted.len() - 1].to_bits()
        );
        for (k, &p) in probs.iter().enumerate() {
            assert_eq!(
                num(sheet.get(r, 7 + k)).to_bits(),
                q.quantile(&sorted, p).unwrap().to_bits()
            );
            assert_eq!(
                num(sheet.get(r, 7 + probs.len() + k)).to_bits(),
                tvar.tvar(&sorted, p).unwrap().to_bits()
            );
        }
    }
}

/// Representative multi-layer inuring tower on a multi-occurrence YLT (with
/// zero-loss years, an aggregate limit on L1, a second excess layer L2, and
/// an inuring stop-loss cover in stage 2), matched bit-for-bit against
/// `YearLossTable` + `Tower::apply`.
#[test]
fn ylt_multi_layer_inuring_tower_matches_core() {
    // 6 simulated years (year 4 and year 6 have zero losses via n_years = 6):
    //   Year 1: [6, 18]         -> L1 (10 xs 10, aal 15): 8;   L2 (15 xs 20, share 0.8): 0
    //   Year 2: [24, 17]        -> L1: min(10 + 7, 15) = 15;   L2: 0.8 * 4 = 3.2
    //   Year 3: [38]            -> L1: 10;                     L2: 0.8 * 15 = 12
    //   Year 4: []              -> 0
    //   Year 5: [12, 22, 16]    -> L1: min(2 + 10 + 6, 15)=15; L2: 0.8 * 2 = 1.6
    //   Year 6: []              -> 0
    // Stage 2 stop-loss SL (10 xs 18 on net of stage 1).
    let ylt_years = [1usize, 1, 2, 2, 3, 5, 5, 5];
    let ylt_losses = [6.0, 18.0, 24.0, 17.0, 38.0, 12.0, 22.0, 16.0];
    let events = YearLossTable::new(&ylt_years, &ylt_losses)
        .unwrap()
        .with_n_years(6)
        .unwrap()
        .events(None, Expansion::Tile)
        .unwrap();

    let core_tower = Tower::inuring(vec![
        vec![
            Layer::xol("L1", 10.0, 10.0)
                .unwrap()
                .aggregate_limit(15.0)
                .unwrap(),
            Layer::xol("L2", 15.0, 20.0).unwrap().share(0.8).unwrap(),
        ],
        vec![Layer::stop_loss("SL", 10.0, 18.0).unwrap()],
    ])
    .unwrap();
    let core_pd = core_tower.apply(&events).unwrap();

    let layers_table = rows(vec![
        vec![
            s("name"),
            s("kind"),
            s("stage"),
            s("limit"),
            s("attachment"),
            s("share"),
            s("agg_limit"),
        ],
        vec![s("L1"), s("xol"), v(1.0), v(10.0), v(10.0), v(1.0), v(15.0)],
        vec![s("L2"), s("xol"), v(1.0), v(15.0), v(20.0), v(0.8)],
        vec![s("SL"), s("stop_loss"), v(2.0), v(10.0), v(18.0)],
    ]);

    let years_col = Grid::column(&ylt_years.iter().map(|&y| y as f64).collect::<Vec<_>>());
    let losses_col = Grid::column(&ylt_losses);

    let sheet_years = call(
        "pro_cap_tower_apply",
        vec![
            losses_col.clone(),
            layers_table.clone(),
            years_col.clone(),
            n(6.0),
        ],
    );
    assert_years_match_pd(
        &sheet_years,
        &core_pd,
        &["Gross", "ceded:L1", "ceded:L2", "ceded:SL", "Net"],
    );

    // Summary view with explicit probabilities and linear quantile method.
    let probs = [0.5, 0.9];
    let sheet_summary = call(
        "pro_cap_tower_apply",
        vec![
            losses_col,
            layers_table,
            years_col,
            n(6.0),
            none(),
            none(),
            t("summary"),
            Grid::row(&probs),
            t("linear"),
        ],
    );
    assert_summary_matches_pd(
        &sheet_summary,
        &core_pd,
        "Layer",
        &probs,
        QuantileMethod::Linear,
        TvarMethod::Linear,
    );
}

/// Annual losses without `years` (`Tower::apply_annual`), plus hours clause
/// on a dated YLT (`EventSet::grouped`), plus paid reinstatements & commission.
#[test]
fn annual_losses_hours_clause_and_terms_match_core() {
    let annual = [5.0, 15.0, 30.0, 45.0];
    let core_tower = Tower::inuring(vec![
        vec![Layer::quota_share("QS", 0.2).unwrap()],
        vec![
            Layer::xol("XL", 10.0, 10.0)
                .unwrap()
                .share(0.5)
                .unwrap()
                .paid_reinstatements(0.5 * 4.0, vec![1.0])
                .unwrap()
                .ceding_commission(0.1)
                .unwrap(),
        ],
    ])
    .unwrap();
    let core_pd = core_tower.apply_annual(&annual).unwrap();

    let layers_table = rows(vec![
        vec![
            s("name"),
            s("kind"),
            s("stage"),
            s("limit"),
            s("attachment"),
            s("share"),
            s("premium"),
            s("reinstatements"),
            s("commission"),
        ],
        vec![
            s("QS"),
            s("quota_share"),
            v(1.0),
            Value::Empty,
            Value::Empty,
            v(0.2),
        ],
        vec![
            s("XL"),
            s("xol"),
            v(2.0),
            v(10.0),
            v(10.0),
            v(0.5),
            v(4.0),
            v(1.0),
            v(0.1),
        ],
    ]);

    let sheet = call("pro_cap_tower_apply", vec![Grid::column(&annual), layers_table]);
    assert_years_match_pd(
        &sheet,
        &core_pd,
        &[
            "Gross",
            "ceded:QS",
            "ceded:XL",
            "Net",
            "reinstatement_premium:XL",
            "ceding_commission:XL",
        ],
    );

    // Hours clause joins two events within 72 hours into one occurrence.
    let ys = [1usize, 1, 2];
    let ls = [8.0, 9.0, 12.0];
    let ts = [0.10, 0.10 + 24.0 / 8760.0, 0.50];
    let grouped = YearLossTable::new(&ys, &ls)
        .unwrap()
        .with_times(ts.to_vec())
        .unwrap()
        .events(None, Expansion::Tile)
        .unwrap()
        .grouped(72.0)
        .unwrap();
    let xol = Tower::new(vec![Layer::xol("10x10", 10.0, 10.0).unwrap()]).unwrap();
    let expected = xol.apply(&grouped).unwrap();

    let xol_table = rows(vec![
        vec![s("name"), s("limit"), s("attachment")],
        vec![s("10x10"), v(10.0), v(10.0)],
    ]);
    let got = call(
        "pro_cap_tower_apply",
        vec![
            Grid::column(&ls),
            xol_table,
            Grid::column(&[1.0, 1.0, 2.0]),
            none(),
            Grid::column(&ts),
            n(72.0),
        ],
    );
    assert_years_match_pd(&got, &expected, &["Gross", "ceded:10x10", "Net"]);
    // Year 1 merged to 17 -> cedes 7 (not 0 + 0).
    assert_eq!(num(got.get(1, 2)), 7.0);
}

/// Real worksheet chaining: `PRO.CAP.TOWER.APPLY` -> `PRO.CAP.PANEL.APPLY`
/// and `PRO.CAP.PANEL.REINSURERS` across multiple years and layers, with and
/// without defaults, verifying exact analytical credit loss, net recovery,
/// collateral netting, unnamed captive layer, and layer/reinsurer reconciliation.
#[test]
fn panel_with_and_without_defaults_matches_core_and_reconciles() {
    let annual = [8.0, 22.0, 45.0, 60.0];
    let layers_table = rows(vec![
        vec![s("name"), s("limit"), s("attachment"), s("share")],
        vec![s("Primary"), v(15.0), v(10.0), v(1.0)],
        vec![s("Excess"), v(25.0), v(25.0), v(0.8)],
        vec![s("Captive"), v(10.0), v(50.0), v(1.0)],
    ]);
    // Spilled tower result straight from PRO.CAP.TOWER.APPLY.
    let tower_sheet = call("pro_cap_tower_apply", vec![Grid::column(&annual), layers_table]);

    let core_tower = Tower::new(vec![
        Layer::xol("Primary", 15.0, 10.0).unwrap(),
        Layer::xol("Excess", 25.0, 25.0).unwrap().share(0.8).unwrap(),
        Layer::xol("Captive", 10.0, 50.0).unwrap(),
    ])
    .unwrap();
    let core_tower_pd = core_tower.apply_annual(&annual).unwrap();

    let lines_table = rows(vec![
        vec![s("reinsurer"), s("layer"), s("line")],
        vec![s("Re A"), s("Primary"), v(0.6)],
        vec![s("Re B"), s("Primary"), v(0.4)],
        vec![s("Re A"), s("Excess"), v(0.5)],
        vec![s("Re B"), s("Excess"), v(0.5)],
        // Captive is intentionally unnamed -> zero credit risk.
    ]);

    // 1. Without defaults (PD = 0 for both reinsurers).
    let no_default_re = rows(vec![
        vec![s("name"), s("probability"), s("recovery"), s("collateral")],
        vec![s("Re A"), v(0.0), v(0.4), v(5.0)],
        vec![s("Re B"), v(0.0), v(0.5), v(0.0)],
    ]);
    let no_def_years = call(
        "pro_cap_panel_apply",
        vec![
            tower_sheet.clone(),
            no_default_re.clone(),
            lines_table.clone(),
            n(7.0),
            t("years"),
        ],
    );
    let no_def_panel = Panel::new(vec![
        Reinsurer::new("Re A", 0.0, 0.4)
            .unwrap()
            .collateral(5.0)
            .unwrap(),
        Reinsurer::new("Re B", 0.0, 0.5).unwrap(),
    ])
    .unwrap()
    .line("Re A", "Primary", 0.6)
    .unwrap()
    .line("Re B", "Primary", 0.4)
    .unwrap()
    .line("Re A", "Excess", 0.5)
    .unwrap()
    .line("Re B", "Excess", 0.5)
    .unwrap();
    let core_no_def = no_def_panel.apply(&core_tower_pd, 7).unwrap();
    assert_years_match_pd(
        &no_def_years,
        &core_no_def,
        &[
            "Gross",
            "ceded:Primary",
            "ceded:Excess",
            "ceded:Captive",
            "Net",
            "credit_loss:Primary",
            "credit_loss:Excess",
            "credit_loss:Captive",
            "recovered:Primary",
            "recovered:Excess",
            "recovered:Captive",
            "Net after default",
        ],
    );
    for r in 1..=4 {
        // Zero credit loss on every layer, recovered == ceded, net_after_default == net.
        assert_eq!(num(no_def_years.get(r, 6)), 0.0);
        assert_eq!(num(no_def_years.get(r, 7)), 0.0);
        assert_eq!(num(no_def_years.get(r, 8)), 0.0);
        assert_eq!(num(no_def_years.get(r, 9)), num(no_def_years.get(r, 2)));
        assert_eq!(num(no_def_years.get(r, 10)), num(no_def_years.get(r, 3)));
        assert_eq!(num(no_def_years.get(r, 11)), num(no_def_years.get(r, 4)));
        assert_eq!(num(no_def_years.get(r, 12)), num(no_def_years.get(r, 5)));
    }

    // 2. Certain default on Re A (PD = 1, recovery = 0.4, collateral = 5),
    //    Re B solvent (PD = 0). Collateral nets across Primary and Excess.
    let cert_default_re = rows(vec![
        vec![s("name"), s("probability"), s("recovery"), s("collateral")],
        vec![s("Re A"), v(1.0), v(0.4), v(5.0)],
        vec![s("Re B"), v(0.0), v(0.5), v(0.0)],
    ]);
    let after_years = call(
        "pro_cap_panel_apply",
        vec![
            tower_sheet.clone(),
            cert_default_re.clone(),
            lines_table.clone(),
            n(7.0),
            t("years"),
        ],
    );
    let by_re_years = call(
        "pro_cap_panel_reinsurers",
        vec![
            tower_sheet.clone(),
            cert_default_re.clone(),
            lines_table.clone(),
            n(7.0),
            t("years"),
        ],
    );
    let cert_panel = Panel::new(vec![
        Reinsurer::new("Re A", 1.0, 0.4)
            .unwrap()
            .collateral(5.0)
            .unwrap(),
        Reinsurer::new("Re B", 0.0, 0.5).unwrap(),
    ])
    .unwrap()
    .line("Re A", "Primary", 0.6)
    .unwrap()
    .line("Re B", "Primary", 0.4)
    .unwrap()
    .line("Re A", "Excess", 0.5)
    .unwrap()
    .line("Re B", "Excess", 0.5)
    .unwrap();
    let core_after = cert_panel.apply(&core_tower_pd, 7).unwrap();
    let core_by_re = cert_panel.by_reinsurer(&core_tower_pd, 7).unwrap();
    assert_years_match_pd(
        &after_years,
        &core_after,
        &[
            "Gross",
            "ceded:Primary",
            "ceded:Excess",
            "ceded:Captive",
            "Net",
            "credit_loss:Primary",
            "credit_loss:Excess",
            "credit_loss:Captive",
            "recovered:Primary",
            "recovered:Excess",
            "recovered:Captive",
            "Net after default",
        ],
    );
    assert_years_match_pd(
        &by_re_years,
        &core_by_re,
        &[
            "credit_loss:Re A",
            "credit_loss:Re B",
            "exposure:Re A",
            "exposure:Re B",
            "default:Re A",
            "default:Re B",
        ],
    );
    // Analytical spot-check on Year 3 (Gross = 45):
    //   Primary ceded = 15, Excess ceded = 0.8 * 20 = 16, Captive ceded = 0, Net = 14.
    //   Re A exposure = 0.6*15 + 0.5*16 = 9 + 8 = 17; after collateral 5 -> 12.
    //   Re A credit loss = (1 - 0.4) * 12 = 7.2, split 9/17 to Primary and 8/17 to Excess.
    assert!((num(by_re_years.get(3, 1)) - 7.2).abs() < 1e-12);
    assert_eq!(num(by_re_years.get(3, 2)), 0.0);
    assert_eq!(num(by_re_years.get(3, 3)), 12.0);
    assert_eq!(num(by_re_years.get(3, 5)), 1.0);
    assert_eq!(num(by_re_years.get(3, 6)), 0.0);
    assert!((num(after_years.get(3, 6)) - 7.2 * (9.0 / 17.0)).abs() < 1e-12);
    assert!((num(after_years.get(3, 7)) - 7.2 * (8.0 / 17.0)).abs() < 1e-12);
    assert_eq!(num(after_years.get(3, 8)), 0.0); // Captive untouched
    assert!((num(after_years.get(3, 12)) - (14.0 + 7.2)).abs() < 1e-12);

    // Every year: sum of layer credit losses == sum of reinsurer credit losses,
    // recovered == ceded - credit_loss, net_after_default == net + total credit loss.
    for r in 1..=4 {
        let layer_cl = num(after_years.get(r, 6))
            + num(after_years.get(r, 7))
            + num(after_years.get(r, 8));
        let re_cl = num(by_re_years.get(r, 1)) + num(by_re_years.get(r, 2));
        assert!((layer_cl - re_cl).abs() < 1e-12, "year {r} credit loss mismatch");
        for l in 0..3 {
            let ceded = num(after_years.get(r, 2 + l));
            let cl = num(after_years.get(r, 6 + l));
            let rec = num(after_years.get(r, 9 + l));
            assert!((rec - (ceded - cl)).abs() < 1e-12);
        }
        let net = num(after_years.get(r, 5));
        let nad = num(after_years.get(r, 12));
        assert!((nad - (net + layer_cl)).abs() < 1e-12);
    }

    // Default summary output of both functions matches core moments/quantiles.
    let probs = [0.99, 0.995, 0.999];
    let after_summary = call(
        "pro_cap_panel_apply",
        vec![tower_sheet.clone(), cert_default_re.clone(), lines_table.clone(), n(7.0)],
    );
    assert_summary_matches_pd(
        &after_summary,
        &core_after,
        "Layer",
        &probs,
        QuantileMethod::InvertedCdf,
        TvarMethod::Exact,
    );
    let by_re_summary = call(
        "pro_cap_panel_reinsurers",
        vec![tower_sheet, cert_default_re, lines_table, n(7.0)],
    );
    assert_summary_matches_pd(
        &by_re_summary,
        &core_by_re,
        "Reinsurer",
        &probs,
        QuantileMethod::InvertedCdf,
        TvarMethod::Exact,
    );
}

/// `PRO.CAP.TOWER.SIM` (both direct `call` and async `jobs::submit`) chained
/// into `PRO.CAP.PANEL.APPLY` and `PRO.CAP.PANEL.REINSURERS` with stochastic
/// wrong-way defaults (Gaussian, Student t, Clayton, custom driver), checking
/// bit-for-bit core parity and repeatability by `seed`.
#[test]
fn simulated_tower_and_stochastic_panel_repeatability_and_factors() {
    let sims = 200usize;
    let sim_seed = 42u64;
    let panel_seed = 19u64;

    let layers_table = rows(vec![
        vec![s("name"), s("limit"), s("attachment"), s("share")],
        vec![s("5x5"), v(5.0), v(5.0), v(1.0)],
        vec![s("10x10"), v(10.0), v(10.0), v(0.75)],
    ]);
    let sim_args = vec![
        n(2.5),
        none(),
        t("lognormal_cv"),
        n(4.0),
        n(1.2),
        none(),
        layers_table.clone(),
        n(sims as f64),
        n(sim_seed as f64),
        t("years"),
    ];
    let tower_years = call("pro_cap_tower_sim", sim_args.clone());

    // Exact repeatability via synchronous call and asynchronous jobs::submit.
    assert_eq!(tower_years, call("pro_cap_tower_sim", sim_args.clone()));
    let (tx, rx) = mpsc::channel();
    submit(
        "pro_cap_tower_sim",
        sim_args.clone(),
        Box::new(move |g| tx.send(g).unwrap()),
    );
    let async_got = rx.recv_timeout(Duration::from_secs(30)).expect("async result");
    assert_eq!(*async_got, tower_years);

    // Different seed produces different simulated years.
    let mut other_seed_args = sim_args;
    other_seed_args[8] = n(99.0);
    assert_ne!(tower_years, call("pro_cap_tower_sim", other_seed_args));

    // Bit-for-bit match against `simulate_events` + `Tower::apply`.
    let core_events = simulate_events(
        &Poisson::new(2.5).unwrap(),
        &Lognormal::from_mean_cv(4.0, 1.2).unwrap(),
        sims,
        sim_seed,
    )
    .unwrap();
    let core_tower = Tower::new(vec![
        Layer::xol("5x5", 5.0, 5.0).unwrap(),
        Layer::xol("10x10", 10.0, 10.0).unwrap().share(0.75).unwrap(),
    ])
    .unwrap();
    let core_pd = core_tower.apply(&core_events).unwrap();
    assert_years_match_pd(&tower_years, &core_pd, &["Gross", "ceded:5x5", "ceded:10x10", "Net"]);

    // Summary default of PRO.CAP.TOWER.SIM matches core_pd.
    let sim_summary = call(
        "pro_cap_tower_sim",
        vec![
            n(2.5),
            none(),
            t("lognormal_cv"),
            n(4.0),
            n(1.2),
            none(),
            layers_table,
            n(sims as f64),
            n(sim_seed as f64),
        ],
    );
    assert_summary_matches_pd(
        &sim_summary,
        &core_pd,
        "Layer",
        &[0.99, 0.995, 0.999],
        QuantileMethod::InvertedCdf,
        TvarMethod::Exact,
    );

    // Stochastic panel with wrong-way risk (Gaussian, Student t, Clayton, custom driver).
    let reinsurers_table = rows(vec![
        vec![
            s("name"),
            s("probability"),
            s("recovery"),
            s("collateral"),
            s("correlation"),
        ],
        vec![s("Alpha"), v(0.15), v(0.4), v(1.0), v(0.4)],
        vec![s("Beta"), v(0.10), v(0.6), v(0.0), v(0.25)],
    ]);
    let lines_table = rows(vec![
        vec![s("reinsurer"), s("layer"), s("line")],
        vec![s("Alpha"), s("5x5"), v(0.6)],
        vec![s("Beta"), s("5x5"), v(0.4)],
        vec![s("Alpha"), s("10x10"), v(0.5)],
        vec![s("Beta"), s("10x10"), v(0.5)],
    ]);

    let make_core_panel = || {
        Panel::new(vec![
            Reinsurer::new("Alpha", 0.15, 0.4)
                .unwrap()
                .collateral(1.0)
                .unwrap()
                .correlation(0.4)
                .unwrap(),
            Reinsurer::new("Beta", 0.10, 0.6)
                .unwrap()
                .correlation(0.25)
                .unwrap(),
        ])
        .unwrap()
        .line("Alpha", "5x5", 0.6)
        .unwrap()
        .line("Beta", "5x5", 0.4)
        .unwrap()
        .line("Alpha", "10x10", 0.5)
        .unwrap()
        .line("Beta", "10x10", 0.5)
        .unwrap()
    };

    // Gaussian (default) + repeatability + seed sensitivity.
    let g_run1 = call(
        "pro_cap_panel_apply",
        vec![
            tower_years.clone(),
            reinsurers_table.clone(),
            lines_table.clone(),
            n(panel_seed as f64),
            t("years"),
        ],
    );
    let g_run2 = call(
        "pro_cap_panel_apply",
        vec![
            tower_years.clone(),
            reinsurers_table.clone(),
            lines_table.clone(),
            n(panel_seed as f64),
            t("years"),
        ],
    );
    let g_other = call(
        "pro_cap_panel_apply",
        vec![
            tower_years.clone(),
            reinsurers_table.clone(),
            lines_table.clone(),
            n(panel_seed as f64 + 1.0),
            t("years"),
        ],
    );
    assert_eq!(g_run1, g_run2);
    assert_ne!(g_run1, g_other);

    let core_g = make_core_panel().apply(&core_pd, panel_seed).unwrap();
    let expected_panel_headers = [
        "Gross",
        "ceded:5x5",
        "ceded:10x10",
        "Net",
        "credit_loss:5x5",
        "credit_loss:10x10",
        "recovered:5x5",
        "recovered:10x10",
        "Net after default",
    ];
    assert_years_match_pd(&g_run1, &core_g, &expected_panel_headers);

    // Student t factor with custom driver.
    let driver: Vec<f64> = (0..sims).map(|i| (i * 17 % 200) as f64).collect();
    let t_sheet = call(
        "pro_cap_panel_apply",
        vec![
            tower_years.clone(),
            reinsurers_table.clone(),
            lines_table.clone(),
            n(panel_seed as f64),
            t("years"),
            none(),
            none(),
            Grid::column(&driver),
            t("student_t"),
            n(4.0),
        ],
    );
    let core_t = make_core_panel()
        .driver(driver.clone())
        .unwrap()
        .factor(DefaultFactor::student_t(4.0).unwrap())
        .unwrap()
        .apply(&core_pd, panel_seed)
        .unwrap();
    assert_years_match_pd(&t_sheet, &core_t, &expected_panel_headers);

    // Clayton factor on by_reinsurer.
    let c_re_sheet = call(
        "pro_cap_panel_reinsurers",
        vec![
            tower_years,
            reinsurers_table,
            lines_table,
            n(panel_seed as f64),
            t("years"),
            none(),
            none(),
            none(),
            t("clayton"),
            n(2.0),
        ],
    );
    let core_c_re = make_core_panel()
        .factor(DefaultFactor::clayton(2.0).unwrap())
        .unwrap()
        .by_reinsurer(&core_pd, panel_seed)
        .unwrap();
    assert_years_match_pd(
        &c_re_sheet,
        &core_c_re,
        &[
            "credit_loss:Alpha",
            "credit_loss:Beta",
            "exposure:Alpha",
            "exposure:Beta",
            "default:Alpha",
            "default:Beta",
        ],
    );
}

/// JSON round-trip: `Tower::to_json`, `Panel::to_json` (with `Setoff` and
/// `DefaultFactor`) and `Tower::to_json_with_panel` work directly in cells.
#[test]
fn tower_and_panel_json_documents_work_on_sheet() {
    let tower = Tower::new(vec![
        Layer::xol("10x10", 10.0, 10.0)
            .unwrap()
            .paid_reinstatements(2.0, vec![1.0])
            .unwrap(),
    ])
    .unwrap();
    let panel = Panel::new(vec![
        Reinsurer::new("Re A", 1.0, 0.4).unwrap(),
        Reinsurer::new("Re B", 0.0, 0.4).unwrap(),
    ])
    .unwrap()
    .line("Re A", "10x10", 0.5)
    .unwrap()
    .line("Re B", "10x10", 0.5)
    .unwrap()
    .setoff(Setoff::per_layer().reinstatement_premiums())
    .factor(DefaultFactor::student_t(5.0).unwrap())
    .unwrap();

    let combined_json = tower.to_json_with_panel(&panel);
    let panel_json = panel.to_json();
    let annual = [5.0, 15.0, 25.0];
    let core_tower_pd = tower.apply_annual(&annual).unwrap();
    let core_after = panel.apply(&core_tower_pd, 11).unwrap();

    // Tower JSON -> PRO.CAP.TOWER.APPLY.
    let tower_sheet = call(
        "pro_cap_tower_apply",
        vec![Grid::column(&annual), t(&combined_json)],
    );
    assert_years_match_pd(
        &tower_sheet,
        &core_tower_pd,
        &["Gross", "ceded:10x10", "Net", "reinstatement_premium:10x10"],
    );

    // Combined Tower-with-Panel JSON -> PRO.CAP.PANEL.APPLY (reinstatement
    // premium set-off preserved through the spilled table!).
    let from_combined = call(
        "pro_cap_panel_apply",
        vec![
            tower_sheet.clone(),
            t(&combined_json),
            none(),
            n(11.0),
            t("years"),
        ],
    );
    assert_years_match_pd(
        &from_combined,
        &core_after,
        &[
            "Gross",
            "ceded:10x10",
            "Net",
            "reinstatement_premium:10x10",
            "credit_loss:10x10",
            "recovered:10x10",
            "Net after default",
        ],
    );

    // Standalone Panel JSON gives identical bits.
    let from_panel = call(
        "pro_cap_panel_apply",
        vec![tower_sheet, t(&panel_json), none(), n(11.0), t("years")],
    );
    assert_eq!(from_panel, from_combined);
}

/// Existing grid tower formula (`PRO.PRC.TOWER.PRICE`) continues to work
/// unchanged alongside the new simulated-year functions.
#[test]
fn existing_grid_tower_formula_still_works() {
    let out = call(
        "pro_prc_tower_price",
        vec![
            n(2.0),
            none(),
            t("lognormal_cv"),
            n(10.0),
            n(1.0),
            none(),
            none(),
            none(),
            Grid::row(&[10.0, 20.0]),
            Grid::row(&[10.0, 20.0]),
            none(),
            none(),
            none(),
            none(),
            none(),
            t("ph"),
            n(0.7),
        ],
    );
    assert_eq!(out.rows, 6); // header + Gross + 2 layers + Occurrence total + Net
    assert_eq!(out.columns, 8);
    assert_eq!(out.get(1, 0), &s("Gross"));
    assert!(num(out.get(1, 1)) > 19.0 && num(out.get(1, 1)) < 21.0);
}

/// Hand-built tower table without a `Year` column works, and invalid inputs
/// return clear `#PROSPICIO!` errors across all four functions.
#[test]
fn hand_built_table_and_invalid_inputs() {
    // Hand-built table without Year column is accepted.
    let hand = rows(vec![
        vec![s("Gross"), s("ceded:L1"), s("Net")],
        vec![v(15.0), v(5.0), v(10.0)],
        vec![v(30.0), v(10.0), v(20.0)],
    ]);
    let re = rows(vec![
        vec![s("name"), s("probability"), s("recovery")],
        vec![s("Re A"), v(1.0), v(0.4)],
    ]);
    let lines = rows(vec![
        vec![s("reinsurer"), s("layer"), s("line")],
        vec![s("Re A"), s("L1"), v(1.0)],
    ]);
    let ok = call(
        "pro_cap_panel_apply",
        vec![hand.clone(), re.clone(), lines.clone(), n(0.0), t("years")],
    );
    assert_eq!(ok.rows, 3);
    assert!((num(ok.get(1, 4)) - 3.0).abs() < 1e-12); // 60% of 5
    assert!((num(ok.get(2, 4)) - 6.0).abs() < 1e-12); // 60% of 10

    // Double application of a panel is rejected by core Panel::apply.
    let double = call("pro_cap_panel_apply", vec![ok, re.clone(), lines.clone()]);
    assert!(is_error(&double), "expected error, got {double:?}");
    assert!(text(&double).contains("credit_loss"));

    // Invalid seeds: negative, fractional, text, >= 2^53.
    for bad_seed in [n(-1.0), n(1.5), t("abc"), n(9007199254740992.0)] {
        let e1 = call(
            "pro_cap_panel_apply",
            vec![hand.clone(), re.clone(), lines.clone(), bad_seed.clone()],
        );
        assert!(is_error(&e1), "bad seed {bad_seed:?} should fail");
        assert!(text(&e1).contains("seed"));

        let e2 = call(
            "pro_cap_tower_sim",
            vec![
                n(1.0),
                none(),
                t("exponential"),
                n(10.0),
                none(),
                none(),
                rows(vec![
                    vec![s("name"), s("limit"), s("attachment")],
                    vec![s("L1"), v(10.0), v(5.0)],
                ]),
                n(10.0),
                bad_seed,
            ],
        );
        assert!(is_error(&e2));
        assert!(text(&e2).contains("seed"));
    }

    // Misaligned Year column is rejected.
    let bad_year = rows(vec![
        vec![s("Year"), s("Gross"), s("ceded:L1"), s("Net")],
        vec![v(1.0), v(15.0), v(5.0), v(10.0)],
        vec![v(3.0), v(30.0), v(10.0), v(20.0)],
    ]);
    let e_yr = call("pro_cap_panel_apply", vec![bad_year, re.clone(), lines.clone()]);
    assert!(is_error(&e_yr));
    assert!(text(&e_yr).contains("Year 2"));

    // Lines not summing to 1 is rejected by Panel::apply.
    let bad_lines = rows(vec![
        vec![s("reinsurer"), s("layer"), s("line")],
        vec![s("Re A"), s("L1"), v(0.7)],
    ]);
    let e_sum = call("pro_cap_panel_apply", vec![hand.clone(), re.clone(), bad_lines]);
    assert!(is_error(&e_sum));
    assert!(text(&e_sum).contains("sum to 1"));

    // Unknown layer in lines is rejected.
    let unknown_layer = rows(vec![
        vec![s("reinsurer"), s("layer"), s("line")],
        vec![s("Re A"), s("Missing"), v(1.0)],
    ]);
    let e_lay = call("pro_cap_panel_apply", vec![hand.clone(), re.clone(), unknown_layer]);
    assert!(is_error(&e_lay));
    assert!(text(&e_lay).contains("Missing"));

    // Missing lines when reinsurers is a table.
    let e_no_lines = call("pro_cap_panel_apply", vec![hand.clone(), re.clone()]);
    assert!(is_error(&e_no_lines));
    assert!(text(&e_no_lines).contains("lines is required"));

    // Tower JSON without a panel passed to PRO.CAP.PANEL.APPLY.
    let no_panel_json = Tower::new(vec![Layer::xol("L1", 10.0, 5.0).unwrap()])
        .unwrap()
        .to_json();
    let e_np = call("pro_cap_panel_apply", vec![hand.clone(), t(&no_panel_json)]);
    assert!(is_error(&e_np));
    assert!(text(&e_np).contains("no \"panel\""));

    // Lines provided alongside JSON panel.
    let panel_json = Panel::new(vec![Reinsurer::new("Re A", 0.1, 0.4).unwrap()])
        .unwrap()
        .line("Re A", "L1", 1.0)
        .unwrap()
        .to_json();
    let e_jl = call(
        "pro_cap_panel_apply",
        vec![hand.clone(), t(&panel_json), lines.clone()],
    );
    assert!(is_error(&e_jl));
    assert!(text(&e_jl).contains("leave lines blank"));

    // Wrong driver length.
    let e_drv = call(
        "pro_cap_panel_apply",
        vec![
            hand.clone(),
            re.clone(),
            lines.clone(),
            n(0.0),
            none(),
            none(),
            none(),
            Grid::column(&[1.0, 2.0, 3.0]),
        ],
    );
    assert!(is_error(&e_drv));
    assert!(text(&e_drv).contains("driver"));

    // Factor parameter errors: gaussian with param, student_t without param or df < 0.25.
    let e_gp = call(
        "pro_cap_panel_apply",
        vec![
            hand.clone(),
            re.clone(),
            lines.clone(),
            n(0.0),
            none(),
            none(),
            none(),
            none(),
            t("gaussian"),
            n(4.0),
        ],
    );
    assert!(is_error(&e_gp));
    let e_t_low = call(
        "pro_cap_panel_apply",
        vec![
            hand,
            re,
            lines,
            n(0.0),
            none(),
            none(),
            none(),
            none(),
            t("student_t"),
            n(0.1),
        ],
    );
    assert!(is_error(&e_t_low));

    // Tower table errors: stage gap, interior blank in annual losses, n_years without years,
    // years spill cap on PRO.CAP.TOWER.SIM.
    let gap_layers = rows(vec![
        vec![s("name"), s("stage"), s("limit"), s("attachment")],
        vec![s("L1"), v(1.0), v(10.0), v(5.0)],
        vec![s("L2"), v(3.0), v(10.0), v(15.0)],
    ]);
    let e_gap = call("pro_cap_tower_apply", vec![Grid::column(&[10.0, 20.0]), gap_layers]);
    assert!(is_error(&e_gap));
    assert!(text(&e_gap).contains("stage 2"));

    let blank_interior = Grid::from_rows(vec![vec![v(10.0)], vec![Value::Empty], vec![v(20.0)]]);
    let ok_layer = rows(vec![
        vec![s("name"), s("limit"), s("attachment")],
        vec![s("L1"), v(10.0), v(5.0)],
    ]);
    let e_blank = call("pro_cap_tower_apply", vec![blank_interior, ok_layer.clone()]);
    assert!(is_error(&e_blank));
    assert!(text(&e_blank).contains("blank"));

    let e_ny = call(
        "pro_cap_tower_apply",
        vec![Grid::column(&[10.0]), ok_layer.clone(), none(), n(5.0)],
    );
    assert!(is_error(&e_ny));
    assert!(text(&e_ny).contains("give years"));

    let e_cap = call(
        "pro_cap_tower_sim",
        vec![
            n(1.0),
            none(),
            t("exponential"),
            n(10.0),
            none(),
            none(),
            ok_layer,
            n(150_000.0),
            n(0.0),
            t("years"),
        ],
    );
    assert!(is_error(&e_cap));
    assert!(text(&e_cap).contains("100000"));
}

/// Review regression (#1281 finding 3): exact layer names after the first
/// colon (including colons and trailing spaces from JSON) survive the
/// `PRO.CAP.TOWER.APPLY` -> `PRO.CAP.PANEL.APPLY` spill round-trip.
#[test]
fn layer_name_with_colon_and_trailing_space_round_trips() {
    let tower = Tower::new(vec![Layer::xol("Fac: A ", 20.0, 5.0).unwrap()]).unwrap();
    let panel = Panel::new(vec![Reinsurer::new("Re A", 1.0, 0.0).unwrap()])
        .unwrap()
        .line("Re A", "Fac: A ", 1.0)
        .unwrap();
    let tower_json = tower.to_json();
    let panel_json = panel.to_json();

    let tower_spill = call(
        "pro_cap_tower_apply",
        vec![Grid::column(&[25.0]), t(&tower_json)],
    );
    assert_eq!(tower_spill.get(0, 2), &s("ceded:Fac: A "));
    assert_eq!(num(tower_spill.get(1, 2)), 20.0);

    let after = call(
        "pro_cap_panel_apply",
        vec![tower_spill, t(&panel_json), none(), n(7.0), t("years")],
    );
    let core_pd = tower.apply_annual(&[25.0]).unwrap();
    let core_after = panel.apply(&core_pd, 7).unwrap();
    assert_years_match_pd(
        &after,
        &core_after,
        &[
            "Gross",
            "ceded:Fac: A ",
            "Net",
            "credit_loss:Fac: A ",
            "recovered:Fac: A ",
            "Net after default",
        ],
    );
    assert_eq!(num(after.get(1, 2)), 20.0); // ceded
    assert_eq!(num(after.get(1, 4)), 20.0); // credit_loss
    assert_eq!(num(after.get(1, 5)), 0.0); // recovered
    assert_eq!(num(after.get(1, 6)), 25.0); // net_after_default
}

/// Review regression (#1281 findings 1, 4 & 5): demonstrates non-overlapping
/// `PRO.CAP.ALLOCATE` (ceded layers + Net, `C14:F18`) and numeric-only
/// `PRO.CAP.DISTORTION.PRICE` (`Gross`, `B15:B18`) slices matching 33.75
/// under identity distortion `ph(1)`, distinguishes year-4 net after default
/// between the 3-layer workbook fixture (23.4) and 2-layer README/fake-host
/// fixture (33.4), and checks `PRO.CAP.TOWER.SIM` repeat/change at seed 7 vs 8.
#[test]
fn allocate_distortion_slices_fixtures_and_seed_repeat_change() {
    let annual = [8.0, 22.0, 45.0, 60.0];
    let three_layers = rows(vec![
        vec![s("name"), s("limit"), s("attachment"), s("share")],
        vec![s("Primary"), v(15.0), v(10.0), v(1.0)],
        vec![s("Excess"), v(25.0), v(25.0), v(0.8)],
        vec![s("Captive"), v(10.0), v(50.0), v(1.0)],
    ]);
    let two_layers = rows(vec![
        vec![s("name"), s("limit"), s("attachment"), s("share")],
        vec![s("Primary"), v(15.0), v(10.0), v(1.0)],
        vec![s("Excess"), v(25.0), v(25.0), v(0.8)],
    ]);
    let re = rows(vec![
        vec![s("name"), s("probability"), s("recovery"), s("collateral")],
        vec![s("Re A"), v(1.0), v(0.4), v(5.0)],
        vec![s("Re B"), v(0.0), v(0.5), v(0.0)],
    ]);
    let lines = rows(vec![
        vec![s("reinsurer"), s("layer"), s("line")],
        vec![s("Re A"), s("Primary"), v(0.6)],
        vec![s("Re B"), s("Primary"), v(0.4)],
        vec![s("Re A"), s("Excess"), v(0.5)],
        vec![s("Re B"), s("Excess"), v(0.5)],
    ]);

    let spill3 = call(
        "pro_cap_tower_apply",
        vec![Grid::column(&annual), three_layers.clone()],
    );
    // Slice C14:F18 (cols 2..6, all 5 rows including header): non-overlapping
    // ceded layers + Net sum to Gross in every year (mean = 33.75).
    let alloc_slice = Grid::from_rows(
        (0..spill3.rows)
            .map(|r| (2..6).map(|c| spill3.get(r, c).clone()).collect())
            .collect(),
    );
    let alloc = call("pro_cap_allocate", vec![alloc_slice, t("ph"), n(1.0)]);
    assert_eq!(alloc.rows, 7);
    assert_eq!(alloc.columns, 5);
    assert!((num(alloc.get(5, 2)) - 33.75).abs() < 1e-12); // Total Allocated
    assert!((num(alloc.get(6, 2)) - 33.75).abs() < 1e-12); // Portfolio

    // Slice B15:B18 (col 1, rows 1..5, numeric only): Gross mean & identity price = 33.75.
    let gross_slice = Grid::from_rows(
        (1..spill3.rows)
            .map(|r| vec![spill3.get(r, 1).clone()])
            .collect(),
    );
    let price = call(
        "pro_cap_distortion_price",
        vec![gross_slice, none(), t("ph"), n(1.0)],
    );
    assert_eq!(price.rows, 4);
    assert!((num(price.get(0, 1)) - 33.75).abs() < 1e-12); // Mean
    assert!((num(price.get(1, 1)) - 33.75).abs() < 1e-12); // Price
    assert!(num(price.get(2, 1)).abs() < 1e-12); // Margin

    // Compare Year 4 across 3-layer (workbook, with Captive) vs 2-layer (README/fake-host):
    // credit loss is 8.4 in both, net is 15 vs 25, net after default is 23.4 vs 33.4.
    let panel3 = call(
        "pro_cap_panel_apply",
        vec![spill3, re.clone(), lines.clone(), n(7.0), t("years")],
    );
    assert!((num(panel3.get(4, 5)) - 15.0).abs() < 1e-12);
    assert!((num(panel3.get(4, 12)) - 23.4).abs() < 1e-12);

    let spill2 = call("pro_cap_tower_apply", vec![Grid::column(&annual), two_layers]);
    let panel2 = call(
        "pro_cap_panel_apply",
        vec![spill2, re, lines, n(7.0), t("years")],
    );
    assert!((num(panel2.get(4, 4)) - 25.0).abs() < 1e-12);
    assert!((num(panel2.get(4, 9)) - 33.4).abs() < 1e-12);

    // Workbook A63 simulation driven by seed B10 = 7: repeats at 7, changes at 8.
    let sim7_a = call(
        "pro_cap_tower_sim",
        vec![
            n(2.5),
            none(),
            t("lognormal_cv"),
            n(4.0),
            n(1.2),
            none(),
            three_layers.clone(),
            n(200.0),
            n(7.0),
            t("summary"),
        ],
    );
    let sim7_b = call(
        "pro_cap_tower_sim",
        vec![
            n(2.5),
            none(),
            t("lognormal_cv"),
            n(4.0),
            n(1.2),
            none(),
            three_layers.clone(),
            n(200.0),
            n(7.0),
            t("summary"),
        ],
    );
    let sim8 = call(
        "pro_cap_tower_sim",
        vec![
            n(2.5),
            none(),
            t("lognormal_cv"),
            n(4.0),
            n(1.2),
            none(),
            three_layers,
            n(200.0),
            n(8.0),
            t("summary"),
        ],
    );
    assert_eq!(sim7_a, sim7_b);
    assert_ne!(num(sim7_a.get(1, 2)), num(sim8.get(1, 2)));
}

/// Review regression (#1281 finding 2): bounded early spill-dimension guards
/// reject oversized `output = "years"` tables (including sparse YLTs,
/// annual-term widths, and post-panel widths) before expanding sparse years or
/// allocating dense core results, while keeping `"summary"` behavior intact.
#[test]
fn early_spill_guards_reject_oversized_years_before_dense_allocation() {
    let one_layer = rows(vec![
        vec![s("name"), s("limit"), s("attachment")],
        vec![s("L1"), v(10.0), v(5.0)],
    ]);

    // 1. Sparse YLT with huge n_years (4,000,000) rejected immediately before expansion.
    let sparse_n = call(
        "pro_cap_tower_apply",
        vec![
            Grid::column(&[10.0]),
            one_layer.clone(),
            Grid::column(&[1.0]),
            n(4_000_000.0),
        ],
    );
    assert!(is_error(&sparse_n));
    assert!(text(&sparse_n).contains("4000000 rows"));

    // 2. Sparse YLT with max year > 100,000 (omitted n_years) rejected before expansion.
    let sparse_max = call(
        "pro_cap_tower_apply",
        vec![
            Grid::column(&[10.0]),
            one_layer.clone(),
            Grid::column(&[100_001.0]),
        ],
    );
    assert!(is_error(&sparse_max));
    assert!(text(&sparse_max).contains("100001 rows"));

    // 3. Summary on a >100,000-year sparse YLT still succeeds (documented summary behavior).
    let summary_ok = call(
        "pro_cap_tower_apply",
        vec![
            Grid::column(&[15.0]),
            one_layer,
            Grid::column(&[1.0]),
            n(100_001.0),
            none(),
            none(),
            t("summary"),
        ],
    );
    assert!(!is_error(&summary_ok), "{summary_ok:?}");
    assert_eq!(summary_ok.rows, 4); // header + gross + ceded:L1 + net

    // 4. 15-layer tower with paid reinstatements + commission -> 2 + 15*3 = 47 components
    //    (48 columns with Year). At 42,000 years: 42,001 * 48 = 2,016,048 > 2,000,000 cells!
    let mut wide_rows = vec![vec![
        s("name"),
        s("limit"),
        s("attachment"),
        s("premium"),
        s("reinstatements"),
        s("commission"),
    ]];
    for i in 1..=15 {
        wide_rows.push(vec![
            s(&format!("L{i}")),
            v(10.0),
            v(5.0 * i as f64),
            v(2.0),
            v(1.0),
            v(0.1),
        ]);
    }
    let wide_layers = rows(wide_rows);

    let wide_ylt = call(
        "pro_cap_tower_apply",
        vec![
            Grid::column(&[10.0]),
            wide_layers.clone(),
            Grid::column(&[1.0]),
            n(42_000.0),
        ],
    );
    assert!(is_error(&wide_ylt));
    assert!(text(&wide_ylt).contains("2016048 cells"));

    // Same width guard triggers on PRO.CAP.TOWER.SIM before simulating 42,000 years.
    let wide_sim = call(
        "pro_cap_tower_sim",
        vec![
            n(1.0),
            none(),
            t("exponential"),
            n(10.0),
            none(),
            none(),
            wide_layers,
            n(42_000.0),
            n(0.0),
            t("years"),
        ],
    );
    assert!(is_error(&wide_sim));
    assert!(text(&wide_sim).contains("2016048 cells"));

    // 5. PRO.CAP.PANEL.APPLY early guard on post-panel width:
    //    45,000 rows x 15 ceded layers (17 input components -> 18 cols = 810,018 input cells),
    //    post-panel has 17 + 30 + 1 = 48 components -> 45,001 * 49 = 2,205,049 > 2,000,000 cells.
    let n_rows_apply = 45_000usize;
    let n_layers = 15usize;
    let mut header = vec![s("Year"), s("Gross")];
    for i in 1..=n_layers {
        header.push(s(&format!("ceded:L{i}")));
    }
    header.push(s("Net"));
    let mut cells = Vec::with_capacity((n_rows_apply + 1) * (n_layers + 3));
    cells.extend(header);
    for y in 1..=n_rows_apply {
        cells.push(v(y as f64));
        cells.push(v(10.0));
        for _ in 0..n_layers {
            cells.push(v(0.0));
        }
        cells.push(v(10.0));
    }
    let big_tower_grid = Grid {
        rows: n_rows_apply + 1,
        columns: n_layers + 3,
        cells,
    };
    let one_re = rows(vec![
        vec![s("name"), s("probability"), s("recovery")],
        vec![s("Re A"), v(0.1), v(0.4)],
    ]);
    let one_line = rows(vec![
        vec![s("reinsurer"), s("layer"), s("line")],
        vec![s("Re A"), s("L1"), v(1.0)],
    ]);
    let panel_over = call(
        "pro_cap_panel_apply",
        vec![
            big_tower_grid,
            one_re,
            one_line,
            n(7.0),
            t("years"),
        ],
    );
    assert!(is_error(&panel_over));
    assert!(text(&panel_over).contains("2205049 cells"));

    // 6. PRO.CAP.PANEL.REINSURERS early guard on 3 * n_reinsurers width:
    //    80,000 rows x 1 layer (4 cols = 320,004 input cells), 9 reinsurers ->
    //    27 components -> 80,001 * 28 = 2,240,028 > 2,000,000 cells.
    let n_rows_re = 80_000usize;
    let mut re_cells = Vec::with_capacity((n_rows_re + 1) * 4);
    re_cells.extend([s("Year"), s("Gross"), s("ceded:L1"), s("Net")]);
    for y in 1..=n_rows_re {
        re_cells.extend([v(y as f64), v(10.0), v(5.0), v(5.0)]);
    }
    let small_tower_grid = Grid {
        rows: n_rows_re + 1,
        columns: 4,
        cells: re_cells,
    };
    let mut nine_re = vec![vec![s("name"), s("probability"), s("recovery")]];
    let mut nine_lines = vec![vec![s("reinsurer"), s("layer"), s("line")]];
    for i in 1..=9 {
        nine_re.push(vec![s(&format!("R{i}")), v(0.1), v(0.4)]);
        nine_lines.push(vec![s(&format!("R{i}")), s("L1"), v(1.0 / 9.0)]);
    }
    let by_re_over = call(
        "pro_cap_panel_reinsurers",
        vec![
            small_tower_grid,
            rows(nine_re),
            rows(nine_lines),
            n(7.0),
            t("years"),
        ],
    );
    assert!(is_error(&by_re_over));
    assert!(text(&by_re_over).contains("2240028 cells"));
}
