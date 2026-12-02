//! The completed triangles (`PRO.RES.*.COMPLETED`, `docs/design/xll.md`
//! decision 68), reached through the catalogue as Excel reaches them: each
//! grid is the `CompletedTriangle` of `prospicio-reserving` for the same
//! fit, cell for cell, with the observed cells the triangle's, the
//! projected rows ending at the fit's ultimate, the tail as one more
//! column, and the percentile levels an argument that reaches the fit.

use crate::common;

use common::{genins, n, num, raa, t, text};
use prospicio_bayes::nuts::Sampler;
use prospicio_reserving::bayes::{BayesBfNormalised, BayesOdp};
use prospicio_reserving::completed::{CompletedTriangle, DEFAULT_LEVELS};
use prospicio_reserving::{
    BornhuetterFerguson, ChainLadder, Mack, MackBootstrap, OdpBootstrap, Tail,
};
use prospicio_xll::call;
use prospicio_xll::reserving::{triangle, triangle_of};
use prospicio_xll::sheet::{Grid, Value};

fn missing(k: usize) -> Vec<Grid> {
    vec![Grid::missing(); k]
}

/// A grid's cell as an option: `None` where blank.
fn cell(v: &Value) -> Option<f64> {
    match v {
        Value::Empty => None,
        Value::Number(x) => Some(*x),
        other => panic!("expected a number or a blank, got {other:?}"),
    }
}

/// `sheet`'s block at row `top` is `c` read by `read`, under `corner`:
/// the ages across (the tail headed "Ult"), the origins 1, 2, ... down,
/// every cell exactly.
fn assert_block(
    sheet: &Grid,
    top: usize,
    corner: &str,
    c: &CompletedTriangle,
    read: impl Fn(usize, usize) -> Option<f64>,
) {
    let (rows, cols) = (c.origins.len(), c.development.len());
    assert_eq!(sheet.columns, cols + 1, "{:?}", sheet.as_scalar());
    assert_eq!(sheet.get(top, 0), &Value::from(corner));
    for (j, &age) in c.development.iter().enumerate() {
        let head = sheet.get(top, j + 1);
        if c.has_tail_age && j == cols - 1 {
            assert_eq!(head, &Value::from("Ult"));
        } else {
            assert_eq!(head, &Value::Number(f64::from(age)));
        }
    }
    for i in 0..rows {
        assert_eq!(sheet.get(top + 1 + i, 0), &Value::Number((i + 1) as f64));
        for j in 0..cols {
            assert_eq!(
                cell(sheet.get(top + 1 + i, j + 1)),
                read(i, j),
                "{corner} origin {i} age {j}"
            );
        }
    }
}

/// Each row's last cell on the sheet is the fit's ultimate, to the bit,
/// and each observed cell the triangle's value.
fn assert_rows_end_at(sheet: &Grid, tri: &Grid, ultimate: &[f64]) {
    let last = sheet.columns - 1;
    for (i, &u) in ultimate.iter().enumerate() {
        // A row observed to its last column has no development left: it
        // stays at its latest value, whatever the method's ultimate
        // (`reserving-v02.md` decision 38, item 4).
        let developed = last == tri.columns && matches!(tri.get(i, last - 1), Value::Number(_));
        if !developed {
            assert_eq!(num(sheet.get(i + 1, last)), u, "origin {i}");
        }
        for c in 0..tri.columns {
            if let Value::Number(x) = tri.get(i, c) {
                assert_eq!(num(sheet.get(i + 1, c + 1)), *x, "observed {i}, {c}");
            }
        }
    }
}

/// RAA cut to its first `columns` ages and its first `rows` origins.
fn raa_cut(rows: usize, columns: usize) -> Grid {
    let raa = raa();
    Grid::from_rows(
        (0..rows)
            .map(|r| (0..columns).map(|c| raa.get(r, c).clone()).collect())
            .collect(),
    )
}

fn cl(tri: Grid, tail: Grid, statistic: &str) -> Grid {
    let mut args = vec![tri, Grid::missing(), tail];
    args.extend(missing(5));
    args.push(t(statistic));
    call("pro_res_cl_completed", args)
}

#[test]
fn the_chain_ladder_grid_is_the_crates_on_square_and_asymmetric_triangles() {
    // RAA, more origins than ages, and more ages than origins.
    for tri in [raa(), raa_cut(10, 4), raa_cut(4, 10)] {
        let fit = ChainLadder::default()
            .fit(&triangle(&tri).unwrap(), "values")
            .unwrap();
        let c = fit.completed(&triangle(&tri).unwrap(), "values").unwrap();
        let sheet = cl(tri.clone(), Grid::missing(), "value");
        assert_eq!(
            (sheet.rows, sheet.columns),
            (tri.rows + 1, tri.columns + 1),
            "{:?}",
            sheet.as_scalar()
        );
        assert_block(&sheet, 0, "Value", &c, |i, j| c.get(i, j));
        assert_rows_end_at(&sheet, &tri, &fit.ultimate);

        let incremental = cl(tri.clone(), Grid::missing(), "incremental");
        assert_block(&incremental, 0, "Incremental", &c, |i, j| {
            c.incremental(i, j)
        });

        let status = cl(tri.clone(), Grid::missing(), "status");
        for i in 0..tri.rows {
            for j in 0..tri.columns {
                let observed = matches!(tri.get(i, j), Value::Number(_));
                let want = if observed { "observed" } else { "projected" };
                assert_eq!(status.get(i + 1, j + 1), &Value::from(want), "{i}, {j}");
            }
        }
    }
}

#[test]
fn a_tail_is_one_more_column_at_the_ultimate() {
    let fit = ChainLadder {
        tail: Tail::from(1.05),
        ..ChainLadder::default()
    }
    .fit(&triangle(&raa()).unwrap(), "values")
    .unwrap();
    let c = fit.completed(&triangle(&raa()).unwrap(), "values").unwrap();
    assert!(c.has_tail_age);

    let sheet = cl(raa(), n(1.05), "");
    assert_eq!((sheet.rows, sheet.columns), (11, 12));
    assert_block(&sheet, 0, "Value", &c, |i, j| c.get(i, j));
    assert_rows_end_at(&sheet, &raa(), &fit.ultimate);
}

#[test]
fn macks_grid_has_each_projected_cells_standard_error() {
    let tri = triangle(&raa()).unwrap();
    let fit = Mack::default().fit(&tri, "values").unwrap();
    let c = fit.completed(&tri, "values").unwrap();
    let mack = |statistic: &str| {
        let mut args = vec![raa()];
        args.extend(missing(8));
        args.push(t(statistic));
        call("pro_res_mack_completed", args)
    };
    let values = mack("");
    assert_block(&values, 0, "Value", &c, |i, j| c.get(i, j));
    assert_rows_end_at(&values, &raa(), &fit.chain_ladder.ultimate);

    let se = mack("se");
    assert_block(&se, 0, "SE", &c, |i, j| c.rmsep(i, j));
    // Observed cells carry no error; the youngest origin's ultimate does.
    assert_eq!(se.get(1, 1), &Value::Empty);
    assert!(num(se.get(10, 10)) > 0.0);

    // A point estimate has no simulated spread.
    let sd = mack("sd");
    assert!(text(&sd).contains("needs a simulated model"), "{sd:?}");
}

#[test]
fn the_expected_loss_grids_are_the_crates() {
    let (tri, premium) = genins();
    let exposure: Vec<f64> = premium.cells.iter().map(num).collect();
    let library = triangle_of(&tri, Some(&exposure), true).unwrap();
    let fit = BornhuetterFerguson {
        apriori: 0.6.into(),
        chain_ladder: ChainLadder::default(),
    }
    .fit(&library, "values", "exposure")
    .unwrap();
    let c = fit.completed(&library, "values").unwrap();

    let mut args = vec![tri.clone(), premium.clone(), n(0.6)];
    args.extend(missing(7));
    args.push(Grid::missing());
    let sheet = call("pro_res_bf_completed", args);
    assert_block(&sheet, 0, "Value", &c, |i, j| c.get(i, j));
    assert_rows_end_at(&sheet, &tri, &fit.ultimate);

    // Expected loss, Benktander with one iteration (BF) and Cape Cod each
    // end at their own exhibit's ultimate.
    let exhibit_ultimates = |symbol: &str, args: Vec<Grid>| -> Vec<f64> {
        let ex = call(symbol, args);
        (1..=tri.rows).map(|r| num(ex.get(r, 5))).collect()
    };
    let cases = [
        (
            "pro_res_el",
            "pro_res_el_completed",
            vec![tri.clone(), premium.clone(), n(0.6)],
            10,
        ),
        (
            "pro_res_benktander",
            "pro_res_benktander_completed",
            vec![tri.clone(), premium.clone(), n(0.6), n(2.0)],
            11,
        ),
        (
            "pro_res_capecod",
            "pro_res_capecod_completed",
            vec![tri.clone(), premium.clone()],
            11,
        ),
    ];
    for (exhibit, completed, args, arity) in cases {
        let ultimate = exhibit_ultimates(exhibit, args.clone());
        let mut full = args;
        full.resize(arity, Grid::missing());
        full.push(t("value"));
        let sheet = call(completed, full);
        assert_eq!(
            (sheet.rows, sheet.columns),
            (tri.rows + 1, tri.columns + 1),
            "{completed} {:?}",
            sheet.as_scalar()
        );
        assert_rows_end_at(&sheet, &tri, &ultimate);
    }
}

/// `PRO.RES.ODP.COMPLETED(RAA, 2000, 3, levels, , , , , statistic)`.
fn odp(levels: Grid, statistic: &str) -> Grid {
    let mut args = vec![raa(), n(2000.0), n(3.0), levels];
    args.extend(missing(4));
    args.push(t(statistic));
    call("pro_res_odp_completed", args)
}

fn odp_fit(cell_levels: Vec<f64>) -> CompletedTriangle {
    let tri = triangle(&raa()).unwrap();
    let levels = cell_levels.clone();
    OdpBootstrap {
        n_sims: 2000,
        seed: 3,
        cell_levels,
        ..OdpBootstrap::default()
    }
    .fit(&tri, "values")
    .unwrap()
    .completed(&tri, "values", &levels)
    .unwrap()
}

fn row(levels: &[f64]) -> Grid {
    Grid::row(levels)
}

#[test]
fn the_odp_bootstraps_grids_are_the_crates_at_the_levels_asked_for() {
    let levels = [0.75, 0.995];
    let c = odp_fit(levels.to_vec());

    let mean = odp(row(&levels), "mean");
    assert_block(&mean, 0, "Mean", &c, |i, j| c.get(i, j));
    let sd = odp(row(&levels), "sd");
    assert_block(&sd, 0, "SD", &c, |i, j| c.std_dev(i, j));
    assert_eq!(sd.get(1, 1), &Value::Empty, "an observed cell has no SD");

    // One grid per level, in the order asked for, a blank row between.
    let p = odp(row(&levels), "percentile");
    assert_eq!((p.rows, p.columns), (2 * 11 + 1, 11));
    assert_block(&p, 0, "P75", &c, |i, j| c.percentile(i, j, 0));
    assert!((0..11).all(|j| p.get(11, j) == &Value::Empty));
    assert_block(&p, 12, "P99.5", &c, |i, j| c.percentile(i, j, 1));

    // The levels summarise the same simulations: the means are those of
    // the default levels' fit, and the mean ultimate is the latest plus
    // the mean reserve of PRO.RES.ODP with the same sims and seed.
    let default = odp_fit(DEFAULT_LEVELS.to_vec());
    assert_block(&mean, 0, "Mean", &default, |i, j| default.get(i, j));
    let blank = odp(Grid::missing(), "percentile");
    assert_eq!(blank.rows, 3 * 11 + 2);
    assert_block(&blank, 0, "P5", &default, |i, j| default.percentile(i, j, 0));
    assert_block(&blank, 24, "P95", &default, |i, j| {
        default.percentile(i, j, 2)
    });
    let exhibit = call("pro_res_odp", vec![raa(), n(2000.0), n(3.0)]);
    for (i, latest) in common::RAA.iter().map(|r| *r.last().unwrap()).enumerate() {
        let reserve = num(exhibit.get(i + 1, 2));
        let ultimate = num(mean.get(i + 1, 10));
        assert!(
            (ultimate - (latest + reserve)).abs() <= 1e-9 * ultimate.abs().max(1.0),
            "origin {i}: {ultimate} against {latest} + {reserve}"
        );
    }

    // Analytic SE is Mack's alone.
    assert!(text(&odp(Grid::missing(), "se")).contains("Mack"));
}

#[test]
fn macks_bootstrap_grid_is_the_crates() {
    let levels = [0.1, 0.5, 0.9];
    let tri = triangle(&raa()).unwrap();
    let c = MackBootstrap {
        n_sims: 1000,
        seed: 11,
        cell_levels: levels.to_vec(),
        ..MackBootstrap::default()
    }
    .fit(&tri, "values")
    .unwrap()
    .completed(&tri, "values", &levels)
    .unwrap();
    let mut args = vec![raa(), n(1000.0), n(11.0), Grid::column(&levels)];
    args.extend(missing(5));
    args.push(t("percentile"));
    let p = call("pro_res_mack_boot_completed", args);
    assert_eq!(p.rows, 3 * 11 + 2, "{:?}", p.as_scalar());
    for (k, corner) in ["P10", "P50", "P90"].into_iter().enumerate() {
        assert_block(&p, 12 * k, corner, &c, |i, j| c.percentile(i, j, k));
    }

    // The levels change no simulation: the means and SDs are those of the
    // default levels' fit, which a range of blank levels asks for.
    let default = MackBootstrap {
        n_sims: 1000,
        seed: 11,
        ..MackBootstrap::default()
    }
    .fit(&tri, "values")
    .unwrap()
    .completed(&tri, "values", &DEFAULT_LEVELS)
    .unwrap();
    let boot = |levels: Grid, statistic: &str| {
        let mut args = vec![raa(), n(1000.0), n(11.0), levels];
        args.extend(missing(5));
        args.push(t(statistic));
        call("pro_res_mack_boot_completed", args)
    };
    let mean = boot(Grid::column(&levels), "mean");
    assert_block(&mean, 0, "Mean", &default, |i, j| default.get(i, j));
    let sd = boot(Grid::column(&levels), "sd");
    assert_block(&sd, 0, "SD", &default, |i, j| default.std_dev(i, j));
    let blank = boot(Grid::from_rows(vec![vec![Value::Empty; 3]]), "percentile");
    assert_block(&blank, 12, "P50", &default, |i, j| {
        default.percentile(i, j, 1)
    });
}

#[test]
fn arguments_are_checked() {
    let bad = cl(raa(), Grid::missing(), "median");
    assert!(text(&bad).starts_with("#PROSPICIO! statistic must be"), "{bad:?}");
    let level = odp(n(1.5), "percentile");
    assert!(text(&level).starts_with("#PROSPICIO!"), "{level:?}");
    let words = odp(t("high"), "percentile");
    assert!(text(&words).contains("levels must be"), "{words:?}");
}

/// `PRO.RES.BAYES.ODP.COMPLETED(RAA, statistic, 200, 2, seed, 1000,
/// levels)`: short chains, enough to check the layout and the cache.
fn bayes_odp(statistic: &str, seed: f64, levels: Grid) -> Grid {
    call(
        "pro_res_bayes_odp_completed",
        vec![
            raa(),
            t(statistic),
            n(200.0),
            n(2.0),
            n(seed),
            n(1000.0),
            levels,
        ],
    )
}

fn bayes_odp_fit(seed: u64, cell_levels: Vec<f64>) -> CompletedTriangle {
    let tri = triangle(&raa()).unwrap();
    let levels = cell_levels.clone();
    BayesOdp {
        sampler: Sampler {
            chains: 2,
            tune: 200,
            draws: 200,
            ..BayesOdp::default().sampler
        },
        n_sims: 1000,
        seed,
        cell_levels,
        ..BayesOdp::default()
    }
    .fit(&tri, "values")
    .unwrap()
    .completed(&tri, "values", &levels)
    .unwrap()
}

#[test]
fn the_bayesian_odp_grids_read_the_fit_of_their_levels() {
    // A seed no other test uses, so the kept fits are this test's.
    let seed = 1251.0;
    let default = bayes_odp_fit(1251, DEFAULT_LEVELS.to_vec());
    let other = bayes_odp_fit(1251, vec![0.75, 0.995]);

    // Default levels, then others, then a default level again: each the
    // library's fit of its levels, whichever fit was kept before.
    let a = bayes_odp("percentile", seed, Grid::missing());
    for (k, corner) in ["P5", "P50", "P95"].into_iter().enumerate() {
        assert_block(&a, 12 * k, corner, &default, |i, j| {
            default.percentile(i, j, k)
        });
    }
    let b = bayes_odp("percentile", seed, row(&[0.75, 0.995]));
    assert_block(&b, 0, "P75", &other, |i, j| other.percentile(i, j, 0));
    assert_block(&b, 12, "P99.5", &other, |i, j| other.percentile(i, j, 1));
    let a95 = bayes_odp("percentile", seed, n(0.95));
    assert_eq!(a95.rows, 11);
    assert_block(&a95, 0, "P95", &default, |i, j| default.percentile(i, j, 2));

    // The levels change no draw: the means and SDs agree.
    let mean = bayes_odp("mean", seed, row(&[0.75, 0.995]));
    assert_block(&mean, 0, "Mean", &default, |i, j| default.get(i, j));
    let sd = bayes_odp("sd", seed, Grid::missing());
    assert_block(&sd, 0, "SD", &other, |i, j| other.std_dev(i, j));

    // The reserves view of the same inputs reads the same draws: each
    // origin's mean ultimate is its latest plus its mean reserve.
    let reserves = call(
        "pro_res_bayes_odp",
        vec![raa(), t("reserves"), n(200.0), n(2.0), n(seed), n(1000.0)],
    );
    for (i, latest) in common::RAA.iter().map(|r| *r.last().unwrap()).enumerate() {
        let reserve = num(reserves.get(i + 1, 2));
        let ultimate = num(mean.get(i + 1, 10));
        assert!(
            (ultimate - (latest + reserve)).abs() <= 1e-9 * ultimate.abs().max(1.0),
            "origin {i}: {ultimate} against {latest} + {reserve}"
        );
    }
}

#[test]
fn the_bayesian_bf_grids_read_the_fit_of_their_levels() {
    let (tri, premium) = genins();
    let exposure: Vec<f64> = premium.cells.iter().map(num).collect();
    let library = triangle_of(&tri, Some(&exposure), true).unwrap();
    let fit = |cell_levels: &[f64]| {
        BayesBfNormalised {
            apriori: 0.65,
            cv: 0.2,
            sampler: Sampler {
                chains: 2,
                tune: 200,
                draws: 200,
                ..BayesBfNormalised::default().sampler
            },
            n_sims: 1000,
            seed: 1251,
            cell_levels: cell_levels.to_vec(),
            ..BayesBfNormalised::default()
        }
        .fit(&library, "values", "exposure")
        .unwrap()
        .completed(&library, "values", cell_levels)
        .unwrap()
    };
    let levels = [0.25, 0.75];
    let c = fit(&levels);
    let default = fit(&DEFAULT_LEVELS);

    let bf = |statistic: &str, levels: Grid| {
        call(
            "pro_res_bayes_bf_completed",
            vec![
                tri.clone(),
                premium.clone(),
                n(0.65),
                n(0.2),
                t(statistic),
                n(200.0),
                n(2.0),
                n(1251.0),
                n(1000.0),
                levels,
            ],
        )
    };
    // Other levels, then the default ones, then other levels again: each
    // the library's fit of its levels, whichever fit was kept before.
    let p = bf("percentile", row(&levels));
    assert_block(&p, 0, "P25", &c, |i, j| c.percentile(i, j, 0));
    assert_block(&p, 12, "P75", &c, |i, j| c.percentile(i, j, 1));
    let d = bf("percentile", Grid::missing());
    for (k, corner) in ["P5", "P50", "P95"].into_iter().enumerate() {
        assert_block(&d, 12 * k, corner, &default, |i, j| {
            default.percentile(i, j, k)
        });
    }
    let p75 = bf("percentile", n(0.75));
    assert_eq!(p75.rows, 11, "{:?}", p75.as_scalar());
    assert_block(&p75, 0, "P75", &fit(&[0.75]), |i, j| {
        c.percentile(i, j, 1)
    });

    // The levels change no draw.
    let mean = bf("mean", row(&levels));
    assert_block(&mean, 0, "Mean", &default, |i, j| default.get(i, j));
    let sd = bf("sd", Grid::missing());
    assert_block(&sd, 0, "SD", &c, |i, j| c.std_dev(i, j));
    let status = bf("status", Grid::missing());
    assert_eq!(status.get(1, 1), &Value::from("observed"));
    assert_eq!(status.get(10, 10), &Value::from("projected"));
}

#[test]
fn nearby_levels_have_their_own_headings() {
    // Levels that share a heading at four decimals show every digit;
    // the others keep their familiar heading.
    let levels = [0.5, 0.5000001, 0.995];
    let c = odp_fit(levels.to_vec());
    let p = odp(row(&levels), "percentile");
    assert_block(&p, 0, "P50", &c, |i, j| c.percentile(i, j, 0));
    assert_block(&p, 12, "P50.00001", &c, |i, j| c.percentile(i, j, 1));
    assert_block(&p, 24, "P99.5", &c, |i, j| c.percentile(i, j, 2));

    // Levels a binary step apart, which multiplying by 100 would round
    // together, still differ.
    let next = f64::from_bits(0.5f64.to_bits() + 1);
    let p = odp(row(&[0.5, next]), "percentile");
    assert_eq!(p.get(0, 0), &Value::from("P50"));
    assert_eq!(p.get(12, 0), &Value::from("P50.00000000000001"));

    // The same level twice keeps one heading, and the exhibits' headings
    // follow the same rule.
    let twice = odp(row(&[0.25, 0.25]), "percentile");
    assert_eq!(twice.get(0, 0), &Value::from("P25"));
    assert_eq!(twice.get(12, 0), &Value::from("P25"));
    let exhibit = call(
        "pro_res_odp",
        vec![raa(), n(2000.0), n(3.0), row(&[0.5, 0.5000001, 0.995])],
    );
    let heads: Vec<&Value> = (5..8).map(|j| exhibit.get(0, j)).collect();
    assert_eq!(
        heads,
        [
            &Value::from("P50"),
            &Value::from("P50.00001"),
            &Value::from("P99.5")
        ]
    );
}

#[test]
fn an_origin_with_no_development_left_stays_at_its_latest_value() {
    // The link from 24 to 36 is exactly 1, so the first origin (observed
    // to 36) and the second (latest 105 at 24) have no development left
    // and stay at their latest values, while the expected loss method's
    // a priori ultimate is 1000 x 0.5 = 500 for every origin.
    let v = |x: f64| Value::Number(x);
    let tri = Grid::from_rows(vec![
        vec![v(50.0), v(75.0), v(75.0)],
        vec![v(80.0), v(105.0), Value::Empty],
        vec![v(40.0), Value::Empty, Value::Empty],
    ]);
    let exposure = Grid::column(&[1000.0, 1000.0, 1000.0]);
    let exhibit = call("pro_res_el", vec![tri.clone(), exposure.clone(), n(0.5)]);
    for r in 1..=3 {
        assert_eq!(num(exhibit.get(r, 5)), 500.0, "EL ultimate, origin {r}");
    }
    let el = |statistic: &str| {
        let mut args = vec![tri.clone(), exposure.clone(), n(0.5)];
        args.extend(missing(7));
        args.push(t(statistic));
        call("pro_res_el_completed", args)
    };
    let grid = el("value");
    assert_eq!(num(grid.get(1, 3)), 75.0);
    assert_eq!(num(grid.get(2, 3)), 105.0);
    let status = el("status");
    assert_eq!(status.get(1, 3), &Value::from("observed"));
    assert_eq!(status.get(2, 3), &Value::from("projected"));
    // The youngest origin develops toward its a priori ultimate.
    assert_eq!(num(grid.get(3, 3)), 500.0);

    // The worksheet reader keeps its rule: no observed value after a
    // blank in a row.
    let hole = Grid::from_rows(vec![
        vec![v(50.0), Value::Empty, v(75.0)],
        vec![v(80.0), v(105.0), Value::Empty],
        vec![v(40.0), Value::Empty, Value::Empty],
    ]);
    let mut args = vec![hole, exposure, n(0.5)];
    args.extend(missing(8));
    let err = call("pro_res_el_completed", args);
    assert!(text(&err).contains("has a value after a blank"), "{err:?}");
}
