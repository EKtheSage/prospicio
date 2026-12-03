//! Equal ratios whose deviation formula leaves round-off (#1283): link
//! ratios all equal at an age, so Mack's sigma is 0, though `y - f x`
//! leaves the round-off of `f x`; and paid-to-incurred ratios all equal at
//! an age, so the Munich `rho` is 0, though the ratio of the sums can lie a
//! unit in the last place away from them. Each is tested with a control
//! whose ratios differ by a unit in the last place, which keeps a positive
//! deviation, and through the Munich chain ladder bootstrap, whose fitted
//! sigma, donors, resampled sigma and projection must agree that such a
//! link is flat (`reserving-v02.md` decision 39 item 5).

use prospicio_prob::Distribution;
use prospicio_reserving::{
    Average, Development, DevelopmentColumn, Grain, Long, Mack, MackProcess, Month, MunichBootstrap,
    MunichBootstrapFit, MunichChainLadder, SigmaInterpolation, Triangle,
};

/// A yearly cumulative triangle from rows of paid and incurred, origins
/// from 2001; a NaN paid value is a missing cell.
fn rows(paid: &[&[f64]], incurred: &[&[f64]]) -> Triangle {
    let (mut origin, mut age, mut p, mut i) = (vec![], vec![], vec![], vec![]);
    for (o, (pr, ir)) in paid.iter().zip(incurred).enumerate() {
        for (k, (&a, &b)) in pr.iter().zip(ir.iter()).enumerate() {
            if a.is_nan() {
                continue;
            }
            origin.push(Month::january(2001 + o as i32));
            age.push(12 * (k as u32 + 1));
            p.push(a);
            i.push(b);
        }
    }
    Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&age),
        values: &[("paid", &p), ("incurred", &i)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

/// The incurred rows of the earlier flat-paid fixture: they vary.
const INCURRED: [&[f64]; 4] = [
    &[200.0, 230.0, 240.0, 236.0],
    &[170.0, 210.0, 205.0],
    &[160.0, 190.0],
    &[150.0],
];

/// Paid link ratios 15/11 at the first link and 2 at the second: equal, but
/// the volume-weighted factor, the rounded 45/33, times 11 is
/// 14.999999999999998.
const ELEVENS: [&[f64]; 4] = [
    &[11.0, 15.0, 30.0, 33.0],
    &[11.0, 15.0, 30.0],
    &[11.0, 15.0],
    &[11.0],
];

/// As [`ELEVENS`] with the youngest link ending a unit in the last place
/// above 15: the first link's ratios really differ.
const NEAR_ELEVENS: [&[f64]; 4] = [
    &[11.0, 15.0, 30.0, 33.0],
    &[11.0, 15.0, 30.0],
    &[11.0, 15.000_000_000_000_002],
    &[11.0],
];

/// Proportional first links on different exposures: each second value is
/// 1.88 times the first in `f64`, so every link ratio is 1.88, while
/// `y - f x` is not 0 for each.
const PROPORTIONAL: [&[f64]; 4] = [
    &[969.07, 1821.8516, 2000.0],
    &[30.0, 56.4, 70.0],
    &[763.9, 1_436.131_999_999_999_8],
    &[400.7],
];

fn development(average: Average) -> Development {
    Development {
        average,
        sigma_interpolation: SigmaInterpolation::Mack,
        ..Default::default()
    }
}

fn munich() -> MunichChainLadder {
    MunichChainLadder {
        paid: development(Average::Volume),
        incurred: development(Average::Volume),
        ..Default::default()
    }
}

fn boot(n_sims: usize, process: MackProcess) -> MunichBootstrap {
    MunichBootstrap {
        munich: munich(),
        n_sims,
        seed: 81,
        process,
        cell_levels: vec![],
    }
}

/// The volume-weighted `sum (y - f x)^2 / x` of the first link, as the
/// formula alone would give it.
fn formula_deviation(rows: &[&[f64]]) -> f64 {
    let pairs: Vec<(f64, f64)> = rows
        .iter()
        .filter(|r| r.len() > 1)
        .map(|r| (r[0], r[1]))
        .collect();
    let f = pairs.iter().map(|p| p.1).sum::<f64>() / pairs.iter().map(|p| p.0).sum::<f64>();
    pairs.iter().map(|&(x, y)| (y - f * x).powi(2) / x).sum()
}

#[test]
fn equal_link_ratios_have_a_sigma_of_zero() {
    assert_eq!(45.0 / 33.0 * 11.0, 14.999_999_999_999_998);
    for rows_ in [ELEVENS, PROPORTIONAL] {
        let ratios: Vec<f64> = rows_.iter().filter(|r| r.len() > 1).map(|r| r[1] / r[0]).collect();
        assert!(ratios.iter().all(|&r| r == ratios[0]), "{ratios:?}");
        assert!(formula_deviation(&rows_) > 0.0);
        let tri = rows(&rows_, &rows_);
        for average in [Average::Volume, Average::Simple, Average::Regression] {
            let fit = development(average).fit(&tri, "paid").unwrap();
            assert_eq!(fit.sigma[0], 0.0, "{average:?} {rows_:?}");
        }
    }
    // Both links of the elevens are flat; the proportional rows' second
    // link varies.
    let fit = development(Average::Volume)
        .fit(&rows(&ELEVENS, &ELEVENS), "paid")
        .unwrap();
    assert_eq!(fit.sigma[1], 0.0);
    let fit = development(Average::Volume)
        .fit(&rows(&PROPORTIONAL, &PROPORTIONAL), "paid")
        .unwrap();
    assert!(fit.sigma[1] > 0.0);
}

/// Ratios a unit in the last place apart are not equal: their sigma is the
/// formula's, small and positive.
#[test]
fn nearly_equal_link_ratios_keep_their_sigma() {
    let ratios: Vec<f64> = NEAR_ELEVENS
        .iter()
        .filter(|r| r.len() > 1)
        .map(|r| r[1] / r[0])
        .collect();
    assert_ne!(ratios[0], ratios[2]);
    let tri = rows(&NEAR_ELEVENS, &NEAR_ELEVENS);
    for average in [Average::Volume, Average::Simple, Average::Regression] {
        let s = development(average).fit(&tri, "paid").unwrap().sigma[0];
        assert!(s > 0.0 && s < 1e-14, "{average:?}: {s}");
    }
}

/// An origin starting at 0 and moving to 4 adds its 4 to the volume
/// factor, 34/22, without a ratio: the other origins' ratios, both 15/11,
/// are off it (residuals of -2), so their sigma is the formula's,
/// `sqrt(8/11)`, not 0. Its second link, 2 from every origin, is flat.
#[test]
fn a_zero_start_in_the_volume_factor_keeps_the_formula() {
    let paid: [&[f64]; 4] = [
        &[11.0, 15.0, 30.0, 33.0],
        &[0.0, 4.0, 8.0],
        &[11.0, 15.0],
        &[11.0],
    ];
    let fit = development(Average::Volume)
        .fit(&rows(&paid, &paid), "paid")
        .unwrap();
    assert_eq!(fit.ldf[0], 34.0 / 22.0);
    assert!((fit.sigma[0] - (8.0_f64 / 11.0).sqrt()).abs() < 1e-15, "{}", fit.sigma[0]);
    assert_eq!(fit.sigma[1], 0.0);
}

/// The volume-weighted Mack through its public standard errors: 0 to 30,
/// 10 to 20 and 20 to 40 give the factor 3 from ratios of 2, the
/// residuals -10 and -20, the sigma `sqrt(30)` and the youngest origin's
/// standard error 59.142952994324595, as before the equal-ratio rule.
/// From 0 to 0 the origin adds nothing: the factor is 2, the ratios are on
/// it, and the sigma is 0 with the standard error 8. Under the regression
/// weights the zero start adds nothing either, and the sigma is 0.
#[test]
fn a_zero_start_counts_in_the_factor_and_the_standard_error() {
    let rows_of = |first: &'static [f64]| -> [&'static [f64]; 4] {
        [first, &[10.0, 20.0, 26.0], &[20.0, 40.0, 60.0], &[30.0]]
    };
    let mack = |average| Mack {
        development: Development {
            average,
            ..Default::default()
        },
        ..Default::default()
    };
    let moved = rows_of(&[0.0, 30.0, 37.5]);
    let fit = mack(Average::Volume)
        .fit(&rows(&moved, &moved), "paid")
        .unwrap();
    let d = &fit.chain_ladder.development;
    assert_eq!(d.ldf[0], 3.0);
    assert!((d.sigma[0] - 30.0_f64.sqrt()).abs() < 1e-14, "{}", d.sigma[0]);
    let se = fit.standard_error[3];
    assert!((se - 59.142_952_994_324_595).abs() < 1e-11, "{se}");

    let stayed = rows_of(&[0.0, 0.0, 0.0]);
    let fit = mack(Average::Volume)
        .fit(&rows(&stayed, &stayed), "paid")
        .unwrap();
    let d = &fit.chain_ladder.development;
    assert_eq!((d.ldf[0], d.sigma[0]), (2.0, 0.0));
    assert!((fit.standard_error[3] - 8.0).abs() < 1e-12, "{}", fit.standard_error[3]);

    let fit = mack(Average::Regression)
        .fit(&rows(&moved, &moved), "paid")
        .unwrap();
    let d = &fit.chain_ladder.development;
    assert_eq!((d.ldf[0], d.sigma[0]), (2.0, 0.0));
}

/// Incurred 1.88 times paid in `f64` on different exposures: every `I/P` is
/// 1.88, but at the second age the sums' ratio is 1.8800000000000001. The
/// ratios carry no information, as with incurred exactly twice paid: every
/// `rho_P` is 0, both slopes are 0, and the paid projection is the chain
/// ladder's. At that age the `P/I` really differ by a unit in the last
/// place, so `rho_I` there stays positive. Before #1283's third review the
/// round-off `rho_P` gave nonzero slopes and the fit failed with a
/// non-finite projection.
#[test]
fn proportional_paid_and_incurred_carry_no_ratio_information() {
    let paid: [&[f64]; 4] = [
        &[969.07, 1500.3, 1800.9, 1850.1],
        &[30.0, 47.7, 60.3],
        &[763.9, 1100.1],
        &[400.7],
    ];
    let incurred: [&[f64]; 4] = [
        &[1821.8516, 2820.564, 3385.692, 3_478.187_999_999_999_6],
        &[56.4, 89.676, 113.363_999_999_999_99],
        &[1_436.131_999_999_999_8, 2_068.187_999_999_999_6],
        &[753.315_999_999_999_9],
    ];
    for (p, i) in paid.iter().zip(&incurred) {
        assert!(p.iter().zip(*i).all(|(x, y)| y / x == 1.88));
    }
    let (p1, i1) = (
        [1500.3, 47.7, 1100.1],
        [2820.564, 89.676, 2_068.187_999_999_999_6],
    );
    assert_ne!(i1.iter().sum::<f64>() / p1.iter().sum::<f64>(), 1.88);
    let tri = rows(&paid, &incurred);
    let fit = munich().fit(&tri, "paid", "incurred").unwrap();
    assert!(fit.rho_paid[..3].iter().all(|&r| r == 0.0), "{:?}", fit.rho_paid);
    assert!(fit.rho_incurred[1] > 0.0);
    assert_eq!((fit.lambda_paid, fit.lambda_incurred), (0.0, 0.0));
    let chain = development(Average::Volume).fit(&tri, "paid").unwrap();
    for (o, row) in paid.iter().enumerate() {
        let projected: f64 = chain.ldf[row.len() - 1..].iter().product::<f64>() * row[row.len() - 1];
        assert!((fit.ultimate_paid[o] - projected).abs() < 1e-9 * projected);
    }
    let boot = boot(500, MackProcess::Normal).fit(&tri, "paid", "incurred").unwrap();
    assert!(boot.reserves_paid.std_dev() > 0.0 && boot.reserves_paid.mean().is_finite());
    assert!(boot.reserves_incurred.std_dev() > 0.0 && boot.reserves_incurred.mean().is_finite());
}

/// Simulation `s`'s total paid and incurred reserves.
fn totals(fit: &MunichBootstrapFit) -> (Vec<f64>, Vec<f64>) {
    let n = fit.reserves_paid.n_components();
    let sum = |m: &[f64]| -> Vec<f64> { m.chunks(n).map(|r| r.iter().sum()).collect() };
    (
        sum(fit.reserves_paid.draw_matrix()),
        sum(fit.reserves_incurred.draw_matrix()),
    )
}

fn sd(x: &[f64]) -> f64 {
    let m = x.iter().sum::<f64>() / x.len() as f64;
    (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt()
}

/// The reported triangle, through the public bootstrap in both column
/// orders: the flat column's fitted sigma, every resample's sigma and its
/// forecast are exact under the normal and residual processes, while the
/// other column varies. Before the fix the fitted sigma was 6.6e-16, the
/// residual process failed every simulation and the swapped normal run's
/// standard deviation was 5e40.
#[test]
fn the_bootstrap_keeps_a_flat_column_with_round_off_flat() {
    let tri = rows(&ELEVENS, &INCURRED);
    for (paid, incurred, paid_flat) in [("paid", "incurred", true), ("incurred", "paid", false)] {
        for process in [MackProcess::Normal, MackProcess::Residuals] {
            let fit = boot(1_000, process).fit(&tri, paid, incurred).unwrap();
            let m = &fit.munich;
            let flat = if paid_flat { &m.paid } else { &m.incurred };
            assert_eq!(flat.chain_ladder.development.sigma, [0.0, 0.0, 0.0]);
            let n = fit.residuals_q.iter().filter(|r| r.is_finite()).count();
            for picks in [(0..n).collect::<Vec<_>>(), (0..n).rev().collect()] {
                let r = fit.resampled(&picks).unwrap();
                let sigma = if paid_flat { &r.sigma_paid } else { &r.sigma_incurred };
                assert_eq!(sigma, &[0.0, 0.0, 0.0], "{paid} {process:?}");
            }
            let point = |u: &[f64]| -> f64 { u.iter().zip(&m.latest_paid).map(|(u, l)| u - l).sum() };
            let (dp, di) = totals(&fit);
            let (f, v, at) = if paid_flat {
                (dp, di, point(&m.ultimate_paid))
            } else {
                (di, dp, point(&m.ultimate_incurred))
            };
            assert!(f.iter().all(|x| (x - at).abs() <= 1e-9 * at.abs()), "{paid} {process:?}");
            assert!(sd(&v) > 1.0, "{paid} {process:?}: {}", sd(&v));
        }
    }
}

/// The control: the youngest first link a unit in the last place away. The
/// first link really varies, so its sigma, its resampled sigma and the
/// residual process's pool stay, and the paid reserves vary, if by little.
#[test]
fn the_bootstrap_keeps_a_nearly_flat_link_varying() {
    let tri = rows(&NEAR_ELEVENS, &INCURRED);
    for process in [MackProcess::Normal, MackProcess::Residuals] {
        let fit = boot(1_000, process).fit(&tri, "paid", "incurred").unwrap();
        let s = fit.munich.paid.chain_ladder.development.sigma[0];
        assert!(s > 0.0 && s < 1e-14, "{s}");
        let n = fit.residuals_q.iter().filter(|r| r.is_finite()).count();
        // The first link's three quadruples (slots 0 to 2) are the donors:
        // the second link's are NaN in the paid residual it needs. Each
        // first-link slot draws its own, the others the first three.
        let picks: Vec<usize> = (0..n).map(|s| s % 3).collect();
        let r = fit.resampled(&picks).unwrap();
        assert!(r.sigma_paid[0] > 0.0);
        assert_eq!(r.sigma_paid[1], 0.0);
        let (dp, di) = totals(&fit);
        assert!(sd(&dp) > 0.0, "{process:?}");
        assert!(sd(&di) > 1.0);
    }
}

/// Paid rows with a first link at 15/11 from four origins and varying links
/// after it, the last link a single ratio.
const ELEVENS_THEN_VARYING: [&[f64]; 5] = [
    &[11.0, 15.0, 20.0, 24.0, 25.0],
    &[11.0, 15.0, 21.0, 23.0],
    &[11.0, 15.0, 19.0],
    &[11.0, 15.0],
    &[11.0],
];

/// The default log-linear fill of the last sigma leaves out an equal-ratio
/// link's 0, where it used to take the round-off sigma's logarithm, near
/// -35, as a point of its line: the fill is now the line through the two
/// varying links' sigmas.
#[test]
fn the_log_linear_fill_leaves_out_an_equal_ratio_link() {
    assert!(formula_deviation(&ELEVENS_THEN_VARYING) > 0.0);
    let tri = rows(&ELEVENS_THEN_VARYING, &ELEVENS_THEN_VARYING);
    let fit = Development::default().fit(&tri, "paid").unwrap();
    let s = &fit.sigma;
    assert_eq!(s[0], 0.0);
    assert!(s[1] > 0.0 && s[2] > 0.0);
    let line = s[2] * s[2] / s[1];
    assert!((s[3] - line).abs() < 1e-12 * line, "{} against {line}", s[3]);
}

/// A missing cell leaves its links out; the others' equal ratios give 0.
#[test]
fn a_hole_stays_out_of_the_equal_ratios() {
    let paid: [&[f64]; 4] = [
        &[11.0, 15.0, 30.0, 33.0],
        &[11.0, f64::NAN, 30.0],
        &[11.0, 15.0],
        &[11.0],
    ];
    let fit = development(Average::Volume)
        .fit(&rows(&paid, &paid), "paid")
        .unwrap();
    assert_eq!(fit.n_links[0], 2);
    assert_eq!(fit.sigma[0], 0.0);
}

/// Only the link ratios kept by `drop_high` or `n_periods` are compared:
/// with the odd ratio left out the rest are equal and the sigma is 0; with
/// it kept the sigma is the formula's.
#[test]
fn only_the_kept_link_ratios_are_compared() {
    // The highest first-link ratio, 2, is the oldest origin's.
    let paid: [&[f64]; 5] = [
        &[11.0, 22.0, 30.0, 33.0, 34.0],
        &[11.0, 15.0, 30.0, 33.0],
        &[11.0, 15.0, 30.0],
        &[11.0, 15.0],
        &[11.0],
    ];
    let tri = rows(&paid, &paid);
    let all = development(Average::Volume).fit(&tri, "paid").unwrap();
    assert!(all.sigma[0] > 0.1);
    let dropped = Development {
        drop_high: 1,
        ..development(Average::Volume)
    };
    let recent = Development {
        n_periods: Some(3),
        ..development(Average::Volume)
    };
    for dev in [dropped, recent] {
        let fit = dev.fit(&tri, "paid").unwrap();
        assert_eq!(fit.n_links[0], 3, "{dev:?}");
        assert_eq!(fit.sigma[0], 0.0, "{dev:?}");
    }
}

/// Proportional first links on different exposures through the bootstrap:
/// the factor is 1.8799999999999997 against ratios of 1.88, so the flat
/// link's residual is a ratio over a sigma of 0. It is NaN, no donor and no
/// variation, in both column orders and under both processes, while the
/// column's second link and the other column vary.
#[test]
fn the_bootstrap_keeps_proportional_links_flat() {
    let incurred: [&[f64]; 4] = [
        &[2000.0, 2300.0, 2400.0],
        &[60.0, 75.0, 80.0],
        &[1500.0, 1700.0],
        &[800.0],
    ];
    let tri = rows(&PROPORTIONAL, &incurred);
    for (paid, inc, paid_flat) in [("paid", "incurred", true), ("incurred", "paid", false)] {
        for process in [MackProcess::Normal, MackProcess::Residuals] {
            let fit = boot(1_000, process).fit(&tri, paid, inc).unwrap();
            let m = &fit.munich;
            let flat = if paid_flat { &m.paid } else { &m.incurred };
            let sigma = &flat.chain_ladder.development.sigma;
            assert_eq!(sigma[0], 0.0);
            assert!(sigma[1] > 0.0);
            let residuals = if paid_flat { &fit.residuals_paid } else { &fit.residuals_incurred };
            // Link 0 of origins 2001 to 2003 (rows of three ages).
            for o in 0..3 {
                assert!(residuals[o * 3].is_nan(), "{paid} {o}: {}", residuals[o * 3]);
            }
            // The first link's three quadruples miss the residual the second
            // link needs, so the second link's two are the donors.
            let picks: Vec<usize> = (0..5).map(|s| 3 + s % 2).collect();
            let r = fit.resampled(&picks).unwrap();
            let rs = if paid_flat { &r.sigma_paid } else { &r.sigma_incurred };
            assert_eq!(rs[0], 0.0, "{paid} {process:?}");
            assert!(rs[1] > 0.0);
            let (dp, di) = totals(&fit);
            assert!(dp.iter().chain(&di).all(|x| x.is_finite()));
            assert!(sd(&dp) > 0.0 && sd(&di) > 0.0, "{paid} {process:?}");
        }
    }
}

/// The bootstrap's sigma* fill (log-linear, #1283 third review): the paid
/// first link is flat (every ratio 1.2), so its sigma* is a measured 0 and
/// no point of the line that fills the last link; that fill is the line
/// through the second and third links, `s2^2 / s1`. It used to take the
/// re-averaged link's round-off as a point and fill 12788938.75. Either
/// column order. A single donor drawn into the second link's equal weights
/// (1.2 from three origins) makes those pseudo ratios equal too: a measured
/// 0, while the third link's, on weights 1.8 and 1.5, varies.
#[test]
fn the_bootstrap_fill_leaves_out_a_measured_zero() {
    let paid: [&[f64]; 5] = [
        &[1.0, 1.2, 1.8, 2.0, 2.2],
        &[1.0, 1.2, 1.5, 1.9],
        &[1.0, 1.2, 1.4],
        &[4.0, 4.8],
        &[2.0],
    ];
    let incurred: [&[f64]; 5] = [
        &[3.0, 3.4, 3.6, 3.8, 4.2],
        &[2.6, 3.1, 3.3, 3.9],
        &[2.8, 2.9, 3.4],
        &[10.0, 11.0],
        &[5.0],
    ];
    let tri = rows(&paid, &incurred);
    for (p, i, paid_flat) in [("paid", "incurred", true), ("incurred", "paid", false)] {
        let fit = MunichBootstrap {
            munich: MunichChainLadder::default(),
            n_sims: 30,
            seed: 0,
            process: MackProcess::None,
            cell_levels: vec![],
        }
        .fit(&tri, p, i)
        .unwrap();
        let flat = if paid_flat { &fit.munich.paid } else { &fit.munich.incurred };
        assert_eq!(flat.chain_ladder.development.sigma[0], 0.0);
        let picks: Vec<usize> = (0..9).map(|s| 4 + s % 5).collect();
        let r = fit.resampled(&picks).unwrap();
        let s = if paid_flat { &r.sigma_paid } else { &r.sigma_incurred };
        assert_eq!(s[0], 0.0);
        assert!(s[1] > 0.0 && s[2] > 0.0);
        let line = s[2] * s[2] / s[1];
        assert!((s[3] - line).abs() < 1e-12 * line, "{p}: {} against {line}", s[3]);
        assert!((s[3] - 0.000_205_891_221_605_908_7).abs() < 1e-12, "{}", s[3]);
        let r = fit.resampled(&[4; 9]).unwrap();
        let s = if paid_flat { &r.sigma_paid } else { &r.sigma_incurred };
        assert_eq!((s[0], s[1]), (0.0, 0.0), "{p}");
        assert!(s[2] > 0.0);
        // One positive point cannot fit a line: the last is the fit's.
        assert_eq!(s[3], flat.chain_ladder.development.sigma[3]);
    }
}

/// Ratios a few units in the last place apart whose residuals `y - f x`
/// cancel to 0 in `f64`: 1.3 and 1.3000000000000003 over 1 and 26, the
/// factor 1.3 times each start rounding to its end. The residual is taken
/// fused there, so the sigma is the exact 6.096514164465497e-16, not 0,
/// and the factor is unchanged.
#[test]
fn a_cancelling_residual_keeps_its_difference() {
    let rows_: [&[f64]; 3] = [&[1.0, 1.3, 1.6], &[26.0, 33.800_000_000_000_004], &[13.0]];
    assert_ne!(1.3 / 1.0, 33.800_000_000_000_004 / 26.0);
    assert_eq!(1.3 * 1.0, 1.3);
    assert_eq!(1.3 * 26.0, 33.800_000_000_000_004);
    let fit = development(Average::Volume)
        .fit(&rows(&rows_, &rows_), "paid")
        .unwrap();
    assert_eq!(fit.ldf[0], 1.3);
    assert!(
        (fit.sigma[0] - 6.096_514_164_465_497e-16).abs() < 1e-28,
        "{}",
        fit.sigma[0]
    );
}

/// The bootstrap's rho* where the fit's is 0: incurred 1.88 times paid, a
/// single donor redrawn into every slot leaves every `I/P` at its observed
/// 1.88, so rho* is a measured 0 at every age (it was 8.7e-15 at the second
/// age, from re-averaging them). In the control the two cells of that age
/// that draw are still equal, but its latest-diagonal cell is not, so the
/// centre over every cell is off them and the fit's rho and rho* there stay
/// positive.
#[test]
fn the_bootstrap_rho_of_equal_ratios_is_zero() {
    let paid: [&[f64]; 4] = [
        &[969.07, 1500.3, 1800.9, 1850.1],
        &[30.0, 47.7, 60.3],
        &[763.9, 1100.1],
        &[400.7],
    ];
    let incurred: Vec<Vec<f64>> = paid.iter().map(|r| r.iter().map(|x| x * 1.88).collect()).collect();
    let refs: Vec<&[f64]> = incurred.iter().map(|r| r.as_slice()).collect();
    let fit = boot(50, MackProcess::Normal)
        .fit(&rows(&paid, &refs), "paid", "incurred")
        .unwrap();
    assert!(fit.munich.rho_paid[..3].iter().all(|&r| r == 0.0));
    let r = fit.resampled(&[3; 5]).unwrap();
    assert_eq!(&r.rho_paid[..3], &[0.0, 0.0, 0.0]);

    // The control: `I/P` 1.88 for the two cells of the second age that
    // draw, 2 for its latest-diagonal cell, and varying at the other ages.
    let factor: [&[f64]; 4] = [
        &[1.7, 1.88, 1.85, 1.9],
        &[1.9, 1.88, 1.95],
        &[2.0, 2.0],
        &[1.8],
    ];
    let moved: Vec<Vec<f64>> = paid
        .iter()
        .zip(factor)
        .map(|(r, f)| r.iter().zip(f).map(|(x, m)| x * m).collect())
        .collect();
    let refs: Vec<&[f64]> = moved.iter().map(|r| r.as_slice()).collect();
    let fit = boot(50, MackProcess::Normal)
        .fit(&rows(&paid, &refs), "paid", "incurred")
        .unwrap();
    assert!(fit.munich.rho_paid[1] > 0.0);
    let r = (0..5)
        .find_map(|d| fit.resampled(&[d; 5]).ok())
        .expect("a donor");
    assert!(r.rho_paid[1] > 0.0, "{:?}", r.rho_paid);
}
