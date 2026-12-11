//! Link ratios left out by name (`Development::exclude`, decision 40 of
//! `docs/design/reserving-v02.md`, issue #1387): one origin's link, a whole
//! origin or a calendar diagonal, carried into Mack's standard errors and
//! both bootstraps.
//!
//! * R ChainLadder's `MackChainLadder(weights = W)` with the 0/1 matrix of
//!   the exclusions (`reference/reserving_link_exclusions_r.csv`, from
//!   `scripts/reserving_link_exclusions_r.R`): the factors, sigmas, Mack's
//!   standard errors and the total reserve on RAA and GenIns.
//! * The issue's RAA numbers, and chainladder-python 0.10.1's
//!   `Development(drop=..., drop_valuation=...)` for which end of a link a
//!   valuation names.
//! * The bootstraps: excluding the diagonals that `n_periods` leaves out
//!   gives the same draws, bit for bit, as `n_periods` (whose bootstraps
//!   are checked against chainladder-python and Mack in
//!   `reserving_bootstrap_exclusions*.rs`); the one-year views inherit the
//!   method's list.
//! * The errors, and no change at all without an exclusion.

use prospicio_reserving::{
    ChainLadder, Development, Error, LinkExclusion, Mack, MackBootstrap, MackProcess, Month,
    OdpBootstrap, OneYearMethod, PatternKind, Period, ProcessDistribution, SelectedPattern, Triangle,
};
use prospicio_validation::{Case, check, reference, triangle, triangle_columns};

/// `Development` of a reference `method`: `link=O:A`, `origin=O` and
/// `valuation=Y` (offsets from the first origin year `first`), `n_periods`
/// and `drop_high`, joined by `;`.
fn development(method: &str, first: i32) -> Development {
    let mut dev = Development::default();
    for part in method.split(';') {
        let (key, value) = part.split_once('=').unwrap();
        let year = |v: &str| first + v.parse::<i32>().unwrap();
        match key {
            "link" => {
                let (o, a) = value.split_once(':').unwrap();
                dev.exclude.push(LinkExclusion::Link {
                    origin: Month::january(year(o)),
                    age: a.parse().unwrap(),
                });
            }
            "origin" => dev
                .exclude
                .push(LinkExclusion::Origin(Month::january(year(value)))),
            "valuation" => dev
                .exclude
                .push(LinkExclusion::Valuation(Month::new(year(value), 12).unwrap())),
            "n_periods" => dev.n_periods = Some(value.parse().unwrap()),
            "drop_high" => dev.drop_high = value.parse().unwrap(),
            other => panic!("unknown setting {other}"),
        }
    }
    dev
}

fn first_year(dataset: &str) -> i32 {
    match dataset {
        "raa" => 1981,
        "genins" => 2001,
        other => panic!("unknown dataset {other}"),
    }
}

#[test]
fn matches_r_mack_chain_ladder_with_link_exclusions() {
    let cases = reference("reserving_link_exclusions_r.csv");
    let mut fits = std::collections::HashMap::new();
    check(&cases, |case: &Case| {
        let (dataset, method) = (case.get("dataset"), case.get("method"));
        // An infinite expected value would pass any result (its relative
        // tolerance is infinite): R's standard errors are Inf when the
        // weights of the projected cells are 0, which the script avoids.
        assert!(
            case.number("expected").is_some_and(f64::is_finite),
            "{dataset} {method}: the expected value is not finite"
        );
        let fit = fits
            .entry((dataset.to_string(), method.to_string()))
            .or_insert_with(|| {
                Mack {
                    development: development(method, first_year(dataset)),
                    ..Default::default()
                }
                .fit(&triangle(dataset), "values")
                .unwrap_or_else(|e| panic!("{dataset} {method}: {e}"))
            });
        let dev = &fit.chain_ladder.development;
        assert!(dev.excluded, "{dataset} {method}");
        let k = || case.number("arg").map(|k| k as usize);
        match case.get("quantity") {
            "ldf" => dev.ldf.get(k()?).copied(),
            "sigma" => dev.sigma.get(k()?).copied(),
            "se" => {
                let year = case.number("arg")? as i32;
                let o = fit
                    .chain_ladder
                    .origins
                    .iter()
                    .position(|&p| p == Period::year(year))?;
                Some(fit.standard_error[o])
            }
            "total_standard_error" => Some(fit.total_standard_error),
            "total_reserve" => Some(fit.chain_ladder.total_reserve()),
            _ => None,
        }
    });
}

fn link_1982() -> Development {
    Development {
        exclude: vec![LinkExclusion::Link {
            origin: Month::january(1982),
            age: 12,
        }],
        ..Default::default()
    }
}

fn mack(dev: Development) -> prospicio_reserving::MackFit {
    Mack {
        development: dev,
        ..Default::default()
    }
    .fit(&triangle("raa"), "values")
    .unwrap()
}

#[test]
fn the_issue_numbers_on_raa() {
    // Excluding 1982's link from 12 to 24 months: the factor 2.8167 from
    // 2.9994 and the total reserve 51014.8 from 52135.2, the numbers the
    // issue found by dropping the cell from a copy of the triangle, and
    // chainladder-python 0.10.1's `Development(drop=('1982', 12))`
    // (2.816738, 51014.77).
    let (plain, excluded) = (mack(Development::default()), mack(link_1982()));
    let round = |x: f64, d: i32| (x * 10f64.powi(d)).round() / 10f64.powi(d);
    assert_eq!(round(plain.chain_ladder.development.ldf[0], 4), 2.9994);
    assert_eq!(round(excluded.chain_ladder.development.ldf[0], 4), 2.8167);
    assert_eq!(round(plain.chain_ladder.total_reserve(), 1), 52135.2);
    assert_eq!(round(excluded.chain_ladder.total_reserve(), 1), 51014.8);
    assert_eq!(round(excluded.chain_ladder.development.ldf[0], 6), 2.816738);
    // One link fewer at 12 to 24, and the fit says so.
    let dev = &excluded.chain_ladder.development;
    assert_eq!(dev.n_links[0], 8);
    assert_eq!(dev.n_links[1..], plain.chain_ladder.development.n_links[1..]);
    assert!(dev.excluded && !plain.chain_ladder.development.excluded);
    // The scratch-copy route gives the right point estimate but no
    // parameter error at the selected age; with the exclusion, Mack's
    // total standard error is R's under the 0/1 weights (19,304.7 from
    // 26,880.7; the reference test checks it to 1e-9).
    assert_eq!(round(plain.total_standard_error, 1), 26880.7);
    assert_eq!(round(excluded.total_standard_error, 1), 19304.7);
    // The mask an exhibit strikes out with.
    let kept = link_1982().kept_links(&triangle("raa"), "values").unwrap();
    assert_eq!(kept.len(), 10);
    assert!(!kept[1][0] && kept[0][0] && kept[2][0]);
    let all = Development::default()
        .kept_links(&triangle("raa"), "values")
        .unwrap();
    for (o, (a, b)) in kept.iter().zip(&all).enumerate() {
        for (k, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(*x, *y && (o, k) != (1, 0), "({o}, {k})");
            assert_eq!(*y, o + k < 9, "({o}, {k})");
        }
    }
}

#[test]
fn a_valuation_names_the_links_that_start_on_it() {
    // chainladder-python 0.10.1: `Development(drop_valuation='1988')` on
    // RAA leaves out the link ratios that start on the 1988 diagonal, with
    // these factors (printed to six decimals).
    let fit = ChainLadder {
        development: Development {
            exclude: vec![LinkExclusion::Valuation(Month::new(1988, 12).unwrap())],
            ..Default::default()
        },
        ..Default::default()
    }
    .fit(&triangle("raa"), "values")
    .unwrap();
    let want = [
        2.857994, 1.544686, 1.297522, 1.171947, 1.113358, 1.046817, 1.029409, 1.033088, 1.009217,
    ];
    let got: Vec<f64> = fit
        .development
        .ldf
        .iter()
        .map(|f| (f * 1e6).round() / 1e6)
        .collect();
    assert_eq!(got, want);
    assert_eq!(round_total(fit.total_reserve()), 53631.3);
}

fn round_total(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// The exclusions that leave out the diagonals before the latest `n`, as
/// `n_periods = n` does on RAA (a complete triangle whose latest valuation
/// is 1990-12).
fn older_diagonals(n: i32) -> Development {
    Development {
        exclude: (1981..1990 - n)
            .map(|y| LinkExclusion::Valuation(Month::new(y, 12).unwrap()))
            .collect(),
        ..Default::default()
    }
}

fn window(n: usize) -> Development {
    Development {
        n_periods: Some(n),
        ..Default::default()
    }
}

fn draws(s: &prospicio_prob::Sampled) -> Vec<u64> {
    bits(&s.clone().into_draws())
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn excluding_the_older_diagonals_is_n_periods_in_mack_and_both_bootstraps() {
    let tri = triangle("raa");
    for n in [3, 5] {
        let (listed, windowed) = (older_diagonals(n as i32), window(n));
        assert_eq!(
            listed.kept_links(&tri, "values").unwrap(),
            windowed.kept_links(&tri, "values").unwrap()
        );
        let (a, b) = (mack(listed.clone()), mack(windowed.clone()));
        assert_eq!(a.chain_ladder.development, b.chain_ladder.development);
        assert_eq!(bits(&a.standard_error), bits(&b.standard_error));
        assert_eq!(a.total_standard_error.to_bits(), b.total_standard_error.to_bits());

        let boot = |development| MackBootstrap {
            n_sims: 500,
            seed: 1387,
            process: MackProcess::Gamma,
            development,
            ..Default::default()
        };
        let (a, b) = (
            boot(listed.clone()).fit(&tri, "values").unwrap(),
            boot(windowed).fit(&tri, "values").unwrap(),
        );
        assert_eq!(draws(a.reserves.total()), draws(b.reserves.total()));

        let odp = |exclude, n_periods| OdpBootstrap {
            n_sims: 500,
            seed: 1387,
            process: ProcessDistribution::Gamma,
            exclude,
            n_periods,
            ..Default::default()
        };
        let (a, b) = (
            odp(listed.exclude, None).fit(&tri, "values").unwrap(),
            odp(Vec::new(), Some(n)).fit(&tri, "values").unwrap(),
        );
        assert_eq!(draws(a.reserves.total()), draws(b.reserves.total()));
        assert_eq!(bits(&a.residuals), bits(&b.residuals));
        assert_eq!(a.scale.to_bits(), b.scale.to_bits());
    }
}

#[test]
fn the_bootstraps_follow_the_exclusion() {
    // What the issue asks to see: the bootstraps with the exclusion
    // against without, on RAA. Without process error the Mack bootstrap's
    // mean is the chain ladder's under the same exclusion.
    let tri = triangle("raa");
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let sd = |x: &[f64]| {
        let m = mean(x);
        (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
    };
    let boot = |development| {
        MackBootstrap {
            n_sims: 4000,
            seed: 1387,
            process: MackProcess::Gamma,
            development,
            ..Default::default()
        }
        .fit(&tri, "values")
        .unwrap()
        .reserves
        .total()
        .clone()
        .into_draws()
    };
    let (plain, excluded) = (boot(Development::default()), boot(link_1982()));
    println!(
        "Mack bootstrap total reserve: mean {:.1} sd {:.1} without, mean {:.1} sd {:.1} with",
        mean(&plain),
        sd(&plain),
        mean(&excluded),
        sd(&excluded)
    );
    // Mack's total standard error falls by 28% with the exclusion; the
    // bootstrap's spread falls with it.
    assert!(sd(&excluded) < 0.85 * sd(&plain));
    let odp = |exclude| {
        OdpBootstrap {
            n_sims: 4000,
            seed: 1387,
            exclude,
            ..Default::default()
        }
        .fit(&tri, "values")
        .unwrap()
    };
    let (plain, excluded) = (odp(Vec::new()), odp(link_1982().exclude));
    let (p, e) = (
        plain.reserves.total().clone().into_draws(),
        excluded.reserves.total().clone().into_draws(),
    );
    println!(
        "ODP bootstrap total reserve: mean {:.1} sd {:.1} scale {:.1} without, mean {:.1} sd {:.1} scale {:.1} with",
        mean(&p),
        sd(&p),
        plain.scale,
        mean(&e),
        sd(&e),
        excluded.scale
    );
    // The excluded link's cell has no residual (it ends at 1982's 24
    // months, the cell after the link).
    let nd = excluded.chain_ladder.development.development.len();
    assert!(excluded.residuals[nd + 1].is_nan());
    assert!(!plain.residuals[nd + 1].is_nan());
    assert!(excluded.scale < plain.scale);
}

fn method(dev: Development) -> OneYearMethod {
    OneYearMethod::ChainLadder(ChainLadder {
        development: dev,
        ..Default::default()
    })
}

#[test]
fn the_one_year_views_inherit_the_methods_list() {
    let tri = triangle("raa");
    let two = vec![
        LinkExclusion::Origin(Month::january(1984)),
        LinkExclusion::Link {
            origin: Month::january(1982),
            age: 12,
        },
    ];
    let dev = |exclude| Development {
        exclude,
        ..Default::default()
    };
    let m = method(dev(two.clone()));
    let boot = |exclude| MackBootstrap {
        n_sims: 300,
        seed: 41,
        process: MackProcess::Gamma,
        development: dev(exclude),
        ..Default::default()
    };
    let inherited = boot(Vec::new()).one_year(&tri, "values", &m).unwrap();
    // The same list in another order is the method's.
    let reversed: Vec<LinkExclusion> = two.iter().rev().copied().collect();
    let own = boot(reversed).one_year(&tri, "values", &m).unwrap();
    assert_eq!(
        bits(inherited.cdr.draw_matrix()),
        bits(own.cdr.draw_matrix())
    );
    let plain = boot(Vec::new())
        .one_year(&tri, "values", &method(Development::default()))
        .unwrap();
    assert_ne!(
        bits(inherited.cdr.draw_matrix()),
        bits(plain.cdr.draw_matrix())
    );
    // A list of its own that is not the method's is an error naming both.
    let other = boot(two[..1].to_vec()).one_year(&tri, "values", &m);
    assert!(
        matches!(&other, Err(Error::ExclusionsMismatch { bootstrap, method })
            if bootstrap.contains("exclude") && method.contains("Link")),
        "{other:?}"
    );
    // The ODP bootstrap's one-year view takes the method's list too.
    let odp = |exclude| OdpBootstrap {
        n_sims: 300,
        seed: 41,
        exclude,
        ..Default::default()
    };
    let inherited = odp(Vec::new()).one_year(&tri, "values", &m).unwrap();
    let own = odp(two.clone()).one_year(&tri, "values", &m).unwrap();
    assert_eq!(
        bits(inherited.cdr.draw_matrix()),
        bits(own.cdr.draw_matrix())
    );
}

fn raa_with(exclude: Vec<LinkExclusion>) -> Result<prospicio_reserving::ChainLadderFit, Error> {
    ChainLadder {
        development: Development {
            exclude,
            ..Default::default()
        },
        ..Default::default()
    }
    .fit(&triangle("raa"), "values")
}

#[test]
fn errors() {
    // A name that matches no observed link ratio: an origin outside the
    // triangle, an age that starts no link (120 is the oldest), a link
    // not yet observed, a valuation that is not month-end of a diagonal.
    for bad in [
        LinkExclusion::Origin(Month::january(1975)),
        LinkExclusion::Link {
            origin: Month::january(1982),
            age: 120,
        },
        LinkExclusion::Link {
            origin: Month::january(1990),
            age: 12,
        },
        LinkExclusion::Valuation(Month::january(1988)),
        LinkExclusion::Valuation(Month::new(1990, 12).unwrap()),
    ] {
        let fit = raa_with(vec![bad]);
        assert!(
            matches!(&fit, Err(Error::LinkExclusion(why)) if why.contains("names no observed")),
            "{bad}: {fit:?}"
        );
    }
    // Any month of the origin's period names it.
    assert!(raa_with(vec![LinkExclusion::Origin(Month::new(1984, 7).unwrap())]).is_ok());
    // Every link ratio of an age excluded: the oldest age has 1981's only.
    let all = raa_with(vec![LinkExclusion::Origin(Month::january(1981))]);
    assert!(
        matches!(all, Err(Error::Factor { age: 8, .. })),
        "{all:?}"
    );
    // ... unless a pattern fully selects that age: its own factor is then
    // missing, as on a latest diagonal, and the projection uses the
    // selection.
    let selected = ChainLadder {
        development: Development {
            exclude: vec![LinkExclusion::Origin(Month::january(1981))],
            pattern: Some(SelectedPattern::new(PatternKind::AgeToAge, vec![(108, 1.01)])),
            ..Default::default()
        },
        ..Default::default()
    }
    .fit(&triangle("raa"), "values")
    .unwrap();
    assert!(selected.development.ldf[8].is_nan());
    assert_eq!(selected.development.n_links[8], 0);
    assert_eq!(selected.ldf()[8], 1.01);
    // The exhibit's mask refuses what the fit refuses, and with the
    // selection keeps no link at that age.
    let only_1981 = |pattern| Development {
        exclude: vec![LinkExclusion::Origin(Month::january(1981))],
        pattern,
        ..Default::default()
    };
    let refused = only_1981(None).kept_links(&triangle("raa"), "values");
    assert!(
        matches!(refused, Err(Error::Factor { age: 8, .. })),
        "{refused:?}"
    );
    let kept = only_1981(Some(SelectedPattern::new(
        PatternKind::AgeToAge,
        vec![(108, 1.01)],
    )))
    .kept_links(&triangle("raa"), "values")
    .unwrap();
    assert!(kept.iter().all(|row| !row[8]));
    // Mack's closed-form one-year view, the Munich chain ladder and a
    // latest diagonal refuse any exclusion, as they refuse n_periods.
    let excluded = mack(link_1982());
    assert!(matches!(
        excluded.claims_development_result(),
        Err(Error::NotSupported { .. })
    ));
    // The saved fit keeps the refusal: no document changes, and
    // `exclusions_set` is written with the fit.
    let reloaded = prospicio_reserving::MackFit::from_json(&excluded.to_json()).unwrap();
    assert_eq!(reloaded.to_json(), excluded.to_json());
    assert!(matches!(
        reloaded.claims_development_result(),
        Err(Error::NotSupported { .. })
    ));
    let munich = prospicio_reserving::MunichChainLadder {
        paid: link_1982(),
        ..Default::default()
    }
    .fit(&triangle_columns("mcl", &["paid", "incurred"]), "paid", "incurred");
    assert!(
        matches!(&munich, Err(Error::NotSupported { setting, .. }) if setting.contains("exclude")),
        "{munich:?}"
    );
    let diagonal = prospicio_reserving::LatestDiagonal::new(
        prospicio_reserving::Grain::Year,
        &[Month::january(2020), Month::january(2021)],
        &[24, 12],
        &[150.0, 100.0],
    )
    .unwrap();
    let on_diagonal = ChainLadder {
        development: Development {
            pattern: Some(SelectedPattern::new(
                PatternKind::AgeToAge,
                vec![(12, 1.5), (24, 1.1)],
            )),
            exclude: vec![LinkExclusion::Origin(Month::january(2020))],
            ..Default::default()
        },
        ..Default::default()
    }
    .fit_diagonal(&diagonal);
    assert!(
        matches!(&on_diagonal, Err(e) if e.to_string().contains("exclude")),
        "{on_diagonal:?}"
    );
}

#[test]
fn no_exclusion_changes_nothing() {
    // An empty list is the default: the same fit, and the same `Debug`
    // text a bootstrap's provenance records.
    let empty = Development {
        exclude: Vec::new(),
        ..Default::default()
    };
    assert_eq!(format!("{empty:?}"), format!("{:?}", Development::default()));
    assert_eq!(
        format!("{empty:?}"),
        "Development { average: Volume, sigma_interpolation: LogLinear }"
    );
    assert!(format!("{:?}", link_1982()).contains("exclude: [Link { origin: 1982-01, age: 12 }]"));
    let tri: Triangle = triangle("raa");
    let odp = |exclude| {
        OdpBootstrap {
            n_sims: 200,
            seed: 7,
            exclude,
            ..Default::default()
        }
        .fit(&tri, "values")
        .unwrap()
    };
    let (a, b) = (odp(Vec::new()), odp(link_1982().exclude));
    let text = |f: &prospicio_reserving::OdpBootstrapFit| format!("{:?}", f.reserves.provenance());
    assert!(!text(&a).contains("exclude"));
    assert!(text(&b).contains("exclude"));
}
