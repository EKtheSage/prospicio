//! Completed triangles over segments and of latest diagonals
//! (`docs/design/reserving-v02.md`, decision 38 item 20, issue #1250).
//!
//! * Over segments: each segment's completed triangle from
//!   `completed_segments` is, to the bit, the one its segment's own fit
//!   gives on its own triangle, for the chain ladder, Mack, Clark, Munich
//!   (paid and incurred), Bornhuetter-Ferguson and Cape Cod, and for the
//!   ODP and Mack bootstraps from their summaries and from their cells at
//!   other levels; a fully developed segment beside RAA projects nothing;
//!   the long table stacks the segments under their key column; a triangle
//!   with other keys or without a segment is an error.
//! * Latest diagonals: the chain ladder applied to GenIns' own latest
//!   diagonal projects the cells of the triangle's completed triangle,
//!   with only the latest cell observed; on a half-year grid the cells
//!   follow the log-linear reading of the factors to ultimate by hand, a
//!   tail adds one grid period at the ultimate, Bornhuetter-Ferguson's
//!   reserve emerges by the pattern, diagonals over segments give each
//!   segment's, and another diagonal is an error.

use prospicio_reserving::{
    BornhuetterFerguson, CapeCod, CellStatus, ChainLadder, ClarkLdf, CompletedTriangle,
    Development, DevelopmentColumn, Error, Grain, LatestDiagonal, LatestDiagonals, Long, Mack,
    MackBootstrap, Month, MunichChainLadder, OdpBootstrap, PatternKind, SegmentFits,
    SelectedPattern, Tail, Triangle,
};
use prospicio_validation::{triangle, triangle_columns};

/// Every column of `tri` under the `lob` values `A` and, doubled, `B`.
fn twins(tri: &Triangle) -> Triangle {
    stack(&[("A", tri, 1.0), ("B", tri, 2.0)])
}

/// The single-segment triangles `parts`, each under its `lob` value and
/// scaled by its factor, as one triangle.
fn stack(parts: &[(&str, &Triangle, f64)]) -> Triangle {
    let mut keys = Vec::new();
    let mut origin = Vec::new();
    let mut ages = Vec::new();
    let mut values: Vec<(String, Vec<f64>)> = Vec::new();
    for &(name, tri, scale) in parts {
        let long = tri.to_long();
        keys.extend(std::iter::repeat_n(name, long.origin.len()));
        origin.extend(long.origin);
        ages.extend(long.development);
        for (column, v) in long.values {
            let scaled = v.iter().map(|x| x * scale);
            match values.iter_mut().find(|(c, _)| *c == column) {
                Some((_, all)) => all.extend(scaled),
                None => values.push((column, scaled.collect())),
            }
        }
    }
    let columns: Vec<(&str, &[f64])> = values
        .iter()
        .map(|(c, v)| (c.as_str(), v.as_slice()))
        .collect();
    Triangle::from_long(&Long {
        keys: &[("lob", &keys)],
        origin: &origin,
        development: DevelopmentColumn::Age(&ages),
        values: &columns,
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

fn lob(tri: &Triangle, value: &str) -> Triangle {
    tri.select(&[("lob", &[value])]).unwrap()
}

/// Each segment of `all` equals `one(segment's triangle, its value)`.
fn each_is(
    what: &str,
    tri: &Triangle,
    all: &SegmentFits<CompletedTriangle>,
    one: impl Fn(&Triangle, &str) -> CompletedTriangle,
) {
    assert_eq!(all.len(), 2, "{what}");
    for (s, value) in ["A", "B"].into_iter().enumerate() {
        assert_eq!(all.labels[s].parts(), [value], "{what}");
        assert_eq!(all.fits[s], one(&lob(tri, value), value), "{what}, {value}");
    }
}

#[test]
fn each_segment_is_its_own_fits_completed_triangle() {
    let genins = twins(&triangle("genins"));
    let cl = ChainLadder {
        tail: 1.05.into(),
        ..Default::default()
    };
    let all = cl
        .fit_segments(&genins, "values")
        .unwrap()
        .completed_segments(&genins, "values")
        .unwrap();
    each_is("chain ladder", &genins, &all, |t, _| {
        cl.fit(t, "values").unwrap().completed(t, "values").unwrap()
    });
    // Segment B is segment A doubled.
    let (a, b) = (&all.fits[0], &all.fits[1]);
    for (x, y) in a.values.iter().zip(&b.values) {
        assert_eq!(x.map(|v| 2.0 * v), *y);
    }

    let all = Mack::default()
        .fit_segments(&genins, "values")
        .unwrap()
        .completed_segments(&genins, "values")
        .unwrap();
    each_is("mack", &genins, &all, |t, _| {
        Mack::default()
            .fit(t, "values")
            .unwrap()
            .completed(t, "values")
            .unwrap()
    });
    assert!(all.fits.iter().all(|f| f.prediction_error.is_some()));

    let all = ClarkLdf::default()
        .fit_segments(&genins, "values")
        .unwrap()
        .completed_segments(&genins, "values")
        .unwrap();
    each_is("clark", &genins, &all, |t, _| {
        ClarkLdf::default()
            .fit(t, "values")
            .unwrap()
            .completed(t, "values")
            .unwrap()
    });

    let mcl = twins(&triangle_columns("mcl", &["paid", "incurred"]));
    let munich = MunichChainLadder::default()
        .fit_segments(&mcl, "paid", "incurred")
        .unwrap();
    let one = |t: &Triangle| {
        MunichChainLadder::default()
            .fit(t, "paid", "incurred")
            .unwrap()
    };
    let paid = munich.completed_paid_segments(&mcl, "paid").unwrap();
    each_is("munich paid", &mcl, &paid, |t, _| {
        one(t).completed_paid(t, "paid").unwrap()
    });
    let incurred = munich
        .completed_incurred_segments(&mcl, "incurred")
        .unwrap();
    each_is("munich incurred", &mcl, &incurred, |t, _| {
        one(t).completed_incurred(t, "incurred").unwrap()
    });

    let wc = twins(&triangle_columns("clrd_wkcomp", &["paid", "premium"]));
    let bf = BornhuetterFerguson {
        apriori: 0.7.into(),
        ..Default::default()
    };
    let all = bf
        .fit_segments(&wc, "paid", "premium")
        .unwrap()
        .completed_segments(&wc, "paid")
        .unwrap();
    each_is("bornhuetter-ferguson", &wc, &all, |t, _| {
        bf.fit(t, "paid", "premium")
            .unwrap()
            .completed(t, "paid")
            .unwrap()
    });
    let all = CapeCod::default()
        .fit_segments(&wc, "paid", "premium")
        .unwrap()
        .completed_segments(&wc, "paid")
        .unwrap();
    each_is("cape cod", &wc, &all, |t, _| {
        CapeCod::default()
            .fit(t, "paid", "premium")
            .unwrap()
            .completed(t, "paid")
            .unwrap()
    });
}

#[test]
fn the_long_table_stacks_the_segments_under_their_keys() {
    let genins = twins(&triangle("genins"));
    let all = ChainLadder::default()
        .fit_segments(&genins, "values")
        .unwrap()
        .completed_segments(&genins, "values")
        .unwrap();
    let long = all.to_long();
    let (a, b) = (all.fits[0].to_long(), all.fits[1].to_long());
    assert_eq!(long.n_rows(), a.n_rows() + b.n_rows());
    assert_eq!(long.n_rows(), 2 * 100);
    assert_eq!(long.keys.len(), 1);
    assert_eq!(long.keys[0].0, "lob");
    assert!(long.keys[0].1[..100].iter().all(|k| k == "A"));
    assert!(long.keys[0].1[100..].iter().all(|k| k == "B"));
    let names: Vec<&str> = long.values.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["value", "incremental", "projected"]);
    assert_eq!(
        long.column("value").unwrap(),
        [a.column("value").unwrap(), b.column("value").unwrap()].concat()
    );
    assert_eq!(
        long.origin.as_ref().unwrap(),
        &[a.origin.clone().unwrap(), b.origin.clone().unwrap()].concat()
    );
    assert_eq!(
        long.age.as_ref().unwrap(),
        &[a.age.clone().unwrap(), b.age.clone().unwrap()].concat()
    );
}

#[test]
fn the_bootstraps_complete_each_segment() {
    let genins = twins(&triangle("genins"));
    let odp = OdpBootstrap {
        n_sims: 300,
        seed: 1250,
        tail: 1.02.into(),
        ..Default::default()
    };
    let mack = MackBootstrap {
        n_sims: 300,
        seed: 1251,
        ..Default::default()
    };
    for levels in [&[][..], &[0.5][..]] {
        let fits = odp.fit_segments(&genins, "values").unwrap();
        let all = fits.completed_segments(&genins, "values", levels).unwrap();
        each_is("odp", &genins, &all, |t, v| {
            fits.segment(&[("lob", v)])
                .unwrap()
                .completed(t, "values", levels)
                .unwrap()
        });
        let fits = mack.fit_segments(&genins, "values").unwrap();
        let all = fits.completed_segments(&genins, "values", levels).unwrap();
        each_is("mack bootstrap", &genins, &all, |t, v| {
            fits.segment(&[("lob", v)])
                .unwrap()
                .completed(t, "values", levels)
                .unwrap()
        });
    }
    // Levels the summaries lack come from each segment's cells.
    let fits = odp.fit_segments_with_cells(&genins, "values").unwrap();
    let all = fits.completed_segments(&genins, "values", &[0.995]).unwrap();
    each_is("odp cells", &genins, &all, |t, v| {
        fits.segment(&[("lob", v)])
            .unwrap()
            .completed(t, "values", &[0.995])
            .unwrap()
    });
    let fits = mack.fit_segments_with_cells(&genins, "values").unwrap();
    let all = fits.completed_segments(&genins, "values", &[0.995]).unwrap();
    each_is("mack bootstrap cells", &genins, &all, |t, v| {
        fits.segment(&[("lob", v)])
            .unwrap()
            .completed(t, "values", &[0.995])
            .unwrap()
    });
    let long = all.to_long();
    assert!(long.column("q99.5").is_some());
    // Without the cells those levels are an error, naming the segment.
    let plain = mack.fit_segments(&genins, "values").unwrap();
    let e = plain
        .completed_segments(&genins, "values", &[0.995])
        .unwrap_err()
        .to_string();
    assert!(e.contains("cell_levels") && e.contains('A'), "{e}");
}

/// A 4 by 4 annual triangle with every cell observed.
fn square4() -> Triangle {
    let origin = [2016, 2017, 2018, 2019].map(Month::january).repeat(4);
    let ages: Vec<u32> = [12, 24, 36, 48].iter().flat_map(|&a| [a; 4]).collect();
    let values = [
        100.0, 110.0, 120.0, 105.0, 150.0, 170.0, 175.0, 160.0, 165.0, 182.0, 196.0, 176.0,
        170.0, 188.0, 199.0, 181.0,
    ];
    Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&ages),
        values: &[("values", &values)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

/// A fully developed square without a tail has no future cell: kept cells
/// have none of it, and its completed triangle is its observed cells.
#[test]
fn a_fully_developed_segment_projects_nothing() {
    let tri = stack(&[("A", &square4(), 1.0), ("B", &triangle("raa"), 1.0)]);
    let odp = OdpBootstrap {
        n_sims: 200,
        seed: 7,
        ..Default::default()
    };
    for fits in [
        odp.fit_segments_with_cells(&tri, "values").unwrap(),
        odp.fit_segments(&tri, "values").unwrap(),
    ] {
        for levels in [&[][..], &[0.995][..]] {
            if fits.cells.is_none() && !levels.is_empty() {
                continue;
            }
            let all = fits.completed_segments(&tri, "values", levels).unwrap();
            let square = &all.fits[0];
            assert!(square.status.iter().all(|s| *s == CellStatus::Observed));
            assert_eq!(square.reserves(), [0.0; 4]);
            let raa = &all.fits[1];
            assert_eq!(
                raa.status.iter().filter(|s| **s == CellStatus::Projected).count(),
                45
            );
        }
    }
}

#[test]
fn a_triangle_with_other_segments_is_an_error() {
    let genins = twins(&triangle("genins"));
    let fits = ChainLadder::default()
        .fit_segments(&genins, "values")
        .unwrap();
    let only_a = lob(&genins, "A");
    let e = fits.completed_segments(&only_a, "values").unwrap_err();
    assert!(matches!(e, Error::InSegment { .. }), "{e}");
    assert!(e.to_string().contains("no segment"), "{e}");
    let e = fits
        .completed_segments(&triangle("genins"), "values")
        .unwrap_err()
        .to_string();
    assert!(e.contains("keys"), "{e}");
    // A fit of one segment takes its own segment's triangle, or the whole.
    let a = fits.segment(&[("lob", "A")]).unwrap();
    let mine = a.completed_segments(&only_a, "values").unwrap();
    let whole = a.completed_segments(&genins, "values").unwrap();
    assert_eq!(mine, whole);
}

/// GenIns' factors to ultimate, as a selected pattern.
fn genins_pattern(tri: &Triangle) -> SelectedPattern {
    let fit = ChainLadder::default().fit(tri, "values").unwrap();
    let ages = &fit.development.development;
    SelectedPattern::new(
        PatternKind::AgeToUltimate,
        ages.iter().copied().zip(fit.cdf.iter().copied()).collect(),
    )
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs())
}

#[test]
fn a_latest_diagonal_projects_the_triangles_cells() {
    let tri = triangle("genins");
    let full = ChainLadder::default()
        .fit(&tri, "values")
        .unwrap()
        .completed(&tri, "values")
        .unwrap();
    let diagonal = LatestDiagonal::from_triangle(&tri, "values", None).unwrap();
    let cl = ChainLadder {
        development: Development {
            pattern: Some(genins_pattern(&tri)),
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = cl.fit_diagonal(&diagonal).unwrap();
    let mine = fit.completed_diagonal(&diagonal).unwrap();
    assert_eq!(mine.column, "latest");
    assert_eq!(mine.development, full.development);
    assert_eq!(mine.latest_position, full.latest_position);
    let nd = mine.development.len();
    for o in 0..mine.origins.len() {
        for d in 0..nd {
            let l = mine.latest_position[o];
            match d.cmp(&l) {
                std::cmp::Ordering::Less => assert_eq!(mine.status(o, d), CellStatus::Missing),
                std::cmp::Ordering::Equal => {
                    assert_eq!(mine.status(o, d), CellStatus::Observed);
                    assert_eq!(mine.get(o, d), full.get(o, d));
                }
                std::cmp::Ordering::Greater => {
                    assert_eq!(mine.status(o, d), CellStatus::Projected);
                    let (x, y) = (mine.get(o, d).unwrap(), full.get(o, d).unwrap());
                    assert!(close(x, y, 1e-12), "{o} {d}: {x} {y}");
                }
            }
        }
    }
    assert_eq!(mine.get(0, nd - 1), Some(fit.ultimate[0]));
    // Another diagonal is an error.
    let other = LatestDiagonal::new(
        Grain::Year,
        diagonal.origins(),
        diagonal.ages(),
        &diagonal.latest().iter().map(|v| v + 1.0).collect::<Vec<_>>(),
    )
    .unwrap();
    let e = fit.completed_diagonal(&other).unwrap_err();
    assert!(matches!(e, Error::Completed(_)), "{e}");
}

#[test]
fn a_pattern_off_the_diagonals_ages_projects_on_its_grid() {
    // Factors to ultimate at 12, 24 and 36 months; origins at 18 and 30.
    let pattern = SelectedPattern::new(
        PatternKind::AgeToUltimate,
        vec![(12, 4.0), (24, 2.0), (36, 1.0)],
    );
    let diagonal = LatestDiagonal::new(
        Grain::Year,
        &[2023, 2024].map(Month::january),
        &[30, 18],
        &[300.0, 100.0],
    )
    .unwrap()
    .with_exposure(&[1000.0, 1000.0])
    .unwrap();
    let chain_ladder = |tail: Tail| ChainLadder {
        development: Development {
            pattern: Some(pattern.clone()),
            ..Default::default()
        },
        tail,
    };
    let fit = chain_ladder(Tail::default())
        .fit_diagonal(&diagonal)
        .unwrap();
    let full = fit.completed_diagonal(&diagonal).unwrap();
    assert_eq!(full.development, [12, 18, 24, 30, 36]);
    assert!(!full.has_tail_age);
    // ln CDF linear between the pattern's ages: CDF(18) = sqrt(8) and
    // CDF(30) = sqrt(2).
    let cdf = [4.0, 8f64.sqrt(), 2.0, 2f64.sqrt(), 1.0];
    for (o, l) in [(0, 3), (1, 1)] {
        let latest = [300.0, 100.0][o];
        for d in 0..5 {
            let want = match d.cmp(&l) {
                std::cmp::Ordering::Less => None,
                std::cmp::Ordering::Equal => Some(latest),
                std::cmp::Ordering::Greater => Some(latest * cdf[l] / cdf[d]),
            };
            match (full.get(o, d), want) {
                (Some(x), Some(y)) => assert!(close(x, y, 1e-12), "{o} {d}: {x} {y}"),
                (x, y) => assert_eq!(x, y, "{o} {d}"),
            }
        }
        assert_eq!(full.get(o, 4), Some(fit.ultimate[o]));
    }
    assert_eq!(full.status(1, 0), CellStatus::Missing);

    // A tail adds one grid period, six months, at the ultimate.
    let tailed = chain_ladder(1.05.into()).fit_diagonal(&diagonal).unwrap();
    let full = tailed.completed_diagonal(&diagonal).unwrap();
    assert!(full.has_tail_age);
    assert_eq!(full.development, [12, 18, 24, 30, 36, 42]);
    for (o, &ultimate) in tailed.ultimate.iter().enumerate() {
        assert_eq!(full.get(o, 5), Some(ultimate));
    }

    // Bornhuetter-Ferguson: latest + expected loss x (1/cdf(age) - 1/cdf(l)).
    let bf = BornhuetterFerguson {
        apriori: 0.6.into(),
        chain_ladder: chain_ladder(Tail::default()),
    }
    .fit_diagonal(&diagonal)
    .unwrap();
    let full = bf.completed_diagonal(&diagonal).unwrap();
    for (o, l) in [(0, 3), (1, 1)] {
        let latest = [300.0, 100.0][o];
        for d in l + 1..5 {
            let want = latest + 600.0 * (1.0 / cdf[d] - 1.0 / cdf[l]);
            let x = full.get(o, d).unwrap();
            assert!(close(x, want, 1e-12), "{o} {d}: {x} {want}");
        }
        assert!(close(full.get(o, 4).unwrap(), bf.ultimate[o], 1e-12));
    }
    let cc = CapeCod {
        chain_ladder: chain_ladder(Tail::default()),
        ..Default::default()
    }
    .fit_diagonal(&diagonal)
    .unwrap();
    assert_eq!(
        cc.completed_diagonal(&diagonal).unwrap(),
        cc.expected_loss.completed_diagonal(&diagonal).unwrap()
    );
}

#[test]
fn diagonals_over_segments_complete_each_segment() {
    let genins = triangle("genins");
    let tri = twins(&genins);
    let diagonals = LatestDiagonals::from_triangle(&tri, "values", None).unwrap();
    let cl = ChainLadder {
        development: Development {
            pattern: Some(genins_pattern(&genins)),
            ..Default::default()
        },
        tail: 1.05.into(),
    };
    let fits = cl.fit_diagonal_segments(&diagonals).unwrap();
    let all = fits.completed_diagonal_segments(&diagonals).unwrap();
    assert_eq!(all.len(), 2);
    for (s, (label, diagonal)) in diagonals.iter().enumerate() {
        assert_eq!(&all.labels[s], label);
        let one = cl.fit_diagonal(diagonal).unwrap();
        assert_eq!(all.fits[s], one.completed_diagonal(diagonal).unwrap());
        assert!(all.fits[s].has_tail_age);
    }
    let long = all.to_long();
    assert_eq!(long.keys[0].0, "lob");
    // One observed cell per origin, the rest projected after it.
    let observed = long
        .column("projected")
        .unwrap()
        .iter()
        .filter(|p| **p == 0.0)
        .count();
    assert_eq!(observed, 20);
    // Diagonals without a segment of the fit's are an error.
    let a = LatestDiagonals::from_triangle(&lob(&tri, "A"), "values", None).unwrap();
    let e = fits.completed_diagonal_segments(&a).unwrap_err().to_string();
    assert!(e.contains("no segment"), "{e}");
}
