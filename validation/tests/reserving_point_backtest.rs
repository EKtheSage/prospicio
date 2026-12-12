//! Point backtests use only information available on the training diagonal.
use prospicio_reserving::{
    Apriori, Benktander, BornhuetterFerguson, CapeCod, ChainLadder, DevelopmentColumn,
    ExpectedLoss, Grain, Long, Month, NamedModel, OneYearMethod, Triangle, TriangleFrame,
    TriangleModel, diagonal_backtest,
};
use prospicio_validation::triangle;

#[test]
fn raa_scores_match_separate_annual_chain_ladder_fits() {
    let raa = triangle("raa");
    let cells = TriangleFrame::new(&raa, "values", None).unwrap();
    let cl = ChainLadder::default();
    let model = NamedModel::new("volume", OneYearMethod::ChainLadder(cl.clone()));
    let bt = diagonal_backtest(&cells, &[&model], 4, 50, 9, 0.9).unwrap();
    assert!(bt.failures().is_empty());
    assert_eq!(bt.models(), ["volume"]);
    assert!(bt.log_densities()[0].is_none());
    for (s, rows) in bt.scored_rows().iter().enumerate() {
        let cut = raa.as_at(Month::new(1986 + s as i32, 12).unwrap()).unwrap();
        let fit = cl
            .fit(&cut, "values")
            .unwrap()
            .completed(&cut, "values")
            .unwrap();
        let mut actual = 0.0;
        let mut expected = 0.0;
        let mut abs_error = 0.0;
        for &r in rows {
            let y = cells.response()[r];
            let pred = fit
                .incremental(cells.origin_of(r), cells.development_of(r))
                .unwrap();
            actual += y;
            expected += pred;
            abs_error += (y - pred).abs();
        }
        assert_eq!(bt.split_scores(0, 0)[s], abs_error / rows.len() as f64);
        assert_eq!(bt.split_scores(0, 2)[s], actual / expected);
        assert_eq!(bt.split_scores(0, 3)[s], (actual - expected).abs());
        for metric in [1, 4, 5] {
            assert!(bt.split_scores(0, metric)[s].is_nan());
        }
    }
}

fn insured(last: f64) -> TriangleFrame {
    let long = triangle("raa").to_long();
    let premium: Vec<_> = long
        .origin
        .iter()
        .zip(&long.development)
        .map(|(o, &d)| {
            if o.year() + (d / 12) as i32 - 1 == 1990 {
                last * f64::from(o.year() - 1980)
            } else {
                30000.0
            }
        })
        .collect();
    let t = Triangle::from_long(&Long {
        origin: &long.origin,
        development: DevelopmentColumn::Age(&long.development),
        keys: &[],
        values: &[("paid", &long.values[0].1), ("premium", &premium)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap();
    TriangleFrame::new(&t, "paid", Some(&[last; 10])).unwrap()
}

#[test]
fn the_last_diagonal_cannot_restate_the_training_premium() {
    let original = insured(31000.0);
    let revised = insured(1000000.0);
    let methods = [
        OneYearMethod::ExpectedLoss(ExpectedLoss::default(), "premium".into()),
        OneYearMethod::BornhuetterFerguson(
            BornhuetterFerguson {
                apriori: Apriori::InOrder(vec![0.7; 10]),
                ..Default::default()
            },
            "premium".into(),
        ),
        OneYearMethod::Benktander(
            Benktander {
                n_iters: 2,
                ..Default::default()
            },
            "premium".into(),
        ),
        OneYearMethod::CapeCod(CapeCod::default(), "premium".into()),
    ];
    let models: Vec<&dyn TriangleModel> = methods.iter().map(|m| m as &dyn TriangleModel).collect();
    let first = diagonal_backtest(&original, &models, 2, 100, 3, 0.9).unwrap();
    let second = diagonal_backtest(&revised, &models, 2, 100, 3, 0.9).unwrap();
    assert!(first.failures().is_empty(), "{:?}", first.failures());
    assert!(second.failures().is_empty(), "{:?}", second.failures());
    for m in 0..models.len() {
        for metric in [0, 2, 3] {
            assert_eq!(
                first.split_scores(m, metric),
                second.split_scores(m, metric)
            );
        }
    }
}

#[test]
fn failures_identify_the_split_without_spoiling_a_sibling_candidate() {
    let cells = insured(32000.0);
    let cl = OneYearMethod::ChainLadder(ChainLadder::default());
    let broken = NamedModel::new(
        "unavailable",
        OneYearMethod::CapeCod(CapeCod::default(), "missing".into()),
    );
    let both = diagonal_backtest(&cells, &[&broken, &cl], 2, 1, 7, 0.9).unwrap();
    let only = diagonal_backtest(&cells, &[&cl], 2, 1, 7, 0.9).unwrap();
    assert_eq!(both.failures().len(), 2);
    assert_eq!(both.warnings(), both.failures());
    for (s, (model, split, message)) in both.failures().iter().enumerate() {
        assert_eq!((*model, *split), (0, s));
        assert!(
            message.contains("unavailable") && message.contains("missing"),
            "{message}"
        );
        assert!(both.split_scores(0, 0)[s].is_nan());
    }
    assert_eq!(both.split_scores(1, 0), only.split_scores(0, 0));
    assert!(diagonal_backtest(&cells, &[&broken], 1, 2, 7, 0.9).is_err());
    let split = cells.diagonal_splits(1).unwrap().pop().unwrap();
    assert!(
        cl.forecast(&cells, &split.train[1..], &both.scored_rows()[1], 1, 0)
            .is_err()
    );
}
