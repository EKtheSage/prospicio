//! The excess of a percentile and of a TVaR over the mean (#1343) in the
//! book's distribution: on the book, on each deal and on either tail.

use super::*;
use prospicio_prob::Empirical;
use prospicio_prob::statistics::TvarMethod;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + b.abs())
}

/// Two deals of premium 10 over five simulations: book losses 5, 3, 5, 12
/// and 12 (mean 7.4), book margins 15, 17, 15, 8 and 8 (mean 12.6).
fn book() -> DealBook {
    let a = DealRun::new("a", vec![10.0; 5], vec![1.0, 2.0, 3.0, 9.0, 4.0]).unwrap();
    let b = DealRun::new("b", vec![10.0; 5], vec![4.0, 1.0, 2.0, 3.0, 8.0]).unwrap();
    DealBook::new(vec![a, b]).unwrap()
}

/// Levels at which the book's percentile and the rank the contributions
/// are read at pick the same simulation of five.
fn grid() -> StatisticsGrid {
    StatisticsGrid::new(vec![50.0, 80.0])
        .unwrap()
        .var_excess_levels(vec![50.0, 80.0])
        .unwrap()
        .tvar_levels(vec![60.0])
        .unwrap()
        .tvar_excess_levels(vec![60.0])
        .unwrap()
        .sd_multiples(vec![1.0])
        .unwrap()
}

const EXCESS: [(&str, &str); 3] = [
    ("Percentile 50 - Mean", "Percentile 50"),
    ("Percentile 80 - Mean", "Percentile 80"),
    ("TVaR 60 - Mean", "TVaR 60"),
];

#[test]
fn the_excess_of_a_deal_is_its_reading_less_its_own_mean_and_adds_up() {
    let grid = grid();
    let d = book().distribution("loss", &grid, Tail::Upper).unwrap();
    assert_eq!(
        d.deals[0].contribution.names,
        [
            "Mean",
            "Percentile 50",
            "Percentile 80",
            "Percentile 50 - Mean",
            "Percentile 80 - Mean",
            "TVaR 60",
            "TVaR 60 - Mean",
        ]
    );
    // The book: the third and fourth smallest losses are 5 and 12, and the
    // worst two average 12.
    assert_eq!(d.total.get("Percentile 50 - Mean"), Some(5.0 - 7.4));
    assert_eq!(d.total.get("Percentile 80 - Mean"), Some(12.0 - 7.4));
    assert!(close(
        d.total.get("TVaR 60 - Mean").unwrap(),
        12.0 - 7.4,
        1e-14
    ));
    // Deal a (mean 3.8) has 3 and 9 in the simulations those percentiles
    // select and 9 and 4 in the tail; deal b (mean 3.6) has 2, 3, and 3
    // and 8.
    let a = &d.deals[0].contribution;
    let b = &d.deals[1].contribution;
    for (st, values) in [
        (a, [3.0 - 3.8, 9.0 - 3.8, 6.5 - 3.8]),
        (b, [2.0 - 3.6, 3.0 - 3.6, 5.5 - 3.6]),
    ] {
        for ((excess, _), want) in EXCESS.iter().zip(values) {
            assert!(close(st.get(excess).unwrap(), want, 1e-14), "{excess}");
        }
    }
    for c in &d.deals {
        for st in [&c.contribution, &c.marginal] {
            assert_eq!(st.names, grid.co_names());
            for (excess, of) in EXCESS {
                let want = st.get(of).unwrap() - st.get("Mean").unwrap();
                assert!(close(st.get(excess).unwrap(), want, 1e-14), "{excess}");
            }
        }
    }
    for (excess, _) in EXCESS {
        let sum: f64 = d
            .deals
            .iter()
            .map(|c| c.contribution.get(excess).unwrap())
            .sum();
        assert!(close(sum, d.total.get(excess).unwrap(), 1e-14), "{excess}");
    }
    // Without b the book is a: losses 1, 2, 3, 9 and 4, whose fourth
    // smallest is 4, 0.2 above their mean.
    assert!(close(
        d.deals[1].marginal.get("Percentile 80 - Mean").unwrap(),
        (12.0 - 7.4) - (4.0 - 3.8),
        1e-14
    ));
}

#[test]
fn the_lower_tails_excess_is_the_negative_of_the_negatives() {
    let grid = grid();
    let book = book();
    let m = book.distribution("margin", &grid, Tail::Lower).unwrap();
    // The table read the margin's negative and turned every value back.
    let margin = book.total("margin").unwrap();
    assert_eq!(margin, [15.0, 17.0, 15.0, 8.0, 8.0]);
    let negative = Sampled::new(margin.iter().map(|v| -v).collect()).unwrap();
    let direct = grid.of(&negative);
    for (excess, of) in EXCESS {
        let cell = m.total.get(excess).unwrap();
        // The negative of the excess read on the negated draws,
        assert_eq!(cell, -direct.get(excess).unwrap(), "{excess}");
        // and the table's own cell less its mean.
        assert_eq!(
            cell,
            m.total.get(of).unwrap() - m.total.get("Mean").unwrap(),
            "{excess}"
        );
    }
    assert_eq!(
        m.total.get("Percentile 80 - Mean"),
        Some(-negative.var_excess(0.8).unwrap())
    );
    assert_eq!(
        m.total.get("TVaR 60 - Mean"),
        Some(-negative.tvar_excess(0.6).unwrap())
    );
    // The margin falls to 8 at the low fifth, 4.6 below its mean of 12.6.
    assert_eq!(m.total.get("Percentile 80"), Some(8.0));
    assert!(close(m.total.get("Mean").unwrap(), 12.6, 1e-15));
    assert!(close(
        m.total.get("Percentile 80 - Mean").unwrap(),
        8.0 - 12.6,
        1e-14
    ));
    assert!(close(
        m.total.get("TVaR 60 - Mean").unwrap(),
        8.0 - 12.6,
        1e-14
    ));
    // The names of the excess cells stay, and mean ± SD still trade places.
    assert_eq!(
        m.total.names,
        [
            "Mean",
            "SD",
            "CoV",
            "Max",
            "Min",
            "Variance",
            "Percentile 50",
            "Percentile 80",
            "Percentile 50 - Mean",
            "Percentile 80 - Mean",
            "TVaR 60",
            "TVaR 60 - Mean",
            "Mean - 1 SD",
            "Mean + 1 SD",
        ]
    );
    // In that simulation deal a's margin is 1 (its mean 6.2) and deal b's
    // 7 (its mean 6.4): the contributions add up to the book's.
    let a = &m.deals[0].contribution;
    let b = &m.deals[1].contribution;
    assert!(close(
        a.get("Percentile 80 - Mean").unwrap(),
        1.0 - 6.2,
        1e-14
    ));
    assert!(close(
        b.get("Percentile 80 - Mean").unwrap(),
        7.0 - 6.4,
        1e-14
    ));
    for c in &m.deals {
        for st in [&c.contribution, &c.marginal] {
            for (excess, of) in EXCESS {
                let want = st.get(of).unwrap() - st.get("Mean").unwrap();
                assert!(close(st.get(excess).unwrap(), want, 1e-14), "{excess}");
            }
        }
    }
    for (excess, _) in EXCESS {
        let sum: f64 = m
            .deals
            .iter()
            .map(|c| c.contribution.get(excess).unwrap())
            .sum();
        assert!(close(sum, m.total.get(excess).unwrap(), 1e-14), "{excess}");
    }
}

#[test]
fn a_grid_without_excess_levels_gives_the_table_it_gave() {
    let plain = StatisticsGrid::new(vec![50.0, 80.0])
        .unwrap()
        .tvar_levels(vec![60.0])
        .unwrap()
        .sd_multiples(vec![1.0])
        .unwrap();
    let book = book();
    for (item, tail) in [("loss", Tail::Upper), ("margin", Tail::Lower)] {
        let before = book.distribution(item, &plain, tail).unwrap();
        let after = book.distribution(item, &grid(), tail).unwrap();
        let same = |b: &Statistics, a: &Statistics| {
            for (name, v) in b.names.iter().zip(&b.values) {
                assert_eq!(a.get(name).map(f64::to_bits), Some(v.to_bits()), "{name}");
            }
        };
        same(&before.total, &after.total);
        for (b, a) in before.deals.iter().zip(&after.deals) {
            assert_eq!(b.contribution.names, plain.co_names());
            same(&b.contribution, &a.contribution);
            same(&b.marginal, &a.marginal);
        }
    }
}

#[test]
fn the_deals_excesses_add_up_to_the_book_read_at_its_own_ranks() {
    // Book losses 5, 3, 5, 12 and 12 in stable ascending order are the
    // simulations 1, 0, 2, 3 and 4. The contributions select by rank
    // (h = p (n - 1), the nearest index for a percentile and ceil(h) for a
    // TVaR's tail), the book's own cells by the grid's methods.
    let grid = StatisticsGrid::new(vec![20.0])
        .unwrap()
        .var_excess_levels(vec![20.0])
        .unwrap()
        .tvar_levels(vec![50.0])
        .unwrap()
        .tvar_excess_levels(vec![50.0])
        .unwrap();
    let d = book().distribution("loss", &grid, Tail::Upper).unwrap();
    let sum = |d: &Distribution, cell: &str| -> f64 {
        d.deals
            .iter()
            .map(|c| c.contribution.get(cell).unwrap())
            .sum()
    };
    // Percentile 20: h = 0.8 picks index 1, simulation 0, where the book
    // loses 5 (deals 1 and 4); the inverted distribution function reads the
    // smallest loss, 3.
    assert_eq!(d.total.get("Percentile 20 - Mean"), Some(3.0 - 7.4));
    assert!(close(sum(&d, "Percentile 20 - Mean"), 5.0 - 7.4, 1e-14));
    // TVaR 50: h = 2, so the tail is the three largest (5, 12 and 12, mean
    // 29 / 3); the exact TVaR is the mean of the worst two and a half,
    // (12 + 12 + 5 / 2) / 2.5 = 10.6.
    assert!(close(
        d.total.get("TVaR 50 - Mean").unwrap(),
        10.6 - 7.4,
        1e-14
    ));
    assert!(close(sum(&d, "TVaR 50 - Mean"), 29.0 / 3.0 - 7.4, 1e-14));
    // Each base cell differs by as much: the excesses add up to the book
    // read at the ranks less the book's mean.
    for (excess, of) in [
        ("Percentile 20 - Mean", "Percentile 20"),
        ("TVaR 50 - Mean", "TVaR 50"),
    ] {
        assert!(close(sum(&d, excess), sum(&d, of) - 7.4, 1e-14), "{excess}");
    }
    // Under the linear TVaR even a level whose tail is a whole number of
    // simulations differs: on 3, 5, 5, 12, 12 the quantile function is 7.8
    // at h = 2.4, and its mean from there to the end is
    // (0.6 (7.8 + 12) / 2 + 12) / 1.6 = 11.2125, where the two simulations
    // of the tail average 12.
    let linear = StatisticsGrid::new(vec![])
        .unwrap()
        .tvar_excess_levels(vec![60.0])
        .unwrap()
        .tvar_method(TvarMethod::Linear);
    let d = book().distribution("loss", &linear, Tail::Upper).unwrap();
    assert!(close(
        d.total.get("TVaR 60 - Mean").unwrap(),
        11.2125 - 7.4,
        1e-14
    ));
    assert!(close(sum(&d, "TVaR 60 - Mean"), 12.0 - 7.4, 1e-14));
}

#[test]
fn a_lower_tails_excess_can_have_either_sign() {
    // 199 losses of 10 and one of 0 (mean 9.95), low values read as the
    // risk: the loss falls below 10 with probability 0.5%, so the value it
    // falls below with probability 1% is 10, above the mean. The mean of
    // the lowest 1% (the 0 and one 10) is 5, below it, as an exact TVaR
    // always is.
    let mut loss = vec![10.0; 200];
    loss[17] = 0.0;
    let deal = DealRun::new("a", vec![20.0; 200], loss).unwrap();
    let book = DealBook::new(vec![deal]).unwrap();
    let grid = StatisticsGrid::new(vec![99.0])
        .unwrap()
        .var_excess_levels(vec![99.0])
        .unwrap()
        .tvar_excess_levels(vec![99.0])
        .unwrap();
    let d = book.distribution("loss", &grid, Tail::Lower).unwrap();
    assert_eq!(d.total.get("Percentile 99"), Some(10.0));
    let mean = d.total.get("Mean").unwrap();
    assert!(close(mean, 9.95, 1e-14));
    assert!(close(
        d.total.get("Percentile 99 - Mean").unwrap(),
        0.05,
        1e-12
    ));
    assert!(d.total.get("Percentile 99 - Mean").unwrap() > 0.0);
    assert!(close(
        d.total.get("TVaR 99 - Mean").unwrap(),
        5.0 - 9.95,
        1e-13
    ));
}
