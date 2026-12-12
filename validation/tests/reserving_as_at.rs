//! A valuation cutoff hides future observations, including their values.
use prospicio_reserving::{DevelopmentColumn, Error, Grain, Long, Month, Triangle};
use prospicio_validation::triangle;

fn month(year: i32, month: u8) -> Month {
    Month::new(year, month).unwrap()
}

#[test]
fn raa_matches_the_rows_available_at_each_year_end() {
    let raa = triangle("raa");
    let long = raa.to_long();
    for year in [1985, 1988] {
        let mut origins = Vec::new();
        let mut ages = Vec::new();
        let mut amounts = Vec::new();
        for (i, origin) in long.origin.iter().enumerate() {
            let age = long.development[i];
            if origin.year() + (age / 12) as i32 - 1 <= year {
                origins.push(*origin);
                ages.push(age);
                amounts.push(long.values[0].1[i]);
            }
        }
        let want = Triangle::from_long(&Long {
            origin: &origins,
            development: DevelopmentColumn::Age(&ages),
            keys: &[],
            values: &[("values", &amounts)],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        }).unwrap();
        let date = month(year, 12);
        assert_eq!(raa.as_at(date).unwrap(), want);
        assert_eq!(raa.as_at(month(year + 1, 4)).unwrap(), want);
        assert_eq!(raa.to_incremental().as_at(date).unwrap(), want.to_incremental());
    }
    assert_eq!(raa.as_at(raa.valuation()).unwrap(), raa);
    assert!(matches!(raa.as_at(month(1981, 11)), Err(Error::Empty)));
}

#[test]
fn a_quarterly_cut_uses_all_measures_and_retains_an_empty_segment() {
    let jan = month(2021, 1);
    let apr = month(2021, 4);
    let jul = month(2021, 7);
    let tri = Triangle::from_long(&Long {
        keys: &[("lob", &["A", "A", "A", "A", "B"])],
        origin: &[jan, jan, apr, apr, jul],
        development: DevelopmentColumn::Age(&[3, 6, 3, 6, 3]),
        values: &[("paid", &[1.0, 4.0, f64::NAN, 99.0, 5.0]),
                  ("case", &[3.0, 1.0, 0.0, 8.0, 7.0])],
        origin_grain: Grain::Quarter,
        development_grain: Grain::Quarter,
        cumulative: true,
    }).unwrap();
    let cut = tri.as_at(month(2021, 7)).unwrap();
    assert_eq!(cut.shape(), [2, 2, 2, 2]);
    assert_eq!(cut.index(), tri.index());
    assert_eq!(cut.valuation(), month(2021, 6));
    assert_eq!(cut.get(0, 0, 0, 1), Some(4.0));
    assert_eq!(cut.get(0, 0, 1, 0), None);
    assert_eq!(cut.get(0, 1, 1, 0), Some(0.0));
    assert_eq!(cut.get(0, 0, 1, 1), None);
    assert_eq!(cut.get(1, 0, 0, 0), None);
    assert_eq!(cut.as_at(month(2021, 3)).unwrap(), tri.as_at(month(2021, 3)).unwrap());
}

#[test]
fn annual_origins_with_quarterly_development_use_calendar_months() {
    let tri = Triangle::from_long(&Long {
        keys: &[],
        origin: &[2020, 2020, 2020, 2021, 2021].map(Month::january),
        development: DevelopmentColumn::Age(&[3, 6, 15, 3, 6]),
        values: &[("paid", &[1.0, 2.0, 3.0, 4.0, 5.0])],
        origin_grain: Grain::Year,
        development_grain: Grain::Quarter,
        cumulative: true,
    }).unwrap();
    let cut = tri.as_at(month(2021, 3)).unwrap();
    assert_eq!(cut.development(), &[3, 6, 15]);
    assert_eq!(cut.shape(), [1, 1, 2, 3]);
    assert_eq!(cut.get(0, 0, 0, 2), Some(3.0));
    assert_eq!(cut.get(0, 0, 1, 0), Some(4.0));
    assert_eq!(cut.get(0, 0, 1, 1), None);
    assert_eq!(cut.valuation_of(0, 2), month(2021, 3));
    assert_eq!(cut.valuation_of(1, 0), month(2021, 3));
    assert_eq!(cut.as_at(month(2021, 2)).unwrap().shape(), [1, 1, 1, 2]);
}
