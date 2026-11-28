//! The observation mask determines which origins contribute to each link ratio.

use prospicio_reserving::{ChainLadder, DevelopmentColumn, Grain, Long, Month, Triangle};

#[test]
fn same_grains_preserve_missing_cells_and_the_reserve() {
    let origin = [2020, 2020, 2020, 2021, 2022].map(Month::january);
    let triangle = Triangle::from_long(&Long {
        keys: &[],
        origin: &origin,
        development: DevelopmentColumn::Age(&[12, 24, 36, 12, 12]),
        values: &[("paid", &[100.0, 150.0, 180.0, 200.0, 100.0])],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    }).unwrap();
    for input in [triangle.clone(), triangle.to_incremental()] {
        let same = input.grain(Grain::Year, Grain::Year).unwrap();
        assert_eq!(same, input);
        assert_eq!(same.get(0, 0, 1, 1), None);
        // Ages 12 to 36 develop by 1.5 * 1.2; two origins still have 300 paid.
        let reserve = ChainLadder::default().fit(&same, "paid").unwrap().total_reserve();
        assert!((reserve - 240.0).abs() < 1e-10);
    }
}
