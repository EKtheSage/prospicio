//! Extreme gamma shapes fail cleanly at every simulation horizon.
use prospicio_reserving::{
    ChainLadder, DevelopmentColumn, Error, Grain, Long, Month, OdpBootstrap, OneYearMethod,
    ProcessDistribution, Triangle,
};

fn three_years(paid: &[f64; 6]) -> Triangle {
    Triangle::from_long(&Long {
        keys: &[],
        origin: &[2018, 2018, 2018, 2019, 2019, 2020].map(Month::january),
        development: DevelopmentColumn::Age(&[12, 24, 36, 12, 24, 12]),
        values: &[("paid", paid)],
        origin_grain: Grain::Year,
        development_grain: Grain::Year,
        cumulative: true,
    })
    .unwrap()
}

#[test]
fn an_overflowing_gamma_shape_is_a_simulation_error_only_with_process_noise() {
    let tri = three_years(&[1e-20, 2e-20, 3e-20, 1e-20, 3e-20, 1e300]);
    let method = OneYearMethod::ChainLadder(ChainLadder::default());
    let mut boot = OdpBootstrap {
        n_sims: 1,
        seed: 11,
        process: ProcessDistribution::Gamma,
        ..Default::default()
    };
    let lifetime = boot.fit(&tri, "paid").unwrap_err();
    assert!(!lifetime.to_string().contains("tail could not be refitted"));
    assert!(
        matches!(lifetime, Error::TailRefit { failed: 1, n_sims: 1, source }
        if matches!(*source, Error::Bootstrap(why) if why.contains("gamma shape")))
    );
    for error in [
        boot.one_year(&tri, "paid", &method).unwrap_err(),
        boot.multi_year(&tri, "paid", &method, 2).unwrap_err(),
    ] {
        assert!(
            matches!(error, Error::OneYear { failed: 1, n_sims: 1, source }
            if matches!(*source, Error::Bootstrap(why) if why.contains("gamma shape")))
        );
    }
    boot.process = ProcessDistribution::None;
    boot.fit(&tri, "paid").unwrap();
    boot.one_year(&tri, "paid", &method).unwrap();
    boot.multi_year(&tri, "paid", &method, 2).unwrap();
}
