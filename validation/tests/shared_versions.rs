//! A deterministic model can report the engine behind its projection.
use prospicio_reserving::{ChainLadder, Mack, OdpBootstrap, ReserveFit, versions};
use prospicio_validation::triangle;

#[test]
fn reports_the_same_build_as_the_stochastic_result() {
    let tri = triangle("raa");
    let chain = ChainLadder::default().fit(&tri, "values").unwrap();
    let mack = Mack::default().fit(&tri, "values").unwrap();
    assert_eq!(chain.versions(), versions());
    assert_eq!(mack.versions(), versions());
    let boot = OdpBootstrap { n_sims: 20, ..Default::default() }.fit(&tri, "values").unwrap();
    for name in ["prospicio-reserving", "prospicio-prob"] {
        let recorded = &boot.reserves.provenance().versions.iter().find(|(key, _)| key == name).unwrap().1;
        assert!(chain.versions().contains(&(name, recorded.as_str())));
    }
}
