//! The umbrella package exposes the compiled versions of its components.
#[test]
fn public_components_share_the_release_version() {
    for version in [
        prospicio::core::VERSION,
        prospicio::math::VERSION,
        prospicio::prob::VERSION,
        prospicio::aggregate::VERSION,
        prospicio::reserving::VERSION,
        prospicio::pricing::VERSION,
        prospicio::models::VERSION,
        prospicio::glm::VERSION,
        prospicio::esg::VERSION,
        #[cfg(feature = "bayes")]
        prospicio::bayes::VERSION,
        #[cfg(feature = "nn")]
        prospicio::nn::VERSION,
    ] {
        assert_eq!(version, prospicio::VERSION);
    }
}
