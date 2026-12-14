//! The report checks the returned grid without changing the calculation (#1367).
use prospicio_aggregate::{
    AuditSettings, Layer, Sizing, Tower, ValidationFlag, audit_portfolio_grid, fft, fft_auto,
    fft_with_source, panjer, validate_grid,
};
use prospicio_prob::{Counting, Distribution, Gamma, Grid, Poisson, Severity};

#[test]
fn explicit_and_automatic_fft_keep_the_original_source_and_all_probabilities() {
    let n = Poisson::new(50.0).unwrap();
    let x = Gamma::new(4.0, 2.5).unwrap();
    for (h, points, flags) in [
        (0.5, 2048, vec![]),
        (
            4.0,
            512,
            vec!["SEV_MEAN", "SEV_CV", "SEV_SKEW", "AGG_MEAN", "AGG_CV"],
        ),
        (
            0.25,
            1024,
            vec!["AGG_MEAN", "AGG_CV", "AGG_SKEW", "DEFECTIVE"],
        ),
    ] {
        let (g, _) = Grid::rounding(&x, h, points).unwrap();
        let (a, r) = fft_with_source(&n, &g, points, &x).unwrap();
        let (b, discrete) = fft(&n, &g, points).unwrap();
        assert_eq!(a.probs(), b.probs());
        assert_eq!(r.tail_mass, discrete.tail_mass);
        assert_eq!(r.aliasing_error, discrete.aliasing_error);
        assert_eq!(r.expected_mean, discrete.expected_mean);
        assert_eq!(r.grid_mean, a.mean());
        assert_eq!(
            r.validation,
            validate_grid(&n, &x, h, points, 1e-4).unwrap()
        );
        assert_eq!(r.validation.passes(), flags.is_empty());
        assert_eq!(
            r.validation
                .flags
                .iter()
                .map(|f| f.name())
                .collect::<Vec<_>>(),
            flags
        );
        assert_eq!(discrete.validation.terms.severity_mean, Some(0.0));
    }
    for log2 in [8, 12] {
        let (a, r, size) = fft_auto(
            &n,
            &x,
            &Sizing {
                log2,
                ..Sizing::default()
            },
        )
        .unwrap();
        let v = validate_grid(&n, &x, size.step, size.points, 1e-4).unwrap();
        assert_eq!(r.validation, v);
        let (g, _) = Grid::rounding(&x, size.step, size.points).unwrap();
        assert_eq!(a.probs(), fft(&n, &g, size.points).unwrap().0.probs());
    }
}

#[test]
fn discrete_severity_and_panjer_check_the_compound_against_the_supplied_law() {
    let n = Poisson::new(2.0).unwrap();
    let x = Grid::new(1.0, vec![0.0, 0.25, 0.75]).unwrap();
    let (a, r) = panjer(&n, &x, 96).unwrap();
    assert!(r.validation.passes(), "{:?}", r.validation);
    assert!((a.mean() - 3.5).abs() < 1e-12);
    let (short, r) = panjer(&n, &x, 3).unwrap();
    assert_eq!(short.probs().len(), 3);
    assert!(r.validation.flags.contains(&ValidationFlag::Defective));
    assert!(r.validation.flags.contains(&ValidationFlag::AggregateCv));
    assert!(r.validation.description().contains("DEFECTIVE"));
    let (_, zero) = fft(&n, &Grid::new(1.0, vec![1.0]).unwrap(), 8).unwrap();
    assert_eq!(zero.validation.convolution_residual, 0.0);
    assert!(zero.validation.passes());
}

#[test]
fn the_portfolio_reports_per_cell_at_the_requested_tolerance() {
    let n = Poisson::new(50.0).unwrap();
    let x = Gamma::new(4.0, 2.5).unwrap();
    let units: [(&dyn Counting, &dyn Severity); 1] = [(&n, &x)];
    let settings = AuditSettings {
        eps: 2e-4,
        ..AuditSettings::default()
    };
    let a = audit_portfolio_grid(&units, 4.0, 9, &settings).unwrap();
    assert!(!a.cells[0].validation.as_ref().unwrap().passes());
    for c in &a.cells {
        let v = c.validation.as_ref().unwrap();
        assert_eq!(v.terms, c.terms);
        assert_eq!(v.tail_mass, c.tail_mass);
        assert_eq!(v.eps, settings.eps);
        assert_eq!(
            v.flags,
            validate_grid(&n, &x, c.step, 1 << c.log2, settings.eps)
                .unwrap()
                .flags
        );
    }
}

#[test]
fn the_tower_distinguishes_direct_compounds_from_annual_transformations() {
    let n = Poisson::new(3.0).unwrap();
    let x = Grid::new(1.0, vec![0.1, 0.3, 0.2, 0.25, 0.15]).unwrap();
    let layer = Layer::xol("layer", 2.0, 1.0).unwrap();
    let t = Tower::new(vec![layer.clone()])
        .unwrap()
        .on_grid(&n, &x, 128)
        .unwrap();
    for r in [
        &t.gross_report,
        &t.ceded_reports[0],
        t.net_report.as_ref().unwrap(),
        t.stage_ceded_reports[0].as_ref().unwrap(),
        t.total_ceded_report.as_ref().unwrap(),
    ] {
        assert!(r.validation.passes(), "{r:?}");
    }
    let annual = Tower::new(vec![layer.aggregate_deductible(1.0).unwrap()])
        .unwrap()
        .on_grid(&n, &x, 128)
        .unwrap();
    assert!(annual.ceded_reports[0].validation.passes());
    assert!(annual.total_ceded.is_some());
    assert!(annual.total_ceded_report.is_none());
    assert!(annual.stage_ceded_reports[0].is_none());
    assert!(annual.net_report.is_none());
}

#[test]
fn rounding_a_layer_and_bucketing_events_are_checked_against_the_original_laws() {
    use prospicio_aggregate::cat::{EltBucketing, EventLossTable};
    let n = Poisson::new(1.0).unwrap();
    let severity = Grid::new(1.0, vec![0.5, 0.5]).unwrap();
    let t = Tower::new(vec![Layer::xol("half", 0.5, 0.0).unwrap()])
        .unwrap()
        .on_grid(&n, &severity, 128)
        .unwrap();
    assert!(!t.on_points);
    assert!(
        t.ceded_reports[0]
            .validation
            .flags
            .contains(&ValidationFlag::SeverityCv)
    );
    let elt = EventLossTable::new(
        &[0.5, 0.25],
        &[11.0, 23.0],
        &[0.0; 2],
        &[0.0; 2],
        &[100.0; 2],
    )
    .unwrap();
    let (_, r, _) = elt
        .aggregate_grid(10.0, 128, EltBucketing::Nearest)
        .unwrap();
    assert!(r.validation.flags.contains(&ValidationFlag::SeverityMean));
    let (_, exact, _) = elt.aggregate_grid(1.0, 512, EltBucketing::Nearest).unwrap();
    assert!(exact.validation.passes());
}

#[test]
fn event_layer_reference_mixes_exact_atoms_and_beta_rows_before_bucketing() {
    use prospicio_aggregate::EventLossTable;
    // Equal rates. A point at 8 pays 4, a uniform on [0,10] pays
    // min((X-2)+, 4). Its kth moment is 0.4 * 4^k * (1 + 1/(k+1)).
    let elt = EventLossTable::new(
        &[0.2, 0.2],
        &[8.0, 5.0],
        &[0.0, 10.0 / 12.0_f64.sqrt()],
        &[0.0; 2],
        &[10.0; 2],
    )
    .unwrap();
    for (k, x) in (1..=3).zip(elt.occurrence_moments(4.0, 2.0).unwrap()) {
        let expected = 4.0_f64.powi(k) * (0.7 + 0.2 / f64::from(k + 1));
        assert!((x - expected).abs() < 1e-9, "{k}: {x} vs {expected}");
    }
    assert!(elt.occurrence_moments(-1.0, 2.0).is_err());
    assert!(elt.occurrence_moments(4.0, -1.0).is_err());
}
