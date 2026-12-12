//! Liu and Verrall Tables 4 and 9, the ordinary chain ladder controls.
//!
//! Passing one column twice makes every observed ratio one. Both Munich
//! slopes vanish. Here the link refits can be integrated exactly, including
//! their shared effect on different origins. See decision 39 and #1275.
use prospicio_prob::Distribution;
use prospicio_reserving::{MunichBootstrap, Triangle};
use prospicio_validation::triangle_columns;

const LAST_SIGMA: f64 = 0.1;

// The public model holds the single-ratio factor fixed. The remaining
// two settings are counterfactual controls for Table 4 only.
#[derive(Clone, Copy)]
pub(super) enum LastFactor {
    Fixed,
    Donor,
    Standardised,
}

struct Link {
    mean: f64,
    variance: f64,
    mean_sigma_sq: f64,
}

// Use the published observations alone. Neither the fitted ages nor the
// residual pool here comes from the bootstrap being checked.
fn links(t: &Triangle, sigma: f64, last: LastFactor) -> Vec<Link> {
    let mut donors = Vec::new();
    let mut ages = Vec::new();
    for k in 0..t.development().len() - 1 {
        let pairs: Vec<_> = (0..t.origins().len())
            .filter_map(|o| Some((t.get(0, 0, o, k)?, t.get(0, 0, o, k + 1)?)))
            .collect();
        let n = pairs.len() as f64;
        let d = pairs.iter().map(|&(x, _)| x).sum::<f64>();
        let b = pairs.iter().map(|&(x, _)| x.sqrt()).sum::<f64>();
        let f = pairs.iter().map(|&(_, y)| y).sum::<f64>() / d;
        let mut sigma_sq = 0.;
        if n > 1. {
            let errors = pairs.iter().map(|&(x, y)| (y - f * x) / x.sqrt());
            sigma_sq = errors.clone().map(|e| e * e).sum::<f64>() / (n - 1.);
            let scale = (n / ((n - 1.) * sigma_sq)).sqrt();
            donors.extend(errors.map(|e| e * scale));
        }
        ages.push((n, d, b, f, sigma_sq));
    }
    let n = t.origins().len();
    assert_eq!(donors.len(), n * (n - 1) / 2 - 1);
    let mu = donors.iter().sum::<f64>() / donors.len() as f64;
    let v = donors.iter().map(|r| (r - mu).powi(2)).sum::<f64>() / donors.len() as f64;
    ages.into_iter()
        .map(|(n, d, b, f, s2)| {
            if n == 1. {
                // One observed link with exposure d. A single extra draw
                // would change the shared factor by sigma * r* / sqrt(d).
                let (shift, variance) = match last {
                    LastFactor::Fixed => (0., 0.),
                    LastFactor::Donor => (mu, v),
                    LastFactor::Standardised => (0., 1.),
                };
                return Link {
                    mean: f + sigma * shift / d.sqrt(),
                    variance: sigma.powi(2) * variance / d,
                    mean_sigma_sq: sigma.powi(2),
                };
            }
            // F* = f + sigma sum(sqrt(x) r*) / d. The weighted residual
            // sum of squares removes the projection along sqrt(x).
            Link {
                mean: f + s2.sqrt() * mu * b / d,
                variance: s2 * v / d,
                mean_sigma_sq: s2 * (v + mu.powi(2) * (n - b * b / d) / (n - 1.)),
            }
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
pub(super) struct Moments {
    pub(super) mean: f64,
    pub(super) low: f64,
    pub(super) high: f64,
}

impl Moments {
    // E|X| lies between |E X| and sqrt(E X²). This applies even if the
    // normal process draws a negative cumulative value.
    fn abs_bounds(self) -> (f64, f64) {
        (self.mean.abs(), (self.mean.powi(2) + self.high).sqrt())
    }

    fn advance(&mut self, link: &Link, (lo, hi): (f64, f64)) {
        let second = link.variance + link.mean.powi(2);
        let parameter = link.variance * self.mean.powi(2);
        self.low = second * self.low + parameter + link.mean_sigma_sq * lo;
        self.high = second * self.high + parameter + link.mean_sigma_sq * hi;
        self.mean *= link.mean;
    }
}

pub(super) fn controls(t: &Triangle, sigma: f64, last: LastFactor) -> (Vec<Moments>, f64) {
    let links = links(t, sigma, last);
    let n = t.origins().len();
    assert_eq!(links.len() + 1, n);
    let latest: Vec<_> = (0..n).map(|o| t.get(0, 0, o, n - 1 - o).unwrap()).collect();
    // Retain only the youngest year's first process shock and propagate
    // it at the later mean factors. E(F*²) >= E(F*)² at each later step.
    let first = (latest[n - 1] * links[0].mean_sigma_sq).sqrt()
        * links[1..].iter().map(|l| l.mean).product::<f64>();
    let mut rows = vec![Moments::default(); n];
    let mut total = Moments::default();
    for (k, link) in links.iter().enumerate() {
        let o = n - 1 - k;
        rows[o].mean = latest[o];
        total.mean += latest[o];
        // One common refitted factor multiplies the sum. Only the
        // independent process innovations have additive variances.
        let mut sum = (0., 0.);
        for row in &mut rows[o..] {
            let bounds = row.abs_bounds();
            sum.0 += bounds.0;
            sum.1 += bounds.1;
            row.advance(link, bounds);
        }
        total.advance(link, sum);
    }
    for (row, x) in rows.iter_mut().zip(latest).skip(1) {
        row.mean -= x;
        total.mean -= x;
    }
    rows.push(total);
    (rows, first)
}

fn interval(samples: &[f64], low: f64, high: f64, name: &str) {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let se = (samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    assert!(
        mean >= low - 6. * se && mean <= high + 6. * se,
        "{name}: {mean} (SE {se}), expected {low} to {high}"
    );
}

#[test]
fn chain_ladder_controls_match_independent_moments_and_bound_the_first_shock() {
    for column in ["paid", "incurred"] {
        let t = triangle_columns("lloyds_liu_verrall", &[column]);
        let (bounds, first) = controls(&t, LAST_SIGMA, LastFactor::Fixed);
        let n = t.origins().len();
        let total = bounds[n];
        if column == "incurred" {
            // Table 9 prints 1963 for 2010 and 2305 in total. These
            // comparisons concern population SDs under our assumptions.
            assert!((first - 2089.489).abs() < 0.0005 && first > 1963.);
            assert!((total.low.sqrt() - 2519.322).abs() < 0.0005);
            assert!((total.high.sqrt() - 2520.894).abs() < 0.0005);
        } else {
            assert!((total.low.sqrt() - 2284.113).abs() < 0.0005);
            assert!((total.high.sqrt() - 2286.881).abs() < 0.0005);
        }
        check_public_fit(&t, column, LAST_SIGMA, &bounds);
    }
}

pub(super) fn check_public_fit(t: &Triangle, column: &str, sigma: f64, bounds: &[Moments]) {
    const SIMS: usize = 1024;
    let n = t.origins().len();
    let mut results = vec![(Vec::new(), Vec::new()); n + 1];
    for batch in 0..24 {
        let model = MunichBootstrap {
            n_sims: SIMS,
            seed: 127550 + batch,
            cell_levels: vec![],
            ..Default::default()
        };
        let fit = model
            .fit_with_terminal_sigmas(t, column, column, [sigma; 2])
            .unwrap();
        let d = if column == "paid" {
            &fit.reserves_paid
        } else {
            &fit.reserves_incurred
        };
        for (o, (means, vars)) in results.iter_mut().enumerate().skip(1) {
            let dist = if o == n {
                d.total()
            } else {
                &d.marginal(&d.components()[o]).unwrap()
            };
            means.push(dist.mean());
            vars.push(dist.std_dev().powi(2) * SIMS as f64 / (SIMS - 1) as f64);
        }
    }
    for (o, (means, vars)) in results.iter().enumerate().skip(1) {
        let b = bounds[o];
        let name = if o == n {
            format!("{column} total")
        } else {
            format!("{column} {}", t.origins()[o])
        };
        interval(means, b.mean, b.mean, &name);
        interval(vars, b.low, b.high, &name);
    }
}
