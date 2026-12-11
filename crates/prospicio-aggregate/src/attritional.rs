//! Attritional losses by class of business (#1344): each class's loss is
//! its premium times a loss ratio with a given distribution, and the
//! classes are simulated together into one labelled column each.
//!
//! [`attritional_losses`] adds the labels and the provenance to what the
//! library already does: a class's loss is the loss ratio scaled by the
//! premium ([`Affine`]), and the classes are drawn by [`copula::simulate`],
//! so the draws are those of that function on the same marginals. The
//! result is what
//! [`EventSet::with_aggregate_part`](crate::EventSet::with_aggregate_part)
//! takes, one column per class, and what
//! `prospicio_pricing::cashflow::PatternDraws::from_classes` turns into the
//! paid pattern of each simulation when the classes pay at different
//! speeds. See `docs/design/aggregate.md`, "Attritional losses by class".

use prospicio_core::{Error, Result, StreamRng};
use prospicio_prob::copula::{self, Copula};
use prospicio_prob::provenance::InputHasher;
use prospicio_prob::{
    Affine, ComponentKey, Distribution, KeyValue, PredictiveDistribution, Provenance, SeverityDist,
};

/// The label dimension of [`attritional_losses`]' result.
const CLASS_DIM: &str = "class";

/// One class of attritional business: its premium and the distribution of
/// its loss ratio, so that its loss is `premium × loss ratio`.
///
/// ```
/// use prospicio_aggregate::AttritionalClass;
/// use prospicio_prob::{Dist, Distribution, Lognormal, SeverityDist};
///
/// let ratio = Lognormal::from_mean_cv(0.6, 0.1).unwrap();
/// let ratio = SeverityDist::try_from(Dist::from(ratio)).unwrap();
/// let motor = AttritionalClass::new("motor", 500.0, ratio).unwrap();
/// assert!((motor.loss().mean() - 300.0).abs() < 1e-9);
/// ```
#[derive(Debug, Clone)]
pub struct AttritionalClass {
    name: String,
    premium: f64,
    loss_ratio: SeverityDist,
}

impl AttritionalClass {
    /// A class named `name` with premium `premium`, finite and positive,
    /// and loss ratio distributed as `loss_ratio`, which cannot be negative
    /// ([`Distribution::require_non_negative`]). The name is the class's
    /// label in the simulated losses and must not be empty.
    pub fn new(name: impl Into<String>, premium: f64, loss_ratio: SeverityDist) -> Result<Self> {
        let name = name.into();
        if name.is_empty() {
            return Err(Error::Data("a class needs a name".into()));
        }
        loss_ratio.require_non_negative("loss_ratio")?;
        if !(premium.is_finite() && premium > 0.0) {
            return Err(Error::InvalidParameter {
                name: "premium",
                value: premium,
                reason: "must be finite and positive",
            });
        }
        Ok(Self {
            name,
            premium,
            loss_ratio,
        })
    }

    /// The class's name, its label in the simulated losses.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The premium.
    pub fn premium(&self) -> f64 {
        self.premium
    }

    /// The distribution of the loss ratio.
    pub fn loss_ratio(&self) -> &SeverityDist {
        &self.loss_ratio
    }

    /// The distribution of the class's loss, `premium × loss ratio`: the
    /// loss ratio scaled by the premium, with no shift.
    pub fn loss(&self) -> Affine {
        Affine::new(self.loss_ratio.clone(), self.premium, 0.0)
            .expect("the premium and the loss ratio were checked by `new`")
    }

    /// The loss ratio as text: its JSON document, or its family's name
    /// when it has none (a `Custom`, a function in the caller's language).
    fn loss_ratio_text(&self) -> String {
        let dist = self.loss_ratio.dist();
        dist.to_json().unwrap_or_else(|_| dist.family().to_string())
    }
}

/// Independent uniforms, one per class in order: what
/// [`attritional_losses`] passes to `copula::simulate` when no copula is
/// given.
struct Independent(usize);

impl Copula for Independent {
    fn dim(&self) -> usize {
        self.0
    }

    fn sample(&self, rng: &mut StreamRng, u: &mut [f64]) {
        for x in u {
            *x = rng.next_open01();
        }
    }
}

/// Simulated attritional losses, one column per class in the order of
/// `classes`, labelled by the class names on the dimension `"class"`.
///
/// Simulation `i` draws its uniforms from `copula` with
/// `StreamRng::new(seed, i)` and sets each class's loss to the quantile of
/// its scaled loss ratio ([`AttritionalClass::loss`]) at its uniform: the
/// result's draws are those of [`copula::simulate`] on the same marginals,
/// bit for bit. With `copula` `None` the classes are independent:
/// simulation `i` takes one uniform per class, in order, from its stream
/// (`rng.next_open01()`), so a single class is the scaled loss ratio
/// sampled by inverse transform.
///
/// The provenance has the model `"attritional_losses"`, a parameter
/// `class:<name>` for each class (its premium and its loss ratio's JSON
/// document, or the family's name for a `Custom`), the parameter `copula`,
/// the random number seed and a hash of the same inputs. The copula enters
/// the record and the hash as `"independent"` or as its JSON document
/// ([`Copula::document`]), which has its family and parameters (a vine's
/// has its structure and pair copulas). A copula without a document (a
/// caller's own type, a nested tree too deep to save) enters as
/// `"dimension d"` only: two runs that differ only in such a copula's
/// parameters have the same hash.
///
/// Fails if there is no class, two classes share a name, or `copula` does
/// not have one dimension per class.
///
/// ```
/// use prospicio_aggregate::{AttritionalClass, attritional_losses};
/// use prospicio_prob::copula::GaussianCopula;
/// use prospicio_prob::{Dist, Distribution, KeyValue, Lognormal, SeverityDist};
///
/// let ratio = |mean, cv| {
///     SeverityDist::try_from(Dist::from(Lognormal::from_mean_cv(mean, cv).unwrap())).unwrap()
/// };
/// let classes = [
///     AttritionalClass::new("motor", 500.0, ratio(0.6, 0.1)).unwrap(),
///     AttritionalClass::new("property", 200.0, ratio(0.5, 0.3)).unwrap(),
/// ];
/// let copula = GaussianCopula::new(&[1.0, 0.4, 0.4, 1.0], 2).unwrap();
/// let losses = attritional_losses(&classes, Some(&copula), 10_000, 42).unwrap();
/// assert_eq!(losses.dims(), ["class"]);
/// assert_eq!(losses.components()[1], [KeyValue::from("property")]);
/// assert!((losses.mean() - 400.0).abs() < 4.0);
/// ```
pub fn attritional_losses(
    classes: &[AttritionalClass],
    copula: Option<&dyn Copula>,
    n_sims: usize,
    seed: u64,
) -> Result<PredictiveDistribution> {
    if classes.is_empty() {
        return Err(Error::Data("at least one class is needed".into()));
    }
    for (k, class) in classes.iter().enumerate() {
        if classes[..k].iter().any(|c| c.name == class.name) {
            return Err(Error::Data(format!(
                "two classes are named {:?}; a class's name is its label",
                class.name
            )));
        }
    }
    if let Some(c) = copula
        && c.dim() != classes.len()
    {
        return Err(Error::Data(format!(
            "a copula of dimension {} for {} classes; it needs one dimension per class",
            c.dim(),
            classes.len()
        )));
    }

    let copula_text = match copula {
        None => "independent".to_string(),
        Some(c) => c
            .document()
            .unwrap_or_else(|| format!("dimension {}", c.dim())),
    };
    let mut hasher = InputHasher::new();
    hasher
        .str("attritional_losses")
        .u64(classes.len() as u64)
        .str(&copula_text);
    let mut provenance = Provenance::new("attritional_losses")
        .version("prospicio-aggregate", env!("CARGO_PKG_VERSION"));
    for class in classes {
        let ratio = class.loss_ratio_text();
        hasher.str(&class.name).f64s(&[class.premium]).str(&ratio);
        provenance = provenance.param(
            format!("class:{}", class.name),
            format!("premium {}, loss ratio {ratio}", class.premium),
        );
    }
    let provenance = provenance
        .param("copula", copula_text)
        .input_hash(hasher.finish());

    let losses: Vec<Affine> = classes.iter().map(AttritionalClass::loss).collect();
    let marginals: Vec<&(dyn Distribution + Sync)> = losses
        .iter()
        .map(|l| l as &(dyn Distribution + Sync))
        .collect();
    let components: Vec<ComponentKey> = classes
        .iter()
        .map(|c| vec![KeyValue::from(c.name.as_str())])
        .collect();
    let independent = Independent(classes.len());
    copula::simulate(
        copula.unwrap_or(&independent),
        &marginals,
        vec![CLASS_DIM.into()],
        components,
        n_sims,
        seed,
        provenance,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use prospicio_prob::copula::{
        Archimedean, ArchimedeanCopula, GaussianCopula, NestedArchimedeanCopula, NestedNode,
        StudentTCopula,
    };
    use prospicio_prob::copula_serial::AnyCopula;
    use prospicio_prob::rvine::RVineCopula;
    use prospicio_prob::vine::{PairCopula, PairFamily, VineCopula, VineKind};
    use prospicio_prob::{Dist, Empirical, Gamma, Lognormal};

    fn ratio(mean: f64, cv: f64) -> SeverityDist {
        SeverityDist::try_from(Dist::from(Lognormal::from_mean_cv(mean, cv).unwrap())).unwrap()
    }

    fn three() -> Vec<AttritionalClass> {
        let gamma = SeverityDist::try_from(Dist::from(Gamma::new(25.0, 0.02).unwrap())).unwrap();
        vec![
            AttritionalClass::new("motor", 500.0, ratio(0.6, 0.1)).unwrap(),
            AttritionalClass::new("property", 200.0, ratio(0.5, 0.3)).unwrap(),
            AttritionalClass::new("liability", 300.0, gamma).unwrap(),
        ]
    }

    fn column(pd: &PredictiveDistribution, name: &str) -> Vec<f64> {
        pd.marginal(&vec![KeyValue::from(name)])
            .unwrap()
            .draws()
            .to_vec()
    }

    #[test]
    fn one_class_is_the_scaled_loss_ratio_by_inverse_transform() {
        let class = AttritionalClass::new("motor", 500.0, ratio(0.6, 0.1)).unwrap();
        let pd = attritional_losses(std::slice::from_ref(&class), None, 20_000, 7).unwrap();
        // The same uniforms through the scaled distribution's quantile.
        let scaled = Affine::new(ratio(0.6, 0.1), 500.0, 0.0).unwrap();
        let direct = PredictiveDistribution::simulate(
            vec!["class".into()],
            vec![vec!["motor".into()]],
            20_000,
            7,
            Provenance::new("direct"),
            |rng, row| row[0] = scaled.quantile(rng.next_open01()).unwrap(),
        )
        .unwrap();
        assert_eq!(pd.draw_matrix(), direct.draw_matrix());
        // The mean is premium × E[ratio] = 300, with a standard error of
        // 300 × 0.1 / sqrt(20,000) = 0.21: within five of them.
        assert!((pd.mean() - 300.0).abs() < 5.0 * 0.21, "{}", pd.mean());
    }

    #[test]
    fn classes_under_a_copula_are_copula_simulate_on_the_scaled_marginals() {
        let classes = three();
        let copula =
            GaussianCopula::new(&[1.0, 0.5, 0.2, 0.5, 1.0, 0.3, 0.2, 0.3, 1.0], 3).unwrap();
        let pd = attritional_losses(&classes, Some(&copula), 5_000, 11).unwrap();
        let scaled: Vec<Affine> = classes.iter().map(AttritionalClass::loss).collect();
        let marginals: Vec<&(dyn Distribution + Sync)> = scaled
            .iter()
            .map(|a| a as &(dyn Distribution + Sync))
            .collect();
        let direct = copula::simulate(
            &copula,
            &marginals,
            vec!["class".into()],
            vec![
                vec!["motor".into()],
                vec!["property".into()],
                vec!["liability".into()],
            ],
            5_000,
            11,
            Provenance::new("direct"),
        )
        .unwrap();
        assert_eq!(pd.draw_matrix(), direct.draw_matrix());
        assert_eq!(pd.dims(), ["class"]);
        assert_eq!(pd.components(), direct.components());
        // A loss is its premium times a ratio: the Gamma class has mean
        // 300 × 25 × 0.02 = 150.
        let liability = column(&pd, "liability");
        let mean = liability.iter().sum::<f64>() / liability.len() as f64;
        assert!((mean - 150.0).abs() < 2.0, "{mean}");
    }

    #[test]
    fn the_provenance_records_the_classes_the_copula_and_the_seed() {
        let classes = three();
        let pd = attritional_losses(&classes, None, 100, 3).unwrap();
        let p = pd.provenance();
        assert_eq!(p.model, "attritional_losses");
        assert_eq!(p.seed, Some(3));
        let param = |name: &str| {
            p.parameters
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
                .unwrap()
        };
        assert!(param("class:motor").starts_with("premium 500, loss ratio {"));
        assert!(param("class:motor").contains("\"family\":\"lognormal\""));
        assert!(param("class:liability").starts_with("premium 300, "));
        assert_eq!(param("copula"), "independent");
        assert!(p.input_hash.as_deref().unwrap().starts_with("blake3:"));

        // The same inputs hash equal on any random number seed; another premium,
        // another loss ratio or a copula do not.
        let hash = |classes: &[AttritionalClass], copula: Option<&dyn Copula>| {
            attritional_losses(classes, copula, 10, 9)
                .unwrap()
                .provenance()
                .input_hash
                .clone()
        };
        assert_eq!(hash(&classes, None), p.input_hash);
        let mut dearer = classes.clone();
        dearer[0] = AttritionalClass::new("motor", 501.0, ratio(0.6, 0.1)).unwrap();
        assert_ne!(hash(&dearer, None), p.input_hash);
        let mut worse = classes.clone();
        worse[0] = AttritionalClass::new("motor", 500.0, ratio(0.61, 0.1)).unwrap();
        assert_ne!(hash(&worse, None), p.input_hash);
        let identity =
            GaussianCopula::new(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 3).unwrap();
        assert_ne!(hash(&classes, Some(&identity)), p.input_hash);
        // A class's name is in the hash too.
        let mut renamed = classes.clone();
        renamed[1] = AttritionalClass::new("fire", 200.0, ratio(0.5, 0.3)).unwrap();
        assert_ne!(hash(&renamed, None), p.input_hash);
    }

    /// A copula with no document: independent uniforms.
    struct Unnamed(usize);

    impl Copula for Unnamed {
        fn dim(&self) -> usize {
            self.0
        }

        fn sample(&self, rng: &mut StreamRng, u: &mut [f64]) {
            for x in u {
                *x = rng.next_open01();
            }
        }
    }

    #[test]
    fn the_copula_is_recorded_by_its_document() {
        let classes = three();
        let record = |copula: &dyn Copula| {
            let pd = attritional_losses(&classes, Some(copula), 10, 9).unwrap();
            let p = pd.provenance();
            assert_eq!(p.parameters.last().unwrap().0, "copula");
            (
                p.parameters.last().unwrap().1.clone(),
                p.input_hash.clone().unwrap(),
            )
        };
        let gaussian = |r: f64| GaussianCopula::new(&[1.0, r, r, r, 1.0, r, r, r, 1.0], 3).unwrap();
        // Two copulas of one family and dimension, with other draws: the
        // record is each one's document and the hashes differ.
        let (weak, strong) = (record(&gaussian(0.1)), record(&gaussian(0.9)));
        assert_eq!(weak.0, gaussian(0.1).to_json());
        assert_eq!(strong.0, gaussian(0.9).to_json());
        assert_ne!(weak.1, strong.1);
        // Another family with the same matrix is recorded by its own
        // document and hashes apart, and the enum over the copulas as the
        // copula it holds.
        let t = StudentTCopula::new(&[1.0, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 1.0], 3, 4.0);
        let t = t.unwrap();
        assert_eq!(record(&t).0, t.to_json());
        assert_ne!(record(&t).1, weak.1);
        assert_eq!(record(&AnyCopula::from(gaussian(0.1))), weak);
        let clayton = ArchimedeanCopula::new(Archimedean::Clayton, 2.0, 3).unwrap();
        assert_eq!(record(&clayton).0, clayton.to_json());
        // A nested Archimedean copula: classes 1 and 2 joined more
        // strongly than either with class 0.
        let inner = NestedNode::new(4.0, vec![1, 2], vec![]);
        let root = NestedNode::new(2.0, vec![0], vec![inner]);
        let nested = NestedArchimedeanCopula::new(Archimedean::Gumbel, root).unwrap();
        assert_eq!(record(&nested).0, nested.to_json().unwrap());
        assert_eq!(record(&AnyCopula::from(nested.clone())), record(&nested));
        // A copula without a document is recorded by its dimension: a
        // caller's own.
        assert_eq!(record(&Unnamed(3)).0, "dimension 3");
    }

    #[test]
    fn a_vine_is_recorded_by_its_document() {
        let classes = three();
        let record = |copula: &dyn Copula| {
            let pd = attritional_losses(&classes, Some(copula), 10, 9).unwrap();
            let p = pd.provenance();
            assert_eq!(p.parameters.last().unwrap().0, "copula");
            (
                p.parameters.last().unwrap().1.clone(),
                p.input_hash.clone().unwrap(),
            )
        };
        // Two D-vines that differ in one pair's parameter: each is recorded
        // by its document and the hashes differ.
        let pair = |theta: f64| PairCopula::new(PairFamily::Gumbel, theta, 0).unwrap();
        let vine = |theta: f64| {
            let pairs = vec![vec![pair(theta), pair(2.0)], vec![pair(1.5)]];
            VineCopula::new(VineKind::Drawable, vec![0, 1, 2], pairs).unwrap()
        };
        assert_eq!(record(&vine(2.0)).0, vine(2.0).to_json());
        assert_ne!(record(&vine(2.0)).1, record(&vine(3.0)).1);
        // The same vine as an R-vine has a document of its own, and the
        // enum over the copulas is recorded as the vine it holds.
        let r = RVineCopula::from(&vine(2.0));
        assert_eq!(record(&r).0, r.to_json());
        assert_ne!(record(&r).1, record(&vine(2.0)).1);
        assert_eq!(record(&AnyCopula::from(vine(2.0))), record(&vine(2.0)));
        assert_eq!(record(&AnyCopula::from(r.clone())), record(&r));
    }

    #[test]
    fn an_identity_gaussian_copula_is_independent_with_other_bits() {
        // Without a copula a class takes its uniform as drawn; a Gaussian
        // copula with the identity matrix takes it through a normal
        // quantile and back, which is the same uniform to rounding only.
        let classes = three();
        let identity =
            GaussianCopula::new(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 3).unwrap();
        let plain = attritional_losses(&classes, None, 500, 5).unwrap();
        let gaussian = attritional_losses(&classes, Some(&identity), 500, 5).unwrap();
        assert_ne!(plain.draw_matrix(), gaussian.draw_matrix());
        for (a, b) in plain.draw_matrix().iter().zip(gaussian.draw_matrix()) {
            assert!((a - b).abs() < 1e-9 * a, "{a} against {b}");
        }
    }

    #[test]
    fn a_custom_loss_ratio_is_named_by_its_family_and_keeps_its_thread() {
        // An exponential loss ratio with mean 0.6 given by its functions,
        // which must stay on the calling thread: the draws are those of
        // the same functions allowed on any thread. Each call of a
        // function notes the thread it runs on.
        use std::sync::{Arc, Mutex};
        use std::thread::{self, ThreadId};
        let custom = |parallel_safe: bool, threads: &Arc<Mutex<Vec<ThreadId>>>| {
            let note = |threads: &Arc<Mutex<Vec<ThreadId>>>| {
                let threads = Arc::clone(threads);
                move || threads.lock().unwrap().push(thread::current().id())
            };
            let (in_cdf, in_quantile) = (note(threads), note(threads));
            let cdf: prospicio_prob::custom::Callback = Arc::new(move |x: f64| {
                in_cdf();
                Ok((1.0 - (-x / 0.6).exp()).max(0.0))
            });
            let quantile: prospicio_prob::custom::Callback = Arc::new(move |p: f64| {
                in_quantile();
                Ok(-0.6 * (1.0 - p).ln())
            });
            let d = prospicio_prob::Custom::new("exponential", cdf, Some(quantile), parallel_safe);
            SeverityDist::try_from(Dist::from(d.unwrap())).unwrap()
        };
        let run = |parallel_safe: bool| {
            let threads = Arc::new(Mutex::new(Vec::new()));
            let ratio = custom(parallel_safe, &threads);
            let class = AttritionalClass::new("motor", 500.0, ratio).unwrap();
            let pd = attritional_losses(&[class], None, 2_000, 13).unwrap();
            let threads = threads.lock().unwrap().clone();
            (pd, threads)
        };
        let ((serial, threads), (parallel, elsewhere)) = (run(false), run(true));
        // One call a simulation at least, every one on this thread. The
        // functions allowed on any thread are called on the pool's, so the
        // first run is kept here and does not merely happen to be.
        assert!(threads.len() >= 2_000, "{}", threads.len());
        assert!(threads.iter().all(|&t| t == thread::current().id()));
        assert!(elsewhere.iter().any(|&t| t != thread::current().id()));
        assert_eq!(serial.draw_matrix(), parallel.draw_matrix());
        // Mean 500 × 0.6 = 300 and the same standard deviation: within
        // five standard errors, 5 × 300 / sqrt(2,000) = 33.5.
        assert!((serial.mean() - 300.0).abs() < 33.5, "{}", serial.mean());
        // No document, so the record has the family's name.
        assert_eq!(
            serial.provenance().parameters[0],
            (
                "class:motor".to_string(),
                "premium 500, loss ratio custom".to_string()
            )
        );
    }

    #[test]
    fn bad_inputs_are_refused() {
        let classes = three();
        assert!(attritional_losses(&[], None, 10, 1).is_err());
        let twice = [classes[0].clone(), classes[0].clone()];
        let err = attritional_losses(&twice, None, 10, 1).unwrap_err();
        assert!(err.to_string().contains("\"motor\""), "{err}");
        for premium in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(AttritionalClass::new("a", premium, ratio(0.6, 0.1)).is_err());
        }
        assert!(AttritionalClass::new("", 1.0, ratio(0.6, 0.1)).is_err());
        let two = GaussianCopula::new(&[1.0, 0.4, 0.4, 1.0], 2).unwrap();
        let err = attritional_losses(&classes, Some(&two), 10, 1).unwrap_err();
        assert!(
            err.to_string().contains("dimension 2 for 3 classes"),
            "{err}"
        );
        assert!(attritional_losses(&classes, None, 0, 1).is_err());
    }

    #[test]
    fn the_getters_return_what_was_given() {
        let class = AttritionalClass::new("motor", 500.0, ratio(0.6, 0.1)).unwrap();
        assert_eq!(class.name(), "motor");
        assert_eq!(class.premium(), 500.0);
        assert!((class.loss_ratio().mean() - 0.6).abs() < 1e-12);
        assert_eq!(class.loss().scale(), 500.0);
        assert_eq!(class.loss().shift(), 0.0);
    }
}
