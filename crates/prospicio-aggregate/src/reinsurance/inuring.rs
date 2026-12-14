//! Compile pairwise inuring orders once. The hot path reads only indices.

use super::{Error, Layer, Result, Tower};
use std::collections::{BTreeSet, HashMap};

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Graph {
    /// The named edges in tower order, including redundant direct edges.
    edges: Vec<(usize, usize)>,
    /// For a full sequence of stages use the original arithmetic throughout.
    ancestors: Option<Vec<Vec<usize>>>,
}

impl Tower {
    /// A directed acyclic inuring order. Every pair `(X, A)` means that X
    /// inures to A. Each layer sees the gross losses less its direct and
    /// indirect predecessors' cessions, once per predecessor and per event.
    /// Other layers leave its input alone. Layers with no predecessors see
    /// gross. Overlapping independent layers can together pay more than gross.
    ///
    /// Layers are returned by depth, retaining their input order within
    /// each depth. A full sequence of stages uses [`Tower::inuring`] exactly.
    /// An empty list of edges is a single stage. Unknown names, repeated
    /// edges, cycles and invalid layers are errors. A top-and-drop layer
    /// and its underlying layer must see the same losses.
    ///
    /// ```
    /// use prospicio_aggregate::{Layer, Tower};
    /// let share = |name, p| Layer::quota_share(name, p).unwrap();
    /// let tower = Tower::inuring_graph(
    ///     vec![share("X", 0.5), share("Y", 0.25), share("A", 0.1), share("B", 0.1)],
    ///     vec![("X".into(), "A".into()), ("Y".into(), "B".into())],
    /// ).unwrap();
    /// assert_eq!(tower.ceded(&[100.0]), [50.0, 25.0, 5.0, 7.5]);
    /// ```
    pub fn inuring_graph(layers: Vec<Layer>, inures_to: Vec<(String, String)>) -> Result<Self> {
        let n = layers.len();
        let mut names = HashMap::new();
        for (i, layer) in layers.iter().enumerate() {
            if names.insert(layer.name.as_str(), i).is_some() {
                return Err(Error::Data(format!("repeated layer name {:?}", layer.name)));
            }
        }
        let index = |name: &String| {
            names
                .get(name.as_str())
                .copied()
                .ok_or_else(|| Error::Data(format!("unknown layer {name:?} in inuring order")))
        };
        let mut outgoing = vec![Vec::new(); n];
        let mut pending = vec![0usize; n];
        let mut edges = BTreeSet::new();
        for (from, to) in inures_to {
            let (x, y) = (index(&from)?, index(&to)?);
            if !edges.insert((x, y)) {
                return Err(Error::Data(format!(
                    "repeated inuring edge {from:?} to {to:?}"
                )));
            }
            outgoing[x].push(y);
            pending[y] += 1;
        }
        let mut depth = vec![0usize; n];
        let mut ready: Vec<_> = (0..n).filter(|&i| pending[i] == 0).collect();
        while let Some(x) = ready.pop() {
            for &y in &outgoing[x] {
                depth[y] = depth[y].max(depth[x] + 1);
                pending[y] -= 1;
                if pending[y] == 0 {
                    ready.push(y);
                }
            }
        }
        if let Some(i) = pending.iter().position(|&p| p != 0) {
            return Err(Error::Data(format!(
                "cycle in inuring order blocks layer {:?}",
                layers[i].name
            )));
        }
        let mut stages = vec![Vec::new(); depth.iter().max().map_or(0, |d| d + 1)];
        for (i, layer) in layers.into_iter().enumerate() {
            stages[depth[i]].push(layer);
        }
        // Every pair of neighbours in consecutive stages must be linked
        // for a staged order. Longer direct edges do not affect this test.
        let adjacent = edges
            .iter()
            .filter(|&&(x, y)| depth[x] + 1 == depth[y])
            .count();
        let staged = adjacent
            == stages
                .windows(2)
                .map(|w| w[0].len() * w[1].len())
                .sum::<usize>();
        let mut next = 0;
        let mut start: Vec<_> = stages
            .iter()
            .map(|s| {
                let i = next;
                next += s.len();
                i
            })
            .collect();
        let order: Vec<_> = depth
            .iter()
            .map(|&d| {
                start[d] += 1;
                start[d] - 1
            })
            .collect();
        let mut tower = Self::inuring(stages)?;
        let mut edges: Vec<_> = edges
            .into_iter()
            .map(|(x, y)| (order[x], order[y]))
            .collect();
        edges.sort_unstable();
        let ancestors = if staged {
            None
        } else {
            let mut prior = vec![BTreeSet::new(); n];
            // Sorted by source in topological order. A predecessor reached
            // over both arms of a diamond is subtracted just once.
            for &(x, y) in &edges {
                let (before, after) = prior.split_at_mut(y);
                after[0].insert(x);
                after[0].extend(&before[x]);
            }
            for (i, layer) in tower.layers.iter().enumerate() {
                if let Some(d) = &layer.drop_down {
                    let u = tower
                        .layers
                        .iter()
                        .position(|l| l.name == d.underlying)
                        .expect("inuring checks the underlying layer");
                    if prior[u] != prior[i] {
                        return Err(Error::Data(format!(
                            "layer {:?} and its underlying layer must have the same inuring predecessors",
                            layer.name
                        )));
                    }
                }
            }
            Some(
                prior
                    .into_iter()
                    .map(|set| set.into_iter().collect())
                    .collect(),
            )
        };
        tower.graph = Some(Graph { edges, ancestors });
        Ok(tower)
    }

    /// Direct pairs in tower order. `None` for a tower built by stages.
    pub fn inures_to(&self) -> Option<Vec<(&str, &str)>> {
        self.graph.as_ref().map(|graph| {
            graph
                .edges
                .iter()
                .map(|&(x, y)| (self.layers[x].name.as_str(), self.layers[y].name.as_str()))
                .collect()
        })
    }

    pub(crate) fn predecessors(&self) -> Option<&[Vec<usize>]> {
        self.graph.as_ref()?.ancestors.as_deref()
    }

    /// Input to layer `at` and the sum ceded before it. For `at == len`
    /// these are net and total ceded. Keep the cession itself for small
    /// payments that could disappear in the subtraction from gross.
    pub(crate) fn graph_occurrence(
        &self,
        loss: f64,
        prior: &[Vec<usize>],
        at: usize,
    ) -> (f64, f64) {
        let seen = |from: &[usize], paid: &[f64]| from.iter().fold(loss, |x, &i| x - paid[i]);
        let mut paid = Vec::with_capacity(at);
        for (layer, from) in self.layers.iter().zip(prior).take(at) {
            paid.push(layer.share * layer.recovery(seen(from, &paid)));
        }
        let total: f64 = paid.iter().sum();
        (
            prior.get(at).map_or(loss - total, |from| seen(from, &paid)),
            total,
        )
    }
}
