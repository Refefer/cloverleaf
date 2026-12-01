//! Personalised PageRank lists: each node's top-k other nodes by random walks with restart, the
//! lists Embedding Propagation's listwise losses ([`crate::algos::ep::loss::ListwiseLoss`]) train
//! on.
use std::fmt::Write;

use float_ord::FloatOrd;
use rayon::prelude::*;

use crate::algos::rwr::RWR;
use crate::algos::utils::Sample;
use crate::sampler::Weighted;
use crate::graph::{Graph as CGraph, CDFGraph, NodeID};
use crate::progress::CLProgressBar;
use crate::error::Error;
use crate::named_graph::NamedGraph;
use crate::vocab::Vocab;

/// Settings for a set of PPR lists ([`ppr_lists_named`]).
#[derive(Clone,Copy,Debug,PartialEq)]
pub struct PprListOptions {
    /// List length.
    pub k: usize,
    /// Random walks per node.
    pub walks: usize,
    /// A restart probability (below 1) or a fixed walk length.
    pub steps: Sample,
    /// The popularity discount: scores / degree^beta.
    pub beta: f32,
    /// Weights are score^compression, normalised.
    pub compression: f32,
    /// Keep only nodes of a different type from the start node.
    pub other_type_only: bool
}

impl PprListOptions {
    /// `k`-long lists from `walks` walks per node of `steps` steps, with the defaults: beta 0.8,
    /// compression 1 and every node type.
    pub fn new(k: usize, walks: usize, steps: Sample) -> Self {
        PprListOptions { k, walks, steps, beta: 0.8, compression: 1., other_type_only: false }
    }

    /// Checks the lists can be built: at least one walk and one entry, and a finite beta and
    /// compression.
    pub fn validate(&self) -> Result<(), Error> {
        if self.walks == 0 || self.k == 0 {
            return Err(Error::InvalidArgument(format!(
                "walks and k must be positive, got {} and {}", self.walks, self.k)))
        }
        if !(self.beta.is_finite() && self.compression.is_finite()) {
            return Err(Error::InvalidArgument(format!(
                "beta and compression must be finite, got {} and {}", self.beta, self.compression)))
        }
        Ok(())
    }
}

/// [`ppr_lists`] over a named graph: every node's top-k PPR list, in node id order.
pub fn ppr_lists_named(graph: &NamedGraph, opts: &PprListOptions, seed: u64, indicator: bool) -> Result<WalkLibrary, Error> {
    ppr_lists_typed(graph.graph(), Some(graph.vocab()), opts, seed, indicator)
}

/// [`ppr_lists`] with `opts`.  `other_type_only` needs the nodes' types, from `vocab`.
pub(crate) fn ppr_lists_typed<G: CGraph + CDFGraph + Send + Sync>(
    graph: &G,
    vocab: Option<&Vocab>,
    opts: &PprListOptions,
    seed: u64,
    indicator: bool
) -> Result<WalkLibrary, Error> {
    opts.validate()?;
    let types = match (opts.other_type_only, vocab) {
        (true, None) => return Err(Error::InvalidArgument(
            "other_type_only needs node types: use a NamedGraph".into())),
        (true, Some(vocab)) => Some(vocab),
        (false, _) => None
    };
    let keep = |node: NodeID, other: NodeID| {
        types.map(|v| v.get_node_type(node) != v.get_node_type(other)).unwrap_or(true)
    };
    Ok(ppr_lists(graph, opts.steps, opts.walks, opts.beta, opts.k, opts.compression,
                 seed, keep, indicator))
}

/// Each node's top-k personalised PageRank list, estimated with `walks` random walks with
/// restart (see [`RWR`]) that follow edges in proportion to their weight.  The node itself, and
/// any node `keep(node, other)` rejects, are left out; the rest are weighted score^compression
/// and normalised to sum to 1.
pub fn ppr_lists<G: CGraph + CDFGraph + Send + Sync>(
    graph: &G,
    steps: Sample,
    walks: usize,
    beta: f32,
    k: usize,
    compression: f32,
    seed: u64,
    keep: impl Fn(NodeID, NodeID) -> bool + Sync,
    indicator: bool
) -> WalkLibrary {
    let mut walk_lib = WalkLibrary::new(graph.len(), k);
    let rwr = RWR { steps, walks, beta, single_threaded: false, seed: seed + 13 };

    let pb = CLProgressBar::new(graph.len() as u64, indicator);
    pb.update_message(|msg| write!(msg, "Computing random walks...").unwrap());
    let idxs = (0..graph.len()).collect::<Vec<_>>();
    idxs.chunks(1024).for_each(|node_ids| {
        let groups: Vec<_> = node_ids.par_iter().map(|node_id| {
            let mut nodes = Vec::with_capacity(k);
            let mut weights = Vec::with_capacity(k);

            let mut scores: Vec<_> = rwr.sample(graph, &Weighted, *node_id).into_iter().collect();
            // Ties broken by node id, so the lists don't depend on hash map order.
            scores.sort_by_key(|(n, v)| (FloatOrd(-*v), *n));
            scores.into_iter()
                .filter(|(n, _v)| n != node_id && keep(*node_id, *n))
                .map(|(n, v)| (n, v.powf(compression)))
                .take(k)
                .for_each(|(n, v)| {
                    nodes.push(n);
                    weights.push(v);
                });

            let sum = weights.iter().sum::<f32>();
            weights.iter_mut().for_each(|v| *v /= sum);
            pb.inc(1);
            (*node_id, nodes, weights)
        }).collect();

        groups.into_iter().for_each(|(node_id, nodes, weights)| {
            walk_lib.set(node_id, &nodes, &weights);
        });
    });
    pb.finish();
    walk_lib
}

/// Each node's top-k personalised PageRank list, as [`ppr_lists`] builds it.
pub struct WalkLibrary {
    k: usize,
    nodes: Vec<NodeID>,
    weights: Vec<f32>,
    lens: Vec<usize>
}

impl WalkLibrary {
    fn new(num_nodes: usize, k: usize) -> Self {
        let nodes = vec![0; num_nodes * k];
        let weights = vec![0f32; num_nodes * k];
        let lens = vec![0; num_nodes];
        WalkLibrary { k, nodes, weights, lens }
    }

    fn set(&mut self, node_id: NodeID, nodes: &[NodeID], weights: &[f32]) {
        let offset = node_id * self.k;
        self.lens[node_id] = weights.len().min(self.k); 
        nodes.iter().zip(weights.iter()).take(self.k).enumerate()
            .for_each(|(i, (ni, wi))| {
                let idx = offset + i;
                self.nodes[idx] = *ni;
                self.weights[idx] = *wi;
            });
    }

    /// The list length.
    pub fn k(&self) -> usize { self.k }

    /// Every node's list, flattened: node `v`'s is entries `v * k .. (v + 1) * k`, padded with
    /// node 0 at weight 0.
    pub fn into_parts(self) -> (Vec<NodeID>, Vec<f32>) { (self.nodes, self.weights) }

    pub fn get(&self, node_id: NodeID) -> (&[NodeID], &[f32]) {
        let offset: usize = node_id * self.k;
        let len = self.lens[node_id];
        let ns = &self.nodes[offset..(offset+len)];
        let ws = &self.weights[offset..(offset+len)];
        (ns, ws)
    }
}

#[cfg(test)]
mod ppr_list_tests {
    use super::*;

    #[test]
    fn test_walk_library() {
        let mut walk_lib = WalkLibrary::new(10, 5);
        let (ns, ws) = walk_lib.get(3);
        assert_eq!(ns, vec![0;0]);
        assert_eq!(ws, vec![0.;0]);

        walk_lib.set(3, &[1, 2], &[1., 2.]);
        let (ns, ws) = walk_lib.get(3);
        assert_eq!(ns, &[1, 2]);
        assert_eq!(ws, &[1., 2.]);
    }

    /// Named PPR lists check their sizes, and can keep only the other node type.
    #[test]
    fn test_ppr_lists_named() {
        use crate::named_graph::NamedGraph;
        use crate::vocab::Vocab;
        use crate::graph::{CSR, CumCSR};
        use std::sync::Arc;
        let mut vocab = Vocab::new();
        for (t, n) in [("q", "a"), ("p", "x"), ("q", "b"), ("p", "y")] { vocab.get_or_insert(t, n); }
        let edges = vec![(0, 1, 1.), (1, 0, 1.), (2, 1, 1.), (1, 2, 1.), (2, 3, 1.), (3, 2, 1.)];
        let graph = NamedGraph::new(Arc::new(vocab), Arc::new(CumCSR::convert(CSR::construct_from_edges(edges, false)))).unwrap();
        let steps = Sample::steps(0.5).unwrap();
        assert!(ppr_lists_named(&graph, &PprListOptions::new(0, 10, steps), 1, false).is_err());
        assert!(ppr_lists_named(&graph, &PprListOptions::new(2, 0, steps), 1, false).is_err());
        let opts = PprListOptions { other_type_only: true, ..PprListOptions::new(3, 200, steps) };
        // Without node types there is nothing to tell the types apart by.
        assert!(ppr_lists_typed(graph.graph(), None, &opts, 1, false).is_err());
        let (nodes, weights) = ppr_lists_named(&graph, &opts, crate::DEFAULT_SEED, false).unwrap().into_parts();
        let types = [0, 1, 0, 1];
        for v in 0..4 {
            for (u, w) in nodes[v * 3..v * 3 + 3].iter().zip(&weights[v * 3..v * 3 + 3]) {
                if *w > 0. { assert_ne!(types[*u], types[v], "node {} kept {}", v, u); }
            }
        }
    }
}
