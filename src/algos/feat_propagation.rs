/// This defines a simple method for propagating features between nodes with features and nodes
/// without features.  It uses a simple sum, filtering method to select discrete features.  This
/// can be helpful when we want to learn smoother embeddings constrained by features instead of
/// learning anonymous node embeddings.
use hashbrown::HashMap;
use float_ord::FloatOrd;

use crate::graph::Graph;
use crate::feature_store::FeatureStore;
use crate::bitset::BitSet;

/// Normalised weight a feature must exceed to propagate, when the Python bindings aren't told:
/// any feature does.
pub const DEFAULT_THRESHOLD: f32 = 0.;

/// Passes the Python bindings run when not told otherwise.
pub const DEFAULT_MAX_ITERS: usize = 20;

/// Propagates features into a feature store.
pub fn propagate_features(
    // Graph to guide propagation with
    graph: &(impl Graph + Send + Sync),
    
    // Feature Store to propagate from and to
    features: &mut FeatureStore,

    // Number of passes to propagate
    max_iters: usize,

    // Max Number of features to propagate to each node
    k: usize,

    // features that fall under this threshold will be filtered out
    threshold: f32
) {
    let mut is_propagated = BitSet::new(features.num_nodes());
    // We use is_propagated to check if a features has been fully
    // propagated.
    for (i, feats) in features.iter().enumerate() {
        if feats.len() > 0 {
            is_propagated.set_bit(i);
        }
    }

    for _iter in 0..max_iters {
        let mut working_map = HashMap::new();
        let mut working_vec = Vec::new();
        let mut is_done = true;
        for node_id in 0..features.num_nodes() {
            if is_propagated.is_set(node_id) { continue }

            let (edges, weights) = graph.get_edges(node_id);
            working_map.clear();
            let mut all_propagated = true;
            
            // Reconstructs the probability distribution
            // TODO: Replace with CDFtoP struct
            let wit = weights.iter().scan(0f32, |state, &w| {
                let p_x = w - *state;
                *state = w;
                Some(p_x)
            });

            for (edge, weight) in edges.iter().zip(wit) {
                let feats = features.get_features(*edge);
                
                // If all the constituent nodes are propagated, we consider this
                // propagated.
                all_propagated &= feats.len() > 0;
                for feat in feats.into_iter() {
                    let e = working_map.entry(*feat).or_insert(0.);
                    *e += weight;
                }
            }

            // L2norm the features
            working_vec.clear();
            working_vec.extend(working_map.drain());
            // Heaviest first; features of equal weight by id, so the result doesn't depend on the
            // map's iteration order.
            working_vec.sort_by_key(|(f, w)| (FloatOrd(-*w), *f));
            let norm = working_vec.iter()
                .map(|(_, w)| w.powf(2.))
                .sum::<f32>().sqrt();

            // Take the best K features after thresholding
            let top_k = working_vec.drain(..)
                .filter(|(_, w)| *w / norm > threshold)
                .take(k)
                .map(|(f, _)| f);

            // Update the feature store with the new features
            features.set_features_raw(node_id, top_k);
            if all_propagated { 
                is_propagated.set_bit(node_id) 
            } else {
                is_done = false;
            }
        }
        if is_done {
            break
        }
    }
}

#[cfg(test)]
mod pf_tests {
    use super::*;
    use crate::graph::{CSR, CumCSR};

    /// Re-propagating a node across iterations must replace its features, not append to them.
    #[test]
    fn test_propagation_does_not_duplicate_features() {
        // Chain 0 - 1 - 2; only node 0 starts with a feature.
        let edges = vec![(0, 1, 1.), (1, 0, 1.), (1, 2, 1.), (2, 1, 1.)];
        let graph = CumCSR::convert(CSR::construct_from_edges(edges, false));
        let mut fs = FeatureStore::new(3);
        fs.set_features(0, [("f", "a")].into_iter());

        propagate_features(&graph, &mut fs, 3, 5, 0.0);

        for node in 0..3 {
            assert_eq!(fs.get_features(node), &[0], "node {}", node);
        }
    }
}
