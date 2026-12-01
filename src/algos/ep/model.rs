//! The Embedding Propagation framework parameterizes over the feature aggregator - that is, given
//! a node with a set of features, how do we combine them to product a node embedding?
//! This module defines them
use std::sync::{Arc, Mutex, RwLock};

use crate::autograd::*;
use hashbrown::HashMap;
use rand::prelude::*;

use crate::FeatureStore;
use crate::EmbeddingStore;
use crate::error::Error;
use crate::graph::{Graph as CGraph,NodeID, CDFtoP};
use crate::algos::aggregator::FeatureAggregator;
use crate::algos::grad_utils::optimizer::DenseAdam;
use crate::algos::utils::{Sample,weighted_reservoir_sample,reservoir_sample};
use super::attention::{attention_pool_dropout,AttentionVars,AttentionWeights};

/// Whether a forward pass trains, with dropout, or evaluates (validation, and the nearest
/// negatives' pool during it), without.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Train,
    Evaluate
}

/// A dropout probability, in [0, 1).  Dropout is inverted: each coordinate is kept with
/// probability 1 - p and scaled by 1 / (1 - p), so the expected value is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Dropout(f32);

impl Dropout {
    /// No dropout.
    pub const NONE: Dropout = Dropout(0f32);

    pub fn new(p: f32) -> Result<Self, Error> {
        if (0f32..1f32).contains(&p) {
            Ok(Dropout(p))
        } else {
            Err(Error::InvalidArgument(format!("dropout must be in [0, 1), got {}", p)))
        }
    }

    pub fn rate(&self) -> f32 {
        self.0
    }

    pub fn is_active(&self) -> bool {
        self.0 > 0f32
    }

    /// The dropout a pass in `mode` applies: this when training, none when evaluating.
    pub fn in_mode(self, mode: Mode) -> Dropout {
        match mode {
            Mode::Train => self,
            Mode::Evaluate => Dropout::NONE
        }
    }

    /// Fills `mask` with a fresh mask: 0 with probability p, else 1 / (1 - p).
    pub fn fill_mask(&self, mask: &mut [f32], rng: &mut impl Rng) {
        let keep = 1f32 / (1f32 - self.0);
        mask.iter_mut().for_each(|m| *m = if rng.gen::<f32>() < self.0 { 0f32 } else { keep });
    }
}

/// Main interface for model.  Needs to be threadsafe
pub trait Model: Send + Sync {

    /// What a forward pass reads besides the feature embeddings: the dropout in effect, and for
    /// attention the attention weights as autograd variables.  Made once per forward pass
    /// (`params`), so all of one node's embeddings use the same weights.
    type Params;

    /// Gets the model ready to train `dims`-wide feature embeddings: attention initialises its
    /// weights, or checks the ones it was warm-started with fit.
    fn prepare(&self, dims: usize, rng: &mut impl Rng) -> Result<(), Error>;

    /// The parameters of one forward pass.  Dropout applies only in [`Mode::Train`].
    fn params(&self, mode: Mode) -> Self::Params;

    /// Given a node, construct a node embedding from its features.
    fn construct_node_embedding<R: Rng>(
        &self,
        params: &Self::Params,
        node: NodeID,
        weight: f32,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        rng: &mut R
    ) -> (NodeCounts, ANode);

    /// Given a node, reconstruct a node from its neighborhood
    fn reconstruct_node_embedding<G: CGraph, R: Rng>(
        &self,
        params: &Self::Params,
        graph: &G,
        node: NodeID,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        rng: &mut R
    ) -> (NodeCounts, ANode);

    /// Construct multiple node embeddings - we use this for negatives, typically.
    fn construct_from_multiple_nodes<I: Iterator<Item=(NodeID, f32)>, R: Rng>(
        &self,
        params: &Self::Params,
        nodes: I,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        rng: &mut R
    ) -> (NodeCounts, ANode);

    /// The gradients of the model's own weights after a backward pass through a forward pass
    /// that used `params`, flattened; None for a model without weights or a loss that didn't
    /// reach them.
    fn dense_gradients(&self, params: &Self::Params, graph: &Graph) -> Option<Vec<f32>>;

    /// Applies summed `dense_gradients` with learning rate `alpha`.
    fn update_dense(&self, gradients: &[f32], alpha: f32);
}

/// Creates node embeddings by averaging features together
pub struct AveragedFeatureModel {
    /// Randomly sample max_features if provided
    max_features: Sample,

    /// In the case of the node reconstruction, we use max_neighbor_nodes instead of the entire
    /// neighborhood.  This is critical when we have nodes with large neighbors.
    max_neighbor_nodes: Sample,

    /// If true, samples neighborhoods proportionally to their edge weights
    weighted_neighbor_sampling: bool,
       
    /// If true, during reconstruction, nodes are blended according to their edge weights.
    weighted_neighbor_averaging: bool,

    /// In training, dropout on each occurrence of a feature's embedding before it is pooled.
    embedding_dropout: Dropout
}

impl AveragedFeatureModel {
    pub fn new(
        max_features: Sample,
        max_neighbor_nodes: Sample,
        weighted_neighbor_sampling: bool,
        weighted_neighbor_averaging: bool
    ) -> Self {
        AveragedFeatureModel {
            max_features,
            max_neighbor_nodes,
            weighted_neighbor_averaging,
            weighted_neighbor_sampling,
            embedding_dropout: Dropout::NONE
        }
    }

    /// In training, every occurrence of a feature in a pooled set gets its own dropout mask
    /// over its embedding's coordinates before the mean, whose denominator is unchanged.
    pub fn with_embedding_dropout(self, embedding_dropout: Dropout) -> Self {
        AveragedFeatureModel { embedding_dropout, ..self }
    }
}

impl Model for AveragedFeatureModel {
    /// The embedding dropout in effect.
    type Params = Dropout;

    fn prepare(&self, _dims: usize, _rng: &mut impl Rng) -> Result<(), Error> {
        Ok(())
    }

    fn params(&self, mode: Mode) -> Dropout {
        self.embedding_dropout.in_mode(mode)
    }

    fn construct_node_embedding<R: Rng>(
        &self,
        params: &Dropout,
        node: NodeID,
        weight: f32,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        rng: &mut R
    ) -> (NodeCounts, ANode) {
        construct_from_multiple_nodes(
            std::iter::once((node, weight)),
            feature_store,
            feature_embeddings,
            self.max_features,
            None, *params, rng)
    }

    fn reconstruct_node_embedding<G: CGraph, R: Rng>(
        &self,
        params: &Dropout,
        graph: &G,
        node: NodeID,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        rng: &mut R
    ) -> (NodeCounts, ANode){
        reconstruct_node_embedding(
            graph,
            node,
            feature_store,
            feature_embeddings,
            self.max_neighbor_nodes,
            self.max_features,
            None,
            *params,
            self.weighted_neighbor_sampling,
            self.weighted_neighbor_averaging,
            rng)
    }

    fn construct_from_multiple_nodes<I: Iterator<Item=(NodeID, f32)>, R: Rng>(
        &self,
        params: &Dropout,
        nodes: I,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        rng: &mut R
    ) -> (NodeCounts, ANode) {
        construct_from_multiple_nodes(
            nodes, feature_store,
            feature_embeddings,
            self.max_features,
            None, *params, rng)
    }

    fn dense_gradients(&self, _params: &Dropout, _graph: &Graph) -> Option<Vec<f32>> {
        None
    }

    fn update_dense(&self, _gradients: &[f32], _alpha: f32) {}
}

/// Attention pooling (see [`AttentionWeights`]): each node's embedding is multi-head
/// self-attention over its feature embeddings, with query, key, value and output projections
/// shared by every feature and learned alongside them.  A reconstruction pools each sampled
/// neighbour from its own features, then takes the neighbours' weighted mean, as the GPU
/// trainer's nested reconstruction does.  Slower than averaging, but it learns which features
/// matter together.
pub struct AttentionFeatureModel {
    heads: usize,

    /// Randomly sample max_features of each node's features if provided
    max_features: Sample,

    /// Neighbors to consider for a reconstruction
    max_neighbor_nodes: Sample,

    /// If true, samples neighborhoods proportionally to their edge weights
    weighted_neighbor_sampling: bool,

    /// If true, a reconstruction weights its neighbours by their edge weights
    weighted_neighbor_averaging: bool,

    /// In training, dropout on each token's embedding where it enters the mean term (the
    /// projections read the undropped embeddings).
    embedding_dropout: Dropout,

    /// In training, dropout on each pooled node's attention term before it is added to the mean.
    attention_dropout: Dropout,

    /// The current weights: None until `prepare` initialises them, unless warm-started.
    /// Readers clone the Arc; an update swaps in a new one.
    weights: RwLock<Option<Arc<AttentionWeights>>>,

    /// The weights' optimiser state, made by `prepare`.  Updates hold it while they run, so
    /// they apply one at a time.
    optimizer: Mutex<Option<DenseAdam>>
}

impl AttentionFeatureModel {
    pub fn new(
        heads: usize,
        max_features: Sample,
        max_neighbor_nodes: Sample,
        weighted_neighbor_sampling: bool,
        weighted_neighbor_averaging: bool
    ) -> Result<Self, Error> {
        if heads == 0 {
            return Err(Error::InvalidArgument("attention needs at least one head".into()))
        }
        Ok(AttentionFeatureModel {
            heads, max_features, max_neighbor_nodes, weighted_neighbor_sampling,
            weighted_neighbor_averaging, embedding_dropout: Dropout::NONE, attention_dropout: Dropout::NONE,
            weights: RwLock::new(None), optimizer: Mutex::new(None)
        })
    }

    /// In training, `embedding` dropout masks each token's embedding where it enters the mean
    /// term, and `attention` dropout each pooled node's attention term before it is added.
    pub fn with_dropout(self, embedding: Dropout, attention: Dropout) -> Self {
        AttentionFeatureModel { embedding_dropout: embedding, attention_dropout: attention, ..self }
    }

    /// Starts training from `weights` (e.g. a GPU-trained model's) rather than fresh ones.
    pub fn warm_start(&self, weights: AttentionWeights) -> Result<(), Error> {
        if weights.heads() != self.heads {
            return Err(Error::InvalidArgument(format!(
                "the weights have {} heads, the model {}", weights.heads(), self.heads)))
        }
        *self.weights.write().expect("attention weights lock") = Some(Arc::new(weights));
        Ok(())
    }

    /// The current weights, once there are some.
    pub fn weights(&self) -> Option<Arc<AttentionWeights>> {
        self.weights.read().expect("attention weights lock").clone()
    }

    /// The aggregator that embeds nodes as this model does, once it has weights.
    pub fn aggregator(&self) -> Option<FeatureAggregator> {
        self.weights().map(|w| FeatureAggregator::attention((*w).clone()))
    }
}

/// Either feature model, chosen at run time: averaged, or attention with some number of heads.
pub enum FeatureModel {
    Averaged(AveragedFeatureModel),
    Attention(AttentionFeatureModel)
}

impl FeatureModel {
    /// Attention pooling with `attention_heads` heads, or averaging when None.
    pub fn new(
        attention_heads: Option<usize>,
        max_features: Sample,
        max_neighbor_nodes: Sample,
        weighted_neighbor_sampling: bool,
        weighted_neighbor_averaging: bool
    ) -> Result<Self, Error> {
        Ok(match attention_heads {
            Some(heads) => FeatureModel::Attention(AttentionFeatureModel::new(heads, max_features,
                max_neighbor_nodes, weighted_neighbor_sampling, weighted_neighbor_averaging)?),
            None => FeatureModel::Averaged(AveragedFeatureModel::new(max_features, max_neighbor_nodes,
                weighted_neighbor_sampling, weighted_neighbor_averaging))
        })
    }

    /// The model with dropout in training: `embedding` on feature embeddings before pooling,
    /// `attention` on attention's added term, which only an attention model has.
    pub fn with_dropout(self, embedding: Dropout, attention: Dropout) -> Result<Self, Error> {
        match self {
            FeatureModel::Averaged(_) if attention.is_active() => Err(Error::InvalidArgument(
                "attention_dropout needs an attention model (attention_heads)".into())),
            FeatureModel::Averaged(model) => Ok(FeatureModel::Averaged(model.with_embedding_dropout(embedding))),
            FeatureModel::Attention(model) => Ok(FeatureModel::Attention(model.with_dropout(embedding, attention)))
        }
    }

    /// Continues an attention model from `aggregator`'s weights, which must be attention
    /// weights for `dims`-dimensional embeddings with the model's heads.
    pub fn warm_start_from(&self, aggregator: &FeatureAggregator, dims: usize) -> Result<(), Error> {
        let FeatureModel::Attention(model) = self else {
            return Err(Error::InvalidArgument("an aggregator warm-starts attention models only".into()))
        };
        let weights = aggregator.attention_weights().ok_or_else(||
            Error::InvalidArgument("the warm start must be an attention aggregator".into()))?;
        if weights.dims() != dims {
            return Err(Error::InvalidArgument(format!(
                "the aggregator is for {}-dimensional embeddings, the model trains {}", weights.dims(), dims)))
        }
        model.warm_start(weights.clone())
    }

    /// The aggregator that embeds nodes as the model does: averaging, or the attention weights
    /// once there are some.
    pub fn aggregator(&self) -> Option<FeatureAggregator> {
        match self {
            FeatureModel::Averaged(_) => Some(FeatureAggregator::averaged()),
            FeatureModel::Attention(model) => model.aggregator()
        }
    }

    /// [`EmbeddingPropagation::learn_features`](super::EmbeddingPropagation::learn_features)
    /// with this model.
    pub fn learn_features(
        &self,
        ep: &super::EmbeddingPropagation,
        graph: &crate::named_graph::NamedGraph,
        features: &mut crate::feature_store::FeatureSet,
        warm_start: Option<crate::embeddings::NodeEmbeddings>
    ) -> Result<crate::embeddings::NodeEmbeddings, Error> {
        match self {
            FeatureModel::Averaged(model) => ep.learn_features(graph, features, warm_start, model),
            FeatureModel::Attention(model) => ep.learn_features(graph, features, warm_start, model)
        }
    }
}

impl Model for AttentionFeatureModel {
    type Params = AttentionVars;

    fn prepare(&self, dims: usize, rng: &mut impl Rng) -> Result<(), Error> {
        let mut weights = self.weights.write().expect("attention weights lock");
        match weights.as_ref() {
            Some(w) if w.dims() != dims => return Err(Error::InvalidArgument(format!(
                "the attention weights are for {}-dimensional embeddings, training {}", w.dims(), dims))),
            Some(_) => {},
            None => *weights = Some(Arc::new(AttentionWeights::init(dims, self.heads, rng)?))
        }
        let count = weights.as_ref().map(|w| w.parameters().len()).unwrap_or(0);
        *self.optimizer.lock().expect("attention optimizer lock") = Some(DenseAdam::new(count));
        Ok(())
    }

    fn params(&self, mode: Mode) -> AttentionVars {
        AttentionVars::new(&self.weights().expect("prepare runs before training"))
            .with_dropout(self.embedding_dropout.in_mode(mode), self.attention_dropout.in_mode(mode))
    }

    fn construct_node_embedding<R: Rng>(
        &self,
        params: &AttentionVars,
        node: NodeID,
        weight: f32,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        rng: &mut R
    ) -> (NodeCounts, ANode) {
        construct_from_multiple_nodes(std::iter::once((node, weight)), feature_store,
            feature_embeddings, self.max_features, Some(params), Dropout::NONE, rng)
    }

    fn reconstruct_node_embedding<G: CGraph, R: Rng>(
        &self,
        params: &AttentionVars,
        graph: &G,
        node: NodeID,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        rng: &mut R
    ) -> (NodeCounts, ANode){
        reconstruct_node_embedding(
            graph,
            node,
            feature_store,
            feature_embeddings,
            self.max_neighbor_nodes,
            self.max_features,
            Some(params),
            Dropout::NONE,
            self.weighted_neighbor_sampling,
            self.weighted_neighbor_averaging,
            rng)
    }

    fn construct_from_multiple_nodes<I: Iterator<Item=(NodeID, f32)>, R: Rng>(
        &self,
        params: &AttentionVars,
        nodes: I,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        rng: &mut R
    ) -> (NodeCounts, ANode) { 
        construct_from_multiple_nodes(nodes, feature_store, feature_embeddings,
            self.max_features, Some(params), Dropout::NONE, rng)
    }

    fn dense_gradients(&self, params: &AttentionVars, graph: &Graph) -> Option<Vec<f32>> {
        params.gradients(graph)
    }

    fn update_dense(&self, gradients: &[f32], alpha: f32) {
        let mut optimizer = self.optimizer.lock().expect("attention optimizer lock");
        let optimizer = optimizer.as_mut().expect("prepare runs before training");
        let current = self.weights().expect("prepare runs before training");
        let mut params = current.parameters();
        optimizer.step(&mut params, gradients, alpha);
        // A step that produced non-finite weights is dropped rather than poisoning every
        // later embedding.
        if let Ok(updated) = current.with_parameters(params) {
            *self.weights.write().expect("attention weights lock") = Some(Arc::new(updated));
        }
    }
}

/// We track the number of times a features has been seen to help reduce the gradient graph we need
/// to compute.  It's a bit of a headache for the book keeping but the speed up is worth it.  Could
/// probably be abstracted better.
pub type NodeCounts = HashMap<usize, (ANode, f32)>;

/// Gets the feature embeddings for a node, adding or updating the counts, and returns the
/// features it sampled and the weight each was counted with.
pub fn collect_embeddings_from_node<R: Rng>(
    node: NodeID,
    mut weight: f32,
    feature_store: &FeatureStore,
    feature_embeddings: &EmbeddingStore,
    feat_map: &mut NodeCounts,
    max_features: Sample,
    rng: &mut R
) -> (Vec<usize>, f32) {
    let feats = feature_store.get_features(node);
    // Scale the node weight by the dropout correction so the feature sample stays unbiased.
    let (max_features, scalar) = max_features.sample(feats.len(), true, rng);
    weight *= scalar;
    let chosen: Vec<usize> = feats.choose_multiple(rng, max_features).cloned().collect();
    for feat in chosen.iter() {
        if let Some((_emb, count)) = feat_map.get_mut(feat) {
            *count += weight;
        } else {
            let emb = feature_embeddings.get_embedding(*feat);
            let v = Variable::pooled(emb);
            feat_map.insert(*feat, (v, weight));
        }
    }
    (chosen, weight)
}

// H(n)
// Average the features associated with a node
// to create the node embedding
pub fn construct_node_embedding<R: Rng>(
    node: NodeID,
    weight: f32,
    feature_store: &FeatureStore,
    feature_embeddings: &EmbeddingStore,
    max_features: Sample,
    rng: &mut R
) -> (NodeCounts, ANode) {
    construct_from_multiple_nodes(std::iter::once((node, weight)), feature_store,
        feature_embeddings, max_features, None, Dropout::NONE, rng)
}

// ~H(n)
// The Expensive function.  We grab a node'ss neighbors
// and use the average of their features to construct
// an estimate of H(n)
fn reconstruct_node_embedding<G: CGraph, R: Rng>(
    graph: &G,
    node: NodeID,
    feature_store: &FeatureStore,
    feature_embeddings: &EmbeddingStore,
    max_nodes: Sample,
    max_features: Sample,
    attention: Option<&AttentionVars>,
    embedding_dropout: Dropout,
    weighted_neighbor_sampling: bool,
    weighted_neighbor_averaging: bool,
    rng: &mut R
) -> (NodeCounts, ANode) {
    let (edges, cdf) = graph.get_edges(node);
    let degree = edges.len() as f32;
    let (nodes_to_sample, scale_weight) = max_nodes.sample(edges.len(), true, rng);

    // Edge probabilities, scaled so the average neighbor has weight 1.
    let neighbors = || edges.iter().cloned().zip(CDFtoP::new(cdf).map(move |p| p * degree));

    // Each branch picks the neighbors and their averaging weights.  When weighted averaging is
    // on, the reconstruction is an estimate of the edge-weighted neighborhood mean.
    let blend = move |(n, w): (NodeID, f32)| {
        (n, scale_weight * if weighted_neighbor_averaging { w } else { 1f32 })
    };
    let sampled: Box<dyn Iterator<Item=(NodeID, f32)>> = if nodes_to_sample == edges.len() {
        // Nothing to sample: blend all neighbors directly, streaming rather than collecting
        // since hub nodes can have millions of edges.
        Box::new(neighbors().map(blend))
    } else if weighted_neighbor_sampling {
        // Neighbors are drawn in proportion to edge weight, which already biases the sample
        // toward heavy edges.  Averaging it uniformly estimates the weighted mean; weighting it
        // again would count the edge weight twice.
        let sample = weighted_reservoir_sample(neighbors(), nodes_to_sample, rng);
        Box::new(sample.into_iter().map(move |(n, _)| (n, scale_weight)))
    } else {
        // A uniform sample, so weighted averaging has to apply the edge weights itself.
        Box::new(reservoir_sample(neighbors(), nodes_to_sample, rng).into_iter().map(blend))
    };

    construct_from_multiple_nodes(sampled,
        feature_store,
        feature_embeddings,
        max_features,
        attention,
        embedding_dropout,
        rng)
}

/// Embeds weighted `nodes` together.  Averaging pools all their features as one set (each
/// weighted by its nodes' weights); attention pools each node from its own features and takes
/// the nodes' weighted mean.  Either way every feature is one autograd leaf, in the returned
/// map, however many nodes share it.
///
/// `embedding_dropout` is the averaged model's (attention's is in its `AttentionVars`): every
/// occurrence of a feature gets its own mask over its embedding's coordinates, and the mean's
/// denominator stays the sum of the weights.
fn construct_from_multiple_nodes<I: Iterator<Item=(NodeID, f32)>, R: Rng>(
    nodes: I,
    feature_store: &FeatureStore,
    feature_embeddings: &EmbeddingStore,
    max_features: Sample,
    attention: Option<&AttentionVars>,
    embedding_dropout: Dropout,
    rng: &mut R,
) -> (NodeCounts, ANode) {
    let mut feature_map = HashMap::new();
    let mut pooled = Vec::new();
    // With dropout, each feature's weight per coordinate: the sum over its occurrences of the
    // occurrence's weight times its mask.  The feature stays one leaf.
    let mut dropped: Option<HashMap<usize, Vec<f32>>> =
        (attention.is_none() && embedding_dropout.is_active()).then(HashMap::new);
    let mut mask = vec![0f32; if dropped.is_some() { feature_embeddings.dims() } else { 0 }];
    for (node, weight) in nodes {
        let (chosen, feature_weight) = collect_embeddings_from_node(node, weight, feature_store,
                                     feature_embeddings,
                                     &mut feature_map,
                                     max_features,
                                     rng);
        if let Some(vars) = attention {
            // A node's own features all count equally; its weight applies to its embedding.
            let tokens: Vec<(ANode, f32)> = chosen.iter()
                .map(|f| (feature_map[f].0.clone(), 1f32))
                .collect();
            pooled.push((attention_pool_dropout(&tokens, vars, rng), weight));
        } else if let Some(dropped) = dropped.as_mut() {
            for feat in chosen.iter() {
                embedding_dropout.fill_mask(&mut mask, rng);
                let weights = dropped.entry(*feat).or_insert_with(|| vec![0f32; mask.len()]);
                weights.iter_mut().zip(mask.iter()).for_each(|(w, m)| *w += feature_weight * m);
            }
        }
    }

    let mean = if attention.is_some() {
        mean_embeddings(pooled.iter())
    } else if let Some(mut dropped) = dropped {
        let mut n = 0f32;
        let terms: Vec<ANode> = feature_map.iter().map(|(feat, (emb, count))| {
            n += *count;
            emb * Constant::new(dropped.remove(feat).expect("every pooled feature has its weights"))
        }).collect();
        terms.sum_all() / n
    } else {
        mean_embeddings(feature_map.values())
    };
    (feature_map, mean)
}

pub fn mean_embeddings<'a>(
    items: impl Iterator<Item=&'a (ANode, f32)>
) -> ANode {
    let mut vs = Vec::new();
    let mut n = 0f32;
    items.for_each(|(emb, count)| {
        // Floating point math is pretty meh 
        if (*count - 1f32).abs() < 1e-6 {
            vs.push(emb.clone());
        } else {
            vs.push(emb * *count);
        }
        n += *count;
    });
    vs.sum_all() / n as f32
}

#[cfg(test)]
mod model_tests {
    use super::*;
    use rand_xorshift::XorShiftRng;
    use crate::distance::Distance;
    use crate::graph::{CSR, CumCSR};
    use crate::algos::ep::attention::AttentionWeights;

    fn store_with_four_features() -> (FeatureStore, EmbeddingStore) {
        let mut fs = FeatureStore::new(1);
        fs.set_features(0, ["a", "b", "c", "d"].iter().map(|f| ("f", *f)));
        let es = EmbeddingStore::new(fs.num_features(), 2, Distance::Cosine);
        (fs, es)
    }

    /// The dropout correction is a multiplicative scale on the node weight.
    #[test]
    fn test_collect_embeddings_scales_weight() {
        let (fs, es) = store_with_four_features();
        let mut rng = XorShiftRng::seed_from_u64(1);

        // No dropout: each feature carries exactly the node weight.
        let mut fm = HashMap::new();
        collect_embeddings_from_node(0, 0.5, &fs, &es, &mut fm, Sample::All, &mut rng);
        assert_eq!(fm.len(), 4);
        for (_, (_, count)) in fm.iter() {
            assert_eq!(*count, 0.5);
        }

        // Keep 2 of 4 features: weight is scaled by n/k = 2.
        let mut fm = HashMap::new();
        collect_embeddings_from_node(0, 0.5, &fs, &es, &mut fm, Sample::Fixed(2), &mut rng);
        assert_eq!(fm.len(), 2);
        for (_, (_, count)) in fm.iter() {
            assert_eq!(*count, 1.0);
        }
    }

    /// Node 0 has a heavy edge to node 1 (weight 98) and light edges to nodes 2 and 3 (weight 1
    /// each).  Every node has a single feature of its own.
    fn weighted_star() -> (CumCSR, FeatureStore, EmbeddingStore) {
        let csr = CSR::construct_from_edges(vec![(0, 1, 98.), (0, 2, 1.), (0, 3, 1.)], false);
        let graph = CumCSR::convert(csr);
        let mut fs = FeatureStore::new(graph.len());
        for node in 0..graph.len() {
            fs.set_features(node, std::iter::once(("f", node.to_string())));
        }
        let es = EmbeddingStore::new(fs.num_features(), 2, Distance::Cosine);
        (graph, fs, es)
    }

    fn feature_of(fs: &FeatureStore, node: NodeID) -> usize {
        fs.get_features(node)[0]
    }

    /// Weighted sampling must pick neighbors in proportion to edge weight even when weighted
    /// averaging is off.
    #[test]
    fn test_weighted_neighbor_sampling_follows_edge_weights() {
        let (graph, fs, es) = weighted_star();
        let model = AveragedFeatureModel::new(Sample::All, Sample::Fixed(1), true, false);
        let heavy = feature_of(&fs, 1);

        let trials = 2000;
        let heavy_picks = (0..trials).filter(|seed| {
            let mut rng = XorShiftRng::seed_from_u64(*seed);
            let (counts, _) = model.reconstruct_node_embedding(&model.params(Mode::Evaluate), &graph, 0, &fs, &es, &mut rng);
            assert_eq!(counts.len(), 1);
            counts.contains_key(&heavy)
        }).count();

        // Expected rate is 98%; uniform sampling would give about 33%.
        let rate = heavy_picks as f32 / trials as f32;
        assert!(rate > 0.95, "heavy neighbor picked {:.3} of the time", rate);
    }

    /// Weighted sampling already favors heavy edges, so a weighted sample is averaged uniformly.
    /// Weighting it again would count the edge weight twice (an effective weight of w^2).
    #[test]
    fn test_weighted_sampling_and_averaging_do_not_double_count() {
        let (graph, fs, es) = weighted_star();
        let model = AveragedFeatureModel::new(Sample::All, Sample::Fixed(2), true, true);

        for seed in 0..50 {
            let mut rng = XorShiftRng::seed_from_u64(seed);
            let (counts, _) = model.reconstruct_node_embedding(&model.params(Mode::Evaluate), &graph, 0, &fs, &es, &mut rng);
            let weights: Vec<f32> = counts.values().map(|(_, w)| *w).collect();
            assert_eq!(weights.len(), 2);
            assert!((weights[0] - weights[1]).abs() < 1e-6,
                    "seed {}: sampled neighbors weighted {:?}", seed, weights);
        }
    }

    #[test]
    fn test_dropout_rates_and_masks() {
        for bad in [-0.1f32, 1.0, 1.5, f32::NAN] {
            assert!(Dropout::new(bad).is_err(), "{}", bad);
        }
        assert!(!Dropout::new(0.).unwrap().is_active() && Dropout::new(0.5).unwrap().is_active());
        let p = Dropout::new(0.25).unwrap();
        assert_eq!((p.in_mode(Mode::Train), p.in_mode(Mode::Evaluate)), (p, Dropout::NONE));
        let mut rng = XorShiftRng::seed_from_u64(4);
        let mut mask = vec![0f32; 40_000];
        p.fill_mask(&mut mask, &mut rng);
        assert!(mask.iter().all(|m| *m == 0. || (*m - 1. / 0.75).abs() < 1e-6));
        let dropped = mask.iter().filter(|m| **m == 0.).count() as f32 / mask.len() as f32;
        assert!((dropped - 0.25).abs() < 0.01, "{}", dropped);
    }

    /// One node with two features, and a neighbour sharing one of them, with distinct embeddings.
    fn dropout_fixture() -> (CumCSR, FeatureStore, EmbeddingStore) {
        let graph = CumCSR::convert(CSR::construct_from_edges(
            vec![(0, 1, 1.), (0, 2, 1.), (1, 0, 1.), (2, 0, 1.)], false));
        let mut fs = FeatureStore::new(graph.len());
        fs.set_features(0, ["a", "b"].iter().map(|f| ("f", *f)));
        fs.set_features(1, ["b", "c"].iter().map(|f| ("f", *f)));
        fs.set_features(2, ["b"].iter().map(|f| ("f", *f)));
        let mut es = EmbeddingStore::new(fs.num_features(), 4, Distance::Cosine);
        for f in 0..fs.num_features() {
            es.get_embedding_mut(f).iter_mut().enumerate().for_each(|(d, e)| *e = 1. + f as f32 + 0.1 * d as f32);
        }
        (graph, fs, es)
    }

    /// Embedding dropout in the averaged model: every occurrence of a feature has its own mask
    /// (kept coordinates scaled by 1 / (1 - p), the mean's denominator unchanged), so the
    /// expected embedding is the undropped one; evaluating is deterministic and identical to a
    /// model without dropout.
    #[test]
    fn test_embedding_dropout_in_the_averaged_model() {
        let (graph, fs, es) = dropout_fixture();
        let plain = AveragedFeatureModel::new(Sample::All, Sample::All, false, false);
        let model = AveragedFeatureModel::new(Sample::All, Sample::All, false, false)
            .with_embedding_dropout(Dropout::new(0.5).unwrap());
        let mut rng = XorShiftRng::seed_from_u64(1);
        let exact = plain.construct_node_embedding(&plain.params(Mode::Train), 0, 1., &fs, &es, &mut rng).1.value();
        let close = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(p, q)| (p - q).abs() < 1e-5);
        assert!(close(&exact, &[1.5, 1.6, 1.7, 1.8]), "{:?}", exact);

        // Evaluating: no dropout, the same values, and the same draws as a model without it.
        let eval = model.params(Mode::Evaluate);
        let mut a = XorShiftRng::seed_from_u64(9);
        assert!(close(&model.construct_node_embedding(&eval, 0, 1., &fs, &es, &mut a).1.value(), &exact));
        let mut b = XorShiftRng::seed_from_u64(9);
        plain.construct_node_embedding(&plain.params(Mode::Train), 0, 1., &fs, &es, &mut b);
        assert_eq!(a.gen::<u64>(), b.gen::<u64>());

        // Training: each coordinate is (m_a x_a + m_b x_b) / 2 with masks in {0, 2}.
        let train = model.params(Mode::Train);
        let (a, b) = (es.get_embedding(0).to_vec(), es.get_embedding(1).to_vec());
        let trials = 4000;
        let mut mean = vec![0f32; 4];
        let mut outcomes = [0usize; 4];
        for _ in 0..trials {
            let (vars, emb) = model.construct_node_embedding(&train, 0, 1., &fs, &es, &mut rng);
            assert_eq!(vars.len(), 2, "each feature is still one leaf");
            for (d, v) in emb.value().iter().enumerate() {
                let options = [0., a[d], b[d], a[d] + b[d]];
                let which = options.iter().position(|o| (o - v).abs() < 1e-5).expect("a masked sum over 2");
                if d == 0 { outcomes[which] += 1; }
                mean[d] += v / trials as f32;
            }
        }
        assert!(mean.iter().zip(exact.iter()).all(|(m, e)| (m - e).abs() < 0.08), "{:?} vs {:?}", mean, exact);
        assert!(outcomes.iter().all(|c| (*c as f32 / trials as f32 - 0.25).abs() < 0.03), "{:?}", outcomes);

        // A reconstruction pools three tokens: b and c from node 1, b again from node 2.  Each
        // occurrence of b has its own mask, so b's weight is 0, 2 or 4 over the 3 tokens.
        let mut weights = std::collections::BTreeSet::new();
        for _ in 0..200 {
            let (vars, emb) = model.reconstruct_node_embedding(&train, &graph, 0, &fs, &es, &mut rng);
            let mut graph = Graph::new();
            graph.backward(&emb.slice(0, 1));
            // d mean_0 / d b_0 = (sum of b's occurrence masks) / 3.
            weights.insert((graph.get_grad(&vars[&1].0).unwrap()[0] * 3.).round() as i32);
        }
        assert_eq!(weights.into_iter().collect::<Vec<_>>(), vec![0, 2, 4]);
        let eval_rec = model.reconstruct_node_embedding(&eval, &graph, 0, &fs, &es, &mut rng).1.value();
        let plain_rec = plain.reconstruct_node_embedding(&plain.params(Mode::Train), &graph, 0, &fs, &es, &mut rng).1.value();
        assert!(close(&eval_rec, &plain_rec));
    }

    /// In the attention model embedding dropout masks the tokens only where they enter the mean
    /// (the projections read them undropped) and attention dropout the added term; evaluating
    /// applies neither.
    #[test]
    fn test_dropout_in_the_attention_model() {
        let (_, fs, es) = dropout_fixture();
        let mut rng = XorShiftRng::seed_from_u64(3);
        let weights = {
            let w = AttentionWeights::init(4, 2, &mut rng).unwrap();
            let out = (0..w.out().len()).map(|_| rng.gen::<f32>() - 0.5).collect();
            AttentionWeights::new(4, 2, w.head_dims(), w.qkv().to_vec(), out).unwrap()
        };
        let build = |embedding: f32, attention: f32| {
            let m = AttentionFeatureModel::new(2, Sample::All, Sample::All, false, false).unwrap()
                .with_dropout(Dropout::new(embedding).unwrap(), Dropout::new(attention).unwrap());
            m.warm_start(weights.clone()).unwrap();
            m
        };
        let plain = build(0., 0.);
        let exact = plain.construct_node_embedding(&plain.params(Mode::Train), 0, 1., &fs, &es, &mut rng).1.value();
        let mean: Vec<f32> = (0..4).map(|d| (es.get_embedding(0)[d] + es.get_embedding(1)[d]) / 2.).collect();
        let added: Vec<f32> = exact.iter().zip(mean.iter()).map(|(e, m)| e - m).collect();
        assert!(added.iter().all(|a| a.abs() > 1e-3), "the attention term is non-zero: {:?}", added);

        for model in [build(0.5, 0.), build(0., 0.5), build(0.3, 0.3)] {
            let eval = model.construct_node_embedding(&model.params(Mode::Evaluate), 0, 1., &fs, &es, &mut rng).1.value();
            assert!(eval.iter().zip(exact.iter()).all(|(p, q)| (p - q).abs() < 1e-5));
        }

        // Attention dropout: the added term is zero or doubled, coordinate by coordinate.
        let model = build(0., 0.5);
        let params = model.params(Mode::Train);
        let (mut zeroed, trials) = (0usize, 2000);
        for _ in 0..trials {
            let got = model.construct_node_embedding(&params, 0, 1., &fs, &es, &mut rng).1.value();
            for d in 0..4 {
                let term = got[d] - mean[d];
                assert!(term.abs() < 1e-4 || (term - 2. * added[d]).abs() < 1e-4, "{} vs {}", term, added[d]);
                if term.abs() < 1e-4 { zeroed += 1; }
            }
        }
        assert!((zeroed as f32 / (4 * trials) as f32 - 0.5).abs() < 0.03);

        // Embedding dropout: the attention term is untouched (it reads the undropped tokens),
        // the mean term is a masked sum of the two tokens.
        let model = build(0.5, 0.);
        let params = model.params(Mode::Train);
        let (a, b) = (es.get_embedding(0).to_vec(), es.get_embedding(1).to_vec());
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..200 {
            let got = model.construct_node_embedding(&params, 0, 1., &fs, &es, &mut rng).1.value();
            for d in 0..4 {
                let term = got[d] - added[d];
                let which = [0., a[d], b[d], a[d] + b[d]].iter().position(|o| (o - term).abs() < 1e-4)
                    .expect("the mean term is a masked sum");
                seen.insert(which);
            }
        }
        assert_eq!(seen.len(), 4);
    }

    /// Dropout on a FeatureModel: attention dropout needs attention.
    #[test]
    fn test_feature_model_dropout() {
        let p = Dropout::new(0.2).unwrap();
        let averaged = || FeatureModel::new(None, Sample::All, Sample::All, false, false).unwrap();
        assert!(averaged().with_dropout(p, Dropout::NONE).is_ok());
        assert!(averaged().with_dropout(p, p).is_err());
        let attention = FeatureModel::new(Some(2), Sample::All, Sample::All, false, false).unwrap();
        assert!(attention.with_dropout(p, p).is_ok());
    }

    /// When the whole neighborhood is used there is nothing to sample, so weighted averaging
    /// blends neighbors by edge weight whether or not weighted sampling is on.
    #[test]
    fn test_weighted_averaging_over_full_neighborhood() {
        let (graph, fs, es) = weighted_star();
        for wns in [false, true] {
            let model = AveragedFeatureModel::new(Sample::All, Sample::All, wns, true);
            let mut rng = XorShiftRng::seed_from_u64(0);
            let (counts, _) = model.reconstruct_node_embedding(&model.params(Mode::Evaluate), &graph, 0, &fs, &es, &mut rng);
            let w = |node| counts[&feature_of(&fs, node)].1;
            assert!((w(1) / w(2) - 98.).abs() < 1e-3, "wns={}: {} vs {}", wns, w(1), w(2));
            assert!((w(2) - w(3)).abs() < 1e-6);
        }
    }
}

