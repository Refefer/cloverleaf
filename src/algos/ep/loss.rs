//! Defines the different losses for use within the Embedding Propagation framework.
//! Admitedly, the EP framework isn't parameterized on loss, so technically choosing a loss other
//! than Margin Loss is a different optimizer. 
use std::borrow::Cow;
use std::num::NonZeroUsize;

use crate::autograd::*;
use rand::prelude::*;
use rand_distr::{Distribution,Uniform};

use crate::EmbeddingStore;
use crate::FeatureStore;
use crate::error::Error;
use crate::graph::{Graph as CGraph,NodeID};
use crate::geometry::Geometry;
use crate::algos::pprrank::PprListOptions;
use crate::algos::utils::weighted_reservoir_sample;
use super::model::*;
use float_ord::FloatOrd;

/// A softmax temperature: similarities are divided by it before the softmax (or the sigmoid).
/// Always finite and positive.
#[derive(Copy,Clone,Debug,PartialEq)]
pub struct Temperature(f32);

impl Temperature {
    pub fn new(temperature: f32) -> Result<Self, Error> {
        if temperature.is_finite() && temperature > 0f32 {
            Ok(Temperature(temperature))
        } else {
            Err(Error::InvalidArgument(format!(
                "temperature must be finite and positive, got {}", temperature)))
        }
    }

    pub fn value(&self) -> f32 {
        self.0
    }
}

/// The width of `node`, which every one of `others` must share.
fn same_dims<'a>(mut others: impl Iterator<Item=&'a [f32]>, node: &[f32]) -> Result<usize, Error> {
    if node.is_empty() || others.any(|o| o.len() != node.len()) {
        return Err(Error::InvalidArgument("every vector must have the same, non-zero, number of dimensions".into()))
    }
    Ok(node.len())
}

/// Which of `count` candidates are scored: all, or those `excluded` doesn't mark.
fn counted(excluded: Option<&[bool]>, count: usize) -> Result<Vec<bool>, Error> {
    match excluded {
        Some(e) if e.len() != count => Err(Error::InvalidArgument(format!(
            "excluded has {} entries for {} candidates", e.len(), count))),
        Some(e) => Ok(e.iter().map(|x| !x).collect()),
        None => Ok(vec![true; count])
    }
}

fn at_least_one(what: &str, n: usize) -> Result<NonZeroUsize, Error> {
    NonZeroUsize::new(n).ok_or_else(|| Error::InvalidArgument(format!("{} must be at least 1, got 0", what)))
}

/// Where the InfoNCE and listwise losses' negatives come from.
#[derive(Copy,Clone,Debug,PartialEq,Eq)]
pub enum Negatives {
    /// This many random negatives per anchor, from the usual sampler (by node type with
    /// `negative_types`).
    Sampled(NonZeroUsize),

    /// Every node of a per-batch pool of this many nodes, drawn as the nearest hard negatives'
    /// pool is (uniformly over all nodes, or in equal shares per drawable type with
    /// `negative_types`), other than the anchor itself, nodes of a type the anchor may not draw
    /// and the loss's own exclusions.
    Pool(NonZeroUsize)
}

impl Negatives {
    /// `n` random negatives per anchor; needs n >= 1.
    pub fn sampled(n: usize) -> Result<Self, Error> {
        at_least_one("sampled negatives", n).map(Negatives::Sampled)
    }

    /// A per-batch pool of `size` nodes; needs size >= 1.
    pub fn pool(size: usize) -> Result<Self, Error> {
        at_least_one("the negative pool", size).map(Negatives::Pool)
    }

    /// Random negatives drawn per anchor: none with a pool.
    pub fn sampled_count(&self) -> usize {
        match self {
            Negatives::Sampled(n) => n.get(),
            Negatives::Pool(_) => 0
        }
    }

    /// The per-batch pool's size, when the negatives are a pool.
    pub fn pool_size(&self) -> Option<usize> {
        match self {
            Negatives::Sampled(_) => None,
            Negatives::Pool(size) => Some(size.get())
        }
    }
}

/// InfoNCE: `-log_softmax([s(h, t), s(h, hu_1), ..., s(h, hu_K)] / temperature)[0]`, with `s`
/// the geometry's similarity (cosine in Euclidean space, negative hyperbolic distance in the
/// Poincaré ball), `t` the reconstruction and `hu` the negatives.  A negative that is the anchor
/// itself, or with `mask_neighbours` one of the anchor's neighbours, is left out of the softmax.
#[derive(Copy,Clone,Debug,PartialEq)]
pub struct InfoNce {
    temperature: Temperature,
    negatives: Negatives,
    mask_neighbours: bool
}

impl InfoNce {
    pub fn new(temperature: f32, negatives: Negatives, mask_neighbours: bool) -> Result<Self, Error> {
        Ok(InfoNce { temperature: Temperature::new(temperature)?, negatives, mask_neighbours })
    }

    pub fn temperature(&self) -> Temperature { self.temperature }

    pub fn negatives(&self) -> Negatives { self.negatives }

    pub fn mask_neighbours(&self) -> bool { self.mask_neighbours }

    /// The loss of one node: its embedding `hv`, reconstruction `thv` and the negatives that
    /// count, all in `geometry`'s space.
    pub fn compute(&self, thv: &ANode, hv: &ANode, hus: &[ANode], geometry: &Geometry) -> ANode {
        let mut others = Vec::with_capacity(hus.len() + 1);
        others.push(thv.clone());
        others.extend(hus.iter().cloned());
        let logits = similarity_logits(hv, &others, self.temperature, geometry);
        -log_softmax(&logits).slice(0, 1)
    }
}

/// How many of a node's PPR list entries a listwise loss scores each time the node is used.
/// The entries are drawn without replacement and kept in list order, their weights renormalised
/// to sum to 1.
#[derive(Copy,Clone,Debug,PartialEq,Eq)]
pub enum ListSample {
    /// Drawn in proportion to the entries' weights.
    ByWeight(NonZeroUsize),

    /// Drawn uniformly.
    Uniform(NonZeroUsize)
}

impl ListSample {
    /// `m` entries in proportion to weight; needs m >= 1.
    pub fn by_weight(m: usize) -> Result<Self, Error> {
        at_least_one("the list sample", m).map(ListSample::ByWeight)
    }

    /// `m` entries uniformly; needs m >= 1.
    pub fn uniform(m: usize) -> Result<Self, Error> {
        at_least_one("the list sample", m).map(ListSample::Uniform)
    }

    /// Entries drawn per use.
    pub fn count(&self) -> usize {
        match self {
            ListSample::ByWeight(m) | ListSample::Uniform(m) => m.get()
        }
    }

    /// Draws from a list: its nodes and weights, in list order.  A list no longer than the
    /// sample is returned whole.
    pub fn draw<R: Rng>(&self, nodes: &[NodeID], weights: &[f32], rng: &mut R) -> (Vec<NodeID>, Vec<f32>) {
        let m = self.count();
        if nodes.len() <= m {
            return (nodes.to_vec(), weights.to_vec())
        }
        let mut picked: Vec<usize> = match self {
            // Efraimidis-Spirakis: the m largest keys u^(1/w).
            ListSample::ByWeight(_) => weighted_reservoir_sample(
                weights.iter().cloned().enumerate(), m, rng).into_iter().map(|(i, _)| i).collect(),
            ListSample::Uniform(_) => rand::seq::index::sample(rng, nodes.len(), m).into_vec()
        };
        picked.sort_unstable();
        let total: f32 = picked.iter().map(|i| weights[*i]).sum();
        (picked.iter().map(|i| nodes[*i]).collect(),
         picked.iter().map(|i| weights[*i] / total).collect())
    }
}

/// What a listwise loss optimises over a node's scored list: the positives (the PPR list, with
/// its weights) first, then the negatives (weight 0).
#[derive(Copy,Clone,Debug,PartialEq,Eq)]
pub enum ListObjective {
    /// ListNet: cross entropy between the PPR weights and one softmax over every item.  With
    /// `passive`, a positive already predicted more likely than its weight contributes nothing.
    ListNet { passive: bool },

    /// Top-k ListMLE: the Plackett-Luce likelihood of the positives coming first, in list
    /// order, with the negatives competing in every denominator.
    ListMLE,

    /// ApproxNDCG (Qin, Liu and Li, 2010): one minus NDCG, each positive's rank replaced by the
    /// smooth estimate `1 + sum_j sigmoid(l_j - l_i)`.  Gains are `2^weight - 1`.
    ApproxNdcg,

    /// LambdaRank (Burges et al., 2006), as the loss of Wang et al. (2018): the logistic loss
    /// `ln(1 + exp(l_j - l_i))` on every pair of a positive `i` and an item `j` of lower gain,
    /// weighted by how much swapping the two at their current ranks would change NDCG.
    LambdaRank
}

impl ListObjective {
    /// The loss of one list from its `logits` (already divided by the temperature) and
    /// `weights`: the PPR weights of the positives, which come first, and 0 for every negative.
    pub fn compute(&self, logits: &ANode, weights: &[f32]) -> ANode {
        match self {
            ListObjective::ListNet { passive } => listnet_loss(logits, weights, *passive),
            ListObjective::ListMLE => {
                let positives = weights.iter().take_while(|w| **w > 0f32).count();
                let loss = plackett_luce_nll(logits, positives);
                if loss.value()[0].is_finite() { loss } else { Constant::scalar(0f32) }
            },
            ListObjective::ApproxNdcg => approx_ndcg_loss(logits, weights),
            ListObjective::LambdaRank => lambda_rank_loss(logits, weights)
        }
    }
}

/// A listwise loss over each node's personalised PageRank list.  There is no reconstruction:
/// the node's own embedding `h` is scored against each listed node's and each negative's own
/// embedding, `logit_i = s(h, x_i) / temperature` with `s` the geometry's similarity, positives
/// first (in list order), then negatives.  A negative that is the anchor or one of its (sampled)
/// list entries is left out.  A node with an empty list contributes nothing.
#[derive(Copy,Clone,Debug,PartialEq)]
pub struct ListwiseLoss {
    objective: ListObjective,
    temperature: Temperature,
    negatives: Negatives,
    lists: PprListOptions,
    sample: Option<ListSample>
}

impl ListwiseLoss {
    /// `lists` are built once before training (seeded with the trainer's seed + 1).  `sample`
    /// scores only some of each list's entries per use; it can't be longer than the lists.
    pub fn new(
        objective: ListObjective,
        temperature: f32,
        negatives: Negatives,
        lists: PprListOptions,
        sample: Option<ListSample>
    ) -> Result<Self, Error> {
        lists.validate()?;
        if let Some(sample) = sample {
            if sample.count() > lists.k {
                return Err(Error::InvalidArgument(format!(
                    "the list sample ({}) can't be longer than the lists (k = {})", sample.count(), lists.k)))
            }
        }
        Ok(ListwiseLoss { objective, temperature: Temperature::new(temperature)?, negatives, lists, sample })
    }

    pub fn objective(&self) -> ListObjective { self.objective }

    pub fn temperature(&self) -> Temperature { self.temperature }

    pub fn negatives(&self) -> Negatives { self.negatives }

    pub fn lists(&self) -> &PprListOptions { &self.lists }

    pub fn sample(&self) -> Option<ListSample> { self.sample }

    /// The entries of a node's list to score this time: all of them, or a sample.
    pub fn entries<'a, R: Rng>(
        &self,
        nodes: &'a [NodeID],
        weights: &'a [f32],
        rng: &mut R
    ) -> (Cow<'a, [NodeID]>, Cow<'a, [f32]>) {
        match self.sample {
            Some(sample) if nodes.len() > sample.count() => {
                let (nodes, weights) = sample.draw(nodes, weights, rng);
                (Cow::Owned(nodes), Cow::Owned(weights))
            },
            _ => (Cow::Borrowed(nodes), Cow::Borrowed(weights))
        }
    }

    /// The loss of one node and its gradients, exactly as training computes them, from pooled
    /// vectors (before the geometry's map): the node's own embedding and its `items`, positives
    /// first then negatives, with `weights` the positives' PPR weights and 0 for each negative.
    /// Items marked in `excluded` aren't scored and get a zero gradient.  Returns the loss and
    /// the gradients with respect to the node and each item.
    pub fn value_and_grads(
        &self,
        node: &[f32],
        items: &[Vec<f32>],
        weights: &[f32],
        excluded: Option<&[bool]>,
        geometry: &Geometry
    ) -> Result<(f32, Vec<f32>, Vec<Vec<f32>>), Error> {
        let dims = same_dims(items.iter().map(|n| n.as_slice()), node)?;
        if weights.len() != items.len() {
            return Err(Error::InvalidArgument(format!("{} weights for {} items", weights.len(), items.len())))
        }
        let counted = counted(excluded, items.len())?;
        let scored_weights: Vec<f32> = weights.iter().zip(counted.iter()).filter(|(_, c)| **c).map(|(w, _)| *w).collect();
        let positives = scored_weights.iter().take_while(|w| **w > 0f32).count();
        if !scored_weights.iter().all(|w| w.is_finite() && *w >= 0f32)
            || scored_weights[positives..].iter().any(|w| *w > 0f32) {
            return Err(Error::InvalidArgument(
                "weights must be finite and non-negative, the positives (weight > 0) before the negatives".into()))
        }
        let hv = Variable::pooled(node);
        let leaves: Vec<ANode> = items.iter().map(|n| Variable::pooled(n)).collect();
        let scored: Vec<ANode> = leaves.iter().zip(counted.iter()).filter(|(_, c)| **c)
            .map(|(x, _)| geometry.to_space_node(x.clone())).collect();
        let loss = self.compute(&geometry.to_space_node(hv.clone()), &scored, &scored_weights, geometry);
        let mut graph = Graph::new();
        graph.backward(&loss);
        let grad = |v: &ANode| graph.get_grad(v).unwrap_or_else(|| vec![0f32; dims]);
        Ok((loss.value()[0], grad(&hv), leaves.iter().map(grad).collect()))
    }

    /// The loss of one node: its embedding `hv` against `items` (positives first, then
    /// negatives), all in `geometry`'s space, with `weights` the positives' PPR weights and 0
    /// for each negative.  0 without positives.
    pub fn compute(&self, hv: &ANode, items: &[ANode], weights: &[f32], geometry: &Geometry) -> ANode {
        if !weights.iter().any(|w| *w > 0f32) {
            return Constant::scalar(0f32)
        }
        let logits = similarity_logits(hv, items, self.temperature, geometry);
        self.objective.compute(&logits, weights)
    }
}

#[derive(Copy,Clone,Debug)]
pub enum Loss {
    /// This is the max margin loss with threshold that's common in embedding work.  FaceNet was
    /// one of the first to define it and a good starting point
    MarginLoss(f32, usize),

    /// Contrastive Loss is another embedding approach; two margins are provided: a positive and a
    /// negative margin, moderating how much each matters
    Contrastive(f32, f32, usize),

    /// This is loss used in the StarSpace paper.  It's basically max margin loss but using cosine
    /// rather than euclidean distances
    StarSpace(f32, usize),

    /// This use negative log likelihood to maximize a 1-of-N ranked list.
    RankLoss(f32, usize),
    
    /// This combines StarSpace and RankLoss, which for search purposes significantly outperforms
    /// the other losses
    RankSpace(f32, usize),

    /// This uses PPR to generate a set of candidates for optimize toward.  Should be broken out as
    /// it's fairly unique.
    PPR(f32, usize, f32),

    /// InfoNCE: a softmax over the geometry's similarities of the node to its reconstruction
    /// and to its negatives, at a temperature.
    InfoNCE(InfoNce),

    /// A listwise loss (ListNet, ListMLE, ApproxNDCG or LambdaRank) over each node's
    /// personalised PageRank list.
    Listwise(ListwiseLoss)
}

/// Constructors; every loss uses at least one negative.
impl Loss {
    /// Max-margin loss over Euclidean distances, with margin `gamma`.
    pub fn margin(gamma: f32, negatives: usize) -> Self {
        Loss::MarginLoss(gamma, negatives.max(1))
    }

    /// Contrastive loss with a positive and a negative margin.
    pub fn contrastive(positive_margin: f32, negative_margin: f32, negatives: usize) -> Self {
        Loss::Contrastive(positive_margin, negative_margin, negatives.max(1))
    }

    /// StarSpace: max-margin loss over cosine similarities, with margin `gamma`.
    pub fn starspace(gamma: f32, negatives: usize) -> Self {
        Loss::StarSpace(gamma, negatives.max(1))
    }

    /// Softmax rank loss with temperature `tau`.
    pub fn rank(tau: f32, negatives: usize) -> Self {
        Loss::RankLoss(tau, negatives.max(1))
    }

    /// StarSpace and rank loss combined, with temperature `tau`.
    pub fn rankspace(tau: f32, negatives: usize) -> Self {
        Loss::RankSpace(tau, negatives.max(1))
    }

    /// Margin loss towards nodes reached by random walks restarting with probability `restart_p`.
    pub fn ppr(gamma: f32, negatives: usize, restart_p: f32) -> Self {
        Loss::PPR(gamma, negatives.max(1), restart_p)
    }

    /// InfoNCE at `temperature`, which must be finite and positive.
    pub fn infonce(temperature: f32, negatives: Negatives, mask_neighbours: bool) -> Result<Self, Error> {
        InfoNce::new(temperature, negatives, mask_neighbours).map(Loss::InfoNCE)
    }

    /// A listwise loss over PPR lists; see [`ListwiseLoss::new`].
    pub fn listwise(
        objective: ListObjective,
        temperature: f32,
        negatives: Negatives,
        lists: PprListOptions,
        sample: Option<ListSample>
    ) -> Result<Self, Error> {
        ListwiseLoss::new(objective, temperature, negatives, lists, sample).map(Loss::Listwise)
    }
}

impl Loss {
    /// Random negatives sampled per anchor: none when the loss scores a per-batch pool.
    pub fn negatives(&self) -> usize {
        match self {
            Loss::Contrastive(_, _, negs) => *negs,
            Loss::MarginLoss(_, negs)  => *negs,
            Loss::StarSpace(_, negs) => *negs,
            Loss::RankLoss(_, negs) => *negs,
            Loss::RankSpace(_, negs) => *negs,
            Loss::PPR(_, negs, _) => *negs,
            Loss::InfoNCE(l) => l.negatives.sampled_count(),
            Loss::Listwise(l) => l.negatives.sampled_count()
        }
    }

    /// The size of the per-batch pool the loss scores every node of, if it does.
    pub fn negative_pool(&self) -> Option<usize> {
        match self {
            Loss::InfoNCE(l) => l.negatives.pool_size(),
            Loss::Listwise(l) => l.negatives.pool_size(),
            _ => None
        }
    }

    /// Whether the loss can score embeddings in `geometry`: the rank and contrastive losses
    /// score by dot product and cosine, which the Poincaré ball doesn't have.
    pub fn supports(&self, geometry: &Geometry) -> bool {
        matches!(geometry, Geometry::Euclidean)
            || matches!(self, Loss::MarginLoss(..) | Loss::PPR(..) | Loss::StarSpace(..)
                              | Loss::InfoNCE(..) | Loss::Listwise(..))
    }

    // hv is the embedding constructed from its features
    // thv is the reconstruction of v from its neighbor nodes or 
    // a random positive, depending on the loss
    // hu is a random negative node constructed via its neighbors
    // All three are already in `geometry`'s space (Geometry::to_space_node).  In the Poincaré ball
    // the margin losses use hyperbolic distance, and StarSpace negative hyperbolic distance in
    // place of cosine similarity.
    // A listwise loss has no reconstruction (the trainer scores each node's PPR list with
    // ListwiseLoss::compute); here it scores thv as a list of one.
    pub fn compute(&self, thv: ANode, hv: ANode, hus: &[ANode], geometry: &Geometry) -> ANode {
        if let (Geometry::Poincare(ball), Loss::StarSpace(gamma, _)) = (geometry, self) {
            // max(0, gamma - (s(thv, hv) - s(hv, hu))) with s = -d: gamma + d(thv, hv) - d(hv, hu).
            let d_pos = *gamma + ball.distance_node(&thv, &hv);
            let losses = hus.iter()
                .map(|hu| (&d_pos - ball.distance_node(hu, &hv)).maximum(0f32))
                .filter(|l| l.value()[0] > 0f32)
                .collect::<Vec<_>>();
            return if losses.len() > 0 {
                let n_losses = losses.len() as f32;
                losses.sum_all() / n_losses
            } else {
                Constant::scalar(0f32)
            }
        }
        let distance = |a: &ANode, b: &ANode| match geometry {
            Geometry::Euclidean => euclidean_distance(a, b),
            Geometry::Poincare(ball) => ball.distance_node(a, b)
        };
        match self {

            Loss::MarginLoss(gamma, _) | Loss::PPR(gamma, _, _) => {
                let d1 = *gamma + distance(&thv, &hv);
                let pos_losses = hus.iter()
                    .map(|hu| &d1 - distance(&thv, hu))
                    .filter(|loss| loss.value()[0] > 0f32)
                    .collect::<Vec<_>>();

                // Only return positive ones
                if pos_losses.len() > 0 {
                    let n_losses = pos_losses.len() as f32;
                    pos_losses.sum_all() / n_losses
                } else {
                    Constant::scalar(0f32)
                }
            },

            Loss::RankSpace(gamma, n) => {
                let ss_loss = Loss::StarSpace(*gamma, *n).compute(thv.clone(), hv.clone(), hus, geometry);
                let rank_loss = Loss::RankLoss(*gamma, *n).compute(thv, hv, hus, geometry);
                ss_loss + rank_loss
            }

            Loss::StarSpace(gamma, _)  => {
                let thv_norm = il2norm(&thv);
                let hv_norm  = il2norm(&hv);

                // margin between a positive node and its reconstruction
                // The more correlated
                let reconstruction_dist = cosine(thv_norm.clone(), hv_norm.clone());
                let losses = hus.iter()
                    .map(|hu| {
                        let hu_norm = il2norm(hu);
                        // Margin loss
                        (*gamma - (&reconstruction_dist - cosine(hv_norm.clone(), hu_norm))).maximum(0f32)
                    })
                    // Only collect losses which are not zero
                    .filter(|l| l.value()[0] > 0f32)
                    .collect::<Vec<_>>();

                // Only return positive ones
                if losses.len() > 0 {
                    let n_losses = losses.len() as f32;
                    losses.sum_all() / n_losses
                } else {
                    Constant::scalar(0f32)
                }
            },

            Loss::Contrastive(pos_margin, neg_margin, _)  => {
                let thv_norm = il2norm(&thv);
                let hv_norm  = il2norm(&hv);

                let pos_reconstruction = (*pos_margin - cosine(thv_norm, hv_norm.clone())).maximum(0f32);
                let mut margins: Vec<_> = hus.iter().map(|hu| {
                        let hu_norm = il2norm(hu);
                        let cs = cosine(hv_norm.clone(), hu_norm);
                        (cs - *neg_margin).maximum(0f32)
                    })
                    .filter(|v| v.value()[0] > 0f32)
                    .collect();

                if pos_reconstruction.value()[0] > 0f32 {
                    margins.push(pos_reconstruction);
                }
                let n = margins.len();
                if n > 0 {
                    margins.sum_all() / n as f32
                } else {
                    Constant::scalar(0f32)
                }
            }

            Loss::RankLoss(tau, _)  => {
                // Get the dot products
                let mut ds: Vec<_> = hus.iter().map(|hu| {
                    hu.dot(&hv)
                }).collect();
                
                // Add the positive example
                ds.push(hv.dot(&thv));
                let len = ds.len();
                let dsc = ds.concat();
                let mut sm = softmax(dsc.clone(), false);
                // Approximate softmax has some underflow issues in the taylor series
                // so, we test if running the natural log causes a NaN, and if so,
                // backtrack to the exact version at the expense of speed
                if sm.value()[len-1] <= 0f32 {
                    sm = softmax(dsc, true);
                }
                let p = sm.slice(len-1, 1);
                let pi = p.value()[0];
                if pi < *tau {
                    -p.ln()
                } else {
                    Constant::scalar(0f32)
                }
            }

            Loss::InfoNCE(infonce) => infonce.compute(&thv, &hv, hus, geometry),

            Loss::Listwise(listwise) => {
                let mut items = Vec::with_capacity(hus.len() + 1);
                items.push(thv);
                items.extend(hus.iter().cloned());
                let mut weights = vec![0f32; items.len()];
                weights[0] = 1f32;
                listwise.compute(&hv, &items, &weights, geometry)
            }

        }
    }

    /// The loss of one node and its gradients, exactly as training computes them, from pooled
    /// vectors (before the geometry's map): the reconstruction, the node's own embedding and
    /// its negatives.  Negatives marked in `excluded` aren't scored (InfoNCE's exclusions) and
    /// get a zero gradient.  Returns the loss and the gradients with respect to the
    /// reconstruction, the node and each negative.  A listwise loss has no reconstruction:
    /// see [`ListwiseLoss::value_and_grads`].
    pub fn value_and_grads(
        &self,
        reconstruction: &[f32],
        node: &[f32],
        negatives: &[Vec<f32>],
        excluded: Option<&[bool]>,
        geometry: &Geometry
    ) -> Result<(f32, Vec<f32>, Vec<f32>, Vec<Vec<f32>>), Error> {
        if let Loss::Listwise(_) = self {
            return Err(Error::InvalidArgument(
                "a listwise loss scores a list, not a reconstruction: use list_value_and_grads".into()))
        }
        if !self.supports(geometry) {
            return Err(Error::InvalidArgument(format!("{:?} needs geometry \"euclidean\", not {}", self, geometry)))
        }
        let dims = same_dims(std::iter::once(reconstruction).chain(negatives.iter().map(|n| n.as_slice())), node)?;
        let counted = counted(excluded, negatives.len())?;
        let thv = Variable::pooled(reconstruction);
        let hv = Variable::pooled(node);
        let hus: Vec<ANode> = negatives.iter().map(|n| Variable::pooled(n)).collect();
        let scored: Vec<ANode> = hus.iter().zip(counted.iter()).filter(|(_, c)| **c)
            .map(|(hu, _)| geometry.to_space_node(hu.clone())).collect();
        let loss = self.compute(geometry.to_space_node(thv.clone()), geometry.to_space_node(hv.clone()), &scored, geometry);
        let mut graph = Graph::new();
        graph.backward(&loss);
        let grad = |v: &ANode| graph.get_grad(v).unwrap_or_else(|| vec![0f32; dims]);
        Ok((loss.value()[0], grad(&thv), grad(&hv), hus.iter().map(grad).collect()))
    }

    pub fn construct_positive<G: CGraph, R: Rng, M: Model>(
        &self,
        params: &M::Params,
        graph: &G,
        node: NodeID,
        feature_store: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        model: &M,
        rng: &mut R
    ) -> (NodeCounts,ANode) {
        match self {
            Loss::PPR(_, num, restart_p) => {
                let mut nodes = Vec::with_capacity(*num);
                for _ in 0..(*num) {
                    if let Some(node) = random_walk(node, graph, rng, *restart_p, 10) {
                        nodes.push((node, 1f32));
                    }
                }
                if nodes.len() == 0 {
                    nodes.push((node, 1f32));
                }
                model.construct_from_multiple_nodes(params, nodes.into_iter(),
                        feature_store, feature_embeddings, rng)
            },
            _ => {
                model.reconstruct_node_embedding(
                    params, graph, node, feature_store, feature_embeddings, rng)
            }
        }

    }

}

fn random_walk<R: Rng, G: CGraph>(
    anchor: NodeID, 
    graph: &G,
    rng: &mut R,
    restart_p: f32,
    max_steps: usize
) -> Option<NodeID> {
    let anchor_edges = graph.get_edges(anchor).0;
    let mut node = anchor;
    let mut i = 0;
    
    // Random walk
    loop {
        i += 1;
        let edges = graph.get_edges(node).0;
        if edges.len() == 0 || i > max_steps {
            break
        }
        let dist = Uniform::new(0, edges.len());
        node = edges[dist.sample(rng)];
        // We want at least one step in our walk
        // before exiting since zero-steps guarantees an anchor
        // edge
        if i > 1 && rng.gen::<f32>() < restart_p && node != anchor { break }
    }

    if node != anchor {
        Some(node)
    } else if anchor_edges.len() > 0 {
        Some(anchor_edges[Uniform::new(0, anchor_edges.len()).sample(rng)])
    } else {
        None
    }
}


fn l2norm(v: ANode) -> ANode {
    v.pow(2f32).sum().pow(0.5)
}

fn il2norm(v: &ANode) -> ANode {
    v / l2norm(v.clone())
}

fn cosine(x1: ANode, x2: ANode) -> ANode {
    x1.dot(&x2)
}

fn euclidean_distance(e1: &ANode, e2: &ANode) -> ANode {
    (e1 - e2).pow(2f32).sum().pow(0.5)
}

/// |v|, floored just above zero so a zero vector normalises to zero rather than NaN.
fn safe_l2norm(v: &ANode) -> ANode {
    (v.pow(2f32).sum() + 1e-30f32).sqrt()
}

/// `s(h, x_i) / temperature` for each of `others`, as one vector: `s` is cosine similarity in
/// Euclidean space and negative hyperbolic distance in the Poincaré ball.  Everything is already
/// in `geometry`'s space.
pub fn similarity_logits(h: &ANode, others: &[ANode], temperature: Temperature, geometry: &Geometry) -> ANode {
    let sims: Vec<ANode> = match geometry {
        Geometry::Euclidean => {
            let hn = h / safe_l2norm(h);
            others.iter().map(|o| hn.dot(&(o / safe_l2norm(o)))).collect()
        },
        Geometry::Poincare(ball) => others.iter().map(|o| -ball.distance_node(o, h)).collect()
    };
    sims.concat() * (1f32 / temperature.value())
}

/// log softmax, shifted by the max so exp can't overflow.
fn log_softmax(logits: &ANode) -> ANode {
    let shift = Constant::scalar(
        logits.value().iter().cloned().fold(f32::NEG_INFINITY, f32::max));
    let shifted = logits - &shift;
    let log_sum = shifted.exp().sum().ln();
    shifted - &log_sum
}

/// ListNet: cross entropy between the PPR distribution over the items (zero for the negatives)
/// and a softmax over their logits.  With `passive`, positives already predicted more likely
/// than their PPR weight contribute nothing.
fn listnet_loss(logits: &ANode, weights: &[f32], passive: bool) -> ANode {
    let log_p = log_softmax(logits);
    let log_p_values = log_p.value();
    let terms = weights.iter().enumerate()
        .filter(|(i, s)| **s > 0f32 && !(passive && log_p_values[*i].exp() > **s))
        .map(|(i, s)| log_p.slice(i, 1) * *s)
        .collect::<Vec<ANode>>();

    if terms.is_empty() {
        Constant::scalar(0f32)
    } else {
        -terms.sum_all()
    }
}

/// Negative log likelihood of the Plackett-Luce model for the first `top` items, already in
/// ranked order, each chosen from itself and everything after it.  Sums log probabilities rather
/// than multiplying probabilities, which underflows for long lists.
fn plackett_luce_nll(logits: &ANode, top: usize) -> ANode {
    let values = logits.value();
    let n = values.len();
    let top = top.min(n);
    if top == 0 {
        return Constant::scalar(0f32)
    }
    let terms: Vec<_> = (0..top).map(|i| {
        // Shift by the tail's max so the largest exp is 1: exp can't overflow and the tail sum is
        // at least 1, so its log can't be -inf.  The shift cancels out of the term.
        let shift = Constant::scalar(
            values[i..].iter().cloned().fold(f32::NEG_INFINITY, f32::max));
        let log_tail_sum = (logits.slice(i, n - i) - &shift).exp().sum().ln();
        log_tail_sum - (logits.slice(i, 1) - &shift)
    }).collect();
    terms.sum_all()
}

/// ApproxNDCG: `1 - DCG / IDCG`, with DCG's ranks the smooth estimates
/// `pi_i = 1 + sum_{j != i} sigmoid(l_j - l_i)` and gains `2^y - 1` from the PPR weights `y`
/// (zero for the negatives, which only push the positives' ranks down).  The logits are already
/// divided by the temperature, which sets how closely the estimate tracks the true rank.  In
/// [0, 1]; 0 for a list without positives.
fn approx_ndcg_loss(logits: &ANode, gains: &[f32]) -> ANode {
    let gain = |y: f32| 2f32.powf(y) - 1f32;
    let mut ideal: Vec<f32> = gains.iter().filter(|y| **y > 0f32).map(|y| gain(*y)).collect();
    ideal.sort_by(|a, b| b.total_cmp(a));
    let idcg: f32 = ideal.iter().enumerate().map(|(r, g)| g / (2f32 + r as f32).log2()).sum();
    if !(idcg > 0f32) {
        return Constant::scalar(0f32)
    }
    let terms: Vec<ANode> = gains.iter().enumerate().filter(|(_, y)| **y > 0f32).map(|(i, y)| {
        // sigmoid(x) = (1 + tanh(x / 2)) / 2, which can't overflow.  Summed over every j, the
        // j = i term adds sigmoid(0) = 1/2, so pi_i = 1/2 + the sum.
        let x = (logits - &logits.slice(i, 1)) * 0.5f32;
        let rank = (x.tanh() + 1f32).sum() * 0.5f32 + 0.5f32;
        (gain(*y) * std::f32::consts::LN_2 / idcg) / (rank + 1f32).ln()
    }).collect();
    1f32 - terms.sum_all()
}

/// LambdaRank as a loss: over every pair of a positive `i` and an item `j` of lower gain,
/// `|delta NDCG_ij| * ln(1 + exp(l_j - l_i))`, where
/// `|delta NDCG_ij| = (g_i - g_j) * |1 / log2(1 + r_i) - 1 / log2(1 + r_j)| / IDCG` is the change
/// in NDCG from swapping the two at their current ranks `r`.  Gains are `2^y - 1` from the PPR
/// weights `y` (zero for the negatives).  The ranks come from the current logits (already
/// divided by the temperature) and are constants, so the gradients are LambdaRank's lambdas.
/// Full NDCG, without a cutoff.  0 for a list without positives.
fn lambda_rank_loss(logits: &ANode, gains: &[f32]) -> ANode {
    let gain: Vec<f32> = gains.iter().map(|y| if *y > 0f32 { 2f32.powf(*y) - 1f32 } else { 0f32 }).collect();
    let mut ideal: Vec<f32> = gain.iter().cloned().filter(|g| *g > 0f32).collect();
    ideal.sort_by(|a, b| b.total_cmp(a));
    let idcg: f32 = ideal.iter().enumerate().map(|(r, g)| g / (2f32 + r as f32).log2()).sum();
    if !(idcg > 0f32) {
        return Constant::scalar(0f32)
    }
    // Each item's discount at its current rank, 1 / log2(1 + rank), ranks from 1.
    let scores = logits.value();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let mut discount = vec![0f32; scores.len()];
    order.iter().enumerate().for_each(|(r, i)| discount[*i] = 1f32 / (2f32 + r as f32).log2());

    let terms: Vec<ANode> = (0..gain.len()).filter(|i| gain[*i] > 0f32).filter_map(|i| {
        let weights: Vec<f32> = (0..gain.len()).map(|j| {
            if gain[i] > gain[j] { (gain[i] - gain[j]) * (discount[i] - discount[j]).abs() / idcg } else { 0f32 }
        }).collect();
        if weights.iter().all(|w| *w == 0f32) {
            return None
        }
        // softplus(x) = max(x, 0) + ln(1 + exp(-|x|)), with -|x| = x - 2 max(x, 0): exp can't
        // overflow.
        let x = logits - &logits.slice(i, 1);
        let relu = x.maximum(0f32);
        let softplus = &relu + &((&x - &(&relu * 2f32)).exp() + 1f32).ln();
        Some((softplus * Constant::new(weights)).sum())
    }).collect();
    if terms.is_empty() {
        return Constant::scalar(0f32)
    }
    terms.sum_all()
}

// Simple softmax.
pub fn softmax(numers: ANode, exact: bool) -> ANode {
    // Doesn't need to be part of the graph
    let numer_values = numers.value();
    let max_value = numer_values.iter()
        .max_by_key(|v| FloatOrd(**v))
        .expect("Shouldn't be non-zero!");

    let mv = Constant::scalar(*max_value);
    let n = if exact {
        (numers - &mv).exp()
    } else {
        (numers - &mv).exp_approx()
    };
    &n / n.sum()
}

#[cfg(test)]
mod ep_loss_tests {

    /// Every constructor uses at least one negative.
    #[test]
    fn test_constructors_clamp_negatives() {
        assert_eq!(Loss::margin(1., 0).negatives(), 1);
        assert_eq!(Loss::starspace(0.5, 0).negatives(), 1);
        assert_eq!(Loss::rankspace(0.5, 3).negatives(), 3);
        assert_eq!(Loss::ppr(1., 0, 0.5).negatives(), 1);
    }

    use super::*;

    #[test]
    fn test_euclidean_dist() {
        let x = Variable::new(vec![1f32, 3f32]);
        let y = Variable::new(vec![3f32, 5f32]);
        let dist = euclidean_distance(&x, &y);
        assert_eq!(dist.value(), &[(8f32).powf(0.5)]);
    }

    /// The Poincaré losses match the GPU trainer's (gpu/ep_gpu/losses.py) on the same tangent
    /// vectors: values and the gradient with respect to h(v)'s tangent vector, through exp0 with
    /// clipping (the third negative is past max_tangent_norm).
    #[test]
    fn test_poincare_losses_match_the_gpu_trainer() {
        use crate::geometry::{Curvature, PoincareBall};
        let geometry = Geometry::Poincare(PoincareBall::new(Curvature::new(0.7).unwrap(), Some(2.0)).unwrap());
        let cases = [
            (Loss::StarSpace(0.5, 3), 0.95257360f32, [0.20113260f32, 0.01119233, 0.33772844, 0.26259622]),
            (Loss::MarginLoss(1.0, 3), 1.62045932, [1.09414995, 0.59685302, -1.69100356, 1.61992657]),
        ];
        for (loss, expected, expected_grad) in cases {
            let t = Variable::new(vec![0.3, -0.8, 0.5, 0.1]);
            let h = Variable::new(vec![0.4, -0.6, 0.2, 0.3]);
            let hus: Vec<ANode> = [vec![-0.5f32, 0.9, 0.3, -0.2], vec![0.35, -0.7, 0.4, 0.2], vec![2.5, 1.0, -1.5, 0.5]]
                .into_iter().map(|v| geometry.to_space_node(Variable::new(v))).collect();
            let value = loss.compute(geometry.to_space_node(t), geometry.to_space_node(h.clone()), &hus, &geometry);
            assert!((value.value()[0] - expected).abs() < 1e-4, "{:?}: {} vs {}", loss, value.value()[0], expected);
            let mut graph = Graph::new();
            graph.backward(&value);
            let grad = graph.get_grad(&h).unwrap();
            for (g, e) in grad.iter().zip(expected_grad.iter()) {
                assert!((g - e).abs() < 1e-3, "{:?}: grad {:?} vs {:?}", loss, grad, expected_grad);
            }
        }
    }

    #[test]
    fn test_only_distance_losses_support_the_poincare_ball() {
        use crate::geometry::{Curvature, PoincareBall};
        let ball = Geometry::Poincare(PoincareBall::new(Curvature::new(1.).unwrap(), None).unwrap());
        assert!(Loss::StarSpace(0.1, 1).supports(&ball) && Loss::MarginLoss(1., 1).supports(&ball));
        assert!(!Loss::RankLoss(0.1, 1).supports(&ball) && !Loss::RankSpace(0.1, 1).supports(&ball));
        assert!(!Loss::Contrastive(0.5, 0.1, 1).supports(&ball));
        assert!(Loss::RankLoss(0.1, 1).supports(&Geometry::Euclidean));
    }

    fn plackett_luce_reference(logits: &[f64]) -> f64 {
        (0..logits.len()).map(|i| {
            let tail = &logits[i..];
            let m = tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + tail.iter().map(|l| (l - m).exp()).sum::<f64>().ln();
            lse - logits[i]
        }).sum()
    }

    /// A badly ordered list has a tiny likelihood; the loss must stay finite, not underflow.
    #[test]
    fn test_plackett_luce_nll_no_underflow() {
        let logits: Vec<f32> = (0..10).map(|i| i as f32 * 5.).collect();
        let reference = plackett_luce_reference(&logits.iter().map(|l| *l as f64).collect::<Vec<_>>());
        let loss = plackett_luce_nll(&Variable::new(logits), 10).value()[0];
        assert!(((loss as f64 - reference) / reference).abs() < 1e-4,
            "loss {} reference {}", loss, reference);
    }

    /// Large logits must not overflow exp.
    #[test]
    fn test_plackett_luce_nll_no_overflow() {
        let logits = vec![100f32, 0.];
        let reference = plackett_luce_reference(&[100., 0.]);
        let loss = plackett_luce_nll(&Variable::new(logits), 2).value()[0];
        assert!((loss as f64 - reference).abs() < 1e-5, "loss {} reference {}", loss, reference);
    }

    fn log_softmax_reference(logits: &[f64]) -> Vec<f64> {
        let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lse = m + logits.iter().map(|l| (l - m).exp()).sum::<f64>().ln();
        logits.iter().map(|l| l - lse).collect()
    }

    const LIST_LOGITS: [f32; 4] = [-0.5, 5., 1.5, -6.];

    /// ListNet is the cross entropy against one softmax over the logits.
    #[test]
    fn test_listnet_is_cross_entropy_over_the_logits() {
        let log_p = log_softmax_reference(&LIST_LOGITS.map(|l| l as f64));
        let reference = -(0.7 * log_p[0] + 0.3 * log_p[1]);
        let loss = listnet_loss(&Variable::new(LIST_LOGITS.to_vec()), &[0.7, 0.3, 0., 0.], false).value()[0] as f64;
        assert!((loss - reference).abs() < 1e-5, "loss {} reference {}", loss, reference);
    }

    /// Passive ListNet skips positives already predicted more likely than their weight.
    #[test]
    fn test_listnet_passive_skips_satisfied_positives() {
        let log_p = log_softmax_reference(&LIST_LOGITS.map(|l| l as f64));
        // Item 1 takes nearly all the mass, item 0 almost none.
        let reference = -(0.5 * log_p[0]);
        let loss = listnet_loss(&Variable::new(LIST_LOGITS.to_vec()), &[0.5, 0.5, 0., 0.], true).value()[0] as f64;
        assert!((loss - reference).abs() < 1e-5, "loss {} reference {}", loss, reference);
    }

    /// Large logits must not overflow.
    #[test]
    fn test_listnet_stable_for_large_logits() {
        let loss = listnet_loss(&Variable::new(vec![100f32, -100.]), &[0f32, 1.], false).value()[0];
        assert!((loss - 200.).abs() < 1e-3, "loss {}", loss);
    }

    /// Top-k ListMLE scores only the positives' positions: reordering the negatives changes nothing.
    #[test]
    fn test_list_mle_ignores_negative_order() {
        let logits = LIST_LOGITS.map(|l| l as f64);
        let weights = [0.6f32, 0.4, 0., 0.];
        let loss = ListObjective::ListMLE.compute(&Variable::new(LIST_LOGITS.to_vec()), &weights).value()[0] as f64;
        let reference = plackett_luce_reference(&logits) - plackett_luce_reference(&logits[2..]);
        assert!((loss - reference).abs() < 1e-5, "loss {} reference {}", loss, reference);

        let swapped = vec![LIST_LOGITS[0], LIST_LOGITS[1], LIST_LOGITS[3], LIST_LOGITS[2]];
        let swapped_loss = ListObjective::ListMLE.compute(&Variable::new(swapped), &weights).value()[0] as f64;
        assert!((loss - swapped_loss).abs() < 1e-6);
    }

    /// The exact NDCG of ranking by `scores`, for checking ApproxNDCG's low-temperature limit.
    fn exact_ndcg(scores: &[f32], gains: &[f32]) -> f32 {
        let g = |y: f32| 2f32.powf(y) - 1f32;
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        let dcg: f32 = order.iter().enumerate().map(|(r, i)| g(gains[*i]) / (2f32 + r as f32).log2()).sum();
        let mut ideal: Vec<f32> = gains.iter().map(|y| g(*y)).collect();
        ideal.sort_by(|a, b| b.total_cmp(a));
        let idcg: f32 = ideal.iter().enumerate().map(|(r, x)| x / (2f32 + r as f32).log2()).sum();
        dcg / idcg
    }

    /// At a low temperature (logits = scores / 0.01) ApproxNDCG is one minus the exact NDCG,
    /// whatever the order.
    #[test]
    fn test_approx_ndcg_matches_exact_ndcg_at_low_temperature() {
        let gains = [0.5f32, 0.3, 0.2, 0., 0., 0.];
        let logits = |scores: &[f32]| Variable::new(scores.iter().map(|s| s / 0.01).collect());
        for scores in [[6f32, 5., 4., 3., 2., 1.], [1., 2., 3., 4., 5., 6.], [4., 6., 1., 5., 2., 3.]] {
            let loss = approx_ndcg_loss(&logits(&scores), &gains).value()[0];
            let want = 1f32 - exact_ndcg(&scores, &gains);
            assert!((loss - want).abs() < 1e-4, "scores {:?}: {} vs {}", scores, loss, want);
        }
        // The ideal order scores 0; no positives, 0 too.
        let perfect = approx_ndcg_loss(&logits(&[6., 5., 4., 3., 2., 1.]), &gains).value()[0];
        assert!(perfect.abs() < 1e-4);
        assert_eq!(approx_ndcg_loss(&Variable::new(vec![1., 2.]), &[0., 0.]).value()[0], 0.);
    }

    /// ApproxNDCG against its definition, by hand in f64: the logits enter the sigmoid as they
    /// are, with no further temperature.
    #[test]
    fn test_approx_ndcg_matches_its_definition() {
        let logits = [0.3f64, 1.2, -0.4, 0.9, 0.1];
        let y = [0.5f64, 0.3, 0.2, 0., 0.];
        let g = |y: f64| 2f64.powf(y) - 1.;
        let idcg: f64 = (0..3).map(|r| g(y[r]) / (2. + r as f64).log2()).sum();
        let dcg: f64 = (0..3).map(|i| {
            let rank = 1. + (0..5).filter(|j| *j != i).map(|j| 1. / (1. + (-(logits[j] - logits[i])).exp())).sum::<f64>();
            g(y[i]) / (1. + rank).log2()
        }).sum();
        let got = approx_ndcg_loss(&Variable::new(logits.map(|l| l as f32).to_vec()), &y.map(|v| v as f32)).value()[0];
        assert!((got as f64 - (1. - dcg / idcg)).abs() < 1e-5, "{} vs {}", got, 1. - dcg / idcg);
    }

    /// Its gradient raises the positives' scores and lowers the negatives', and stays finite for
    /// large score gaps.
    #[test]
    fn test_approx_ndcg_gradient() {
        let scores = Variable::new(vec![2., 6., 4., -1000.]);
        let loss = approx_ndcg_loss(&scores, &[0.6, 0.4, 0., 0.]);
        let mut graph = Graph::new();
        graph.backward(&loss);
        let grad = graph.get_grad(&scores).unwrap();
        assert!(grad.iter().all(|g| g.is_finite()), "{:?}", grad);
        assert!(grad[0] < 0. && grad[2] > 0., "descent raises positive 0, lowers negative 2: {:?}", grad);
    }

    /// LambdaRank is the delta-NDCG-weighted pairwise logistic loss, at the logits' own ranks.
    #[test]
    fn test_lambda_rank_matches_the_pairwise_definition() {
        let gains = [0.5f32, 0.3, 0.2, 0., 0., 0.];
        let g = |y: f32| if y > 0. { 2f32.powf(y) - 1. } else { 0. };
        for (raw, temperature) in [([6f32, 5., 4., 3., 2., 1.], 1f32), ([1., 2., 3., 4., 5., 6.], 0.5),
                                   ([4., 6., 1., 5., 2., 3.], 2.)] {
            let scores = raw.map(|s| s / temperature);
            let loss = lambda_rank_loss(&Variable::new(scores.to_vec()), &gains).value()[0];
            let mut order: Vec<usize> = (0..6).collect();
            order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
            let mut rank = [0f32; 6];
            order.iter().enumerate().for_each(|(r, i)| rank[*i] = 1. + r as f32);
            let idcg: f32 = (0..3).map(|r| g(gains[r]) / (2. + r as f32).log2()).sum();
            let mut want = 0f32;
            for i in 0..6 {
                for j in 0..6 {
                    if g(gains[i]) > g(gains[j]) {
                        let swap = (g(gains[i]) - g(gains[j])) * (1. / (1. + rank[i]).log2() - 1. / (1. + rank[j]).log2()).abs();
                        want += swap / idcg * (1. + (scores[j] - scores[i]).exp()).ln();
                    }
                }
            }
            assert!((loss - want).abs() < 1e-5, "scores {:?}: {} vs {}", scores, loss, want);
        }
        // A better order costs less; no positives costs nothing.
        let at = |s: [f32; 6]| lambda_rank_loss(&Variable::new(s.to_vec()), &gains).value()[0];
        assert!(at([6., 5., 4., 3., 2., 1.]) < at([5., 6., 4., 3., 2., 1.]));
        assert!(at([5., 6., 4., 3., 2., 1.]) < at([1., 2., 3., 4., 5., 6.]));
        assert_eq!(lambda_rank_loss(&Variable::new(vec![1., 2.]), &[0., 0.]).value()[0], 0.);
    }

    /// Its gradient raises the positives' scores and lowers the negatives', and stays finite for
    /// large score gaps in either direction.
    #[test]
    fn test_lambda_rank_gradient() {
        let scores = Variable::new(vec![2., 6., 4., -1000., 1000.]);
        let loss = lambda_rank_loss(&scores, &[0.6, 0.4, 0., 0., 0.]);
        assert!(loss.value()[0].is_finite());
        let mut graph = Graph::new();
        graph.backward(&loss);
        let grad = graph.get_grad(&scores).unwrap();
        assert!(grad.iter().all(|g| g.is_finite()), "{:?}", grad);
        assert!(grad[0] < 0. && grad[1] < 0. && grad[2] > 0. && grad[4] > 0., "{:?}", grad);
    }

    fn cosine64(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
        let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        dot / (norm(a) * norm(b))
    }

    /// exp0 then hyperbolic distance, in f64, straight from the formulas.
    fn ball_distance64(c: f64, a: &[f32], b: &[f32]) -> f64 {
        let exp0 = |v: &[f32]| {
            let norm = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let f = (c.sqrt() * norm).tanh() / (c.sqrt() * norm);
            v.iter().map(|x| *x as f64 * f).collect::<Vec<f64>>()
        };
        let (x, y) = (exp0(a), exp0(b));
        let sq = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
        let diff: f64 = x.iter().zip(&y).map(|(p, q)| (p - q).powi(2)).sum();
        (1. + 2. * c * diff / ((1. - c * sq(&x)) * (1. - c * sq(&y)))).acosh() / c.sqrt()
    }

    const T: [f32; 4] = [0.3, -0.8, 0.5, 0.1];
    const H: [f32; 4] = [0.4, -0.6, 0.2, 0.3];
    const NEGS: [[f32; 4]; 3] = [[-0.5, 0.9, 0.3, -0.2], [0.35, -0.7, 0.4, 0.2], [0.9, 1.0, -0.5, 0.5]];

    fn negs() -> Vec<Vec<f32>> {
        NEGS.iter().map(|n| n.to_vec()).collect()
    }

    fn poincare() -> Geometry {
        Geometry::new("poincare", Some(0.7), None).unwrap()
    }

    /// InfoNCE is -log softmax of the positive among [s(h, t), s(h, hu)...] / temperature, with
    /// cosine in Euclidean space and negative hyperbolic distance in the ball.
    #[test]
    fn test_infonce_matches_a_hand_computation() {
        let temperature = 0.2f64;
        let loss = Loss::infonce(temperature as f32, Negatives::sampled(3).unwrap(), false).unwrap();
        let nll = |sims: Vec<f64>| {
            let z: f64 = sims.iter().map(|s| (s / temperature).exp()).sum();
            -((sims[0] / temperature).exp() / z).ln()
        };
        let cos: Vec<f64> = std::iter::once(&T).chain(NEGS.iter()).map(|x| cosine64(&H, x)).collect();
        let (value, ..) = loss.value_and_grads(&T, &H, &negs(), None, &Geometry::Euclidean).unwrap();
        assert!((value as f64 - nll(cos)).abs() < 1e-5, "{}", value);

        let dist: Vec<f64> = std::iter::once(&T).chain(NEGS.iter()).map(|x| -ball_distance64(0.7, &H, x)).collect();
        let (value, ..) = loss.value_and_grads(&T, &H, &negs(), None, &poincare()).unwrap();
        assert!((value as f64 - nll(dist)).abs() < 1e-4, "{}", value);
    }

    /// Central differences of `f` at `x`, coordinate by coordinate.
    fn numeric_grad(x: &[f32], f: impl Fn(&[f32]) -> f32) -> Vec<f32> {
        let h = 1e-2f32;
        (0..x.len()).map(|i| {
            let (mut up, mut down) = (x.to_vec(), x.to_vec());
            up[i] += h;
            down[i] -= h;
            (f(&up) - f(&down)) / (2. * h)
        }).collect()
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 5e-3), "{}: {:?} vs {:?}", what, got, want);
    }

    /// InfoNCE's gradients with respect to the reconstruction, the node and each negative match
    /// finite differences, in both geometries.
    #[test]
    fn test_infonce_gradients() {
        let loss = Loss::infonce(0.5, Negatives::pool(8).unwrap(), true).unwrap();
        for geometry in [Geometry::Euclidean, poincare()] {
            let (_, d_t, d_h, d_negs) = loss.value_and_grads(&T, &H, &negs(), None, &geometry).unwrap();
            let value = |t: &[f32], h: &[f32], n: &[Vec<f32>]| loss.value_and_grads(t, h, n, None, &geometry).unwrap().0;
            assert_close(&d_t, &numeric_grad(&T, |t| value(t, &H, &negs())), "reconstruction");
            assert_close(&d_h, &numeric_grad(&H, |h| value(&T, h, &negs())), "node");
            for i in 0..3 {
                let numeric = numeric_grad(&NEGS[i], |x| { let mut n = negs(); n[i] = x.to_vec(); value(&T, &H, &n) });
                assert_close(&d_negs[i], &numeric, "negative");
            }
        }
    }

    /// An excluded negative is out of the softmax: the loss is that of the others alone, and
    /// its gradient is zero.  With every negative excluded the loss is 0.
    #[test]
    fn test_infonce_exclusions() {
        let loss = Loss::infonce(0.3, Negatives::sampled(3).unwrap(), false).unwrap();
        let g = Geometry::Euclidean;
        let (value, d_t, d_h, d_negs) = loss.value_and_grads(&T, &H, &negs(), Some(&[false, true, false]), &g).unwrap();
        let others = vec![NEGS[0].to_vec(), NEGS[2].to_vec()];
        let (want, want_t, want_h, want_negs) = loss.value_and_grads(&T, &H, &others, None, &g).unwrap();
        assert_eq!((value, &d_t, &d_h), (want, &want_t, &want_h));
        assert_eq!(d_negs, vec![want_negs[0].clone(), vec![0.; 4], want_negs[1].clone()]);
        let (all, ..) = loss.value_and_grads(&T, &H, &negs(), None, &g).unwrap();
        assert!(all > value, "another negative only adds to the loss: {} vs {}", all, value);
        let (none, ..) = loss.value_and_grads(&T, &H, &negs(), Some(&[true; 3]), &g).unwrap();
        assert!(none.abs() < 1e-6);
        assert!(loss.value_and_grads(&T, &H, &negs(), Some(&[true]), &g).is_err());
        assert!(loss.value_and_grads(&T[..3], &H, &negs(), None, &g).is_err());
    }

    /// The existing losses go through the same hook: the margin loss by hand.
    #[test]
    fn test_value_and_grads_margin() {
        let d = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>().sqrt();
        let terms: Vec<f32> = NEGS.iter().map(|n| 1. + d(&T, &H) - d(&T, n)).filter(|l| *l > 0.).collect();
        let want = terms.iter().sum::<f32>() / terms.len() as f32;
        let (value, _, d_h, _) = Loss::margin(1., 3).value_and_grads(&T, &H, &negs(), None, &Geometry::Euclidean).unwrap();
        assert!((value - want).abs() < 1e-5, "{} vs {}", value, want);
        let numeric = numeric_grad(&H, |h| Loss::margin(1., 3).value_and_grads(&T, h, &negs(), None, &Geometry::Euclidean).unwrap().0);
        assert_close(&d_h, &numeric, "node");
        assert!(Loss::rank(0.5, 3).value_and_grads(&T, &H, &negs(), None, &poincare()).is_err());
    }

    fn lists() -> PprListOptions {
        PprListOptions::new(4, 10, crate::algos::utils::Sample::Fixed(3))
    }

    fn listwise(objective: ListObjective, temperature: f32) -> ListwiseLoss {
        ListwiseLoss::new(objective, temperature, Negatives::sampled(2).unwrap(), lists(), None).unwrap()
    }

    const OBJECTIVES: [ListObjective; 5] = [ListObjective::ListNet { passive: false }, ListObjective::ListNet { passive: true },
                                             ListObjective::ListMLE, ListObjective::ApproxNdcg, ListObjective::LambdaRank];

    /// A listwise loss's logits are the geometry's similarities over the temperature: the loss
    /// of pooled vectors is the objective on logits computed by hand.
    #[test]
    fn test_listwise_logits_are_similarity_over_temperature() {
        let items: Vec<Vec<f32>> = std::iter::once(T.to_vec()).chain(negs()).collect();
        let weights = [0.6f32, 0.4, 0., 0.];
        let temperature = 0.25f32;
        for (geometry, sim) in [(Geometry::Euclidean, Box::new(|x: &[f32]| cosine64(&H, x)) as Box<dyn Fn(&[f32]) -> f64>),
                                (poincare(), Box::new(|x: &[f32]| -ball_distance64(0.7, &H, x)))] {
            let logits: Vec<f32> = items.iter().map(|x| (sim(x) / temperature as f64) as f32).collect();
            for objective in OBJECTIVES {
                let want = objective.compute(&Variable::new(logits.clone()), &weights).value()[0];
                let (got, ..) = listwise(objective, temperature).value_and_grads(&H, &items, &weights, None, &geometry).unwrap();
                assert!((got - want).abs() < 2e-4, "{:?} in {}: {} vs {}", objective, geometry, got, want);
            }
        }
        // ListNet end to end, by hand.
        let cos: Vec<f64> = items.iter().map(|x| cosine64(&H, x) / 0.25).collect();
        let log_p = log_softmax_reference(&cos);
        let (got, ..) = listwise(ListObjective::ListNet { passive: false }, 0.25)
            .value_and_grads(&H, &items, &weights, None, &Geometry::Euclidean).unwrap();
        assert!((got as f64 + 0.6 * log_p[0] + 0.4 * log_p[1]).abs() < 1e-5, "{}", got);
    }

    /// Every objective's gradients, through the similarity and the geometry's map, match finite
    /// differences.
    #[test]
    fn test_listwise_gradients() {
        let items: Vec<Vec<f32>> = std::iter::once(T.to_vec()).chain(negs()).collect();
        let weights = [0.6f32, 0.4, 0., 0.];
        for geometry in [Geometry::Euclidean, poincare()] {
            for objective in [ListObjective::ListNet { passive: false }, ListObjective::ListMLE,
                              ListObjective::ApproxNdcg, ListObjective::LambdaRank] {
                let loss = listwise(objective, 0.5);
                let value = |h: &[f32], x: &[Vec<f32>]| loss.value_and_grads(h, x, &weights, None, &geometry).unwrap().0;
                let (_, d_h, d_items) = loss.value_and_grads(&H, &items, &weights, None, &geometry).unwrap();
                let what = format!("{:?} in {}", objective, geometry);
                assert_close(&d_h, &numeric_grad(&H, |h| value(h, &items)), &what);
                for i in 0..items.len() {
                    let numeric = numeric_grad(&items[i], |x| { let mut n = items.clone(); n[i] = x.to_vec(); value(&H, &n) });
                    assert_close(&d_items[i], &numeric, &what);
                }
            }
        }
    }

    /// Excluded items aren't scored; an empty list costs nothing and has no gradient.
    #[test]
    fn test_listwise_exclusions_and_empty_lists() {
        let items: Vec<Vec<f32>> = std::iter::once(T.to_vec()).chain(negs()).collect();
        let g = Geometry::Euclidean;
        for objective in OBJECTIVES {
            let loss = listwise(objective, 0.5);
            let (value, d_h, d_items) = loss.value_and_grads(&H, &items, &[1., 0., 0., 0.], Some(&[false, false, true, false]), &g).unwrap();
            let kept = vec![items[0].clone(), items[1].clone(), items[3].clone()];
            let (want, want_h, want_items) = loss.value_and_grads(&H, &kept, &[1., 0., 0.], None, &g).unwrap();
            assert_eq!((value, &d_h), (want, &want_h), "{:?}", objective);
            assert_eq!(d_items, vec![want_items[0].clone(), want_items[1].clone(), vec![0.; 4], want_items[2].clone()]);

            let (empty, d_h, d_items) = loss.value_and_grads(&H, &items, &[0.; 4], None, &g).unwrap();
            assert_eq!(empty, 0.);
            assert!(d_h.iter().chain(d_items.iter().flatten()).all(|v| *v == 0.));
        }
        let loss = listwise(ListObjective::ListMLE, 0.5);
        assert!(loss.value_and_grads(&H, &items, &[0., 1., 0., 0.], None, &g).is_err(), "positives come first");
        assert!(loss.value_and_grads(&H, &items, &[1., 0., 0.], None, &g).is_err());
        assert!(Loss::Listwise(loss).value_and_grads(&T, &H, &negs(), None, &g).is_err());
    }

    /// A list sample draws distinct entries, keeps them in list order and renormalises their
    /// weights; a list no longer than the sample is kept whole.
    #[test]
    fn test_list_sample_is_without_replacement_in_order_and_renormalised() {
        use rand_xorshift::XorShiftRng;
        let nodes: Vec<NodeID> = vec![10, 11, 12, 13, 14];
        let weights = [0.4f32, 0.3, 0.15, 0.1, 0.05];
        let mut rng = XorShiftRng::seed_from_u64(11);
        let trials = 20_000;
        for sample in [ListSample::by_weight(2).unwrap(), ListSample::uniform(2).unwrap()] {
            let mut picked = [0usize; 5];
            for _ in 0..trials {
                let (n, w) = sample.draw(&nodes, &weights, &mut rng);
                assert_eq!(n.len(), 2);
                assert!(n[0] < n[1], "distinct and in list order: {:?}", n);
                assert!((w.iter().sum::<f32>() - 1.).abs() < 1e-6);
                let (a, b) = (n[0] - 10, n[1] - 10);
                assert!((w[0] / w[1] - weights[a] / weights[b]).abs() < 1e-4, "renormalised, not reweighted");
                picked[a] += 1;
                picked[b] += 1;
            }
            let rate = picked.map(|c| c as f32 / trials as f32);
            match sample {
                ListSample::Uniform(_) => assert!(rate.iter().all(|r| (r - 0.4).abs() < 0.02), "{:?}", rate),
                // In proportion to weight: the first of two draws is entry i with probability w_i.
                ListSample::ByWeight(_) => {
                    assert!(rate.windows(2).all(|r| r[0] > r[1] + 0.03), "{:?}", rate);
                    // P(0 drawn) = w_0 + sum_j w_j w_0 / (1 - w_j).
                    let want: f32 = 0.4 + (1..5).map(|j| weights[j] * 0.4 / (1. - weights[j])).sum::<f32>();
                    assert!((rate[0] - want).abs() < 0.02, "{} vs {}", rate[0], want);
                }
            }
        }
        let whole = ListSample::uniform(5).unwrap().draw(&nodes, &weights, &mut rng);
        assert_eq!(whole, (nodes.clone(), weights.to_vec()));
        // Through the loss: a sample only when the list is longer.
        let loss = ListwiseLoss::new(ListObjective::ListMLE, 1., Negatives::sampled(1).unwrap(), lists(),
                                     Some(ListSample::by_weight(3).unwrap())).unwrap();
        assert_eq!(loss.entries(&nodes, &weights, &mut rng).0.len(), 3);
        assert_eq!(loss.entries(&nodes[..2], &weights[..2], &mut rng).0.as_ref(), &nodes[..2]);
        assert_eq!(listwise(ListObjective::ListMLE, 1.).entries(&nodes, &weights, &mut rng).0.len(), 5);
    }

    /// The new losses check their settings where they're built.
    #[test]
    fn test_new_loss_settings_are_checked() {
        let negatives = Negatives::sampled(2).unwrap();
        assert!(Negatives::sampled(0).is_err() && Negatives::pool(0).is_err());
        assert!(ListSample::by_weight(0).is_err() && ListSample::uniform(0).is_err());
        assert_eq!((Negatives::pool(7).unwrap().pool_size(), Negatives::pool(7).unwrap().sampled_count()), (Some(7), 0));
        for bad in [0f32, -1., f32::NAN, f32::INFINITY] {
            assert!(Loss::infonce(bad, negatives, false).is_err(), "{}", bad);
            assert!(Loss::listwise(ListObjective::ListMLE, bad, negatives, lists(), None).is_err(), "{}", bad);
        }
        // The sample can't be longer than the lists, which need walks and entries.
        assert!(Loss::listwise(ListObjective::ListMLE, 1., negatives, lists(), Some(ListSample::uniform(5).unwrap())).is_err());
        assert!(Loss::listwise(ListObjective::ListMLE, 1., negatives, lists(), Some(ListSample::uniform(4).unwrap())).is_ok());
        assert!(Loss::listwise(ListObjective::ListMLE, 1., negatives, PprListOptions { k: 0, ..lists() }, None).is_err());
        assert!(Loss::listwise(ListObjective::ListMLE, 1., negatives, PprListOptions { walks: 0, ..lists() }, None).is_err());
        assert!(Loss::listwise(ListObjective::ListMLE, 1., negatives, PprListOptions { beta: f32::NAN, ..lists() }, None).is_err());

        let infonce = Loss::infonce(0.1, Negatives::pool(64).unwrap(), true).unwrap();
        assert_eq!((infonce.negatives(), infonce.negative_pool()), (0, Some(64)));
        let listnet = Loss::listwise(ListObjective::ListNet { passive: true }, 0.1, negatives, lists(), None).unwrap();
        assert_eq!((listnet.negatives(), listnet.negative_pool()), (2, None));
        assert!(infonce.supports(&poincare()) && listnet.supports(&poincare()));
    }

    #[test]
    fn test_l2norm() {
        let x = Variable::new(vec![1f32, 3f32]);
        let norm = il2norm(&x);
        let denom = 10f32.powf(0.5);
        assert_eq!(norm.value(), &[1f32 / denom, 3f32 / denom]);
    }

}
