//! Defines the embedding propagation algorithm.  It needs to be rebranded since the actual paper
//! defines it around a loss which we instead parameterize.  Maybe EmbeddingLearner or something
//! generic?
pub mod loss;
pub mod model;
pub mod attention;
pub mod negatives;

use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use hashbrown::HashMap;
use std::collections::{HashMap as CHashMap};
use rand::prelude::*;
use rand_distr::StandardNormal;
use rand_xorshift::XorShiftRng;
use crate::autograd::*;

use crate::graph::{Graph as CGraph,CDFGraph,NodeID};
use crate::embeddings::EmbeddingStore;
use crate::distance::Distance;
use crate::geometry::Geometry;
use crate::progress::CLProgressBar;
use crate::feature_store::{FeatureStore, FeatureSet};
use crate::embeddings::NodeEmbeddings;
use crate::error::Error;
use crate::named_graph::NamedGraph;
use std::sync::Arc;
use crate::algos::utils::node_seed;
use crate::algos::grad_utils::scheduler::LRScheduler;
use crate::algos::grad_utils::optimizer::{Optimizer,FeatureOptimizer,OptimizerKind};
use crate::algos::pprrank::{ppr_lists_typed,WalkLibrary};
use crate::algos::grad_utils::node_sampler::*;
use crate::algos::grad_utils::accumulator::GradientAccumulator;

use self::loss::*;
use self::model::{Mode,Model,NodeCounts};
use self::negatives::{HardNegatives, NegativeTypes, TypedNodes, RandomNegatives, HardPool, NegativePool};
use crate::vocab::Vocab;

/// How the learning rate changes over training.
#[derive(Clone,Copy,Debug,PartialEq)]
pub enum LearningRateSchedule {
    /// Linear warmup from alpha / 100 over the first 20% of updates, then cosine decay back to
    /// alpha / 100 by the last update.
    CosineWarmup,

    /// alpha throughout, as in the EP paper.
    Constant
}

impl LearningRateSchedule {
    /// The schedule over `total_updates` updates peaking at `alpha`, evaluated at the 1-based
    /// update count.
    pub fn scheduler(&self, alpha: f32, total_updates: usize) -> LRScheduler {
        match self {
            LearningRateSchedule::CosineWarmup => {
                let warm_up_steps = (total_updates as f32 / 5f32) as usize;
                LRScheduler::cos_decay(alpha / 100f32, alpha, warm_up_steps, total_updates)
            },
            LearningRateSchedule::Constant => LRScheduler::constant(alpha)
        }
    }
}

/// How feature embeddings are initialised when no warm start is given.
#[derive(Clone,Copy,Debug,PartialEq)]
pub enum EmbeddingInit {
    /// Each coordinate uniform in [-1, 1), then the embedding is scaled to unit length.
    UnitNorm,

    /// Glorot (Xavier) uniform, as in the EP paper: each coordinate from U(-l, l) with
    /// l = sqrt(6 / (num_features + dims)).
    GlorotUniform
}

/// How often the feature embeddings are updated.
#[derive(Clone,Copy,Debug,PartialEq)]
pub enum UpdateFrequency {
    /// After every batch: batches run in parallel and each applies its own update as it
    /// finishes.
    Batch,

    /// Once per epoch (pass): every batch computes its gradients against the same embeddings,
    /// they are summed over the whole pass, and one update applies the sum at the end.  Lower
    /// variance, but only `passes` updates in total, so it generally needs a larger learning rate
    /// or more passes.  Keeps an extra gradient table the size of the feature embeddings.
    Epoch
}

fn parse_choice<T: Copy>(what: &str, value: &str, choices: &[(&str, T)]) -> Result<T, Error> {
    choices.iter().find(|(name, _)| *name == value).map(|(_, v)| *v).ok_or_else(|| {
        let names: Vec<String> = choices.iter().map(|(n, _)| format!("{:?}", n)).collect();
        Error::InvalidArgument(format!("{} must be {}, got {:?}", what, names.join(" or "), value))
    })
}

/// "cosine" or "constant".
impl std::str::FromStr for LearningRateSchedule {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        parse_choice("lr_schedule", s, &[("cosine", LearningRateSchedule::CosineWarmup),
                                         ("constant", LearningRateSchedule::Constant)])
    }
}

/// "unit" or "glorot".
impl std::str::FromStr for EmbeddingInit {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        parse_choice("init", s, &[("unit", EmbeddingInit::UnitNorm), ("glorot", EmbeddingInit::GlorotUniform)])
    }
}

/// "batch" or "epoch".
impl std::str::FromStr for UpdateFrequency {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        parse_choice("update_frequency", s, &[("batch", UpdateFrequency::Batch), ("epoch", UpdateFrequency::Epoch)])
    }
}

#[derive(Clone,Copy,Debug)]
pub enum LossWeighting {
    DegreeLog,
    DegreeExponential(f32),
    None
}

/// Defines the propagator
#[derive(Debug)]
pub struct EmbeddingPropagation {
    /// Learning rate for updating feature embeddings
    pub alpha: f32,

    /// Loss to minimize.
    pub loss: Loss,

    /// Batch size to use.  Larger batches have fewer updates, but also lower variance
    pub batch_size: usize,

    /// Sice of the node embeddings.  Feature embeddings can be larger if they use attention
    pub d_model: usize,

    /// Number of passes to optimize for
    pub passes: usize,

    /// Hard negatives alongside the loss's random ones: none, from random walks, or the
    /// nearest nodes of a per-batch pool (margin and StarSpace losses).
    pub hard_negatives: HardNegatives,

    /// Which node types each anchor type's negatives may be (random and nearest ones alike).
    /// Needs node types, so only [`learn_features`](Self::learn_features) supports it.
    pub negative_types: Option<NegativeTypes>,

    /// Reweights losses according to the number of outbound edges they have
    pub loss_weighting: LossWeighting,

    /// Random seed
    pub seed: u64,

    /// We split out valid_pct of nodes to use for validation.
    pub valid_pct: f32,

    /// If added, we add noise to the gradients as a way to regularize the results; this can be
    /// useful when the model overfits and validation start to diverge.
    pub noise: f32,

    /// Whether to show a pretty indicator
    pub indicator: bool,

    /// Optimizer for the feature embeddings
    pub optimizer: OptimizerKind,

    /// Learning rate schedule
    pub lr_schedule: LearningRateSchedule,

    /// Initialisation of the feature embeddings when no warm start is given
    pub init: EmbeddingInit,

    /// Whether updates are applied after every batch or once per epoch
    pub update_frequency: UpdateFrequency,

    /// Learning rate of the model's own dense weights (attention's projections), on the same
    /// schedule as `alpha`.  Dense matrices every node uses need far smaller steps than sparse
    /// feature embeddings.
    pub dense_alpha: f32,

    /// The space node embeddings live in: pooled vectors are mapped into it before the loss
    /// (see [`crate::geometry`]).  Node embeddings are then built with this geometry too:
    /// [`FeatureAggregator::with_geometry`](crate::algos::aggregator::FeatureAggregator::with_geometry).
    pub geometry: Geometry
}

impl EmbeddingPropagation {
    /// Checks the settings can train: positive dims, batch size and learning rate, a
    /// non-negative dense learning rate and noise, all finite, and a validation share in [0, 1).
    /// Learning checks this first.
    pub fn validate(&self) -> Result<(), Error> {
        let bad = |what: &str, v: f32| Error::InvalidArgument(format!("{} must be finite and {}, got {}", what,
            if what == "alpha" { "positive" } else { "non-negative" }, v));
        if !(self.alpha.is_finite() && self.alpha > 0.) { return Err(bad("alpha", self.alpha)) }
        if !(self.dense_alpha.is_finite() && self.dense_alpha >= 0.) { return Err(bad("dense_alpha", self.dense_alpha)) }
        if !(self.noise.is_finite() && self.noise >= 0.) { return Err(bad("noise", self.noise)) }
        if self.d_model == 0 || self.batch_size == 0 {
            return Err(Error::InvalidArgument(format!(
                "dims and batch_size must be positive, got {} and {}", self.d_model, self.batch_size)))
        }
        if !(0. ..1.).contains(&self.valid_pct) {
            return Err(Error::InvalidArgument(format!("valid_pct must be in [0, 1), got {}", self.valid_pct)))
        }
        if let HardNegatives::Nearest(_) = self.hard_negatives {
            if !matches!(self.loss, Loss::MarginLoss(..) | Loss::StarSpace(..)) {
                return Err(Error::InvalidArgument(format!(
                    "nearest hard negatives need the margin or StarSpace loss, not {:?}", self.loss)))
            }
        }
        if self.negative_types.is_some() && matches!(self.hard_negatives, HardNegatives::RandomWalk(n) if n > 0) {
            return Err(Error::InvalidArgument(
                "random-walk hard negatives ignore node types; use nearest hard negatives with negative_types".into()))
        }
        if matches!(self.hard_negatives, HardNegatives::RandomWalk(n) if n > 0) {
            if let Loss::Listwise(_) = self.loss {
                return Err(Error::InvalidArgument("hard negatives don't apply to the listwise losses".into()))
            }
            if self.loss.negative_pool().is_some() {
                return Err(Error::InvalidArgument(
                    "random-walk hard negatives replace sampled negatives; the loss scores a negative pool".into()))
            }
        }
        if !self.loss.supports(&self.geometry) {
            return Err(Error::InvalidArgument(format!(
                "{:?} scores by dot product or cosine, so it needs geometry \"euclidean\", not {}",
                self.loss, self.geometry)))
        }
        Ok(())
    }

    /// Learns feature embeddings over a named graph and returns them named by feature.  Nodes
    /// without features get one of their own; `warm_start` continues from earlier feature
    /// embeddings, which must be indexed by the features.
    pub fn learn_features<M: Model>(
        &self,
        graph: &NamedGraph,
        features: &mut FeatureSet,
        warm_start: Option<NodeEmbeddings>,
        model: &M
    ) -> Result<NodeEmbeddings, Error> {
        features.prepare_for_learning(graph, warm_start.as_ref())?;
        // Offsets from a shared namespace's features start at zero.
        let offsets = |feature: usize| features.is_offset(feature);
        let starts_at_zero: Option<&dyn Fn(usize) -> bool> =
            if features.shared_namespace().is_some() { Some(&offsets) } else { None };
        let embeddings = self.learn_feature_embeddings(graph.graph(), &features.features,
                                                       warm_start.map(|w| w.embeddings), model,
                                                       Some(graph.vocab()), starts_at_zero)?;
        Ok(NodeEmbeddings { vocab: Arc::new(features.features.clone_vocab()), embeddings })
    }
}

/// The defaults the Python bindings use.
impl Default for EmbeddingPropagation {
    fn default() -> Self {
        EmbeddingPropagation {
            alpha: 0.9,
            loss: Loss::MarginLoss(1f32, 1),
            batch_size: 50,
            d_model: 100,
            passes: 100,
            hard_negatives: HardNegatives::None,
            negative_types: None,
            loss_weighting: LossWeighting::None,
            seed: crate::DEFAULT_SEED,
            valid_pct: 0.1,
            noise: 0.0,
            indicator: true,
            optimizer: OptimizerKind::Adam,
            lr_schedule: LearningRateSchedule::CosineWarmup,
            init: EmbeddingInit::UnitNorm,
            update_frequency: UpdateFrequency::Batch,
            dense_alpha: 1e-3,
            geometry: Geometry::Euclidean
        }
    }
}

impl EmbeddingPropagation {

    /// Learns the feature embeddings, and a model's own weights (attention's) in the model.
    pub fn learn<G: CGraph + CDFGraph + Send + Sync, M: Model>(
        &self, 
        graph: &G, 
        features: &FeatureStore,
        feature_embeddings: Option<EmbeddingStore>,
        model: &M
    ) -> Result<EmbeddingStore, Error> {
        if self.negative_types.is_some() {
            return Err(Error::InvalidArgument(
                "negative_types needs node types: learn with learn_features and a NamedGraph".into()))
        }
        self.learn_feature_embeddings(graph, features, feature_embeddings, model, None, None)
    }

    // The uber expensive function.  `starts_at_zero` picks the features initialised to zero
    // rather than randomly, when there is no warm start.
    fn learn_feature_embeddings<G: CGraph + CDFGraph + Send + Sync, M: Model>(
        &self,
        graph: &G,
        features: &FeatureStore,
        feature_embeddings: Option<EmbeddingStore>,
        model: &M,
        vocab: Option<&Vocab>,
        starts_at_zero: Option<&dyn Fn(usize) -> bool>
    ) -> Result<EmbeddingStore, Error> {
        self.validate()?;

        let mut rng = XorShiftRng::seed_from_u64(self.seed);

        let dims = self.d_model;
        let feature_embeddings = if let Some(embs) = feature_embeddings {
            embs
        } else {
            let mut fe = EmbeddingStore::new(features.num_features(), dims, Distance::Cosine);
            // Initialize embeddings as random
            initialize_embedding_store(&mut fe, self.init, &mut rng);
            if let Some(zero) = starts_at_zero {
                for idx in (0..fe.len()).filter(|idx| zero(*idx)) {
                    fe.get_embedding_mut(idx).fill(0f32);
                }
            }
            fe
        };
        model.prepare(feature_embeddings.dims(), &mut rng)?;

        let optimizer = FeatureOptimizer::new(self.optimizer,
            feature_embeddings.dims(),
            feature_embeddings.len());

        // Pull out validation idxs;
        let mut node_idxs: Vec<_> = (0..graph.len()).into_iter().collect();
        node_idxs.shuffle(&mut rng);
        let valid_idx = (graph.len() as f32 * self.valid_pct) as usize;
        let valid_idxs = node_idxs.split_off(graph.len() - valid_idx);

        // Number of update stpes
        let steps_per_pass = (node_idxs.len() as f32 / self.batch_size as f32).ceil() as usize;

        let pb = CLProgressBar::new((self.passes * steps_per_pass) as u64, self.indicator);
        
        // Enable/disable shared memory pool
        use_shared_pool(false);

        // Epoch updates sum every batch's gradients here and apply them at the end of the pass.
        let epoch_grads = match self.update_frequency {
            UpdateFrequency::Batch => None,
            UpdateFrequency::Epoch => Some(GradientAccumulator::new(
                feature_embeddings.len(), feature_embeddings.dims()))
        };

        // And the model's dense gradients, when it has weights of its own.
        let epoch_dense: std::sync::Mutex<Option<Vec<f32>>> = std::sync::Mutex::new(None);

        let updates_per_pass = if epoch_grads.is_some() { 1 } else { steps_per_pass };
        let total_updates = updates_per_pass * self.passes;
        let lr_scheduler = self.lr_schedule.scheduler(self.alpha, total_updates);

        // Noise 
        let noise_scheduler = if self.noise > 1e-9 {
            let min_noise = 1e-9f32;
            let decay = (((min_noise.ln()) - self.noise.ln()) / (total_updates as f32)).exp();
            LRScheduler::exp_decay(0.0, self.noise, decay)
        } else {
            LRScheduler::noop()
        };

        // Negatives come from every node, validation nodes included (they just aren't anchors):
        // a node that is never a negative is only ever pulled towards its neighbours, which in
        // the Poincaré ball draws it towards the origin, near everything.
        let num_nodes = graph.len();
        // Negatives by node type: each type's nodes, resolved once.
        let typed = match (&self.negative_types, vocab) {
            (Some(spec), Some(vocab)) => Some(TypedNodes::new(spec, vocab)?),
            (Some(_), None) => return Err(Error::InvalidArgument("negative_types needs the graph's node types".into())),
            (None, _) => None
        };
        let nearest = match self.hard_negatives { HardNegatives::Nearest(n) => Some(n), _ => None };
        let random_sampler = RandomNegatives::new(&self.hard_negatives, typed.as_ref(), num_nodes);
        let pool_size = self.loss.negative_pool();

        // A listwise loss's PPR lists, built once.
        let lists = match &self.loss {
            Loss::Listwise(listwise) => Some(ppr_lists_typed(
                graph, vocab, listwise.lists(), self.seed.wrapping_add(1), self.indicator)?),
            _ => None
        };

        let mut last_error = std::f32::INFINITY;
        let step = AtomicUsize::new(1);
        let mut valid_error = std::f32::INFINITY;
        
        for pass in 1..(self.passes + 1) {

            pb.update_message(|msg| {
                msg.clear();
                let cur_step = step.load(Ordering::Relaxed);
                let alpha = lr_scheduler.compute(cur_step);
                let noise = noise_scheduler.compute(cur_step);
                write!(msg, "Pass {}/{}, Train: {:.5}, Valid: {:.5}, LR: {:.5}, Noise: {:.5}", pass, self.passes, 
                       last_error, valid_error, alpha, noise)
                    .expect("Error writing out indicator message!");
            });

            if pass % 10 == 0 {
                println!();
            }

            // Shuffle for SGD
            node_idxs.shuffle(&mut rng);
            let err_cnt: (f32, usize) = node_idxs.par_iter().chunks(self.batch_size).enumerate().map(|(i, nodes)| {

                // Nearest hard negatives: this batch's pool, embedded with the current weights.
                let hard_pool = nearest.as_ref().map(|n| HardPool::build(
                    n, typed.as_ref(), num_nodes, features, &feature_embeddings, model, &self.geometry,
                    node_seed(self.seed, pass, i, usize::MAX)));
                // The pool a loss scores every node of.
                let pool = pool_size.map(|size| NegativePool::draw(
                    size, typed.as_ref(), num_nodes, node_seed(self.seed, pass, i, usize::MAX)));
                let negatives = BatchNegatives { sampler: &random_sampler, hard_pool: hard_pool.as_ref(),
                                                 pool: pool.as_ref(), lists: lists.as_ref() };

                let n_nodes = nodes.len();
                // Each node's gradients are summed into the batch's as they are produced.  Holding
                // every node's own map until the batch is done costs nodes x features x dims at
                // once, for each batch in flight; summed as they come, a batch holds about one
                // vector per distinct feature it touches.
                let batch = nodes.par_iter().filter_map(|node_id| {
                    let n_id = **node_id;
                    let mut rng = XorShiftRng::seed_from_u64(node_seed(self.seed, pass, i, n_id));
                    let params = model.params(Mode::Train);
                    let (mut loss, vars) = self.run_forward_pass(
                        graph, n_id, &features, &feature_embeddings,
                        model, &params, &negatives, &mut rng);

                    loss = match self.loss_weighting {
                        LossWeighting::DegreeLog => {
                            let decrease = (1f32 + graph.degree(n_id) as f32).ln();
                            loss / decrease
                        },
                        LossWeighting::DegreeExponential(weight) => {
                            let decrease = (graph.degree(n_id) as f32).powf(weight);
                            loss / decrease
                        },
                        LossWeighting::None => { loss }
                    };

                    let loss_value = loss.value()[0];

                    // Sometimes there are weird errors due to underflows in softmax
                    // In this case, just print the graph and don't return
                    if loss_value.is_nan() {
                        Graph::print_graph(&loss);
                        None
                    } else if loss_value > 0f32 {
                        let grads = self.extract_gradients(&loss, vars, model, &params);
                        Some((loss_value, grads))
                    } else {
                        None
                    }
                }).fold(BatchGradients::default, |mut sum, (loss_value, grads)| {
                    sum.add(loss_value, grads);
                    sum
                }).reduce(BatchGradients::default, BatchGradients::merge);

                let BatchGradients { features: mut all_grads, dense, error, nodes: cnt } = batch;

                if let Some(acc) = &epoch_grads {
                    // Applied once the whole pass is done.
                    all_grads.par_iter().for_each(|(feat, grad)| acc.add(*feat, grad));
                    if let Some(g) = dense {
                        let mut sum = epoch_dense.lock().expect("epoch dense gradients lock");
                        match sum.as_mut() {
                            Some(s) => s.iter_mut().zip(g.iter()).for_each(|(si, gi)| *si += gi),
                            None => *sum = Some(g)
                        }
                    }
                } else if cnt > 0 {
                    let cur_step = step.fetch_add(1, Ordering::Relaxed);
                    // Add gaussian noise to help regulate embeddings
                    if self.noise > 0.0 {
                        let noise = noise_scheduler.compute(cur_step);
                        all_grads.par_iter_mut().for_each(|(feat, emb)| {
                            let mut rng = XorShiftRng::seed_from_u64(node_seed(self.seed, pass, i, *feat));
                            emb.iter_mut().for_each(|ei| {
                                *ei += noise * rng.sample::<f32,StandardNormal>(StandardNormal);
                            });
                        });
                    }

                    // Backpropagate embeddings
                    let alpha = lr_scheduler.compute(cur_step);
                    optimizer.update(&feature_embeddings, all_grads, alpha, cur_step as f32);
                    if let Some(g) = dense {
                        model.update_dense(&g, self.dense_alpha * lr_scheduler.multiplier(cur_step));
                    }
                } else {
                    step.fetch_add(1, Ordering::Relaxed);
                }

                // Update progress bar
                pb.inc(1);
                if cnt > 0 {
                    error / n_nodes as f32
                } else {
                    0f32
                }
            })
            .map(|x| { if x.is_infinite() { (0f32, 1usize) } else { (x, 1usize) } })
            .reduce(|| (0f32, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));

            last_error = err_cnt.0 / if err_cnt.1 > 0 { err_cnt.1 as f32} else { 1f32 };

            if let Some(acc) = &epoch_grads {
                let cur_step = step.fetch_add(1, Ordering::Relaxed);
                let alpha = lr_scheduler.compute(cur_step);
                let noise = noise_scheduler.compute(cur_step);
                (0..acc.rows()).into_par_iter().for_each_init(|| vec![0f32; acc.dims()], |grad, feat| {
                    // Features no node in the pass touched aren't updated, as with batch updates.
                    if acc.take_row(feat, grad) {
                        if self.noise > 0.0 {
                            let mut rng = XorShiftRng::seed_from_u64(node_seed(self.seed, pass, 0, feat));
                            grad.iter_mut().for_each(|gi| {
                                *gi += noise * rng.sample::<f32,StandardNormal>(StandardNormal);
                            });
                        }
                        optimizer.update_row(&feature_embeddings, feat, grad, alpha, cur_step as f32);
                    }
                });
                if let Some(g) = epoch_dense.lock().expect("epoch dense gradients lock").take() {
                    model.update_dense(&g, self.dense_alpha * lr_scheduler.multiplier(cur_step));
                }
            }

            // Once-per-pass regularisation (AdamW's weight decay), at the schedule's position
            // after the pass's last update.
            let last_step = step.load(Ordering::Relaxed).saturating_sub(1).max(1);
            optimizer.end_pass(&feature_embeddings, lr_scheduler.multiplier(last_step));
            
            if valid_idxs.len() > 0 {
                // Validate.  We use the same random seed for consistency across iterations.
                let valid_errors = valid_idxs.par_iter().chunks(self.batch_size).enumerate().map(|(i, nodes)| {
                    let hard_pool = nearest.as_ref().map(|n| HardPool::build(
                        n, typed.as_ref(), num_nodes, features, &feature_embeddings, model, &self.geometry,
                        node_seed(self.seed.wrapping_sub(1), 0, i, usize::MAX)));
                    let pool = pool_size.map(|size| NegativePool::draw(
                        size, typed.as_ref(), num_nodes, node_seed(self.seed.wrapping_sub(1), 0, i, usize::MAX)));
                    let negatives = BatchNegatives { sampler: &random_sampler, hard_pool: hard_pool.as_ref(),
                                                     pool: pool.as_ref(), lists: lists.as_ref() };

                    nodes.par_iter().map(|node_id| {
                        let mut rng = XorShiftRng::seed_from_u64(self.seed.wrapping_sub(1));
                        // Without dropout: the validation loss measures the model as it embeds.
                        let loss = self.run_forward_pass(
                            graph, **node_id, &features, &feature_embeddings,
                            model, &model.params(Mode::Evaluate), &negatives, &mut rng).0;

                        loss.value()[0]
                    }).sum::<f32>()
                }).sum::<f32>();
                
                valid_error = valid_errors / valid_idxs.len() as f32;
            }
        }
        pb.finish();
        Ok(feature_embeddings)
    }

    /// One node's loss, and the feature variables of every embedding that went into it.
    fn run_forward_pass<G: CGraph + Send + Sync, R: Rng, M: Model>(
        &self,
        graph: &G,
        node: NodeID,
        features: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        model: &M,
        params: &M::Params,
        batch: &BatchNegatives,
        rng: &mut R
    ) -> (ANode, Vec<NodeCounts>) {
        if let Loss::Listwise(listwise) = &self.loss {
            return self.run_listwise_pass(listwise, graph, node, features, feature_embeddings, model, params, batch, rng)
        }
        let (sampler, pool) = (batch.sampler, batch.hard_pool);
        let g = &self.geometry;
        // h(v)
        let (hv_vars, hv) = model.construct_node_embedding(
            params, node, 1f32, features, &feature_embeddings, rng);
        
        // ~h(v), in the embedding space (the identity in Euclidean space)
        let (thv_vars, thv) = self.loss.construct_positive(
            params, graph, node, features, &feature_embeddings, model, rng);
        let thv = g.to_space_node(thv);
        
        // h(u)
        let num_negs = self.loss.negatives();
        let mut negatives = Vec::with_capacity(num_negs + self.hard_negatives.extra());
        // Negatives that are slots of the batch's pool, each embedded from its slot's seed so
        // the whole batch trains against one embedding of it.
        let mut shared = Vec::new();

        // Sample random negatives, from the graph or the pool, then add the pool's nodes nearest
        // the reconstruction.
        match pool {
            Some(pool) if pool.supplies_random() => {
                shared = pool.random(node, num_negs, rng);
                shared.extend(pool.nearest(graph, node, &thv.value(), g));
            },
            Some(pool) => {
                sampler.sample_negatives(graph, node, &mut negatives, num_negs, rng);
                negatives.extend(pool.nearest(graph, node, &thv.value(), g).into_iter().map(|slot| slot.node));
            },
            None => sampler.sample_negatives(graph, node, &mut negatives, num_negs, rng)
        }
        // Every admissible node of the loss's pool.
        if let Some(pool) = batch.pool {
            negatives.extend(pool.candidates(node));
        }
        // InfoNCE's exclusions: the anchor itself and, when masked, its neighbours.
        if let Loss::InfoNCE(infonce) = &self.loss {
            let mut neighbours = if infonce.mask_neighbours() { graph.get_edges(node).0.to_vec() } else { Vec::new() };
            neighbours.sort_unstable();
            negatives.retain(|n| *n != node && neighbours.binary_search(n).is_err());
        }

        let mut vars = Vec::with_capacity(negatives.len() + shared.len() + 2);
        vars.push(hv_vars);
        vars.push(thv_vars);
        let mut hus = Vec::with_capacity(negatives.len() + shared.len());
        negatives.into_iter().for_each(|neg_node| {
            let (hu_var, hu) = model.construct_node_embedding(params, neg_node, 1f32, features, &feature_embeddings, rng);
            vars.push(hu_var);
            hus.push(hu);
        });
        shared.into_iter().for_each(|slot| {
            let mut slot_rng = XorShiftRng::seed_from_u64(slot.seed);
            let (hu_var, hu) = model.construct_node_embedding(params, slot.node, 1f32, features, &feature_embeddings, &mut slot_rng);
            vars.push(hu_var);
            hus.push(hu);
        });

        // Into the embedding space, then the error.
        let hus: Vec<ANode> = hus.into_iter().map(|hu| g.to_space_node(hu)).collect();
        let loss = self.loss.compute(thv, g.to_space_node(hv), &hus, g);

        (loss, vars)

    }

    /// A listwise loss's forward pass: the node against its PPR list's entries (all, or a
    /// sample) and its negatives, each embedded from its own features.  A negative that is the
    /// node itself or one of the scored entries is left out, not redrawn.
    fn run_listwise_pass<G: CGraph + Send + Sync, R: Rng, M: Model>(
        &self,
        listwise: &ListwiseLoss,
        graph: &G,
        node: NodeID,
        features: &FeatureStore,
        feature_embeddings: &EmbeddingStore,
        model: &M,
        params: &M::Params,
        batch: &BatchNegatives,
        rng: &mut R
    ) -> (ANode, Vec<NodeCounts>) {
        let g = &self.geometry;
        let (list_nodes, list_weights) = match batch.lists {
            Some(lists) => lists.get(node),
            None => (&[][..], &[][..])
        };
        let (positives, positive_weights) = listwise.entries(list_nodes, list_weights, rng);
        if positives.is_empty() {
            return (Constant::scalar(0f32), Vec::new())
        }

        let mut negatives = Vec::new();
        batch.sampler.sample_negatives(graph, node, &mut negatives, listwise.negatives().sampled_count(), rng);
        if let Some(pool) = batch.pool {
            negatives.extend(pool.candidates(node));
        }
        negatives.retain(|n| *n != node && !positives.contains(n));

        let (hv_vars, hv) = model.construct_node_embedding(params, node, 1f32, features, feature_embeddings, rng);
        let mut vars = Vec::with_capacity(positives.len() + negatives.len() + 1);
        vars.push(hv_vars);
        let mut items = Vec::with_capacity(positives.len() + negatives.len());
        for other in positives.iter().chain(negatives.iter()) {
            let (item_vars, item) = model.construct_node_embedding(params, *other, 1f32, features, feature_embeddings, rng);
            vars.push(item_vars);
            items.push(g.to_space_node(item));
        }
        let mut weights = positive_weights.into_owned();
        weights.resize(items.len(), 0f32);
        let loss = listwise.compute(&g.to_space_node(hv), &items, &weights, g);
        (loss, vars)
    }

    /// The feature gradients, summed per feature, and the model's dense gradients (None without
    /// dense weights, or when any is non-finite, which skips this node's contribution as
    /// `extract_grads` skips non-finite feature gradients).
    fn extract_gradients<M: Model>(
        &self, 
        loss: &ANode,
        vars: Vec<NodeCounts>,
        model: &M,
        params: &M::Params
    ) -> (HashMap<usize, Vec<f32>>, Option<Vec<f32>>) {

        // Compute gradients
        let mut agraph = Graph::new();

        // This call is about 90% of the entire cost of the algorithm, and with attention the
        // graph is far deeper than with averaging.
        agraph.backward(&loss);

        let mut grads = HashMap::new();
        vars.into_iter().for_each(|node_vars| {
            extract_grads(&agraph, &mut grads, node_vars.into_iter());
        });

        let dense = model.dense_gradients(params, &agraph)
            .filter(|g| g.iter().all(|gi| gi.is_finite()));
        (grads, dense)
    }

}

/// The gradients of one batch, summed over its nodes: per feature, the dense (attention)
/// weights', the summed loss and how many nodes had one.
// std's HashMap rather than hashbrown's: the optimizer has had trouble draining hashbrown 0.13's.
#[derive(Default)]
struct BatchGradients {
    features: CHashMap<usize, Vec<f32>>,
    dense: Option<Vec<f32>>,
    error: f32,
    nodes: usize
}

impl BatchGradients {
    fn add_dense(&mut self, grad: Option<Vec<f32>>) {
        if let Some(g) = grad {
            match self.dense.as_mut() {
                Some(sum) => sum.iter_mut().zip(g.iter()).for_each(|(s, gi)| *s += gi),
                None => self.dense = Some(g)
            }
        }
    }

    fn add_feature(&mut self, feat: usize, grad: Vec<f32>) {
        match self.features.entry(feat) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                e.get_mut().iter_mut().zip(grad.iter()).for_each(|(ei, gi)| *ei += *gi);
            },
            std::collections::hash_map::Entry::Vacant(e) => { e.insert(grad); }
        }
    }

    /// Adds one node's loss and gradients.
    fn add(&mut self, loss: f32, (features, dense): (HashMap<usize, Vec<f32>>, Option<Vec<f32>>)) {
        self.error += loss;
        self.nodes += 1;
        self.add_dense(dense);
        for (feat, grad) in features.into_iter() {
            self.add_feature(feat, grad);
        }
    }

    /// The sum of two parts of a batch; the smaller is poured into the larger.
    fn merge(self, other: Self) -> Self {
        let (mut into, from) = if self.features.len() >= other.features.len() { (self, other) } else { (other, self) };
        into.error += from.error;
        into.nodes += from.nodes;
        into.add_dense(from.dense);
        for (feat, grad) in from.features.into_iter() {
            into.add_feature(feat, grad);
        }
        into
    }
}

/// Where one batch's negatives come from: the random sampler, the nearest hard negatives' pool,
/// the pool a loss scores every node of, and a listwise loss's PPR lists.
struct BatchNegatives<'x, 'a, 'b> {
    sampler: &'x RandomNegatives<'a, 'b>,
    hard_pool: Option<&'x HardPool<'a, 'b>>,
    pool: Option<&'x NegativePool<'a, 'b>>,
    lists: Option<&'x WalkLibrary>
}

/// We extract the gradients for each unique feature.  The same feature can appear as a separate
/// leaf in h(v), ~h(v) and each h(u), so its total gradient is the sum over every leaf.
pub fn extract_grads(
    graph: &Graph, 
    grads: &mut HashMap<usize, Vec<f32>>, 
    vars: impl Iterator<Item=(usize, (ANode, f32))>
) {
    for (feat_id, (var, _)) in vars {
        if let Some(grad) = graph.get_grad(&var) {
            if grad.iter().all(|gi| !(gi.is_nan() || gi.is_infinite())) {
                // Can get some nans in weird cases, such as the distance between
                // a node and it's reconstruction when it shares all features.
                // Since that's not all that helpful anyways, we simply ignore it and move on
                match grads.get_mut(&feat_id) {
                    Some(acc) => acc.iter_mut().zip(grad.iter()).for_each(|(a, g)| *a += *g),
                    None => { grads.insert(feat_id, grad); }
                }
            }
        }
    }
}

// Randomize embeddings.  Might make more sense to have in the embedding file.
fn initialize_embedding_store(es: &mut EmbeddingStore, init: EmbeddingInit, rng: &mut impl Rng) {
    match init {
        EmbeddingInit::UnitNorm => randomize_embedding_store(es, rng),
        EmbeddingInit::GlorotUniform => {
            let limit = (6f32 / (es.len() + es.dims()) as f32).sqrt();
            for idx in 0..es.len() {
                es.get_embedding_mut(idx).iter_mut().for_each(|ei| {
                    *ei = limit * (2f32 * rng.gen::<f32>() - 1f32);
                });
            }
        }
    }
}

fn randomize_embedding_store(es: &mut EmbeddingStore, rng: &mut impl Rng) {
    for idx in 0..es.len() {
        let e = es.get_embedding_mut(idx);
        let mut norm = 0f32;
        e.iter_mut().for_each(|ei| {
            *ei = 2f32 * rng.gen::<f32>() - 1f32;
            norm += ei.powf(2f32);
        });
        norm = norm.sqrt();
        e.iter_mut().for_each(|ei| *ei /= norm);
    }
}


#[cfg(test)]
mod ep_tests {
    use super::*;
    use crate::algos::utils::Sample;

    /// A feature can appear as a separate autograd leaf in h(v), ~h(v) and each h(u); its
    /// gradient is the sum over all of them.
    #[test]
    fn test_extract_grads_sums_shared_features() {
        let a = Variable::new(vec![1., 2.]);
        let b = Variable::new(vec![1., 2.]);
        let c = Variable::new(vec![5., 5.]);
        let loss = a.sum() + b.sum() * 3f32 + c.sum() * 2f32;

        let mut graph = Graph::new();
        graph.backward(&loss);

        let mut grads = HashMap::new();
        let first: Vec<(usize, (ANode, f32))> = vec![(7, (a, 1.))];
        let second: Vec<(usize, (ANode, f32))> = vec![(7, (b, 1.)), (9, (c, 1.))];
        extract_grads(&graph, &mut grads, first.into_iter());
        extract_grads(&graph, &mut grads, second.into_iter());

        assert_eq!(grads[&7], vec![4., 4.]);
        assert_eq!(grads[&9], vec![2., 2.]);
    }
    use crate::graph::{CumCSR,CSR};

    fn build_star_edges() -> Vec<(usize, usize, f32)> {
        let mut edges = Vec::new();
        let max = 100;
        for ni in 0..max {
            for no in (ni+1)..max {
                edges.push((ni, no, 1f32));
                edges.push((no, ni, 1f32));
            }
        }
        edges
    }

    #[test]
    fn test_simple_learn_dist() {
        let edges = build_star_edges();
        let csr = CSR::construct_from_edges(edges, false);
        let ccsr = CumCSR::convert(csr);
        
        let mut feature_store = FeatureStore::new(ccsr.len());
        feature_store.fill_missing_nodes();

        let model = super::model::AveragedFeatureModel::new(Sample::All, Sample::All, false, false);
        let ep = EmbeddingPropagation {
            alpha: 1e-2,
            loss: Loss::MarginLoss(1f32, 1usize),
            batch_size: 32,
            hard_negatives: HardNegatives::None,
            negative_types: None,
            loss_weighting: LossWeighting::None,
            d_model: 5,
            valid_pct: 0.0,
            passes: 50,
            noise: 0.0,
            seed: 202220222,
            indicator: false,
            optimizer: OptimizerKind::Adam,
            lr_schedule: LearningRateSchedule::CosineWarmup,
            init: EmbeddingInit::UnitNorm,
            update_frequency: UpdateFrequency::Batch,
            dense_alpha: 1e-3,
            geometry: Geometry::Euclidean
        };

        let embeddings = ep.learn(&ccsr, &feature_store, None, &model).unwrap();
        for idx in 0..embeddings.len() {
            let e = embeddings.get_embedding(idx);
            println!("{:?} -> {:?}", idx, e);
        }
    }

    /// Two 20-node cliques joined by a single edge.
    fn two_cliques() -> CumCSR {
        let mut edges = Vec::new();
        for c in 0..2 {
            for a in 0..20 {
                for b in 0..20 {
                    if a != b { edges.push((c * 20 + a, c * 20 + b, 1f32)); }
                }
            }
        }
        edges.push((0, 20, 1.));
        edges.push((20, 0, 1.));
        CumCSR::convert(CSR::construct_from_edges(edges, false))
    }

    fn quick_ep(update_frequency: UpdateFrequency, alpha: f32, passes: usize) -> EmbeddingPropagation {
        EmbeddingPropagation {
            alpha, passes, batch_size: 8, d_model: 8, valid_pct: 0.0, indicator: false,
            lr_schedule: LearningRateSchedule::Constant, init: EmbeddingInit::GlorotUniform,
            update_frequency, ..EmbeddingPropagation::default()
        }
    }

    /// The initial and trained feature embeddings, one feature per node.
    fn train(update_frequency: UpdateFrequency, alpha: f32, passes: usize) -> (EmbeddingStore, EmbeddingStore) {
        let graph = two_cliques();
        let mut features = FeatureStore::new(graph.len());
        features.fill_missing_nodes();
        let model = super::model::AveragedFeatureModel::new(Sample::All, Sample::All, false, false);
        // Same seed, so zero passes gives the starting point.
        let init = quick_ep(update_frequency, alpha, 0).learn(&graph, &features, None, &model).unwrap();
        let trained = quick_ep(update_frequency, alpha, passes).learn(&graph, &features, None, &model).unwrap();
        (init, trained)
    }

    /// The largest change to any coordinate between two stores.
    fn max_change(a: &EmbeddingStore, b: &EmbeddingStore) -> f32 {
        (0..a.len()).flat_map(|i| a.get_embedding(i).iter().zip(b.get_embedding(i))
            .map(|(x, y)| (x - y).abs()).collect::<Vec<_>>()).fold(0f32, f32::max)
    }

    /// One pass of epoch updates is a single Adam step, which moves each coordinate by at most
    /// alpha; batch updates take one step per batch.
    #[test]
    fn test_epoch_updates_apply_once_per_pass() {
        let alpha = 0.01;
        let (init, epoch) = train(UpdateFrequency::Epoch, alpha, 1);
        let moved = max_change(&init, &epoch);
        assert!(moved <= alpha * 1.0001 && moved > alpha * 0.5, "moved {} for alpha {}", moved, alpha);

        let (init, batch) = train(UpdateFrequency::Batch, alpha, 1);
        let moved = max_change(&init, &batch);
        assert!(moved > alpha * 1.5, "batch updates moved only {}", moved);
    }

    /// Epoch updates still learn: each clique ends up closer to itself than to the other.
    #[test]
    fn test_epoch_updates_learn() {
        let (_, embs) = train(UpdateFrequency::Epoch, 0.02, 100);
        let dist = |a: usize, b: usize| Distance::Cosine.compute(embs.get_embedding(a), embs.get_embedding(b));
        let within = (2..20).map(|i| dist(1, i)).sum::<f32>() / 18.;
        let across = (21..40).map(|i| dist(1, i)).sum::<f32>() / 19.;
        // Untrained, both are near 1.
        assert!(across - within > 1.0, "within-clique distance {}, across {}", within, across);
    }

    /// EP in the Poincaré ball learns too: each clique ends up closer to itself, by hyperbolic
    /// distance, than to the other, with either distance loss.
    #[test]
    fn test_poincare_ep_separates_the_cliques() {
        use crate::geometry::{Curvature, PoincareBall};
        let graph = two_cliques();
        let mut features = FeatureStore::new(graph.len());
        features.fill_missing_nodes();
        let model = super::model::AveragedFeatureModel::new(Sample::All, Sample::All, false, false);
        let ball = PoincareBall::new(Curvature::new(0.5).unwrap(), None).unwrap();
        for loss in [Loss::MarginLoss(1., 3), Loss::StarSpace(1., 3)] {
            let ep = EmbeddingPropagation { loss, geometry: Geometry::Poincare(ball),
                                            ..quick_ep(UpdateFrequency::Batch, 0.05, 30) };
            let embs = ep.learn(&graph, &features, None, &model).unwrap();
            let point = |i: usize| { let mut v = embs.get_embedding(i).to_vec(); ep.geometry.to_space(&mut v); v };
            let dist = |a: usize, b: usize| ball.curvature().distance(&point(a), &point(b));
            let within = (2..20).map(|i| dist(1, i)).sum::<f32>() / 18.;
            let across = (21..40).map(|i| dist(1, i)).sum::<f32>() / 19.;
            // The GPU trainer's clique test's criterion: StarSpace separates id-only cliques only
            // weakly in the ball (all distances grow together), the margin loss clearly.
            assert!(across > within, "{:?}: within-clique distance {}, across {}", loss, within, across);
        }
    }

    /// AdamW's weight decay is once per pass, so every feature decays by the same factor with
    /// batch and epoch updates alike, however many updates touched it.  A tiny learning rate
    /// makes the gradient steps negligible next to the decay.
    #[test]
    fn test_adamw_decay_is_per_pass_in_both_modes() {
        use crate::algos::grad_utils::optimizer::WeightDecay;
        let graph = two_cliques();
        let mut features = FeatureStore::new(graph.len());
        features.fill_missing_nodes();
        let model = super::model::AveragedFeatureModel::new(Sample::All, Sample::All, false, false);
        let (rate, passes) = (1f32, 3);
        let expected = (-rate * passes as f32).exp();
        for mode in [UpdateFrequency::Batch, UpdateFrequency::Epoch] {
            let ep = |passes| EmbeddingPropagation {
                optimizer: OptimizerKind::AdamW(WeightDecay::new(rate).unwrap()),
                ..quick_ep(mode, 1e-6, passes)
            };
            let init = ep(0).learn(&graph, &features, None, &model).unwrap();
            let trained = ep(passes).learn(&graph, &features, None, &model).unwrap();
            for i in 0..init.len() {
                for (a, b) in init.get_embedding(i).iter().zip(trained.get_embedding(i)) {
                    assert!((a * expected - b).abs() < 1e-4,
                        "{:?}: feature {} went from {} to {}, expected {}", mode, i, a, b, a * expected);
                }
            }
        }
    }

    /// Glorot uniform draws every coordinate from U(-l, l) with l = sqrt(6 / (rows + dims)).
    #[test]
    fn test_glorot_uniform_init() {
        let (rows, dims) = (1000, 128);
        let mut es = EmbeddingStore::new(rows, dims, Distance::Cosine);
        let mut rng = XorShiftRng::seed_from_u64(0);
        initialize_embedding_store(&mut es, EmbeddingInit::GlorotUniform, &mut rng);
        let limit = (6f32 / (rows + dims) as f32).sqrt();
        let mut max_abs = 0f32;
        for idx in 0..rows {
            for v in es.get_embedding(idx) {
                assert!(v.abs() <= limit, "{} outside +-{}", v, limit);
                max_abs = max_abs.max(v.abs());
            }
        }
        // The draws should fill the range, not collapse near zero.
        assert!(max_abs > 0.99 * limit, "max |v| {} for limit {}", max_abs, limit);
    }

    /// The default initialisation gives every embedding unit length.
    #[test]
    fn test_unit_norm_init() {
        let mut es = EmbeddingStore::new(10, 16, Distance::Cosine);
        let mut rng = XorShiftRng::seed_from_u64(0);
        initialize_embedding_store(&mut es, EmbeddingInit::UnitNorm, &mut rng);
        for idx in 0..10 {
            let norm = es.get_embedding(idx).iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1f32).abs() < 1e-5, "row {} has norm {}", idx, norm);
        }
    }


    /// Two cliques, each node with its own feature and one it shares with its pair (2k, 2k+1),
    /// so attention has several tokens per node to pool.
    fn two_cliques_with_pairs() -> (CumCSR, FeatureStore) {
        let graph = two_cliques();
        let mut features = FeatureStore::new(graph.len());
        for node in 0..graph.len() {
            features.set_features(node, [("n", node.to_string()), ("p", (node / 2).to_string())].into_iter());
        }
        (graph, features)
    }

    /// Five sampled neighbours per reconstruction keeps the debug-build test quick.
    fn attention_model() -> super::model::AttentionFeatureModel {
        super::model::AttentionFeatureModel::new(2, Sample::All, Sample::Fixed(5), false, false).unwrap()
    }

    fn attention_ep(update_frequency: UpdateFrequency, passes: usize) -> EmbeddingPropagation {
        EmbeddingPropagation { dense_alpha: 0.01, loss: Loss::StarSpace(0.5, 3), ..quick_ep(update_frequency, 0.05, passes) }
    }

    /// Node embeddings from the trained feature embeddings and the model's aggregator.
    fn embed_nodes(features: &FeatureStore, fe: &EmbeddingStore, model: &super::model::AttentionFeatureModel) -> Vec<Vec<f32>> {
        let weights = model.weights().unwrap();
        (0..features.num_nodes()).map(|node| {
            let x: Vec<&[f32]> = features.get_features(node).iter().map(|f| fe.get_embedding(*f)).collect();
            let mut out = vec![0f32; fe.dims()];
            weights.pool(&x, &vec![1f32; x.len()], &mut out);
            out
        }).collect()
    }

    /// CPU attention EP learns: each clique ends up closer to itself than to the other, and the
    /// projections train, the output projection leaving zero.
    #[test]
    fn test_attention_learns_the_cliques() {
        let (graph, features) = two_cliques_with_pairs();
        let model = attention_model();
        let fe = attention_ep(UpdateFrequency::Batch, 30).learn(&graph, &features, None, &model).unwrap();
        let weights = model.weights().unwrap();
        assert_eq!((weights.dims(), weights.heads(), weights.head_dims()), (8, 2, 8));
        assert!(weights.out().iter().any(|v| v.abs() > 1e-3), "the output projection didn't train");
        let embs = embed_nodes(&features, &fe, &model);
        let dist = |a: usize, b: usize| Distance::Cosine.compute(&embs[a], &embs[b]);
        let within = (2..20).map(|i| dist(1, i)).sum::<f32>() / 18.;
        let across = (21..40).map(|i| dist(1, i)).sum::<f32>() / 19.;
        assert!(across - within > 0.35, "within-clique distance {}, across {}", within, across);
    }

    /// One pass of epoch updates is one dense Adam step, so no attention weight moves by more
    /// than dense_alpha; batch updates take a step per batch.
    #[test]
    fn test_attention_epoch_updates_take_one_dense_step_per_pass() {
        let (graph, features) = two_cliques_with_pairs();
        let moved = |mode| {
            let start = attention_model();
            attention_ep(mode, 0).learn(&graph, &features, None, &start).unwrap();
            let model = attention_model();
            attention_ep(mode, 1).learn(&graph, &features, None, &model).unwrap();
            start.weights().unwrap().parameters().iter().zip(model.weights().unwrap().parameters())
                .map(|(a, b)| (a - b).abs()).fold(0f32, f32::max)
        };
        let epoch = moved(UpdateFrequency::Epoch);
        assert!(epoch > 0.005 && epoch <= 0.01 * 1.0001, "epoch mode moved {}", epoch);
        assert!(moved(UpdateFrequency::Batch) > 0.015);
    }

    /// Warm-start weights must fit the embeddings being trained.
    #[test]
    fn test_attention_warm_start_must_match_dims() {
        let (graph, features) = two_cliques_with_pairs();
        let model = attention_model();
        let mut rng = XorShiftRng::seed_from_u64(0);
        model.warm_start(super::attention::AttentionWeights::init(6, 2, &mut rng).unwrap()).unwrap();
        assert!(attention_ep(UpdateFrequency::Batch, 1).learn(&graph, &features, None, &model).is_err());
        assert!(model.warm_start(super::attention::AttentionWeights::init(8, 3, &mut rng).unwrap()).is_err());
        let fitting = super::attention::AttentionWeights::init(8, 2, &mut rng).unwrap();
        model.warm_start(fitting.clone()).unwrap();
        attention_ep(UpdateFrequency::Batch, 0).learn(&graph, &features, None, &model).unwrap();
        assert_eq!(*model.weights().unwrap(), fitting);
    }


    #[test]
    fn test_settings_parse_from_strings() {
        assert_eq!("constant".parse::<LearningRateSchedule>().unwrap(), LearningRateSchedule::Constant);
        assert_eq!("glorot".parse::<EmbeddingInit>().unwrap(), EmbeddingInit::GlorotUniform);
        assert_eq!("epoch".parse::<UpdateFrequency>().unwrap(), UpdateFrequency::Epoch);
        for bad in ["", "Cosine", "linear"] {
            assert!(matches!(bad.parse::<LearningRateSchedule>(), Err(Error::InvalidArgument(_))), "{}", bad);
        }
        assert!("step".parse::<UpdateFrequency>().is_err() && "xavier".parse::<EmbeddingInit>().is_err());
    }

    /// Queries and products in two communities; each query is linked to its community's
    /// products.  Its features: its own id only.
    fn two_markets() -> (NamedGraph, FeatureSet) {
        use crate::graph::EdgeType;
        use crate::named_graph::GraphBuilder;
        let mut gb = GraphBuilder::new();
        for c in 0..2 {
            for q in 0..8 {
                for p in 0..8 {
                    gb.add_edge(("query", format!("q{}-{}", c, q).as_str()), ("product", format!("p{}-{}", c, p).as_str()),
                                1., EdgeType::Undirected);
                }
            }
        }
        let graph = gb.build(true).unwrap();
        let features = FeatureSet::from_graph(&graph);
        (graph, features)
    }

    /// Cross-type random negatives, from the graph or the pool, with nearest hard negatives train
    /// in the Poincaré ball: each query's nearest products are its own market's.
    #[test]
    fn test_typed_nearest_negatives_learn_in_the_ball() {
        use crate::geometry::{Curvature, PoincareBall};
        use self::negatives::{NearestNegatives, RandomNegativeSource};
        for source in [RandomNegativeSource::Graph, RandomNegativeSource::Pool] {
            let (graph, mut features) = two_markets();
            let model = super::model::AveragedFeatureModel::new(Sample::All, Sample::All, false, false);
            let ball = PoincareBall::new(Curvature::new(0.5).unwrap(), None).unwrap();
            // Margin loss: on this toy, with only id features, StarSpace in the ball (on either
            // trainer) doesn't separate the markets, while the margin loss does.
            let ep = EmbeddingPropagation {
                loss: Loss::MarginLoss(1., 2), geometry: Geometry::Poincare(ball),
                hard_negatives: HardNegatives::Nearest(NearestNegatives::new(2, 16).unwrap().with_random(source)),
                negative_types: Some("query=product;product=query".parse().unwrap()),
                ..quick_ep(UpdateFrequency::Batch, 0.01, 60)
            };
            let embs = ep.learn_features(&graph, &mut features, None, &model).unwrap();
            let point = |t: &str, n: String| {
                let node = graph.node_id(t, &n).unwrap();
                let mut v = embs.embeddings.get_embedding(features.store().get_features(node)[0]).to_vec();
                ep.geometry.to_space(&mut v);
                v
            };
            // Each query's 8 nearest products are its own community's.
            let mut right = 0;
            for c in 0..2 {
                for q in 0..8 {
                    let x = point("query", format!("q{}-{}", c, q));
                    let mut d: Vec<(f32, usize)> = (0..2).flat_map(|cc| (0..8).map(move |p| (cc, p)))
                        .map(|(cc, p)| (ep.geometry.distance(&x, &point("product", format!("p{}-{}", cc, p))), cc))
                        .collect();
                    d.sort_by(|a, b| a.0.total_cmp(&b.0));
                    right += d[..8].iter().filter(|(_, cc)| *cc == c).count();
                }
            }
            assert!(right >= 120, "{:?}: {} of 128 nearest products in the query's own market", source, right);
            // Without node types, negative_types can't be resolved.
            assert!(ep.learn(graph.graph(), features.store(), None, &model).is_err());
        }
    }

    /// Mean cosine distance from node 1 to its own clique and to the other one.
    fn clique_distances(embs: &EmbeddingStore) -> (f32, f32) {
        let dist = |a: usize, b: usize| Distance::Cosine.compute(embs.get_embedding(a), embs.get_embedding(b));
        ((2..20).map(|i| dist(1, i)).sum::<f32>() / 18., (21..40).map(|i| dist(1, i)).sum::<f32>() / 19.)
    }

    fn averaged() -> super::model::AveragedFeatureModel {
        super::model::AveragedFeatureModel::new(Sample::All, Sample::All, false, false)
    }

    fn id_features(graph: &CumCSR) -> FeatureStore {
        let mut features = FeatureStore::new(graph.len());
        features.fill_missing_nodes();
        features
    }

    fn ppr_options() -> crate::algos::pprrank::PprListOptions {
        crate::algos::pprrank::PprListOptions::new(6, 60, Sample::steps(0.5).unwrap())
    }

    fn listwise(objective: ListObjective, negatives: Negatives, sample: Option<ListSample>) -> Loss {
        Loss::listwise(objective, 0.2, negatives, ppr_options(), sample).unwrap()
    }

    /// InfoNCE trains, with sampled negatives or a per-batch pool, with and without masking
    /// neighbours, in Euclidean space and in the ball.
    #[test]
    fn test_infonce_learns_the_cliques() {
        use crate::geometry::{Curvature, PoincareBall};
        let graph = two_cliques();
        let features = id_features(&graph);
        let cases = [(Negatives::sampled(5).unwrap(), false), (Negatives::sampled(5).unwrap(), true),
                     (Negatives::pool(12).unwrap(), false), (Negatives::pool(12).unwrap(), true)];
        for (negatives, mask) in cases {
            let ep = EmbeddingPropagation { loss: Loss::infonce(0.2, negatives, mask).unwrap(),
                                            ..quick_ep(UpdateFrequency::Batch, 0.02, 30) };
            let embs = ep.learn(&graph, &features, None, &averaged()).unwrap();
            let (within, across) = clique_distances(&embs);
            assert!(across - within > 0.5, "{:?} mask {}: within {}, across {}", negatives, mask, within, across);
        }
        // In the ball, with the tangent vectors clipped: unclipped, id-only features drift to
        // the edge, where every distance grows together.
        let ball = PoincareBall::new(Curvature::new(0.5).unwrap(), Some(1.0)).unwrap();
        let ep = EmbeddingPropagation { loss: Loss::infonce(0.5, Negatives::sampled(5).unwrap(), false).unwrap(),
                                        geometry: Geometry::Poincare(ball), ..quick_ep(UpdateFrequency::Batch, 0.02, 60) };
        let embs = ep.learn(&graph, &features, None, &averaged()).unwrap();
        let point = |i: usize| { let mut v = embs.get_embedding(i).to_vec(); ep.geometry.to_space(&mut v); v };
        let dist = |a: usize, b: usize| ball.curvature().distance(&point(a), &point(b));
        let within = (2..20).map(|i| dist(1, i)).sum::<f32>() / 18.;
        let across = (21..40).map(|i| dist(1, i)).sum::<f32>() / 19.;
        assert!(across - within > 0.2, "poincare: within {}, across {}", within, across);
    }

    /// Every listwise objective trains inside Embedding Propagation, with sampled or pooled
    /// negatives, whole lists or samples of them, and batch or epoch updates.
    #[test]
    fn test_listwise_losses_learn_the_cliques() {
        let graph = two_cliques();
        let features = id_features(&graph);
        let sampled = Negatives::sampled(5).unwrap();
        let cases = [
            (ListObjective::ListNet { passive: false }, sampled, None, UpdateFrequency::Batch),
            (ListObjective::ListNet { passive: true }, sampled, Some(ListSample::uniform(3).unwrap()), UpdateFrequency::Batch),
            (ListObjective::ListMLE, sampled, None, UpdateFrequency::Batch),
            (ListObjective::ListMLE, Negatives::pool(12).unwrap(), Some(ListSample::by_weight(3).unwrap()), UpdateFrequency::Batch),
            (ListObjective::ApproxNdcg, sampled, None, UpdateFrequency::Batch),
            (ListObjective::LambdaRank, sampled, None, UpdateFrequency::Batch),
            (ListObjective::LambdaRank, Negatives::pool(12).unwrap(), None, UpdateFrequency::Epoch),
        ];
        for (objective, negatives, sample, mode) in cases {
            let (alpha, passes) = if mode == UpdateFrequency::Epoch { (0.05, 100) } else { (0.02, 30) };
            let ep = EmbeddingPropagation { loss: listwise(objective, negatives, sample), valid_pct: 0.1,
                                            loss_weighting: LossWeighting::DegreeLog, ..quick_ep(mode, alpha, passes) };
            let embs = ep.learn(&graph, &features, None, &averaged()).unwrap();
            let (within, across) = clique_distances(&embs);
            // Each node lists 6 of its 19 clique-mates, a different 6 per node, so the cliques
            // tighten less than they would if every node listed the same few.
            assert!(across - within > 0.35, "{:?} {:?} {:?}: within {}, across {}", objective, negatives, sample, within, across);
        }
    }

    /// A listwise loss with attention pooling, feature sampling and dropout, in the ball.
    #[test]
    fn test_listwise_trains_with_attention_and_dropout() {
        use super::model::Dropout;
        let (graph, features) = two_cliques_with_pairs();
        let p = Dropout::new(0.1).unwrap();
        let model = super::model::AttentionFeatureModel::new(2, Sample::Fixed(2), Sample::Fixed(5), false, false).unwrap()
            .with_dropout(p, p);
        let ep = EmbeddingPropagation { loss: listwise(ListObjective::ListNet { passive: false }, Negatives::sampled(4).unwrap(), None),
                                        valid_pct: 0.1, ..attention_ep(UpdateFrequency::Batch, 20) };
        let fe = ep.learn(&graph, &features, None, &model).unwrap();
        assert!(model.weights().unwrap().out().iter().any(|v| v.abs() > 1e-3), "the output projection didn't train");
        let embs = embed_nodes(&features, &fe, &model);
        let dist = |a: usize, b: usize| Distance::Cosine.compute(&embs[a], &embs[b]);
        let within = (2..20).map(|i| dist(1, i)).sum::<f32>() / 18.;
        let across = (21..40).map(|i| dist(1, i)).sum::<f32>() / 19.;
        assert!(across - within > 0.35, "within-clique distance {}, across {}", within, across);
    }

    /// Typed listwise training: each query's list holds products only, its negatives are
    /// products, and its nearest products end up its own market's.
    #[test]
    fn test_listwise_with_typed_lists_and_negatives() {
        let (graph, mut features) = two_markets();
        let lists = crate::algos::pprrank::PprListOptions { other_type_only: true, ..ppr_options() };
        for negatives in [Negatives::sampled(4).unwrap(), Negatives::pool(12).unwrap()] {
            let ep = EmbeddingPropagation {
                loss: Loss::listwise(ListObjective::ListMLE, 0.2, negatives, lists, None).unwrap(),
                negative_types: Some("query=product;product=query".parse().unwrap()),
                ..quick_ep(UpdateFrequency::Batch, 0.02, 40)
            };
            let embs = ep.learn_features(&graph, &mut features, None, &averaged()).unwrap();
            let point = |t: &str, n: String| {
                let node = graph.node_id(t, &n).unwrap();
                embs.embeddings.get_embedding(features.store().get_features(node)[0]).to_vec()
            };
            let mut right = 0;
            for c in 0..2 {
                for q in 0..8 {
                    let x = point("query", format!("q{}-{}", c, q));
                    let mut d: Vec<(f32, usize)> = (0..2).flat_map(|cc| (0..8).map(move |p| (cc, p)))
                        .map(|(cc, p)| (Distance::Cosine.compute(&x, &point("product", format!("p{}-{}", cc, p))), cc))
                        .collect();
                    d.sort_by(|a, b| a.0.total_cmp(&b.0));
                    right += d[..8].iter().filter(|(_, cc)| *cc == c).count();
                }
            }
            assert!(right >= 120, "{:?}: {} of 128 nearest products in the query's own market", negatives, right);
            // Lists by node type need the node types.
            assert!(EmbeddingPropagation { negative_types: None, ..ep }.learn(graph.graph(), features.store(), None, &averaged()).is_err());
        }
    }

    /// The forward pass leaves out what the losses exclude: for a listwise loss the node itself
    /// and its list's entries, for InfoNCE the node and (masked) its neighbours.  A node with an
    /// empty list has no loss and no variables.
    #[test]
    fn test_forward_pass_exclusions() {
        // Two cliques, plus node 40, which nothing leads out of: its list is empty.
        let mut edges = Vec::new();
        for c in 0..2 {
            for a in 0..20 {
                for b in 0..20 {
                    if a != b { edges.push((c * 20 + a, c * 20 + b, 1f32)); }
                }
            }
        }
        edges.push((39, 40, 1.));
        let graph = CumCSR::convert(CSR::construct_from_edges(edges, false));
        let features = id_features(&graph);
        let model = averaged();
        let mut fe = EmbeddingStore::new(features.num_features(), 4, Distance::Cosine);
        let mut rng = XorShiftRng::seed_from_u64(2);
        initialize_embedding_store(&mut fe, EmbeddingInit::UnitNorm, &mut rng);
        let lists = ppr_lists_typed(&graph, None, &ppr_options(), 3, false).unwrap();
        assert!(lists.get(40).0.is_empty() && lists.get(1).0.len() == 6);
        let sampler = RandomNegatives::new(&HardNegatives::None, None, graph.len());
        let pool = NegativePool::draw(400, None, graph.len(), 5);
        let params = model.params(Mode::Train);

        let ep = EmbeddingPropagation { loss: listwise(ListObjective::ListMLE, Negatives::pool(400).unwrap(), None),
                                        ..quick_ep(UpdateFrequency::Batch, 0.01, 1) };
        let batch = BatchNegatives { sampler: &sampler, hard_pool: None, pool: Some(&pool), lists: Some(&lists) };
        let (loss, vars) = ep.run_forward_pass(&graph, 40, &features, &fe, &model, &params, &batch, &mut rng);
        assert_eq!(loss.value()[0], 0.);
        assert!(vars.is_empty());

        let positives = lists.get(1).0;
        let admissible = pool.candidates(1).count();
        let scored = pool.candidates(1).filter(|n| !positives.contains(n)).count();
        assert!(pool.candidates(1).all(|n| n != 1) && scored < admissible, "the pool holds some of the list");
        let (loss, vars) = ep.run_forward_pass(&graph, 1, &features, &fe, &model, &params, &batch, &mut rng);
        assert!(loss.value()[0] > 0.);
        assert_eq!(vars.len(), 1 + positives.len() + scored);

        // Sampled negatives that hit the list are dropped, not redrawn.
        let ep = EmbeddingPropagation { loss: listwise(ListObjective::ListMLE, Negatives::sampled(200).unwrap(), None), ..ep };
        let batch = BatchNegatives { pool: None, ..batch };
        let (_, vars) = ep.run_forward_pass(&graph, 1, &features, &fe, &model, &params, &batch, &mut rng);
        assert!(vars.len() < 1 + positives.len() + 200 && vars.len() > 1 + positives.len() + 100, "{}", vars.len());

        // InfoNCE over the pool: everything but node 1, and with masking but its clique too.
        for (mask, expected) in [(false, admissible), (true, pool.candidates(1).filter(|n| *n >= 20).count())] {
            let ep = EmbeddingPropagation { loss: Loss::infonce(0.2, Negatives::pool(400).unwrap(), mask).unwrap(), ..quick_ep(UpdateFrequency::Batch, 0.01, 1) };
            let batch = BatchNegatives { pool: Some(&pool), lists: None, ..batch };
            let (loss, vars) = ep.run_forward_pass(&graph, 1, &features, &fe, &model, &params, &batch, &mut rng);
            assert!(loss.value()[0] > 0.);
            assert_eq!(vars.len(), 2 + expected, "mask_neighbours {}", mask);
        }
    }

    /// The row-wise optimizers train Embedding Propagation.
    #[test]
    fn test_rowwise_optimizers_learn() {
        let graph = two_cliques();
        let features = id_features(&graph);
        for (optimizer, alpha) in [(OptimizerKind::RowwiseAdam, 0.02), (OptimizerKind::RowwiseAdagrad, 0.1)] {
            for mode in [UpdateFrequency::Batch, UpdateFrequency::Epoch] {
                let passes = if mode == UpdateFrequency::Epoch { 150 } else { 40 };
                let ep = EmbeddingPropagation { optimizer, ..quick_ep(mode, alpha, passes) };
                let (within, across) = clique_distances(&ep.learn(&graph, &features, None, &averaged()).unwrap());
                assert!(across - within > 0.8, "{:?} {:?}: within {}, across {}", optimizer, mode, within, across);
            }
        }
    }

    /// Training with embedding dropout still learns, and a model evaluates the same with or
    /// without it (the validation loss runs without dropout).
    #[test]
    fn test_embedding_dropout_trains() {
        use super::model::Dropout;
        let graph = two_cliques();
        let features = id_features(&graph);
        let model = averaged().with_embedding_dropout(Dropout::new(0.3).unwrap());
        let ep = EmbeddingPropagation { valid_pct: 0.1, ..quick_ep(UpdateFrequency::Batch, 0.02, 40) };
        let embs = ep.learn(&graph, &features, None, &model).unwrap();
        let (within, across) = clique_distances(&embs);
        assert!(across - within > 0.8, "within {}, across {}", within, across);

        // The validation forward pass: the same loss from the dropout model as from a plain one.
        let sampler = RandomNegatives::new(&HardNegatives::None, None, graph.len());
        let batch = BatchNegatives { sampler: &sampler, hard_pool: None, pool: None, lists: None };
        let start = quick_ep(UpdateFrequency::Batch, 0.02, 0).learn(&graph, &features, None, &model).unwrap();
        let loss_of = |m: &super::model::AveragedFeatureModel, mode: Mode, seed: u64| {
            let mut rng = XorShiftRng::seed_from_u64(seed);
            ep.run_forward_pass(&graph, 0, &features, &start, m, &m.params(mode), &batch, &mut rng).0.value()[0]
        };
        let plain = averaged();
        for seed in 0..8 {
            assert_eq!(loss_of(&model, Mode::Evaluate, seed), loss_of(&plain, Mode::Evaluate, seed));
            assert_eq!(loss_of(&model, Mode::Evaluate, seed), loss_of(&model, Mode::Evaluate, seed));
        }
        assert!((0..8).any(|seed| loss_of(&model, Mode::Train, seed) != loss_of(&plain, Mode::Train, seed)),
                "dropout changes the training loss");
    }

    /// Features loaded under a shared namespace: the node-type features (offsets) start at zero,
    /// the shared ones and a featureless node's own don't; a warm start is left alone; and the
    /// offsets train away from zero.
    #[test]
    fn test_offsets_start_at_zero() {
        use crate::feature_store::FeatureNamespace;
        let (graph, mut features) = two_markets();
        let path = std::env::temp_dir().join(format!("cloverleaf-ep-offsets-{}", std::process::id()));
        let mut lines = String::new();
        for c in 0..2 {
            for i in 0..7 {
                lines.push_str(&format!("query\tq{}-{}\tmarket{} item{}\n", c, i, c, i));
                lines.push_str(&format!("product\tp{}-{}\tmarket{} item{}\n", c, i, c, i));
            }
        }
        std::fs::write(&path, lines).unwrap();
        let res = features.load_into(path.to_str().unwrap(), &FeatureNamespace::node_type_and_shared("word").unwrap());
        std::fs::remove_file(&path).unwrap();
        res.unwrap();

        let ep = |passes| EmbeddingPropagation { loss: Loss::StarSpace(0.5, 3), ..quick_ep(UpdateFrequency::Batch, 0.02, passes) };
        let init = ep(0).learn_features(&graph, &mut features, None, &averaged()).unwrap();
        let is_zero = |e: &NodeEmbeddings, f: usize| e.embeddings.get_embedding(f).iter().all(|v| *v == 0.);
        let (mut offsets, mut others) = (0, 0);
        for f in 0..features.num_features() {
            let (namespace, _) = features.feature_name(f).unwrap();
            let offset = namespace == "query" || namespace == "product";
            assert_eq!(is_zero(&init, f), offset, "feature {:?}", features.feature_name(f));
            if offset { offsets += 1 } else { others += 1 }
        }
        // 2 market + 7 item words per node type; the 9 shared words, and 4 featureless nodes.
        assert_eq!((offsets, others), (2 * 9, 9 + 4));

        let trained = ep(10).learn_features(&graph, &mut features, None, &averaged()).unwrap();
        let moved = (0..features.num_features()).filter(|f| features.is_offset(*f) && !is_zero(&trained, *f)).count();
        assert!(moved > offsets / 2, "{} of {} offsets trained", moved, offsets);

        // A warm start keeps its values, zero or not.
        let kept = ep(0).learn_features(&graph, &mut features, Some(NodeEmbeddings {
            vocab: trained.vocab.clone(), embeddings: trained.embeddings }), &averaged()).unwrap();
        assert_eq!((0..features.num_features()).filter(|f| features.is_offset(*f) && !is_zero(&kept, *f)).count(), moved);
    }

    /// The trainer's schedule: cosine with a fifth of the updates as warmup, from and back to
    /// alpha / 100, or constant.
    #[test]
    fn test_learning_rate_schedule() {
        let cosine = LearningRateSchedule::CosineWarmup.scheduler(0.5, 100);
        assert!((cosine.compute(20) - 0.5).abs() < 1e-6 && (cosine.compute(100) - 0.005).abs() < 1e-6);
        assert!((cosine.compute(10) - (0.005 + 0.5 * 0.495)).abs() < 1e-6, "{}", cosine.compute(10));
        let want = 0.005 + 0.5 * 0.495 * (1. + (std::f32::consts::PI * 0.5).cos());
        assert!((cosine.compute(60) - want).abs() < 1e-6);
        let constant = LearningRateSchedule::Constant.scheduler(0.5, 100);
        assert_eq!((constant.compute(1), constant.compute(100)), (0.5, 0.5));
    }

    /// Hard negatives don't combine with the listwise losses or with a loss's negative pool.
    #[test]
    fn test_validate_rejects_hard_negatives_with_the_new_losses() {
        use self::negatives::NearestNegatives;
        let sampled = Negatives::sampled(3).unwrap();
        let pool = Negatives::pool(8).unwrap();
        let nearest = HardNegatives::Nearest(NearestNegatives::new(1, 4).unwrap());
        let listnet = |n| listwise(ListObjective::ListNet { passive: false }, n, None);
        let bad = [
            EmbeddingPropagation { loss: listnet(sampled), hard_negatives: HardNegatives::RandomWalk(1), ..EmbeddingPropagation::default() },
            EmbeddingPropagation { loss: listnet(sampled), hard_negatives: nearest, ..EmbeddingPropagation::default() },
            EmbeddingPropagation { loss: Loss::infonce(0.1, sampled, false).unwrap(), hard_negatives: nearest, ..EmbeddingPropagation::default() },
            EmbeddingPropagation { loss: Loss::infonce(0.1, pool, false).unwrap(), hard_negatives: HardNegatives::RandomWalk(1),
                                   ..EmbeddingPropagation::default() },
        ];
        for ep in bad.iter() {
            assert!(ep.validate().is_err(), "{:?}", ep);
        }
        let good = [
            EmbeddingPropagation { loss: Loss::infonce(0.1, sampled, true).unwrap(), hard_negatives: HardNegatives::RandomWalk(1),
                                   ..EmbeddingPropagation::default() },
            EmbeddingPropagation { loss: listnet(pool), geometry: Geometry::new("poincare", Some(1.), None).unwrap(),
                                   ..EmbeddingPropagation::default() },
        ];
        for ep in good.iter() {
            ep.validate().unwrap();
        }
    }

    /// Settings that can't train are rejected before training starts.
    #[test]
    fn test_validate_rejects_untrainable_settings() {
        assert!(EmbeddingPropagation::default().validate().is_ok());
        let bad = [
            EmbeddingPropagation { alpha: 0., ..EmbeddingPropagation::default() },
            EmbeddingPropagation { dense_alpha: f32::NAN, ..EmbeddingPropagation::default() },
            EmbeddingPropagation { batch_size: 0, ..EmbeddingPropagation::default() },
            EmbeddingPropagation { d_model: 0, ..EmbeddingPropagation::default() },
            EmbeddingPropagation { valid_pct: 1., ..EmbeddingPropagation::default() },
            EmbeddingPropagation { noise: -1., ..EmbeddingPropagation::default() },
            EmbeddingPropagation { loss: Loss::RankLoss(0.5, 3),
                geometry: Geometry::new("poincare", Some(1.), None).unwrap(), ..EmbeddingPropagation::default() },
            EmbeddingPropagation { loss: Loss::RankLoss(0.5, 3),
                hard_negatives: HardNegatives::Nearest(self::negatives::NearestNegatives::new(1, 4).unwrap()),
                ..EmbeddingPropagation::default() },
            EmbeddingPropagation { hard_negatives: HardNegatives::RandomWalk(2),
                negative_types: Some("query=product".parse().unwrap()), ..EmbeddingPropagation::default() },
        ];
        let graph = two_cliques();
        let mut features = FeatureStore::new(graph.len());
        features.fill_missing_nodes();
        let model = super::model::AveragedFeatureModel::new(Sample::All, Sample::All, false, false);
        for ep in bad.iter() {
            assert!(ep.validate().is_err());
            assert!(ep.learn(&graph, &features, None, &model).is_err());
        }
    }

    /// FeatureModel picks the model, warm-starts attention only, and gives each model's aggregator.
    #[test]
    fn test_feature_model() {
        use super::model::FeatureModel;
        use crate::algos::aggregator::FeatureAggregator;
        let averaged = FeatureModel::new(None, Sample::All, Sample::All, false, false).unwrap();
        assert_eq!(averaged.aggregator().unwrap().to_string(), "Averaged");
        let mut rng = XorShiftRng::seed_from_u64(1);
        let weights = FeatureAggregator::attention(super::attention::AttentionWeights::init(8, 2, &mut rng).unwrap());
        assert!(averaged.warm_start_from(&weights, 8).is_err());
        let attention = FeatureModel::new(Some(2), Sample::All, Sample::All, false, false).unwrap();
        assert!(attention.aggregator().is_none(), "no weights before training or a warm start");
        assert!(attention.warm_start_from(&FeatureAggregator::averaged(), 8).is_err());
        assert!(attention.warm_start_from(&weights, 6).is_err());
        attention.warm_start_from(&weights, 8).unwrap();
        assert_eq!(attention.aggregator().unwrap().attention_weights(), weights.attention_weights());
        assert!(FeatureModel::new(Some(0), Sample::All, Sample::All, false, false).is_err());
    }

}
