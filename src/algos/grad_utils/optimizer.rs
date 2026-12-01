//! Defines the actual gradient optimizers for SGD.
//! Nothing particularly special about these, just canonical versions of the ones used in practice.
use rayon::prelude::*;
use crate::embeddings::EmbeddingStore;
use crate::distance::Distance;
use std::collections::{HashMap as CHashMap};
use std::sync::atomic::{AtomicU32, Ordering};

/// Optimizer trait.  We provide it the feature set, the gradient maps, and a few other details
/// (such as alpha==learning rate), and it optimizes.
pub trait Optimizer: Sync {
    /// Applies one feature's gradient.  `step` is the 1-based count of updates applied so far,
    /// including this one.
    fn update_row(
        &self,
        feature_embeddings: &EmbeddingStore,
        feat_id: usize,
        grad: &[f32],
        alpha: f32,
        step: f32
    );

    /// Called once at the end of every pass, with the learning rate schedule's multiplier there
    /// (see [`LRScheduler::multiplier`](super::scheduler::LRScheduler::multiplier)).  For
    /// regularisation that should happen once per pass whatever the number of updates.  Does
    /// nothing by default.
    fn end_pass(&self, _feature_embeddings: &EmbeddingStore, _schedule_multiplier: f32) {}

    /// Applies a batch of per-feature gradients in parallel.
    fn update(
        &self, 
        feature_embeddings: &EmbeddingStore,
        grads: CHashMap<usize, Vec<f32>>,
        alpha: f32,
        step: f32
    ) {
        grads.into_par_iter().for_each(|(feat_id, grad)| {
            self.update_row(feature_embeddings, feat_id, &grad, alpha, step);
        });
    }

}

/// Decoupled weight decay rate for AdamW.  Always finite and non-negative.
#[derive(Clone,Copy,Debug,PartialEq)]
pub struct WeightDecay(f32);

impl WeightDecay {
    /// The default rate, about 0.1% shrinkage a pass.
    pub const DEFAULT: f32 = 0.001;

    pub fn new(rate: f32) -> Option<Self> {
        if rate.is_finite() && rate >= 0f32 { Some(WeightDecay(rate)) } else { None }
    }

    pub fn rate(&self) -> f32 {
        self.0
    }
}

/// Which optimizer the learners use.
#[derive(Clone,Copy,Debug,PartialEq)]
pub enum OptimizerKind {
    /// Adam (Kingma & Ba, 2015).
    Adam,

    /// AdamW (Loshchilov & Hutter, 2019): Adam plus weight decay applied directly to the weights
    /// rather than folded into the gradient, so the decay isn't rescaled by Adam's per-parameter
    /// step sizes.  The rate is per pass: at the end of each pass every feature embedding is
    /// multiplied by `exp(-m * rate)`, where `m` is the learning rate schedule's multiplier.
    AdamW(WeightDecay),

    /// Adam with one second moment per feature rather than per coordinate:
    /// `v = b2 v + (1 - b2) mean_d(g^2)`, and the step is
    /// `lr * (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)`.  Keeps the full first moment and
    /// one float per feature, a third less state than Adam.
    RowwiseAdam,

    /// Adagrad with one accumulator per feature: `v += mean_d(g^2)`, and the step is
    /// `lr * g / (sqrt(v) + eps)`.  No momentum or bias correction, and only one float of state
    /// per feature.
    RowwiseAdagrad
}

impl OptimizerKind {
    /// AdamW with weight decay `rate` per pass, which must be finite and non-negative.
    pub fn adamw(rate: f32) -> Result<Self, crate::error::Error> {
        WeightDecay::new(rate).map(OptimizerKind::AdamW).ok_or_else(|| crate::error::Error::InvalidArgument(
            format!("weight_decay must be finite and non-negative, got {}", rate)))
    }
}

/// Adam Optimizer, with optional decoupled weight decay (AdamW).  Should basically be always
/// preferred over momentum due to better performance in almost all cases.  Requires 3x the
/// learnable parameters (aka all the feature embeddings): the weights plus the first and second
/// moments.  Weight decay adds no memory.
///
/// Gradient updates are sparse: only features with a gradient in a batch are touched.  Weight
/// decay is not: it is applied to every feature once per pass (see [`Optimizer::end_pass`]), so
/// how much a feature decays doesn't depend on how often it gets a gradient, on whether updates
/// are per batch or per pass, or on the base learning rate.  Decaying a feature only when it was
/// updated would tie its decay to its frequency, and decaying it lazily for the updates it missed
/// would need a step counter per feature.
pub struct AdamOptimizer {
    beta_1: f32,
    beta_2: f32,
    eps: f32,
    weight_decay: f32,
    mom: EmbeddingStore,
    var: EmbeddingStore
}

impl AdamOptimizer {
    /// Adam, or AdamW for [`OptimizerKind::AdamW`]; the row-wise kinds have their own
    /// optimizers ([`FeatureOptimizer::new`] picks).
    pub fn new(kind: OptimizerKind, dims: usize, length: usize) -> Self {
        let weight_decay = match kind {
            OptimizerKind::AdamW(wd) => wd.rate(),
            OptimizerKind::Adam | OptimizerKind::RowwiseAdam | OptimizerKind::RowwiseAdagrad => 0f32
        };
        let mom = EmbeddingStore::new(length, dims, Distance::Cosine);
        let var = EmbeddingStore::new(length, dims, Distance::Cosine);
        AdamOptimizer { beta_1: 0.9, beta_2: 0.999, eps: 1e-8, weight_decay, mom, var }
    }
}

impl Optimizer for AdamOptimizer {

    fn update_row(
        &self,
        feature_embeddings: &EmbeddingStore,
        feat_id: usize,
        grad: &[f32],
        alpha: f32,
        step: f32
    ) {
        let t = step;
        {
            // Can get some nans in weird cases, such as the distance between
            // a node and it's reconstruction when it shares all features.
            // We just skip over those weird ones.
            if grad.iter().all(|gi| !gi.is_nan()) {

                // Update first order mean
                let mom = self.mom.get_embedding_mut_hogwild(feat_id);
                mom.iter_mut().zip(grad.iter()).for_each(|(m_i, g_i)| {
                    *m_i = self.beta_1 * *m_i + (1. - self.beta_1) * g_i;
                });

                // Update secord order variance 
                let var = self.var.get_embedding_mut_hogwild(feat_id);
                var.iter_mut().zip(grad.iter()).for_each(|(v_i, g_i)| {
                    *v_i = self.beta_2 * *v_i + (1. - self.beta_2) * g_i.powf(2.);
                });

                // Create the new grad and update
                let emb = feature_embeddings.get_embedding_mut_hogwild(feat_id);
                let bias_1 = 1. - self.beta_1.powf(t);
                let bias_2 = 1. - self.beta_2.powf(t);
                emb.iter_mut().zip(mom.iter().zip(var.iter())).for_each(|(e_i, (m_i, v_i))| {
                    let m_i = m_i / bias_1;
                    let v_i = v_i / bias_2;
                    let g_i = m_i / (v_i.sqrt() + self.eps);
                    *e_i -= alpha * g_i;
                });

            }
        }
    }

    /// Weight decay: `exp` keeps the factor in (0, 1], so a large rate can't flip signs.
    fn end_pass(&self, feature_embeddings: &EmbeddingStore, schedule_multiplier: f32) {
        if self.weight_decay > 0. && schedule_multiplier > 0. {
            let factor = (-schedule_multiplier * self.weight_decay).exp();
            (0..feature_embeddings.len()).into_par_iter().for_each(|feat_id| {
                feature_embeddings.get_embedding_mut_hogwild(feat_id).iter_mut()
                    .for_each(|e_i| *e_i *= factor);
            });
        }
    }
}

/// One f32 per feature, updated from many threads the way the embeddings are (a feature's row
/// is only ever written by the update that owns it in a batch; concurrent batches race benignly).
struct RowScalars(Vec<AtomicU32>);

impl RowScalars {
    fn zeros(rows: usize) -> Self {
        let zero = 0f32.to_bits();
        RowScalars((0..rows).map(|_| AtomicU32::new(zero)).collect())
    }

    fn get(&self, row: usize) -> f32 {
        f32::from_bits(self.0[row].load(Ordering::Relaxed))
    }

    fn set(&self, row: usize, value: f32) {
        self.0[row].store(value.to_bits(), Ordering::Relaxed);
    }
}

fn mean_square(grad: &[f32]) -> f32 {
    grad.iter().map(|g| g * g).sum::<f32>() / grad.len().max(1) as f32
}

/// Row-wise Adam ([`OptimizerKind::RowwiseAdam`]): the first moment per coordinate, the second
/// one per feature.  Sparse, like [`AdamOptimizer`]: only features with a gradient are touched.
pub struct RowwiseAdam {
    beta_1: f32,
    beta_2: f32,
    eps: f32,
    mom: EmbeddingStore,
    var: RowScalars
}

impl RowwiseAdam {
    pub fn new(dims: usize, length: usize) -> Self {
        RowwiseAdam { beta_1: 0.9, beta_2: 0.999, eps: 1e-8,
                      mom: EmbeddingStore::new(length, dims, Distance::Cosine), var: RowScalars::zeros(length) }
    }
}

impl Optimizer for RowwiseAdam {
    fn update_row(&self, feature_embeddings: &EmbeddingStore, feat_id: usize, grad: &[f32], alpha: f32, step: f32) {
        if !grad.iter().all(|gi| !gi.is_nan()) {
            return
        }
        let mom = self.mom.get_embedding_mut_hogwild(feat_id);
        mom.iter_mut().zip(grad.iter()).for_each(|(m_i, g_i)| {
            *m_i = self.beta_1 * *m_i + (1. - self.beta_1) * g_i;
        });
        let var = self.beta_2 * self.var.get(feat_id) + (1. - self.beta_2) * mean_square(grad);
        self.var.set(feat_id, var);

        let bias_1 = 1. - self.beta_1.powf(step);
        let bias_2 = 1. - self.beta_2.powf(step);
        let denom = (var / bias_2).sqrt() + self.eps;
        let emb = feature_embeddings.get_embedding_mut_hogwild(feat_id);
        emb.iter_mut().zip(mom.iter()).for_each(|(e_i, m_i)| {
            *e_i -= alpha * (m_i / bias_1) / denom;
        });
    }
}

/// Row-wise Adagrad ([`OptimizerKind::RowwiseAdagrad`]): one accumulated mean squared gradient
/// per feature, and nothing else.  Sparse: only features with a gradient are touched.
pub struct RowwiseAdagrad {
    eps: f32,
    sums: RowScalars
}

impl RowwiseAdagrad {
    pub fn new(length: usize) -> Self {
        RowwiseAdagrad { eps: 1e-8, sums: RowScalars::zeros(length) }
    }
}

impl Optimizer for RowwiseAdagrad {
    fn update_row(&self, feature_embeddings: &EmbeddingStore, feat_id: usize, grad: &[f32], alpha: f32, _step: f32) {
        if !grad.iter().all(|gi| !gi.is_nan()) {
            return
        }
        let sum = self.sums.get(feat_id) + mean_square(grad);
        self.sums.set(feat_id, sum);
        let denom = sum.sqrt() + self.eps;
        let emb = feature_embeddings.get_embedding_mut_hogwild(feat_id);
        emb.iter_mut().zip(grad.iter()).for_each(|(e_i, g_i)| {
            *e_i -= alpha * g_i / denom;
        });
    }
}

/// The feature embeddings' optimizer, whichever [`OptimizerKind`] was chosen.
pub enum FeatureOptimizer {
    Adam(AdamOptimizer),
    RowwiseAdam(RowwiseAdam),
    RowwiseAdagrad(RowwiseAdagrad)
}

impl FeatureOptimizer {
    /// The optimizer of `kind` for `length` features of `dims` dimensions.
    pub fn new(kind: OptimizerKind, dims: usize, length: usize) -> Self {
        match kind {
            OptimizerKind::Adam | OptimizerKind::AdamW(_) => FeatureOptimizer::Adam(AdamOptimizer::new(kind, dims, length)),
            OptimizerKind::RowwiseAdam => FeatureOptimizer::RowwiseAdam(RowwiseAdam::new(dims, length)),
            OptimizerKind::RowwiseAdagrad => FeatureOptimizer::RowwiseAdagrad(RowwiseAdagrad::new(length))
        }
    }
}

impl Optimizer for FeatureOptimizer {
    fn update_row(&self, feature_embeddings: &EmbeddingStore, feat_id: usize, grad: &[f32], alpha: f32, step: f32) {
        match self {
            FeatureOptimizer::Adam(o) => o.update_row(feature_embeddings, feat_id, grad, alpha, step),
            FeatureOptimizer::RowwiseAdam(o) => o.update_row(feature_embeddings, feat_id, grad, alpha, step),
            FeatureOptimizer::RowwiseAdagrad(o) => o.update_row(feature_embeddings, feat_id, grad, alpha, step)
        }
    }

    fn end_pass(&self, feature_embeddings: &EmbeddingStore, schedule_multiplier: f32) {
        match self {
            FeatureOptimizer::Adam(o) => o.end_pass(feature_embeddings, schedule_multiplier),
            FeatureOptimizer::RowwiseAdam(o) => o.end_pass(feature_embeddings, schedule_multiplier),
            FeatureOptimizer::RowwiseAdagrad(o) => o.end_pass(feature_embeddings, schedule_multiplier)
        }
    }
}

/// Adam over a dense parameter vector, such as attention's projection weights, which every
/// update touches in full.  Counts its own steps for the bias correction.
pub struct DenseAdam {
    beta_1: f32,
    beta_2: f32,
    eps: f32,
    steps: i32,
    mom: Vec<f32>,
    var: Vec<f32>
}

impl DenseAdam {
    pub fn new(len: usize) -> Self {
        DenseAdam { beta_1: 0.9, beta_2: 0.999, eps: 1e-8, steps: 0, mom: vec![0.; len], var: vec![0.; len] }
    }

    /// One step on `params` with gradient `grad` and learning rate `alpha`.
    pub fn step(&mut self, params: &mut [f32], grad: &[f32], alpha: f32) {
        assert!(params.len() == self.mom.len() && grad.len() == self.mom.len(), "parameter count");
        self.steps += 1;
        let bias_1 = 1. - self.beta_1.powi(self.steps);
        let bias_2 = 1. - self.beta_2.powi(self.steps);
        for (((p, g), m), v) in params.iter_mut().zip(grad).zip(self.mom.iter_mut()).zip(self.var.iter_mut()) {
            *m = self.beta_1 * *m + (1. - self.beta_1) * g;
            *v = self.beta_2 * *v + (1. - self.beta_2) * g * g;
            *p -= alpha * (*m / bias_1) / ((*v / bias_2).sqrt() + self.eps);
        }
    }
}


#[cfg(test)]
mod optimizer_tests {

    #[test]
    fn test_adamw_constructor_checks_the_rate() {
        assert_eq!(OptimizerKind::adamw(0.1).unwrap(), OptimizerKind::AdamW(WeightDecay::new(0.1).unwrap()));
        assert!(OptimizerKind::adamw(-1.).is_err() && OptimizerKind::adamw(f32::NAN).is_err());
    }

    use super::*;

    /// A constant gradient moves every parameter by alpha per step, in the gradient's
    /// opposite direction, as sparse Adam does.
    #[test]
    fn test_dense_adam_steps_are_alpha_sized() {
        let mut adam = DenseAdam::new(2);
        let mut params = vec![0f32, 0f32];
        for step in 1..4 {
            adam.step(&mut params, &[2., -3.], 0.1);
            assert!((params[0] + 0.1 * step as f32).abs() < 1e-4, "{:?}", params);
            assert!((params[1] - 0.1 * step as f32).abs() < 1e-4, "{:?}", params);
        }
    }

    /// With bias correction at step t, a constant gradient gives m_hat = g and v_hat = g^2, so
    /// every Adam step moves the weight by exactly alpha (minus eps).
    #[test]
    fn test_adam_steps_are_alpha_sized_with_constant_grad() {
        let fe = EmbeddingStore::new(1, 1, Distance::Cosine);
        let adam = AdamOptimizer::new(OptimizerKind::Adam, 1, 1);
        let mut last = 0f32;
        for step in 1..6 {
            let mut grads = CHashMap::new();
            grads.insert(0usize, vec![2f32]);
            adam.update(&fe, grads, 0.1, step as f32);
            let cur = fe.get_embedding(0)[0];
            assert!(((last - cur) - 0.1).abs() < 1e-4, "step {} moved {}", step, last - cur);
            last = cur;
        }
    }

    fn store_with(values: &[f32]) -> EmbeddingStore {
        let fe = EmbeddingStore::new(values.len(), 1, Distance::Cosine);
        for (i, v) in values.iter().enumerate() {
            fe.get_embedding_mut_hogwild(i)[0] = *v;
        }
        fe
    }

    /// Updates don't decay: AdamW's gradient step is exactly Adam's.
    #[test]
    fn test_adamw_update_matches_adam() {
        let adam_fe = store_with(&[1.0]);
        let adamw_fe = store_with(&[1.0]);
        let adam = AdamOptimizer::new(OptimizerKind::Adam, 1, 1);
        let adamw = AdamOptimizer::new(OptimizerKind::AdamW(WeightDecay::new(0.5).unwrap()), 1, 1);
        for (opt, fe) in [(&adam, &adam_fe), (&adamw, &adamw_fe)] {
            let mut grads = CHashMap::new();
            grads.insert(0usize, vec![2f32]);
            opt.update(fe, grads, 0.1, 1.0);
        }
        assert!((adam_fe.get_embedding(0)[0] - 0.9).abs() < 1e-4);
        assert_eq!(adam_fe.get_embedding(0)[0], adamw_fe.get_embedding(0)[0]);
    }

    /// The end of a pass multiplies every feature by exp(-multiplier * rate), whether or not it
    /// had a gradient.
    #[test]
    fn test_adamw_end_pass_decays_every_feature() {
        let fe = store_with(&[1.0, -2.0]);
        let adamw = AdamOptimizer::new(OptimizerKind::AdamW(WeightDecay::new(0.5).unwrap()), 1, 2);
        adamw.end_pass(&fe, 0.4);
        let factor = (-0.2f32).exp();
        assert!((fe.get_embedding(0)[0] - factor).abs() < 1e-6, "{}", fe.get_embedding(0)[0]);
        assert!((fe.get_embedding(1)[0] + 2. * factor).abs() < 1e-6, "{}", fe.get_embedding(1)[0]);
    }

    /// A huge rate shrinks weights toward zero but never flips their sign.
    #[test]
    fn test_adamw_end_pass_never_flips_sign() {
        let fe = store_with(&[1.0]);
        let adamw = AdamOptimizer::new(OptimizerKind::AdamW(WeightDecay::new(50.).unwrap()), 1, 1);
        adamw.end_pass(&fe, 1.0);
        let w = fe.get_embedding(0)[0];
        assert!(w >= 0. && w < 1e-6, "{}", w);
    }

    /// Adam has no decay, and a zero schedule multiplier means no decay for AdamW.
    #[test]
    fn test_end_pass_without_decay_is_a_no_op() {
        let fe = store_with(&[1.0]);
        AdamOptimizer::new(OptimizerKind::Adam, 1, 1).end_pass(&fe, 1.0);
        AdamOptimizer::new(OptimizerKind::AdamW(WeightDecay::new(0.5).unwrap()), 1, 1).end_pass(&fe, 0.0);
        assert_eq!(fe.get_embedding(0)[0], 1.0);
    }

    fn apply(kind: OptimizerKind, weights: &[f32], steps: &[Vec<(usize, Vec<f32>)>], alpha: f32) -> Vec<Vec<f32>> {
        let dims = 2;
        let fe = EmbeddingStore::new(weights.len() / dims, dims, Distance::Cosine);
        for row in 0..fe.len() {
            fe.get_embedding_mut_hogwild(row).copy_from_slice(&weights[row * dims..(row + 1) * dims]);
        }
        let opt = FeatureOptimizer::new(kind, dims, fe.len());
        for (i, step) in steps.iter().enumerate() {
            opt.update(&fe, step.iter().cloned().collect(), alpha, (i + 1) as f32);
        }
        (0..fe.len()).map(|r| fe.get_embedding(r).to_vec()).collect()
    }

    fn close(a: &[f32], b: &[f64]) -> bool {
        a.iter().zip(b.iter()).all(|(x, y)| (*x as f64 - y).abs() < 1e-6)
    }

    /// Row-wise Adam against the formulas, by hand in f64: m per coordinate, one v per row from
    /// the mean squared gradient, both bias-corrected by the global step.  Row 1 has no gradient
    /// at step 1 and isn't touched; row 0 has none at step 2.
    #[test]
    fn test_rowwise_adam_matches_the_formulas() {
        let (b1, b2, eps, lr) = (0.9f64, 0.999f64, 1e-8f64, 0.1f64);
        let g1 = [0.5f64, -1.5];
        let g2 = [2.0f64, 0.25];
        let g3 = [-1.0f64, 3.0];
        let got = apply(OptimizerKind::RowwiseAdam, &[1., 2., 3., 4.],
            &[vec![(0, vec![0.5, -1.5])], vec![(1, vec![2.0, 0.25])], vec![(0, vec![-1.0, 3.0])]], lr as f32);

        // Row 0: steps 1 and 3.
        let mut w = [1f64, 2.];
        let (mut m, mut v) = ([0f64; 2], 0f64);
        for (t, g) in [(1, g1), (3, g3)] {
            for d in 0..2 { m[d] = b1 * m[d] + (1. - b1) * g[d]; }
            v = b2 * v + (1. - b2) * (g[0] * g[0] + g[1] * g[1]) / 2.;
            let denom = (v / (1. - b2.powi(t))).sqrt() + eps;
            for d in 0..2 { w[d] -= lr * (m[d] / (1. - b1.powi(t))) / denom; }
        }
        assert!(close(&got[0], &w), "{:?} vs {:?}", got[0], w);

        // Row 1: step 2 only, corrected for t = 2.
        let v = (1. - b2) * (g2[0] * g2[0] + g2[1] * g2[1]) / 2.;
        let denom = (v / (1. - b2.powi(2))).sqrt() + eps;
        let w1: Vec<f64> = (0..2).map(|d| [3f64, 4.][d] - lr * ((1. - b1) * g2[d] / (1. - b1.powi(2))) / denom).collect();
        assert!(close(&got[1], &w1), "{:?} vs {:?}", got[1], w1);
        // One second moment per row: both coordinates share a denominator, so the first step
        // moves them in proportion to the gradient, unlike Adam, which moves each by lr.
        let first = apply(OptimizerKind::RowwiseAdam, &[0., 0.], &[vec![(0, vec![0.5, -1.5])]], 0.1);
        assert!((first[0][1] / first[0][0] + 3.).abs() < 1e-4, "{:?}", first);
        let adam = apply(OptimizerKind::Adam, &[0., 0.], &[vec![(0, vec![0.5, -1.5])]], 0.1);
        assert!((adam[0][0] + 0.1).abs() < 1e-5 && (adam[0][1] - 0.1).abs() < 1e-5, "{:?}", adam);
    }

    /// Row-wise Adagrad: v += mean(g^2); w -= lr g / (sqrt(v) + eps), without bias correction
    /// or momentum, whatever the step count.
    #[test]
    fn test_rowwise_adagrad_matches_the_formulas() {
        let (eps, lr) = (1e-8f64, 0.1f64);
        let grads = [[0.5f64, -1.5], [2.0, 0.25], [-1.0, 3.0]];
        let got = apply(OptimizerKind::RowwiseAdagrad, &[1., 2., 3., 4.],
            &[vec![(0, vec![0.5, -1.5])], vec![(0, vec![2.0, 0.25]), (1, vec![2.0, 0.25])], vec![(0, vec![-1.0, 3.0])]],
            lr as f32);
        let mut w = [1f64, 2.];
        let mut v = 0f64;
        for g in grads {
            v += (g[0] * g[0] + g[1] * g[1]) / 2.;
            for d in 0..2 { w[d] -= lr * g[d] / (v.sqrt() + eps); }
        }
        assert!(close(&got[0], &w), "{:?} vs {:?}", got[0], w);
        let v1 = (4. + 0.0625) / 2f64;
        let w1 = [3. - lr * 2. / (v1.sqrt() + eps), 4. - lr * 0.25 / (v1.sqrt() + eps)];
        assert!(close(&got[1], &w1), "{:?} vs {:?}", got[1], w1);
    }

    /// The row-wise optimizers keep one float per row for the second moment, don't decay at the
    /// end of a pass, and skip NaN gradients.
    #[test]
    fn test_rowwise_state_and_end_pass() {
        assert_eq!(RowwiseAdam::new(16, 10).var.0.len(), 10);
        assert_eq!(RowwiseAdagrad::new(10).sums.0.len(), 10);
        for kind in [OptimizerKind::RowwiseAdam, OptimizerKind::RowwiseAdagrad] {
            let fe = store_with(&[1.0, -2.0]);
            let opt = FeatureOptimizer::new(kind, 1, 2);
            opt.end_pass(&fe, 1.0);
            opt.update_row(&fe, 0, &[f32::NAN], 0.1, 1.);
            assert_eq!((fe.get_embedding(0)[0], fe.get_embedding(1)[0]), (1.0, -2.0), "{:?}", kind);
        }
        // AdamW still decays through the dispatching optimizer.
        let fe = store_with(&[1.0]);
        FeatureOptimizer::new(OptimizerKind::adamw(0.5).unwrap(), 1, 1).end_pass(&fe, 1.0);
        assert!((fe.get_embedding(0)[0] - (-0.5f32).exp()).abs() < 1e-6);
    }

    #[test]
    fn test_weight_decay_rejects_negative_and_non_finite() {
        assert!(WeightDecay::new(0.0).is_some());
        assert!(WeightDecay::new(0.01).is_some());
        assert!(WeightDecay::new(-0.01).is_none());
        assert!(WeightDecay::new(f32::NAN).is_none());
        assert!(WeightDecay::new(f32::INFINITY).is_none());
    }
}
