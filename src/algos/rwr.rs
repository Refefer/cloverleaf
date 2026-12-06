//! Classic Random walk with Restarts.  This uses the Rp3b algorithm to allow biasing toward/away
//! from popular nodes to rarer nodes.  
use hashbrown::{HashMap,HashSet};
use rand::prelude::*;
use rand_xorshift::XorShiftRng;
use rand_distr::{Binomial,Distribution,StandardNormal};
use rayon::prelude::*;

use crate::graph::{Graph,NodeID,CDFtoP,CDFGraph};
use crate::error::Error;
use crate::sampler::{Sampler, Weighted, Unweighted, weighted_sample_cdf};
use crate::algos::utils::Sample;

/// How a walk picks its next edge.  A node's walks step together, so each method is asked for
/// several samples of one node's edges at a time.
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub enum EdgeSampling {
    /// Every edge is equally likely, whatever its weight.
    Uniform,
    /// In proportion to weight, every sample an independent draw by binary search on the row's
    /// CDF: O(log degree) each.
    #[default]
    Exact,
    /// In proportion to weight, as in XWalk (Eskreis-Winkler et al., 2023): the first sample is
    /// an exact draw and the rest come from a Metropolis-Hastings chain started there: O(1)
    /// each.  The chain proposes an edge a normally distributed number of places along the row
    /// from the current one ([`MH_PROPOSAL_VARIANCE`]); rows are sorted by weight, so nearby
    /// edges have similar weights and most proposals are accepted.  The samples have the right
    /// distribution but are correlated, more so on rows with skewed weights, where a given
    /// number of walks is worth fewer independent draws.
    MetropolisHastings,
}

/// Variance of the Metropolis-Hastings proposal's step along a row, as a fraction of the row's
/// length squared.  The step's standard deviation is never less than one place.
pub const MH_PROPOSAL_VARIANCE: f32 = 0.005;

impl EdgeSampling {
    /// Adds `walks` samples of `node`'s edges to `entries`, as counts per neighbour.  Walks at a
    /// node without out edges restart from `origin`.
    fn draw<G: CDFGraph>(
        self,
        graph: &G,
        node: NodeID,
        walks: usize,
        origin: NodeID,
        rng: &mut impl Rng,
        entries: &mut HashMap<NodeID, usize>
    ) {
        if walks == 0 { return }
        let (edges, weights) = graph.get_edges(node);
        if edges.is_empty() {
            *entries.entry(origin).or_insert(0) += walks;
            return;
        }
        // A draw above the row's last CDF entry (rounding) belongs to the last edge.
        let last = edges.len() - 1;
        match self {
            EdgeSampling::Uniform => for _ in 0..walks {
                *entries.entry(edges[rng.gen_range(0..=last)]).or_insert(0) += 1;
            },
            EdgeSampling::Exact => for _ in 0..walks {
                let idx = weighted_sample_cdf(weights, rng).min(last);
                *entries.entry(edges[idx]).or_insert(0) += 1;
            },
            EdgeSampling::MetropolisHastings => {
                let probs = CDFtoP::new(weights);
                let mut cur_idx = weighted_sample_cdf(weights, rng).min(last);
                *entries.entry(edges[cur_idx]).or_insert(0) += 1;
                let sd = (MH_PROPOSAL_VARIANCE.sqrt() * edges.len() as f32).max(1.);
                for _ in 1..walks {
                    // A step past the heaviest edge (the row's last) is reflected back and one
                    // before the lightest is rejected: both keep the proposal symmetric, so the
                    // acceptance test needs only the two probabilities.
                    let step = (rng.sample::<f32, _>(StandardNormal) * sd).round() as i64;
                    let mut candidate = cur_idx as i64 + step;
                    // Reflected about the row's end, not its last edge: one place past the end
                    // lands on the last edge, which is what makes the two directions equal.
                    if candidate > last as i64 { candidate = 2 * last as i64 + 1 - candidate; }
                    // A rejected proposal counts the current edge again: the repeats are what
                    // give a heavy edge its share.
                    if candidate >= 0 && rng.gen::<f32>() * probs.prob(cur_idx) < probs.prob(candidate as usize) {
                        cur_idx = candidate as usize;
                    }
                    *entries.entry(edges[cur_idx]).or_insert(0) += 1;
                }
            }
        }
    }
}

/// The most samples drawn from one node in one go.  A node holding more walks than this (the
/// start node, on the first step) has them drawn in pieces of this size, on separate threads;
/// a step with no more samples than this in total runs on the calling thread.
const DRAW_CHUNK: usize = 4096;

/// Seed for the rng [`seeded_rollouts`] draws rollout seeds from, when none is given.
pub const ROLLOUT_SEED: u64 = crate::DEFAULT_SEED + 125;

#[derive(Clone,Copy,Debug)]
pub struct RWR {
    pub steps: Sample,
    pub walks: usize,
    pub beta: f32,
    pub single_threaded: bool,
    pub seed: u64,
    /// How walks pick their next edge.
    pub sampling: EdgeSampling
}

impl RWR {
    /// A walker with the defaults the Python bindings use: beta of 0.5, multithreaded, the
    /// default seed and exact edge sampling.
    pub fn new(steps: Sample, walks: usize) -> Self {
        RWR { steps, walks, beta: 0.5, single_threaded: false, seed: crate::DEFAULT_SEED,
              sampling: EdgeSampling::default() }
    }

    /// [`new`](Self::new) with the walk length given as a restart parameter: `restarts` >= 1
    /// walks that many steps, 0 < `restarts` < 1 stops after each step with that probability.
    /// Anything else is an [`Error::InvalidArgument`].
    pub fn from_restarts(restarts: f32, walks: usize) -> Result<Self, Error> {
        let steps = Sample::steps(restarts).map_err(|_| Error::InvalidArgument(
            "restarts must be in (0, 1) or [1, inf)".into()))?;
        Ok(RWR::new(steps, walks))
    }

    /// Each node's score as the end of a walk from `start_node`, discounted by degree.
    ///
    /// The walks advance level by level: all the walks standing on a node take their next step
    /// together, drawn as [`EdgeSampling`] says, so each row is read once per step however many
    /// walks pass through it.  A step's nodes are sampled on every core unless
    /// `single_threaded`.  Each node's samples are seeded from the walker's seed, the step and
    /// the node, so the scores are the same on one thread or many.
    pub fn sample<G: CDFGraph + Send + Sync>(
        &self, 
        graph: &G, 
        start_node: NodeID
    ) -> HashMap<NodeID, f32> {
        let mut ends: HashMap<NodeID, usize> = HashMap::new();
        let mut level: Vec<(NodeID, usize)> = Vec::new();
        // Zero-length walks end where they start.
        if matches!(self.steps, Sample::Fixed(0)) {
            ends.insert(start_node, self.walks);
        } else if self.walks > 0 {
            level.push((start_node, self.walks));
        }

        let merge = |mut a: HashMap<NodeID, usize>, mut b: HashMap<NodeID, usize>| {
            if a.len() < b.len() { std::mem::swap(&mut a, &mut b); }
            b.into_iter().for_each(|(k, v)| *a.entry(k).or_insert(0) += v);
            a
        };

        // (node, samples to draw, which piece of the node's samples this is)
        let mut tasks: Vec<(NodeID, usize, u64)> = Vec::new();
        let mut step = 1usize;
        while !level.is_empty() {
            tasks.clear();
            let mut draws = 0;
            for &(node, count) in level.iter() {
                draws += count;
                let pieces = count.div_ceil(DRAW_CHUNK);
                tasks.extend((0..pieces).map(|i| (node, DRAW_CHUNK.min(count - i * DRAW_CHUNK), i as u64)));
            }
            let draw = |mut acc: HashMap<NodeID, usize>, &(node, walks, piece): &(NodeID, usize, u64)| {
                let mut rng = XorShiftRng::seed_from_u64(self.draw_seed(step, node, piece));
                self.sampling.draw(graph, node, walks, start_node, &mut rng, &mut acc);
                acc
            };
            let next = if self.single_threaded || draws <= DRAW_CHUNK {
                tasks.iter().fold(HashMap::new(), draw)
            } else {
                tasks.par_iter().fold(HashMap::new, draw).reduce(HashMap::new, merge)
            };

            level.clear();
            match self.steps {
                Sample::Fixed(steps) => {
                    if steps == step {
                        ends = next;
                    } else {
                        level.extend(next);
                    }
                },
                Sample::Probability(p) => {
                    // In id order, so the one rng gives each node the same draw every time.
                    level.extend(next);
                    level.sort_unstable();
                    let mut rng = XorShiftRng::seed_from_u64(self.draw_seed(step, start_node, u64::MAX));
                    level.retain_mut(|(node, count)| {
                        // Each walk stops here independently with probability p.  Rounding the
                        // expected count instead stops every lone walk.
                        let stopped = Binomial::new(*count as u64, p as f64)
                            .expect("p is validated by Sample")
                            .sample(&mut rng) as usize;
                        if stopped > 0 {
                            *ends.entry(*node).or_insert(0) += stopped;
                        }
                        *count -= stopped;
                        *count > 0
                    });
                },
                Sample::All => { panic!("Sample::All is illegal!") }
            }
            step += 1;
        }

        ends.into_iter()
            .map(|(k, v)| {
                // Walks can end on nodes without out edges; treat them as degree 1.
                let d = (graph.degree(k).max(1) as f32).powf(self.beta);
                (k, v as f32 / ((self.walks as f32) * d))
            })
            .collect()
    }

    /// The seed for one piece of one node's samples at one step.
    fn draw_seed(&self, step: usize, node: NodeID, piece: u64) -> u64 {
        self.seed
            ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (node as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ piece.wrapping_mul(0x1656_67B1_9E37_79F9)
    }

}

/// Creates a trajectory by randomly walking through the graph, recording it
/// in the output vector.  We can use this for a variety of other problems, such as SMCI.
/// Runs one rollout per rng from `start_node`, returning each full path (start node included).
pub fn rollouts<G>(
    graph: &G,
    steps: Sample,
    weighted: bool,
    start_node: NodeID,
    rngs: Vec<XorShiftRng>
) -> Vec<Vec<NodeID>>
    where G: Graph + Send + Sync,
          Weighted: Sampler<G>
{
    rngs.into_par_iter().map(|mut rng| {
        let mut walk = vec![start_node];
        if weighted {
            rollout(graph, steps, &Weighted, start_node, &mut rng, &mut walk);
        } else {
            rollout(graph, steps, &Unweighted, start_node, &mut rng, &mut walk);
        };
        walk
    }).collect()
}

/// [`rollouts`] of `count` walks, the i-th seeded with the next value drawn from `rng` plus i.
pub fn seeded_rollouts<G>(
    graph: &G,
    steps: Sample,
    weighted: bool,
    start_node: NodeID,
    count: usize,
    rng: &mut impl Rng
) -> Vec<Vec<NodeID>>
    where G: Graph + Send + Sync,
          Weighted: Sampler<G>
{
    let rngs = (0..count as u64)
        .map(|i| XorShiftRng::seed_from_u64(rng.gen::<u64>().wrapping_add(i)))
        .collect();
    rollouts(graph, steps, weighted, start_node, rngs)
}

pub fn rollout<G: Graph + Send + Sync>(
    graph: &G, 
    steps: Sample, 
    sampler: &impl Sampler<G>,
    start_node: NodeID,
    rng: &mut impl Rng,
    output: &mut Vec<NodeID>
) {
    let mut cur_node = start_node;
    match steps {
       Sample::Probability(alpha) => loop {
           // Sample the next edge
           cur_node = sampler.sample(graph, cur_node, rng)
               .unwrap_or(start_node);

           output.push(cur_node);
           if rng.gen::<f32>() < alpha {
               break;
           }
       },
       Sample::Fixed(steps) => for _ in 0..steps {
           // Sample the next edge
           cur_node = sampler.sample(graph, cur_node, rng)
               .unwrap_or(start_node);
           output.push(cur_node);
       },
       Sample::All => { panic!("Sample::All is illegal!") }
   };
}

/// Personalized PageRank estimated by pushing residual mass along edges until what is left at
/// each node is below `eps` per edge: deterministic, and fast on graphs of low degree.
#[derive(Clone,Copy,Debug)]
pub struct SparsePpr {
    restarts: f32,
    eps: f32
}

impl SparsePpr {
    /// Error tolerance the Python bindings use when none is given.
    pub const DEFAULT_EPS: f32 = 1e-5;

    /// Restarts with probability `restarts`, which must be in (0, 1), and stops pushing below
    /// `eps`, which must be positive and finite (at 0 the push never ends); else an
    /// [`Error::InvalidArgument`].
    pub fn new(restarts: f32, eps: f32) -> Result<Self, Error> {
        if !(restarts > 0f32 && restarts < 1f32) {
            return Err(Error::InvalidArgument("restarts must be between (0, 1)".into()))
        }
        if !(eps > 0f32 && eps.is_finite()) {
            return Err(Error::InvalidArgument(format!("eps must be positive and finite, got {}", eps)))
        }
        Ok(SparsePpr { restarts, eps })
    }

    pub fn restarts(&self) -> f32 {
        self.restarts
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// The estimate for walks from `start_node`.
    pub fn compute<G: Graph>(&self, graph: &G, start_node: NodeID) -> HashMap<NodeID, f32> {
        ppr_estimate(graph, start_node, self.restarts, self.eps)
    }
}

pub fn ppr_estimate<G: Graph>(
    graph: &G,
    start_node: NodeID,
    alpha: f32,
    eps: f32,
) -> HashMap<NodeID, f32> {
    let mut r = HashMap::new();
    let mut pi = HashMap::new();
    let mut push_set = HashSet::new();
    let mut push = Vec::new();
    r.insert(start_node, 1f32);
    push_set.insert(start_node);
    push.push(start_node);
    while let Some(w) = push.pop() {
        push_set.remove(&w);

        let r_hat = r[&w];
        *pi.entry(w).or_insert(0f32) += alpha * r_hat;
        r.insert(w, (1f32 - alpha) * r_hat / 2f32);

        let (edges, weights) = graph.get_edges(w);
        if r[&w] > eps * edges.len() as f32 {
            push_set.insert(w);
            push.push(w);
        }

        edges.iter().zip( CDFtoP::new(weights) ).for_each(|(u, u_w)| {
            let r_u = *r.get(u).unwrap_or(&0f32) + u_w * (1f32 - alpha) * r_hat / 2f32;
            r.insert(*u, r_u);
            if r_u > eps * graph.degree(*u) as f32 && !push_set.contains(u) {
                push_set.insert(*u);
                push.push(*u);
            }
        });
    }
    pi
}


#[cfg(test)]
mod rwr_tests {
    use super::*;
    use crate::graph::{CumCSR,CSR};
    use float_ord::FloatOrd;

    fn build_edges() -> Vec<(usize, usize, f32)> {
        vec![
            (0, 1, 1.),
            (1, 1, 3.),
            (1, 2, 2.),
            (2, 1, 0.5),
            (1, 0, 10.),
        ]
    }

    #[test]
    fn test_rwr() {
        let ccsr = CumCSR::convert(CSR::construct_from_edges(build_edges(), false));
        let rwr = RWR {
            steps: Sample::Probability(0.1),
            walks: 10_000,
            beta: 0.5,
            single_threaded: false,
            seed: 20222022, sampling: EdgeSampling::Uniform
        };

        let map = rwr.sample(&ccsr, 0);
        // Node 1 is where walks pass most often.  Nodes 0 and 2 are near mirror images (each is
        // reached from 1 one time in three and leads only back to 1), so their scores are close
        // and their order is down to the seed.
        let mut v: Vec<_> = map.iter().map(|(idx, w)| (*idx, *w)).collect();
        v.sort_by_key(|(_idx, w)| FloatOrd(*w));
        assert_eq!(v[2].0, 1);
        assert!((map[&0] - map[&2]).abs() < 0.03, "{:?}", map);
    }

    /// One step from a node samples its edges in proportion to their weight with either weighted
    /// method, and evenly with the uniform one.  With beta 0 and fixed steps the scores are the
    /// raw visit frequencies, as XWalk ranks by.
    #[test]
    fn test_sample_matches_edge_weights() {
        let weights: Vec<f32> = (0..60).map(|i| 1. / (1. + i as f32).powf(1.5)).collect();
        let total: f32 = weights.iter().sum();
        // Targets in an order unrelated to weight: the graph sorts each row itself.
        let edges: Vec<_> = weights.iter().enumerate().map(|(i, w)| (0, 1 + (i * 37) % 60, *w)).collect();
        let graph = CumCSR::convert(CSR::construct_from_edges(edges.clone(), false));
        for sampling in [EdgeSampling::Uniform, EdgeSampling::Exact, EdgeSampling::MetropolisHastings] {
            for single_threaded in [true, false] {
                let rwr = RWR { steps: Sample::Fixed(1), walks: 400_000, beta: 0., single_threaded, seed: 99, sampling };
                let scores = rwr.sample(&graph, 0);
                assert!((scores.values().sum::<f32>() - 1.).abs() < 1e-4);
                for (_, to, w) in edges.iter() {
                    let expected = if sampling == EdgeSampling::Uniform { 1. / 60. } else { w / total };
                    let got = scores.get(to).copied().unwrap_or(0.);
                    assert!((got - expected).abs() < 0.004 + 0.05 * expected, "{:?}, node {}: {} vs {}", sampling, to, got, expected);
                }
            }
        }
    }

    /// Every walk is counted once, however the edges are sampled; a walk count of zero adds nothing.
    #[test]
    fn test_draw_counts_every_walk() {
        let graph = CumCSR::convert(CSR::construct_from_edges(build_edges(), false));
        for sampling in [EdgeSampling::Uniform, EdgeSampling::Exact, EdgeSampling::MetropolisHastings] {
            for walks in [0usize, 1, 2, 17] {
                let mut entries = HashMap::new();
                let mut rng = XorShiftRng::seed_from_u64(3);
                sampling.draw(&graph, 1, walks, 1, &mut rng, &mut entries);
                assert_eq!(entries.values().sum::<usize>(), walks);
            }
        }
    }

    /// Exact draws are independent, so their frequencies are as close to the weights as a
    /// multinomial's; the Metropolis-Hastings chain's are not.  Exact sampling is the default.
    #[test]
    fn test_exact_sampling_is_default_and_tighter() {
        assert_eq!(RWR::new(Sample::Fixed(1), 10).sampling, EdgeSampling::Exact);
        let weights: Vec<f32> = (0..200).map(|i| 1. / (1. + i as f32).powf(1.5)).collect();
        let total: f32 = weights.iter().sum();
        let edges: Vec<_> = weights.iter().enumerate().map(|(i, w)| (0, 1 + i, *w)).collect();
        let graph = CumCSR::convert(CSR::construct_from_edges(edges.clone(), false));
        // Few enough walks that each seed's Metropolis-Hastings samples are one chain.
        let error = |sampling| (0..20u64).map(|seed| {
            let rwr = RWR { steps: Sample::Fixed(1), walks: DRAW_CHUNK, beta: 0., single_threaded: false, seed, sampling };
            let scores = rwr.sample(&graph, 0);
            edges.iter().map(|(_, to, w)| (scores.get(to).copied().unwrap_or(0.) - w / total).powi(2)).sum::<f32>()
        }).sum::<f32>();
        assert!(error(EdgeSampling::Exact) * 3. < error(EdgeSampling::MetropolisHastings));
    }

    /// A zero-length walk ends where it starts.
    #[test]
    fn test_sample_zero_steps_ends_at_the_start() {
        let ccsr = CumCSR::convert(CSR::construct_from_edges(build_edges(), false));
        for sampling in [EdgeSampling::Uniform, EdgeSampling::Exact, EdgeSampling::MetropolisHastings] {
            let rwr = RWR { steps: Sample::Fixed(0), walks: 100, beta: 0.0, single_threaded: true, seed: 20222022, sampling };
            let scores = rwr.sample(&ccsr, 0);
            assert_eq!(scores.len(), 1);
            assert_eq!(scores.get(&0), Some(&1.0));
        }
    }

    /// A seed gives the same scores on one thread and on many, and from one call to the next;
    /// another seed gives different ones.
    #[test]
    fn test_sample_is_the_same_on_any_thread_count() {
        let graph = fan_out_graph();
        for sampling in [EdgeSampling::Uniform, EdgeSampling::Exact, EdgeSampling::MetropolisHastings] {
            for steps in [Sample::Fixed(2), Sample::Probability(0.3)] {
                let rwr = RWR { steps, walks: 5 * DRAW_CHUNK + 17, beta: 0.5, single_threaded: false, seed: 11, sampling };
                let scores = rwr.sample(&graph, 0);
                assert_eq!(scores, rwr.sample(&graph, 0));
                assert_eq!(scores, RWR { single_threaded: true, ..rwr }.sample(&graph, 0));
                assert!(scores != RWR { seed: 12, ..rwr }.sample(&graph, 0));
            }
        }
    }

    /// `weighted=false` must sample neighbors uniformly regardless of edge weight.
    #[test]
    fn test_rollouts_unweighted_ignores_edge_weights() {
        let edges = vec![(0, 1, 1000.), (0, 2, 1.), (1, 0, 1.), (2, 0, 1.)];
        let ccsr = CumCSR::convert(CSR::construct_from_edges(edges, false));
        let n = 4000;
        let rngs = (0..n).map(|i| XorShiftRng::seed_from_u64(1234 + i)).collect();

        let walks = rollouts(&ccsr, Sample::Fixed(1), false, 0, rngs);
        assert_eq!(walks.len(), n as usize);
        let to_light_edge = walks.iter().filter(|w| w[1] == 2).count();
        let frac = to_light_edge as f32 / n as f32;
        assert!((0.45..0.55).contains(&frac),
            "unweighted rollouts took the light edge {} of {} times", to_light_edge, n);
    }


    /// Node 0 fans out to 100 children; child i leads to grandchild 100 + i, which loops on
    /// itself.  With restart probability p, a walk stops on a child with probability p, so 90%
    /// of walks should end past the children.
    fn fan_out_graph() -> CumCSR {
        let mut edges = Vec::new();
        for i in 1..=100 {
            edges.push((0, i, 1.));
            edges.push((i, 100 + i, 1.));
            edges.push((100 + i, 100 + i, 1.));
        }
        CumCSR::convert(CSR::construct_from_edges(edges, false))
    }

    #[test]
    fn test_sample_restarts_are_unbiased_when_walks_spread() {
        let graph = fan_out_graph();
        let rwr = RWR { steps: Sample::Probability(0.1), walks: 100, beta: 0.,
                        single_threaded: false, seed: 1234, sampling: Default::default() };
        let scores = rwr.sample(&graph, 0);
        let past_children: f32 = scores.iter().filter(|(k, _)| **k > 100).map(|(_, v)| *v).sum();
        assert!((past_children - 0.9).abs() < 0.1, "fraction past children: {}", past_children);
    }

    /// Every walk at a node without out edges restarts from the start node.
    #[test]
    fn test_sample_restarts_all_walks_at_dead_ends() {
        let graph = CumCSR::convert(CSR::construct_from_edges(vec![(0, 1, 1.)], false));
        let rwr = RWR { steps: Sample::Fixed(2), walks: 100, beta: 0.,
                        single_threaded: false, seed: 1234, sampling: Default::default() };
        let scores = rwr.sample(&graph, 0);
        assert_eq!(scores.len(), 1, "{:?}", scores);
        assert_eq!(scores.get(&0), Some(&1.0), "{:?}", scores);
    }

    #[test]
    fn test_from_restarts() {
        assert!(matches!(RWR::from_restarts(3., 10).unwrap().steps, Sample::Fixed(3)));
        assert!(matches!(RWR::from_restarts(0.25, 10).unwrap().steps, Sample::Probability(p) if p == 0.25));
        let rwr = RWR::from_restarts(1., 7).unwrap();
        assert_eq!((rwr.walks, rwr.beta, rwr.single_threaded, rwr.seed), (7, 0.5, false, crate::DEFAULT_SEED));
        for bad in [0., -1., f32::NAN] {
            assert!(matches!(RWR::from_restarts(bad, 10), Err(Error::InvalidArgument(_))), "{}", bad);
        }
    }

    #[test]
    fn test_sparse_ppr_validates_restarts() {
        let ccsr = CumCSR::convert(CSR::construct_from_edges(build_edges(), false));
        let ppr = SparsePpr::new(0.2, SparsePpr::DEFAULT_EPS).unwrap();
        assert_eq!(ppr.compute(&ccsr, 0), ppr_estimate(&ccsr, 0, 0.2, 1e-5));
        for bad in [0., 1., -0.5, 2., f32::NAN] {
            assert!(matches!(SparsePpr::new(bad, 1e-5), Err(Error::InvalidArgument(_))), "{}", bad);
        }
        for bad_eps in [0., -1e-5, f32::INFINITY, f32::NAN] {
            assert!(matches!(SparsePpr::new(0.2, bad_eps), Err(Error::InvalidArgument(_))), "{}", bad_eps);
        }
    }

    /// Each rollout is seeded from the rng, so the same seed gives the same rollouts.
    #[test]
    fn test_seeded_rollouts_match_explicit_seeds() {
        let ccsr = CumCSR::convert(CSR::construct_from_edges(build_edges(), false));
        let mut rng = XorShiftRng::seed_from_u64(ROLLOUT_SEED);
        let walks = seeded_rollouts(&ccsr, Sample::Probability(0.3), true, 0, 5, &mut rng);

        let mut rng = XorShiftRng::seed_from_u64(ROLLOUT_SEED);
        let rngs = (0..5u64).map(|i| XorShiftRng::seed_from_u64(rng.gen::<u64>().wrapping_add(i))).collect();
        assert_eq!(walks, rollouts(&ccsr, Sample::Probability(0.3), true, 0, rngs));
        assert!(walks.iter().all(|w| w[0] == 0));
    }

    /// A walk can end on a node with no out edges; its degree of zero must not make the score
    /// inf on any sampling path.
    #[test]
    fn test_scores_finite_at_zero_degree_nodes() {
        let graph = CumCSR::convert(CSR::construct_from_edges(vec![(0, 1, 1.)], false));
        for single_threaded in [false, true] {
            let rwr = RWR { steps: Sample::Fixed(1), walks: 100, beta: 0.5,
                            single_threaded, seed: 1234, sampling: Default::default() };
            for sampling in [EdgeSampling::Uniform, EdgeSampling::Exact, EdgeSampling::MetropolisHastings] {
                assert_eq!(RWR { sampling, ..rwr }.sample(&graph, 0).get(&1), Some(&1.0));
            }
        }
    }
}
