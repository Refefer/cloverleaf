Cloverleaf
====

Cloverleaf is a high performance graph library which provides a number of different optimizers for a variety of different usecases.  The library allows practioners to mine graphs for useful information through a variety of techniques, scalable to hundreds of millions of nodes and billions of edges (given sufficent hardware).  A key goal of the library is to avoid GPU computing while scaling to large scale graphs, enabling less well resourced teams to learn effective representations on industry scale graphs.  While it offers a suite of established tools, it also serves as a testing ground for new approaches in graph learning aligned with those needs.

The library is broken up into a few different methods:

1. Graph Clustering
    - Label Propagation Algorithm (with parallel extensions), which fits each graph node into a single cluster.
    - Speaker-Listener Propagation Algorithm (Allows for multiple clusters).
2. Graph Embedding
    - Walk Distance Embeddings
    - Vector Propagation on Click Graphs (VPCG)
    - FastRP (very sparse random projections, optionally from node features)
    - Embedding Propagation with several novel extensions
    - PPR Embeddings
    - Instant Embeddings
3. Random Walks
    - Random Walks with Restarts
    - Guided Random Walks with Restarts
4. Tournaments
    - Luce Spectral Ranking
5. Utilities
    - Approximate Nearest Neighbors (ANN) via Random Projections
    - Neighborhood Alignment, and aligning nodes with no edges yet (by matching distances, or by mean shift)

Everything above runs on the CPU.  For graphs where Embedding Propagation, attention pooling especially, is too slow there, `gpu/` holds an optional PyTorch trainer for the same models: it reads and writes cloverleaf's files, so cloverleaf embeds new nodes, aligns and searches with what it trains (see [gpu/README.md](gpu/README.md)).

## Installation

You need Rust 1.85 or newer (`rustup update`) and Python 3.9 or newer.  From a checkout:

```
make python                  # builds the bindings into .venv (or your active virtualenv)
source .venv/bin/activate
python -c "import cloverleaf; print(cloverleaf.Graph)"
```

`make python` creates the virtualenv if needed, installs maturin, and builds a release module optimised for this machine's CPU (`-C target-cpu=native`).  `make gpu` does the same and also installs the GPU trainer's dependencies (torch).  `make wheel` builds a portable wheel in `dist/` to install elsewhere, and `make help` lists the targets.

Without make, either let pip build it (portable, release mode):

```
pip install .                                            # from a checkout
pip install "git+https://github.com/Refefer/cloverleaf"  # or straight from GitHub
```

or build it in place with maturin, as `make python` does:

```
pip install "maturin>=1.9.4" numpy
RUSTFLAGS="-C target-cpu=native" maturin develop --release
```

`make test` runs every test suite.  Separately: `cargo test --release` for the Rust side, `pytest` for the Python bindings, and `cd gpu && pytest tests` for the GPU trainer.  `tests/python/test_snapshot.py` checks the bindings' results against a recorded snapshot; after an intended change to them, rerun it with `python tests/python/test_snapshot.py --update` and review the diff to `snapshot.json`.

### Using Cloverleaf from Rust

Cloverleaf is also a Rust library.  The Python bindings sit behind the `python` feature, which maturin turns on, so a Rust project that depends on cloverleaf doesn't build pyo3 or need Python:

```toml
[dependencies]
cloverleaf = { git = "https://github.com/Refefer/cloverleaf" }
```

The Rust API mirrors the Python one: `NamedGraph`, `FeatureSet` and `NodeEmbeddings` play the roles of `Graph`, `FeatureSet` and `NodeEmbeddings`, the algorithms live under `cloverleaf::algos`, and files are read and written in the same formats.  The Python classes are thin wrappers over these types.  `examples/embed.rs` trains Embedding Propagation on a graph file end to end:

```rust
let graph = NamedGraph::load("graph.edges", EdgeType::Undirected, &GraphLoadOptions::default())?;
let mut features = FeatureSet::from_graph(&graph);
let ep = EmbeddingPropagation { d_model: 64, passes: 50, ..EmbeddingPropagation::default() };
let model = AveragedFeatureModel::new(Sample::All, Sample::Fixed(10), false, false);
let feature_embeddings = ep.learn_features(&graph, &mut features, None, &model)?;
let nodes = NodeEmbedder::new(FeatureAggregator::averaged())
    .embed_feature_set(&features, &feature_embeddings)?;
nodes.save("embeddings.out", None)?;
```

```
cargo run --release --example embed -- graph.edges embeddings.out [features.txt]
```

`cargo doc --open` documents the API, including a table mapping each Python class to its Rust counterpart.

`examples/dataset/pinterest/bench_rp3b.py` benchmarks the RP3b random walker against the published RP3beta results on Pinterest, and `bench_ep.py` beside it does the same for Embedding Propagation (`pip install numpy scipy`, then run it from that directory; see the script for details).

## Data Format

Graphs can be defined either adhoc or loaded from files.  Notably, Cloverleaf does _not_ allow for live graph updating currently; this allows it to make a number of optimizations to maximize the memory and compute efficiency of the graph.

### Adhoc Graph Definition

Cloverleaf provides a [GraphBuilder](https://github.com/Refefer/cloverleaf/blob/367ef706e96a6674088882a7c7a0567853329c19/src/lib.rs#L427-L455) helper object for adhoc construction of graphs.  The method `add_edge` adds an edge between two nodes.  Nodes are defined by two attributes: the node_type, and the node_name, which together represent a unique node within the Cloverleaf graph.

#### Parameters

1. `from_node` - Fully qualified node tuple - (node_type, node_name)
2. `to_node` - Fully qualified node tuple - (node_type, node_name)
3. `edge_weight` - Edge weight; used in a variety of algorithms.
4. `edge_type` - Directed or Undirected.  Cloverleaf internally stores edges as directed; setting the edge_type as Undirected will create two directed edges between the two nodes.

```python3
import cloverleaf

gb = cloverleaf.GraphBuilder()
gb.add_edge(('query', 'red sox'), ('sku', '15715'), 1, cloverleaf.EdgeType.Undirected)
graph = gb.build_graph()
```

### Load Graph From Disk

This is the prefered method of loading graphs into Cloverleaf.  The file format is simple, using TSVs for specifying the graphs:

Edges file:

```
From_Node_Type<TAB>From_Node_Name<TAB>To_Node_Type<TAB>To_Node_Name<TAB>Edge_Weight\n
```

For example:

```
user	Alice	movie	Dr. Strangelove	5
user	Bob	movie	Vertigo	4
```

To load a graph from disk, the `load()` method is invoked:

```python3
import cloverleaf
graph = cloverleaf.Graph.load("karate.edges", cloverleaf.EdgeType.Undirected)
# Read 34 nodes, 156 edges...
```

### Loading Features

Some algorithms use node features as part of the optimization step.  FeatureSets can be instantiated in two ways:

1. Loaded from a file.
2. Instantiated from a defined graph.

It is preferable to instantiate a FeatureSet from a graph for memory efficiency:

```python3
fs = cloverleaf.FeatureSet.new_from_graph(graph)
fs.get_features(('node', '1'))
# []
fs.set_features(('node', '1'), ['hello', 'world'])
fs.get_features(('node', '1'))
# ['hello', 'world']
```

After instantiating, the `load_into()` can be called to add features to all nodes:

Features file:

```
Node_Type<TAB>Node_Name<TAB>feat1 feat2 ...\n
```

Invoked with:

```python3
>>> fs.load_into("path")
```

## Algorithms In Detail

### Label Propagation Algorithm

This is a classic method for computing node cluster based on graph topology.  It's best used for cases where homophily is of predominant interest; that is, walk distance has bearing on the node similarity.

Cloverleaf implements the algorithm with a few additional features.  First, it allows running the algorithm multiple times with different seeds to create a cluster embedding (with Hamming Distance as the metric), which is controlled by `k`.  It also allows setting of max passes and setting a random seed.

The embedder returns a NodeEmbeddings object.

#### Parameters

1. `k` - Number of times to rerun LPA
2. `passes` - Number of iterations to run each LPA.
3. `seed` - Random seed to use.

#### Example

```python3
>>> import cloverleaf
>>> graph = cloverleaf.Graph.load("karate.edges", cloverleaf.EdgeType.Undirected)
>>> lpa_embedder = cloverleaf.ClusterLPAEmbedder(k=5, passes=20)
>>> embs = lpa_embedder.learn(graph)
k=5,passes=20,seed=20222022
Finished 1/5
Finished 2/5
Finished 3/5
Finished 4/5
Finished 5/5
>>> embs.get_embedding(('node', '12'))
[1.0, 1.0, 5.0, 1.0, 15.0]
```

### Speaker-Listener Propagation Algorithm

Unlike LPA, which assigns a single cluster id to each node in the graph, SLPA allows for a node to occupy different numbers of clusters.  Similarity is given as Jaccard.  A cluster ID of -1 is used as a sentinel value indicating that no cluster id occupies that slot (which will be influenced by the threshold parameter)

#### Parameters
1. `k` - Number of overlapping clusters a node is allowed to occupy
2. `threshold` - Filters out communities from a node with less than K.
3. `seed` - Random seed to use.


#### Example

```python3
>>> import cloverleaf
>>> graph = cloverleaf.Graph.load("karate.edges", cloverleaf.EdgeType.Undirected)
>>> slpa = cloverleaf.SLPAEmbedder(k=5, threshold=0.2)
>>> embs = slpa.learn(graph)
>>> embs.get_embedding(('node', '12'))
[1.0, 11.0, 13.0, -1.0, -1.0, -1.0]
```

### Walk Distance Embeddings

Walk Distance Embeddings create embeddings by learning a walk distance, that is the minimum number of edges between two nodes, and a set of landmark nodes.  Importantly, this requires a fully connected graph - disconnected components will not work with this algorithm.  It is fast, deterministic, and produces reasonably good embeddings for the compute.  Returns NodeEmbeddings with the distance metric set to ALT (triangular inequality).

#### Parameters
1. `n_landmarks` - Number of to use for computing distance
2. `seed` - Random seed to use.  If provided, randomly samples landmark nodes; otherwise selects landmarks by highest degree count


#### Example

```python3
>>> dist_embedder = cloverleaf.DistanceEmbedder(n_landmarks=5)
>>> embs = dist_embedder.learn(graph)
>>> embs.get_embedding(('node', '12'))
[2.0, 1.0, 2.0, 3.0, 3.0]
```

### Vector Propagation on Click Graphs (VPCG)

VPCG is a node feature based embedding learning, applicable to bipartite graphs.  Starting with discrete features from one side of the graph, it propagates the features to the other side in an iterative fashion, diffusing common terms across related nodes, learning a set of terms and associated weights with each.  After the optimization step is completed, it computes a hash embedding (in the vein of Vowpal Wabbit), collapsing the sparse embedding into a dense embedding. 

This is a great baseline for both Search and Recommendation applications, with User <> Product and Query <> Product graphs respectably.

#### Parameters
1. `max_terms` - Number of discrete features, typically words or tokens, to track per node.  The more tokens tracked, the higher fidelity the embedding at the expense of memory.
2. `passes` - Number of times to propagate features.  Too many passes will overfit the dataset for transductive usecases, with passes=10 or 20 being reasonable starting points.
3. `dims` - Size of the dense embedding to hash the sparse VPCG terms to.

#### Example

```python3
>>> graph = cloverleaf.Graph.load("graph.edges", cloverleaf.EdgeType.Undirected)
>>> node_features = cloverleaf.FeatureSet.new_from_graph(graph)
>>> node_features.load_into("graph.features")
>>> vpcg_embedder = cloverleaf.VpcgEmbedder(max_terms=100, passes=10, dims=256)
>>> embs = vpcg_embedder.learn(graph, node_features, "query")
```

### FastRP

FastRP [11] embeds nodes without training anything.  Every node starts from a very sparse random vector, and its embedding is a weighted sum of that vector's propagations through the graph, each scaled to unit length:

```
N_0 = degree^normalization_strength · R        (R: entries ±1 with probability 1/(2s) each, else 0)
N_i = P · N_(i-1)                              (P averages over a node's neighbours, by edge weight)
E   = Σ_i weights[i] · N_i / |N_i|
```

Given a `FeatureSet`, the last `feature_dims` dimensions start from the mean of random vectors for the node's features instead of its own, so nodes that share features start close (the id and feature blocks are each scaled to unit length first, so they weigh the same).  It makes a fast, strong baseline, and the feature variant is a training-free counterpart to Embedding Propagation.

Random vectors are hashed from node and feature names, so a seed gives the same embeddings whatever the node order, run or machine.  It holds up to three `nodes × dims` float buffers (two when only the last weight is non-zero).

#### Parameters
1. `dims` - Dimensions of the embeddings.
2. `weights` - `weights[0]` weighs a node's own starting vector and `weights[i]` its propagation `i` hops out; there are `len(weights) - 1` propagations.  Default `[0, 0, 1, 1]`.
3. `normalization_strength` - β: starting vectors are scaled by degree^β, so negative values quiet high-degree nodes in their neighbours' embeddings.  Default 0.
4. `sparsity` - s ≥ 1, the inverse density of the random vectors.  Default 3; 1 is a dense ±1 projection.
5. `seed` - Seed for the random vectors.

`learn(graph, features=None, feature_dims=None)` embeds every node; with features, `feature_dims` defaults to half the dimensions.  Embeddings compare by cosine.

#### Choosing settings

The defaults (`weights=[0, 0, 1, 1]`, no degree normalization) are a good starting point with features.  From structure alone, more hops weighted towards the last one and a mildly negative `normalization_strength` (around -0.3) tend to do better; for example `weights=[0.75, 0.1, 1, 0.1, 0.2, 40]`.  The settings are cheap to search, since an embedding takes milliseconds to seconds.

On the citation graphs at 256 dimensions, picking settings on validation nodes from 24 random trials (logistic regression on the embeddings; 80/20 split, Micro-F1, and the 20-labels-per-class protocol of [5]):

| | Cora | Citeseer | Pubmed |
|---|---|---|---|
| Structure only, 80/20 | 83.4 | 56.7 | 69.2 |
| With word features, 80/20 | 86.2 | 71.8 | 84.5 |
| With word features, 20 per class | 78.3 | 60.8 | 77.1 |

Each embedding took 3 to 27 ms.  Trained Embedding Propagation is ahead with features (82.6 / 72.0 / 81.8 at 20 per class), most of all on Citeseer.

#### Example

```python3
>>> graph = cloverleaf.Graph.load("graph.edges", cloverleaf.EdgeType.Undirected)
>>> embs = cloverleaf.FastRPEmbedder(dims=256).learn(graph)            # structure only
>>> features = cloverleaf.FeatureSet.new_from_graph(graph)
>>> features.load_into("graph.features")
>>> embs = cloverleaf.FastRPEmbedder(dims=256, weights=[1, 1, 1, 1]).learn(graph, features)
```

### Embedding Propagation

Embedding Propagation is a node embedding method which uses both the graph structure and node features to learn node embeddings.  As with the original paper, EP-B is implemented as a baseline.  In addition, Cloverleaf offers a variety of useful extensions:

1. Multiple losses - EP, Starspace, Rankspace, Contrastive, PPR, and more
2. Average or attention-based node feature aggregation.  Attention is multi-head self-attention over a node's features with query, key, value and output projections shared by every feature; it's the same model as the GPU trainer's (`gpu/`), so weights trained by either load into `FeatureAggregator` and embed new nodes identically.
3. Neighborhood Alignment - Uses graph topology to influence node feature-based embeddings.
4. Hyperbolic embeddings - `geometry="poincare"` places node embeddings in the Poincaré ball (see below), matching the GPU trainer's `--geometry poincare`.

The paper's results reproduce: `examples/ep_paper/reproduce.py` trains EP-B with the paper's settings (`loss=EPLoss.margin(gamma, 1)`, `alpha=0.001`, `lr_schedule="constant"`, `init="glorot"`, `batch_size=64`, `passes=200`) and matches its node classification results on Cora, Citeseer, Pubmed, PPI and POS, and on BlogCatalog with 5 sampled neighbors (`max_nodes=5`).  See `examples/ep_paper/README.md` for the numbers.

To maximize cpu utilization, Hogwild [8] is used to update weights lock free.  This has the side effect of non-determinism in runs as well; similarly, if collisions between features are likely, the fidelity of the embeddings will be impacted.  In practice it's a non-issue but worth paying attention to, especially if reproducability is critical.

The result of the optimization phase is feature embeddings, which can be used to construct node embeddings dynamically or in batch: `NodeEmbedder(aggregator).embed_feature_set(...)` for every node, or `embed_adhoc(...)` for a node that wasn't in the graph, from its features alone.  The aggregator is `FeatureAggregator.Averaged()` for the averaged model; for attention it's the learned weights, `ep.feature_aggregator()`, which can be saved and loaded with the embeddings.

Neighborhood alignment (`NeighborhoodAligner`) then pulls each node towards its neighbors.  By default those are its direct neighbors; `sampler=NeighborhoodSampler.ppr(2)` aligns it toward its personalised PageRank neighbourhood instead (here, walks of two steps), which reaches past the nodes it shares an edge with.  A new node has no neighbors, so `EmbeddingAligner` places it in the aligned space from its nearest nodes: `method="distances"` keeps its distances to them, and `method="mean_shift"` moves it as they moved on average.  Mean shift with training queries as the anchors works well for new search queries.  Both aligners average in Euclidean space: use them with Euclidean embeddings, and Poincaré ones unaligned (they already place nodes by their neighbourhoods).

For large graphs, the GPU trainer in `gpu/` trains the same models, with the same losses, optimizers and options, much faster, and its output loads straight into the classes above; [gpu/README.md](gpu/README.md) gives guidance on choosing a configuration for a task.  A model's configuration moves between the two as plain settings: `ep.settings()` returns a dict keyed by the constructor's keywords, with the loss, optimizer and loss weighting as dicts with a `"type"` (`{"type": "starspace", "gamma": 0.5, "negatives": 5}`), and `EmbeddingPropagator.from_settings(settings)` builds the propagator back.  It is plain enough to write as JSON, and is what the GPU trainer saves next to a model.

#### Losses

`loss` is a `cloverleaf.EPLoss`, which carries its own settings:

* `EPLoss.margin(gamma, negatives)` (the paper's), `EPLoss.starspace(gamma, negatives)`, `EPLoss.contrastive(positive_margin, negative_margin, negatives)`, `EPLoss.rank(tau, negatives)`, `EPLoss.rankspace(tau, negatives)` and `EPLoss.ppr(gamma, negatives, restart_p)` compare each node with the reconstruction from its neighbors and with `negatives` random nodes.
* `EPLoss.infonce(temperature, negatives, mask_neighbours=False)` is the softmax form: `-log softmax([s(h, t), s(h, u_1), ..., s(h, u_K)] / temperature)[0]`, with `s` cosine similarity (negative hyperbolic distance in the Poincaré ball), `t` the reconstruction and `u` the negatives.  A negative that is the node itself, or with `mask_neighbours` one of its neighbors, is left out.
* `EPLoss.listnet(temperature, lists, negatives, passive=False, sample=None)`, `EPLoss.listmle(...)`, `EPLoss.approxndcg(...)` and `EPLoss.lambdarank(...)` are listwise losses over each node's personalised PageRank list, for relevance beyond direct neighbors.  They have no reconstruction: a node's own embedding is scored against the embedding of every node on its list and of every negative, `logit = s(h, x) / temperature`, the listed nodes first, in list order.  A negative that is the node itself or on its list is left out, and a node with an empty list contributes nothing.
    * ListNet is the cross entropy between the list's weights and one softmax over the logits; `passive` skips listed nodes already predicted more likely than their weight.
    * ListMLE is top-k ListMLE: the Plackett–Luce likelihood of the listed nodes coming first, in list order, ahead of the negatives.  The order among the negatives isn't scored.
    * ApproxNDCG (Qin, Liu and Li, 2010) optimises NDCG itself: one minus NDCG, with the list's weights as gains (`2^w - 1`) and each listed node's rank the smooth estimate `1 + sum_j sigmoid(logit_j - logit_i)`.  A lower temperature tracks the true rank more closely but has sharper gradients.
    * LambdaRank (Burges et al., 2006, as the loss of Wang et al., 2018) is a logistic loss, `ln(1 + exp(logit_j - logit_i))`, on every pair of a listed node and a node of lower gain, weighted by how much swapping the two at their current ranks would change NDCG, so pairs near the top of the ranking carry the most gradient.

  `lists` is a `PprLists(k, walks, steps, beta=0.8, compression=1.0, other_type_only=False)`: the lists are built once before training, as `ppr_lists` builds them.  `sample=ListSample.by_weight(m)` or `ListSample.uniform(m)` scores only `m` of a list's entries each time the node is used, drawn without replacement (in proportion to weight, or uniformly), kept in list order with their weights renormalised.

The InfoNCE and listwise losses take their negatives as a `Negatives`: `Negatives.sampled(n)` draws `n` random nodes per node, as the other losses do, and `Negatives.pool(size)` scores every node of a pool of `size` nodes drawn afresh for each batch (in equal shares per type with `negative_types`).  A pool gives each node far more negatives, at a matching cost: on CPU every pool node is embedded for every node of the batch.  Random-walk and nearest hard negatives don't apply to the listwise losses.

```python
lists = cl.PprLists(k=20, walks=1000, steps=0.3, other_type_only=True)
loss = cl.EPLoss.lambdarank(0.1, lists, cl.Negatives.sampled(20), sample=cl.ListSample.by_weight(8))
ep = cl.EmbeddingPropagator(loss=loss, dims=64, negative_types="query=product;product=query")
```

#### The Poincaré ball

With `geometry="poincare"`, a node's pooled features are read as a tangent vector at the origin of the Poincaré ball of curvature `-curvature` and mapped into the ball, `exp0(v) = tanh(sqrt(c)|v|) v / (sqrt(c)|v|)`; pairs are compared by hyperbolic distance.  The margin and PPR losses use that distance, and StarSpace, InfoNCE and the listwise losses use it as their similarity (so `gamma` and `temperature` are in distance units); the rank and contrastive losses need Euclidean space.  Distance grows exponentially towards the ball's edge, so general nodes can sit near the origin and specific ones further out, and hierarchies fit in few dimensions.  The arithmetic matches the GPU trainer's, clamps included, so embeddings from either side embed and score the same way.

```python
ep = cl.EmbeddingPropagator(loss=cl.EPLoss.starspace(1.0, 12), dims=64, geometry="poincare", curvature=0.3)
features = ep.learn_features(graph, feature_set)
embedder = cl.NodeEmbedder(ep.feature_aggregator())      # maps into the ball
nodes = embedder.embed_feature_set(feature_set, features)  # compared with PoincareDistance(0.3)

# A GPU-trained Poincaré model: the same pooling, mapped into the ball.
agg = cl.FeatureAggregator.Averaged().with_geometry("poincare", 0.3)
gpu_nodes = cl.NodeEmbeddings.load("PREFIX.node-embeddings", cl.PoincareDistance(0.3))
```

Train in the ball with a much smaller `alpha` than in Euclidean space, around 0.01–0.03 with Adam.  Cosine similarity ignores a vector's length, so in Euclidean space large steps do little harm, but in the ball length is position: Adam moves a sparse feature by about `alpha` per coordinate on each update, and at Euclidean rates the feature vectors grow until nodes pile up at the ball's edge, where the map is clamped and no gradient brings them back.  `max_tangent_norm` bounds how far out they can go.

`FeatureAggregator` files record a Poincaré geometry on a first line (`Poincare<TAB>curvature<TAB>max_tangent_norm`); Euclidean ones are unchanged.  `cl.PoincareDistance(c)` works wherever a `cl.Distance` does.

#### Parameters
1. `alpha` - Learning rate for the optimization step.
2. `loss` - one of cloverleaf.EPLoss - margin, contrastive, starspace, rank, rankspace, ppr, infonce, listnet, listmle, approxndcg, lambdarank (see Losses above).
3. `batch_size` - Number of examples to use per update step.
4. `dims` - Dimension size of each feature.
5. `passes` - Number of epochs to train the feature embeddings.
6. `max_nodes` - Maximum number of neighbor nodes, randomly sampled, used to reconstruct the node embedding.  Higher numbers of nodes potentially increase fidelity at the expense of compute time.
7. `max_features` - Maximum number of features per node, randomly sampled, to use for aggregation.  Higher numbers of features increase fidelity at the cost of run time.
8. `attention_heads` - If set, pools each node's features with this many heads of self-attention instead of averaging them.  The projections are learned alongside the feature embeddings, at `dense_alpha` (default 1e-3), and a reconstruction pools each sampled neighbor on its own before averaging them.  After `learn_features`, `feature_aggregator()` returns the learned weights as a `FeatureAggregator`; `learn_features(..., aggregator=...)` continues from saved ones, such as a GPU export's `PREFIX.aggregator`.  Warning: far more expensive than averaging on CPU.
9. `dense_alpha` - Learning rate of the attention projections, on the same schedule as `alpha`.
10. `update_frequency` - "batch" (an update after every batch) or "epoch" (gradients summed over a pass, one update at its end).
11. `noise` - Adds gradient noise to the updates; likely to be removed in the future.
12. `hard_negatives` - Computes hard negatives through a fixed random walk from the anchor node, providing a similar but non-neighbor to the node.
    * `nearest_negatives` - Instead, hard negatives from the embeddings themselves: each batch embeds `negative_pool` candidate nodes (default 2048), and every node adds the `nearest_negatives` candidates nearest its reconstruction to the loss's random negatives, never itself or its own neighbors (the nearest nodes are often real neighbors, and pushing them away would fight the positive term).  Margin and StarSpace losses only.
    * `random_negatives_from_pool` - With `nearest_negatives`: each node draws the loss's random negatives from the batch's pool too (the candidates it may use: not itself, and of a type `negative_types` allows it), uniformly and with replacement.  Every candidate the batch uses, as a random or a nearest negative, is then embedded once for the whole batch, from one sample of its features and one dropout mask, so a batch embeds at most `negative_pool` nodes as negatives however many nodes and negatives it has.  That is much cheaper on the GPU trainer; the price is that the nodes of a batch share their negatives rather than drawing independent ones.  False draws each node's own random negatives from the whole graph instead.  Default True.
    * `negative_types` - Which node types each node type's negatives may be, as `"query=product;product=query"`; types left out may draw any type.  Each allowed type is equally likely however rare, and nearest negatives respect it too.  On a bipartite graph, giving each side the other side's nodes as negatives trains the ranking retrieval uses.  Needs node types, so it works with `learn_features`.
13. `valid_pct` - Percentage of nodes in the graph to use for validation.  Validation nodes are never anchors, but they are drawn as negatives like any other node.
14. `optimizer` - `cloverleaf.Optimizer.adam()` (default), `cloverleaf.Optimizer.adamw(weight_decay)`, `cloverleaf.Optimizer.rowwise_adam()` or `cloverleaf.Optimizer.rowwise_adagrad()`.  The row-wise optimizers keep less state, which is what limits the largest graphs: Adam keeps two more tables the size of the feature embeddings; row-wise Adam keeps Adam's first moment but one second moment per feature (the running mean of the gradient's mean square), and row-wise Adagrad only one accumulator per feature (`v += mean(g^2)`, step `alpha * g / (sqrt(v) + eps)`).  All of them touch only the features a batch has a gradient for.  AdamW's decay is per pass: at the end of each pass every feature embedding is multiplied by `exp(-weight_decay)` (scaled down along with the learning rate schedule), however many updates the pass had.  Default `weight_decay` 0.001.
15. `lr_schedule` - `"cosine"` (default) warms the learning rate up over the first 20% of updates, then decays it along a cosine; `"constant"` keeps it at `alpha`, as in the paper.
16. `init` - `"unit"` (default) starts each feature embedding as a random unit vector; `"glorot"` uses Glorot uniform, as in the paper.
17. `update_frequency` - `"batch"` (default) updates the embeddings after every batch; `"epoch"` still processes batches, but sums their gradients over the pass and applies one update at the end.  That gives `passes` updates in total, so it usually wants a larger `alpha` or more passes, and it keeps an extra gradient table the size of the feature embeddings.  It works best on dense graphs: with an average degree in the tens, a node's features get a gradient in dozens of batches a pass, and summing them removes the noise of that many small steps.  On the EP paper's benchmarks (see `examples/ep_paper`) it gained 1–8 points of F1 on BlogCatalog, PPI and POS (average degree 19–65) at `alpha` 0.01–0.05, and lost 1–2 points of accuracy on Cora, Citeseer and Pubmed (average degree under 5), where `"batch"` is the better choice.  On nodes unseen during training the gains held on BlogCatalog and PPI but not POS, and epoch updates peaked after about 100 passes, so choose `passes` on a held-out split.
18. `geometry` - `"euclidean"` (default) or `"poincare"`: the space node embeddings live in (see above).
19. `curvature` - The Poincaré ball's curvature magnitude (default 1); lower is flatter.
20. `max_tangent_norm` - Poincaré only: clips the pooled tangent vector to this norm before the map, keeping points away from the ball's edge.
21. `embedding_dropout` - In training, drops each coordinate of a feature's embedding with this probability (scaling the rest by `1 / (1 - p)`) before it is pooled, with a fresh mask for every occurrence of the feature.  With attention it applies where the embedding enters the mean; the projections read it whole.  Default 0.
22. `attention_dropout` - Attention only: in training, drops each coordinate of the attention term with this probability before it is added to the features' mean.  Default 0.  The validation loss is computed without either dropout.

Features loaded with `FeatureNamespace.node_type_and_shared(shared)` train as offsets: each token's node-type features start at zero rather than at random (unless feature embeddings are passed in to continue from), so a query word and the same word in a title start out identical, at their shared feature, and drift apart only as training needs.  The features of nodes that had none (`fill_missing_nodes`) start random as usual.

#### Example

Due to the extensive number of options, the reader is encouraged to read `scripts/learn.py` which provides a convenient entry into the Embedding Propagation methods.


### Instant Embeddings

Instant Embeddings is an approach which uses an estimate of a nodes personalized page rank to compute a node embedding.  It combines a blend of local neighborhood topology
and the hashing trick to compressing a nodes local neighborhood to a fixed dimension vector.  In practice, this scales to a large number of nodes efficiently and shows
competitive performance with other node embedding algorithms at a fraction of the computational cost.

Unlike in the original paper, we use random walks to estimate the personalized page rank for a node; it's slightly slower than the sparse method they use but offers increased
flexibility in neighborhood control.

#### Parameters
1. `dims` - Number of dimensions for each node embedding.
2. `num_walks` - Number of walks to use to estimate the PPR.
3. `hashes` - Number of hash functions to use for hashign trick.  3 is a good default.
4. `steps` - Defines the number of steps to use.  If between (0,1), treats it as a telportation probability.  If > 1, uses fixed length walks of size `steps`.
5. `beta` - Beta parameter that biases toward or away from rarer nodes.

#### Example

```python3
>>> graph = cloverleaf.Graph.load("graph.edges", cloverleaf.EdgeType.Undirected)
>>> ie_embedder = cloverleaf.InstantEmbeddings(dims=512, num_walks=10_000, hashes=3, steps=1/3, beta=0.8)
>>> embs = ie_embedder.learn(graph)
```


### PPR Embed

PPR Embed is an extension of Instant Embeddings which, instead of hashing the node ids, hashes features associated with those nodes.  It allows for a content based hashing rather
than a structural version.  Unlike VPCG, this is flexible to all types of graphs rather than just bipartite.

#### Parameters
1. `dims` - Number of dimensions for each node embedding.
2. `num_walks` - Number of walks to use to estimate the PPR.
3. `steps` - Defines the number of steps to use.  If between (0,1), treats it as a telportation probability.  If > 1, uses fixed length walks of size `steps`.
4. `beta` - Beta parameter that biases toward or away from rarer nodes.
5. `eps` - Minimum weight to require for a feature to be hashed.

#### Example

```python3
>>> graph = cloverleaf.Graph.load("graph.edges", cloverleaf.EdgeType.Undirected)
>>> node_features = cloverleaf.FeatureSet.new_from_graph(graph)
>>> node_features.load_into("graph.features")
>>> ppr_embedder = cloverleaf.PPREmbedder(dims=512, num_walks=10_000, steps=1/3, beta=0.8, eps=1e-3)
>>> embs = ppr_embedder.learn(graph, node_features)
```

### Random Walk with Restarts
Random Walks with Restarts is an algorithm which estimates the stationary distribution from a given node, returning the top K most highest weighted nodes with respect to starting context.  

#### Parameters
1. `walks` - Number of random walks to perform.  The larger the number, the more accurate the estimation with the expense of latency.
2. `restarts` - Float defining the termination criteria.  When `restarts` is between (0,1), walk termination is probabilistic.  When `restarts` >=1, it is interpreted as a fixed number of steps (e.g. restarts=3 would indicate walks should be terminated after three steps). 
3. `beta` - Damping parameter controlling how much to bias toward popular vs rare items. See [6] for more details.
4. `sampling` - How weighted walks sample a node's edges. `EdgeSampling.Exact`, the default, draws every sample independently in proportion to weight. `EdgeSampling.MetropolisHastings` draws the first sample exactly and the rest from a Metropolis-Hastings chain that steps between edges of similar weight, as XWalk does; it is cheaper per sample, but its samples are correlated, so it needs many more walks for the same quality, most of all on nodes whose edge weights are skewed.

#### Example

```python3
>>> rwr = cloverleaf.RandomWalker(walks=100_000, restarts=1/3, beta=0.8)
>>> rwr.walk(graph, ('node', '1'), k=5)
[(('node', '12'), 0.026669999584555626), (('node', '13'), 0.019355567172169685), (('node', '11'), 0.018968328833580017), (('node', '18'), 0.018936293199658394), (('node', '5'), 0.018457578495144844)]
```

### Guided Random Walk with Restarts
Guided Random Walks with Restarts is an algorithm which estimates the stationary distribution from a given node conditioned on a starting node and an embedding context, returning the top K most highest weighted nodes.  GRWR reweights random walks during the estimation process, guiding the walk distribution toward nodes which (ideally) minimize the distance of walked nodes and the context.  This is helpful when additional side information is helpful in guiding the stationary distribution estimate; for example, user personalization embeddings are often useful in combination with random walks.

#### Parameters
1. `walks` - Number of random walks to perform.  The larger the number, the more accurate the estimation with the expense of latency.
2. `restarts` - Float defining the termination criteria.  When `restarts` is between (0,1), walk termination is probabilistic.  When `restarts` >=1, it is interpreted as a fixed number of steps (e.g. restarts=3 would indicate walks should be terminated after three steps). 
3. `beta` - Damping parameter controlling how much to bias toward popular vs rare items. See [6] for more details.
4. `blend` - This defines how much weight to place on the guidance.  When the blend approaches 0, more weight is placed on the graph topology; when the blend approaches 1, more weight is placed on minimizing embedding distances.

#### Example

```python3
>>> slpa = cloverleaf.SLPAEmbedder(k=5, threshold=0.1) # This isn't a particularly useful embedding for this application but serves as an example
>>> embs = slpa.learn(graph)
>>> brw = cloverleaf.BiasedRandomWalker(walks=100_000, restarts=1/3, beta=0.5, blend=0.8)
>>> brw.walk(graph, embs, ('node', '1'), context=cloverleaf.Query.node('node', '16'), k=5)
[(('node', '1'), 0.08715250343084335), (('node', '34'), 0.022087719291448593), (('node', '33'), 0.015960847958922386), (('node', '9'), 0.014207975938916206), (('node', '14'), 0.014015674591064453)]
```

### Luce Spectral Ranking
Luce Spectral Ranking is an approach for learning the parameters of a Plackett-Luce model by leveraging properties of random walks.  It's fast, scales well, and has great error rates compared to ground truths, outperforming most bradley-terry models and logistic regression variants.

Because it requires the graph to be constructed in a particular way, and with additional bookkeeping, LSR uses the TournamentBuilder to construct the underlying representations.

#### Parameters
1. `passes` - Maximum number of passes to run the algorithm.  More passes, the lower the error.

#### Example
```python3 
>>> tb = cloverleaf.TournamentBuilder()
>>> with open('prefs') as f:
...  for line in f:
...   winner, loser = line.strip().split()
...   tb.add_outcome(('n', winner), ('n', loser), 1)
...
>>> tournament = tb.build()
>>> lsr = cloverleaf.LSR(20)
>>> pl = lsr.learn(tournament)
```

### Approximate Nearest Neighbors
A simple random projection based ANN method which can be consumed directly or in subsequent algorithms (e.g. Neighborhod Alignment)

#### Parameters
1. `embs` - Embeddings to indext
2. `n_trees` - Number of random projection trees to use.  More trees increase accuracy at the expense of compute. 
3. `max_nodes_per_leaf` - Cloverleaf will keep splitting trees until each leaf node contains less than or equal to max_nodes_per_leaf.
4. `seed` - Random seed to use for choosing hyperlanes.

```python3
>>> slpa = cloverleaf.SLPAEmbedder(k=5, threshold=0.1) # This isn't a particularly useful embedding for this application but serves as an example
>>> embs = slpa.learn(graph)
>>> ann = cloverleaf.EmbAnn(embs, 5, 10)
>>> ann.find(embs, cloverleaf.Query.node('user', '1'))
```

## TODO

1. Lots of documentation still needed
2. Lots of tests still needed :)
3. Build examples for each of the methods currently available
4. Algos: Power Iteration based PageRank optimizer

## References

1. ZhuЃ, Xiaojin, and Zoubin GhahramaniЃн. "Learning from labeled and unlabeled data with label propagation." ProQuest Number: INFORMATION TO ALL USERS (2002).
2. Xie, Jierui, Boleslaw K. Szymanski, and Xiaoming Liu. "Slpa: Uncovering overlapping communities in social networks via a speaker-listener interaction dynamic process." 2011 ieee 11th international conference on data mining workshops. IEEE, 2011.
3. Goldberg, Andrew V., and Chris Harrelson. "Computing the shortest path: A search meets graph theory." SODA. Vol. 5. 2005.
4. Jiang, Shan, et al. "Learning query and document relevance from a web-scale click graph." Proceedings of the 39th International ACM SIGIR conference on Research and Development in Information Retrieval. 2016.
5. Garcia Duran, Alberto, and Mathias Niepert. "Learning graph representations with embedding propagation." Advances in neural information processing systems 30 (2017).
6. Christoffel, Fabian, et al. "Blockbusters and wallflowers: Accurate, diverse, and scalable recommendations with random walks." Proceedings of the 9th ACM Conference on Recommender Systems. 2015.
7. Eksombatchai, Chantat, et al. "Pixie: A system for recommending 3+ billion items to 200+ million users in real-time." Proceedings of the 2018 world wide web conference. 2018.
8. Recht, Benjamin, et al. "Hogwild!: A lock-free approach to parallelizing stochastic gradient descent." Advances in neural information processing systems 24 (2011).
9. Postăvaru, Ştefan, et al. "InstantEmbedding: Efficient local node representations." arXiv preprint arXiv:2010.06992 (2020).
10. Maystre, Lucas, and Matthias Grossglauser. "Fast and accurate inference of Plackett\u2013Luce models." Advances in neural information processing systems 28 (2015).
11. Chen, Haochen, et al. "Fast and accurate network embeddings via very sparse random projection." Proceedings of the 28th ACM International Conference on Information and Knowledge Management. 2019.

## Python API Reference

### Core Graph Types
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `Graph` | `Graph.load(path: str, edge_type: EdgeType, chunk_size: int = 1, skip_rows: int = 0, weighted: bool = True, deduplicate: bool = False) -> Graph` | • `contains_node(name: tuple[str,str]) -> bool`<br>• `nodes() -> int`<br>• `edges() -> int`<br>• `get_edges(node: tuple[str,str], normalized: bool \| None = None) -> tuple[list[tuple[str,str]], list[float]]`<br>• `vocab() -> VocabIterator`<br>• `node_names() -> list[str]`<br>• `node_type_ids() -> tuple[list[str], bytearray]` (int64 type index per node)<br>• `csr() -> tuple[bytearray, bytearray, bytearray]` (row offsets and targets as int64, transition probabilities as float32, for `numpy.frombuffer`)<br>• `save(path: str, comp_level: int \| None = None)`<br>• `transpose() -> Graph` |
| `EdgeType` | enum values `EdgeType.Directed`, `EdgeType.Undirected` | *(used in GraphBuilder)* |
| `Distance` | enum values `Distance.Cosine`, `Distance.Euclidean`, `Distance.Dot`, `Distance.ALT`, `Distance.Jaccard`, `Distance.Hamming` | `compute(e1: list[float], e2: list[float]) -> float` |

### Query Objects
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `Query` | • `Query.node(node_type: str, node_name: str)`<br>• `Query.embedding(emb: list[float])`<br>• `Query.node_id(node_id: int)` | *(no additional public methods)* |

### Graph Construction
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `GraphBuilder` | `GraphBuilder()` | • `add_edge(from_node: tuple[str,str], to_node: tuple[str,str], weight: float, node_type: EdgeType)`<br>• `build_graph(deduplicate: bool = True) -> Graph \| None` |

### Random Walks
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `RandomWalker` | `RandomWalker(restarts: float, walks: int, beta: float \| None = None, sampling: EdgeSampling \| None = None)` | `walk(graph: Graph, node: tuple[str,str], seed: int \| None = None, k: int \| None = None, filter_type: str \| list[str] \| None = None, single_threaded: bool \| None = None, weighted: bool \| None = True) -> list[tuple[tuple[str,str], float]]` |
| `BiasedRandomWalker` | `BiasedRandomWalker(restarts: float, walks: int, beta: float \| None = None, blend: float \| None = None)` | `walk(graph: Graph, embeddings: NodeEmbeddings, node: tuple[str,str], context: Query, k: int \| None = None, seed: int \| None = None, rerank_context: Query \| None = None, filter_type: str \| list[str] \| None = None) -> list[tuple[tuple[str,str], float]]` |

### Sparse Personalized PageRank
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `SparsePPR` | `SparsePPR(restarts: float, eps: float \| None = None)` | `compute(graph: Graph, node: tuple[str,str], k: int \| None = None, filter_type: str \| list[str] \| None = None) -> list[tuple[tuple[str,str], float]]` |

### Neighborhood Alignment
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `NeighborhoodAligner` | `NeighborhoodAligner(alpha: float \| None = None, max_neighbors: int \| None = None, sampler: NeighborhoodSampler \| None = None)` | `align(embeddings: NodeEmbeddings, graph: Graph) -> NodeEmbeddings` |
| `NeighborhoodSampler` | `NeighborhoodSampler.edges(max_neighbors: int \| None = None)`, `NeighborhoodSampler.ppr(steps: float, k: int \| None = None, walks: int \| None = None, beta: float \| None = None, seed: int \| None = None)` | Which nodes `NeighborhoodAligner` aligns each node toward: its direct neighbors, or its top-`k` (default 30) personalised PageRank neighbourhood from `walks` (default 1000) random walks; `steps` >= 1 is a fixed walk length, a value in (0, 1) the probability of stopping after each step. |
| `EmbeddingAligner` | `EmbeddingAligner(num_nodes: int, random_nodes: int = 0, alpha: float = 0.1, error: float = 0.01, max_iters: int = 10, method: str = "distances")`; `method="mean_shift"` moves the embedding by its anchors' mean displacement instead of matching distances (alpha, error and max_iters apply to "distances" only) | `align(orig_embeddings: NodeEmbeddings, orig_ann: EmbAnn, translated_embeddings: NodeEmbeddings, query: Query, seed: int \| None = None) -> list[float]`<br>`bulk_align(... ) -> list[list[float]]` |

### Ranking & PageRank
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `PageRank` | `PageRank(iterations: int, damping: float = 0.85, eps: float = 1e-5)` | `learn(graph: Graph, indicator: bool = True) -> NodeEmbeddings` |

Ranking losses over personalised PageRank lists (ListNet, ListMLE, ApproxNDCG, LambdaRank) are `EmbeddingPropagator` losses: see `EPLoss` under Embedding Core.

### Feature handling
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `FeatureNamespace` | `FeatureNamespace.single(ns: str)`<br>`FeatureNamespace.node_type()`<br>`FeatureNamespace.prefix(delim: str)`<br>`FeatureNamespace.node_type_and_shared(shared: str)` (each token becomes its node type's feature and one in `shared`, common to every node type) | *(used when loading features)* |
| `FeatureSet` | • `FeatureSet.new_from_graph(graph: Graph)`<br>• `FeatureSet.new_from_file(path: str, namespace: FeatureNamespace \| None = None)` | `set_features(node: tuple[str,str], features: list[tuple[str,str]])`<br>`get_features(node: tuple[str,str]) -> list[tuple[str,str]]`<br>`load_into(path: str, f_ns: FeatureNamespace \| None = None, dedup: bool = False)` (`dedup` counts a token repeated on a line once)<br>`fill_missing_nodes()`<br>`csr() -> tuple[bytearray, bytearray]` (feature offsets and ids, int64)<br>`feature_keys() -> list[tuple[str,str]]`<br>`nodes() -> int`<br>`num_features() -> int` |
| `FeaturePropagator` | `FeaturePropagator(k: int, threshold: float = 0.0, max_iters: int = 20)` | `propagate(graph: Graph, features: FeatureSet) -> None` |
| `FeatureWeight` | enum values `FeatureWeight.Uniform`, `FeatureWeight.IDF` | *(used in VPCG)* |
| `FeatureAggregator` | • `FeatureAggregator.Averaged()`<br>• `FeatureAggregator.Attention(dims: int, heads: int, head_dims: int, qkv: list[float], out: list[float])` (trained attention weights; usually loaded from a file written by EP or the GPU trainer)<br>• `FeatureAggregator.Weighted(alpha: float, fs: FeatureSet)` | `save(path: str) -> None`<br>`load(path: str) -> FeatureAggregator` |

### Embedding Core
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `NodeEmbeddings` | • `NodeEmbeddings.new(graph: Graph, dims: int, distance: Distance)`<br>• `NodeEmbeddings.new_from_list(list: list[tuple[tuple[str,str], list[float]]], distance: Distance)` | `contains(node: tuple[str,str]) -> bool`<br>`get_embedding(node: tuple[str,str]) -> list[float]`<br>`set_embedding(node: tuple[str,str], embedding: list[float])`<br>`nearest_neighbor(emb: list[float], k: int, filter_type: str \| list[str] \| None = None) -> list[tuple[tuple[str,str], float]]`<br>`compute_distance(e1: Query, e2: Query) -> float`<br>`l2norm()`<br>`save(path: str, comp_level: int \| None = None)`<br>`load(path: str, distance: Distance \| None = None, filter_type: ... ) -> NodeEmbeddings` |
| `write_embeddings` (function) | `write_embeddings(path: str, keys: list[tuple[str,str]] \| Graph \| FeatureSet, embeddings: 2-D float32 array, comp_level: int \| None = None)` (a Graph or FeatureSet supplies its nodes' or features' keys in id order) | Writes embeddings made outside cloverleaf (e.g. a numpy array, or a PyTorch tensor via `.cpu().numpy()`) in the format `NodeEmbeddings.load` reads, formatting rows in parallel. |
| `ppr_lists` (function) | `ppr_lists(graph: Graph, k: int, walks: int, steps: float, beta: float = 0.8, compression: float = 1.0, other_type_only: bool = False, seed: int \| None = None, indicator: bool = True) -> tuple[bytes, bytes]` | Every node's top-k personalised PageRank list, as the listwise losses train on: little-endian int64 node ids and float32 weights, `graph.nodes() * k` of each, for `numpy.frombuffer(...).reshape(-1, k)`. `other_type_only` keeps only nodes of a different type from the start node. |
| `EmbeddingPropagator` | See full signature below* (many optional arguments)<br>`EmbeddingPropagator.from_settings(settings: dict, indicator: bool = True)` | `learn_features(graph: Graph, features: FeatureSet, feature_embeddings: NodeEmbeddings \| None = None, aggregator: FeatureAggregator \| None = None) -> NodeEmbeddings`<br>`feature_aggregator() -> FeatureAggregator`<br>`settings() -> dict` (the constructor's keywords as plain values; `from_settings` reads it back, rejecting unknown keys) |
| `EPLoss` | `EPLoss.margin(gamma: float, negatives: int = 1)`<br>`EPLoss.contrastive(positive_margin: float, negative_margin: float, negatives: int)`<br>`EPLoss.starspace(gamma: float, negatives: int)`<br>`EPLoss.rank(tau: float, negatives: int)`<br>`EPLoss.rankspace(tau: float, negatives: int)`<br>`EPLoss.ppr(gamma: float, negatives: int, restart_p: float)`<br>`EPLoss.infonce(temperature: float, negatives: Negatives, mask_neighbours: bool = False)`<br>`EPLoss.listnet(temperature: float, lists: PprLists, negatives: Negatives, passive: bool = False, sample: ListSample \| None = None)`<br>`EPLoss.listmle(temperature: float, lists: PprLists, negatives: Negatives, sample: ListSample \| None = None)`<br>`EPLoss.approxndcg(...)`, `EPLoss.lambdarank(...)` (as `listmle`) | `value_and_grads(reconstruction: list[float], node: list[float], negatives: list[list[float]], geometry: str = "euclidean", curvature: float \| None = None, max_tangent_norm: float \| None = None, excluded: list[bool] \| None = None) -> (loss, d_reconstruction, d_node, d_negatives)`<br>`list_value_and_grads(node: list[float], items: list[list[float]], weights: list[float], geometry=..., curvature=..., max_tangent_norm=..., excluded=None) -> (loss, d_node, d_items)` (listwise losses; items are the listed nodes, then the negatives)<br>The loss of one node from pooled vectors, and its gradients, exactly as training computes them. |
| `Negatives` | `Negatives.sampled(n: int)`<br>`Negatives.pool(size: int)` | *(the InfoNCE and listwise losses' negatives)* |
| `PprLists` | `PprLists(k: int, walks: int, steps: float, beta: float = 0.8, compression: float = 1.0, other_type_only: bool = False)` | *(the lists a listwise loss trains on; built as `ppr_lists` builds them)* |
| `ListSample` | `ListSample.by_weight(m: int)`<br>`ListSample.uniform(m: int)` | *(how many of a list's entries a listwise loss scores per use)* |
| `Optimizer` | `Optimizer.adam()`<br>`Optimizer.adamw(weight_decay: float = 0.001)`<br>`Optimizer.rowwise_adam()`<br>`Optimizer.rowwise_adagrad()` | `apply(weights: list[list[float]], updates: list[dict[int, list[float]]], alpha: float) -> list[list[float]]` (the weights after each sparse update in turn; update `i` is step `i + 1`) |
| `learning_rate` (function) | `learning_rate(schedule: str, alpha: float, step: int, total: int) -> float` | The learning rate `EmbeddingPropagator` uses at update `step` (from 1) of `total`, for `lr_schedule` "cosine" or "constant". |
| `NodeEmbedder` | `NodeEmbedder(feat_agg: FeatureAggregator)` | `embed_feature_set(feat_set: FeatureSet, feature_embeddings: NodeEmbeddings) -> NodeEmbeddings`<br>`embed_adhoc(features: list[tuple[str,str]], feature_embeddings: NodeEmbeddings, strict: bool = True) -> list[float]` |
| `EmbeddingAligner` | `EmbeddingAligner(num_nodes: int, random_nodes: int = 0, alpha: float = 0.1, error: float = 0.01, max_iters: int = 10, method: str = "distances")` | (see methods above) |

*Full signature for `EmbeddingPropagator.__new__` includes optional arguments such as `alpha`, `loss`, `batch_size`, `dims`, `passes`, `seed`, `max_nodes`, `weighted_neighbor_sampling`, `weighted_neighbor_averaging`, `max_features`, `loss_weighting`, `valid_pct`, `hard_negatives`, `nearest_negatives`, `negative_pool`, `random_negatives_from_pool`, `negative_types`, `indicator`, `attention_heads`, `dense_alpha`, `noise`, `optimizer`, `lr_schedule`, `init`, `update_frequency`, `geometry`, `curvature`, `max_tangent_norm`, `embedding_dropout`, `attention_dropout` (all default to sensible values).*

### ANN utilities
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `GraphAnn` | `GraphAnn(graph: Graph, max_steps: int = 1000)` | `find(query: Query, embeddings: NodeEmbeddings, k: int, seed: int \| None = None) -> list[tuple[tuple[str,str], float]]` (raises `ValueError` unless `embeddings` has the graph's nodes in the same order) |
| `EmbAnn` | `EmbAnn(embs: NodeEmbeddings, n_trees: int, max_nodes_per_leaf: int, test_hp_per_split: int \| None = None, num_sampled_nodes_split_test: int \| None = None, filter_type: str \| list[str] \| None = None, seed: int \| None = None)` | `find(embeddings: NodeEmbeddings, query: Query, k: int, min_search_size: int \| None = None) -> list[tuple[tuple[str,str], float]]`<br>`find_leaf_indices(query: list[float]) -> list[int]`<br>`find_leaf_paths(query: list[float]) -> list[list[int]]`<br>`depth() -> list[int]` |

### Advanced Embeddings
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `DistanceEmbedder` | `DistanceEmbedder(n_landmarks: int, seed: int \| None = None)` | `learn(graph: Graph) -> NodeEmbeddings` |
| `ClusterLPAEmbedder` | `ClusterLPAEmbedder(k: int, passes: int, seed: int \| None = None)` | `learn(graph: Graph) -> NodeEmbeddings` |
| `SLPAEmbedder` | `SLPAEmbedder(t: int, threshold: int, memory_size: int \| None = None, rule: ListenerRule \| None = None, seed: int \| None = None)` | `learn(graph: Graph) -> NodeEmbeddings` |
| `VpcgEmbedder` | `VpcgEmbedder(max_terms: int, passes: int, dims: int, alpha: float = 1.0, err: float = 1e-5, feature_weight: FeatureWeight = FeatureWeight.Uniform)` | `learn(graph: Graph, features: FeatureSet, start_node_type: str \| list[str]) -> NodeEmbeddings` (raises `ValueError` if `dims` is 0 or a node is left without features to embed)<br>`learn_feature_mapping(... ) -> VpcgFeatureMappings`<br>Both raise `ValueError` unless `features` has the graph's nodes in the same order, as `FeatureSet.new_from_graph` builds |
| `FastRPEmbedder` | `FastRPEmbedder(dims: int, weights: list[float] \| None = None, normalization_strength: float = 0.0, sparsity: float = 3.0, seed: int \| None = None, indicator: bool = True)` (raises `ValueError` on 0 dims, empty, all-zero or non-finite weights, or sparsity under 1) | `learn(graph: Graph, features: FeatureSet \| None = None, feature_dims: int \| None = None) -> NodeEmbeddings` (raises `ValueError` for `feature_dims` without features or outside 1..dims, and unless `features` has the graph's nodes in the same order) |
| `VpcgFeatureMappings` | *(returned by `VpcgEmbedder.learn_feature_mapping`)* | `get_feature_map(node: tuple[str,str]) -> list[tuple[int,float]]`<br>`__getitem__(node_id: int) -> list[tuple[int,float]]` |
| `PPREmbedder` | `PPREmbedder(dims: int, num_walks: int, steps: float, beta: float = 0.8, eps: float = 1e-5)` | `learn(graph: Graph, features: FeatureSet, seed: int \| None = None) -> NodeEmbeddings` (raises `ValueError` unless `features` has the graph's nodes in the same order, as `FeatureSet.new_from_graph` builds) |
| `InstantEmbeddings` | *static constructors*:<br>`InstantEmbeddings.random_walk(dims: int, hashes: int, num_walks: int, steps: float, beta: float = 0.8, seed: int \| None = None)`<br>`InstantEmbeddings.sparse_ppr(dims: int, hashes: int, steps: float, eps: float = 1e-5)` | `learn(graph: Graph) -> NodeEmbeddings` |

### Ranking & Tournament
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `TournamentBuilder` | `TournamentBuilder()` | `add_outcome(winner: tuple[str,str], loser: tuple[str,str], weight: float)`<br>`add_ranked_outcomes(order: list[tuple[str,str]], weight: float)`<br>`build() -> Tournament \| None` |
| `Tournament` | *(created by builder)* | *(used as input to LSR)* |
| `LSR` | `LSR(passes: int)` | `learn(tournament: Tournament, indicator: bool = True) -> NodeEmbeddings` |

### Miscellaneous utilities
| Class | Constructor (Python) | Key Methods |
|-------|----------------------|-------------|
| `ConnectedComponents` | *(no init)* | `learn(graph: Graph) -> NodeEmbeddings`<br>`prune_largest_components(graph: Graph, k: int) -> Graph \| None` |
| `ListenerRule` | enum values `ListenerRule.Best`, `ListenerRule.Probabilistic` | *(used by SLPAEmbedder)* |
| `LossWeighting` | `LossWeighting.Log()`<br>`LossWeighting.Exponential(weight: float)` | *(used in EmbeddingPropagator)* |
| `RandomPath` | `RandomPath(seed: int \| None = None)` | `rollout(graph: Graph, node: tuple[str,str], count: int, restarts: float, weighted: bool) -> list[list[tuple[str,str]]]` |

---

## License

Licensed under either of

* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
* MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
