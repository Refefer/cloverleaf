# EP on the GPU

A PyTorch implementation of cloverleaf's Embedding Propagation, for graphs where training on the
CPU is too slow, attention pooling in particular.  It reads cloverleaf's graph and feature files
and writes files cloverleaf loads, so embedding new nodes, alignment, ANN search and evaluation
all stay in cloverleaf.

## Install

From the repository root, `make gpu` builds cloverleaf into a virtualenv and installs torch and the
other requirements into it (see the main README).  Or, with cloverleaf already installed:

```
pip install -r requirements.txt
```

## Quickstart

```
cd examples
python quickstart.py
```

trains on a small synthetic query/product graph, then embeds a query the graph has never seen,
aligns it and retrieves products, all in cloverleaf.  `examples/` has the other examples.

## Training

`python -m ep_gpu.train --edges GRAPH --features FEATURES --out PREFIX` trains with the defaults;
`--help` lists every option and the `Config` class in `ep_gpu/train.py` documents them.
`examples/train.sh` is a starting point for large graphs.

The settings are cloverleaf's `EmbeddingPropagator`'s, with the same names, defaults and meaning,
and the choices that carry settings of their own are the same typed objects:

```python
from ep_gpu import Config, EPLoss, Negatives, Optimizer, PprLists, ListSample

Config(loss=EPLoss.starspace(gamma=1.0, negatives=6), nearest_negatives=6,
       negative_types="query=product;product=query", optimizer=Optimizer.rowwise_adagrad(),
       geometry="poincare", curvature=0.3, alpha=0.3, dims=256, batch_size=4096)
Config(loss=EPLoss.lambdarank(temperature=0.4, lists=PprLists(k=100, walks=2000, steps=3, beta=0.5),
                              negatives=Negatives.pool(2048), sample=ListSample.by_weight(10)))
```

On the command line a typed setting is its constructor as text:
`--loss "starspace(gamma=1.0, negatives=6)" --optimizer "rowwise_adagrad()"`.

Which settings suit a graph depends on the task, so start from the guidance below and choose by
a retrieval evaluation on held-out nodes, not by training or validation loss, which have ranked
models differently from retrieval.  Tune on validation queries and keep a separate set of test
queries for the settings you end up with.

**Loss.**  StarSpace (a margin on cosine, or on distance in the Poincaré ball) is the robust
default for retrieval.  The margin loss (EP-B's) suits embeddings used as features, such as node
classification.  InfoNCE puts more weight on the top of the ranking but overfits: pair it with
`--valid-edges` and `--keep-best-probe` to stop at the best pass.  The listwise losses (ListNet,
ListMLE, ApproxNDCG, LambdaRank) train against personalised PageRank lists, for multi-hop relevance.

**Negatives.**  Random negatives give the broadest separation from unrelated nodes.  To retrieve
one node type for another (items for queries, papers for authors), draw each side's negatives
from the other side (`negative_types`), which trains the ranking retrieval uses.  A few nearest
negatives (`nearest_negatives`) alongside random ones sharpen the top of the ranking at some cost
to recall; because margin losses average only violated margins, even one carries much of the
gradient.  With nearest negatives, the random ones come from the same per-batch pool and each
pool node is embedded once for the whole batch.  Negatives are then a small, fixed part of a step
however large the batch.  `random_negatives_from_pool=False` (`--no-random-negatives-from-pool`)
draws each anchor's own from the graph instead, which embeds `batch_size * negatives` more nodes:
with thousands of anchors and several negatives each that can be a large part of a step.  Compare
the two by a retrieval evaluation before choosing.

**Geometry.**  Euclidean space (cosine) suits graphs without a strong hierarchy.  On graphs with
a hierarchy or a heavily skewed popularity (a few hubs, a long tail of rare nodes), the Poincaré
ball (`geometry="poincare"`) can place general, popular nodes near the origin and specific ones
further out, and holds up at far lower widths.  Lower `curvature` is flatter and closer to
Euclidean; higher favours the hierarchy at the head.  Margins are then in distance units, so
scale the loss's `gamma` up from cosine values.

**Pooling.**  Mean pooling is the safe default.  Attention (`attention_heads`) helps when nodes
carry many features of uneven value, such as long documents, and tends to memorise
identifier-like features (a node's own id, codes in a title) otherwise, most of all in the
Poincaré ball; use a strong `attention_dropout` (0.6 or more) there.

**Alignment.**  Neighbourhood alignment (cloverleaf's `NeighborhoodAligner`, then
`EmbeddingAligner(method="mean_shift")` for nodes without edges) helps Euclidean models,
most of all ones trained with random negatives.  Poincaré models already place nodes by their
neighbourhoods, and averaging a node with neighbours at different distances from the origin
blurs that, so use their embeddings unaligned; cloverleaf's aligners also average in Euclidean
space, which isn't the ball's own mean.

**Width.**  Euclidean models usually want 100 or more dimensions; Poincaré ones often do as well
with 32-64, a several-fold smaller feature table.

**Scale and optimisation.**  For large graphs, row-wise Adagrad with a bfloat16 table
(`--optimizer "rowwise_adagrad()" --table-dtype bfloat16`) needs a fraction of Adam's memory and
takes a larger learning rate (around 0.1-0.5); use large batches (thousands of nodes) there and
small ones (tens to hundreds) on graphs of a few thousand nodes.  The cosine schedule is a good
default.  Sample a dozen or so neighbours per reconstruction (`max_nodes`) and about half of
each node's features (`max_features`) as regularisation, and use `weighted_neighbor_averaging`
when edge weights carry signal.  `--graph-cache` saves the parsed graph for the next run.

## Output

`PREFIX.feature-embeddings` (the feature table), `PREFIX.aggregator` (the pooling and geometry,
as a cloverleaf `FeatureAggregator` file), `PREFIX.node-embeddings` (every node, pooled from all
its features) and `PREFIX.settings.json` (how the model was trained).  All are text, so they can
be read and edited by hand, and cloverleaf loads every model this trainer can produce:

```python
import cloverleaf as cl
features = cl.NodeEmbeddings.load("PREFIX.feature-embeddings", cl.Distance.Cosine)
embedder = cl.NodeEmbedder(cl.FeatureAggregator.load("PREFIX.aggregator"))
new_node = embedder.embed_adhoc([("query", "red"), ("query", "shoes")], features, strict=False)
```

embeds a node from its features exactly as the trained model does, with mean or attention
pooling, in Euclidean space or the Poincaré ball (`tests/test_cloverleaf_parity.py` checks this;
`ep_gpu.embed_feature_sets` does the same in PyTorch).  Search a Poincaré model's node embeddings
with `cloverleaf.PoincareDistance(curvature)`.

`PREFIX.settings.json` holds the settings in the form `EmbeddingPropagator.settings()` returns
and `EmbeddingPropagator.from_settings()` reads, so a model trained here can be trained again in
cloverleaf with the same settings, and the reverse (`ep_gpu.train.from_settings`):

```json
{"trainer": "ep_gpu",
 "settings": {"alpha": 0.3, "loss": {"type": "starspace", "gamma": 1.0, "negatives": 6},
              "optimizer": {"type": "rowwise_adagrad"}, "geometry": "poincare", "curvature": 0.3, "...": "..."},
 "gpu": {"precision": "bf16", "table_dtype": "bfloat16", "...": "..."}}
```

## Parity with cloverleaf

This trainer and cloverleaf's `EmbeddingPropagator` are two implementations of one model.  For
the same nodes, features and sampled neighbours and negatives they compute the same loss and the
same gradients, apply the same optimiser update, and follow the same schedule; a model trained by
either embeds and searches identically through cloverleaf.  `tests/test_rust_parity.py` checks
the numbers against cloverleaf itself: every loss's value and gradients in both geometries, every
optimiser's updates, the learning rate schedule, and node embeddings rebuilt from exported files.
Only the random number streams differ, so two runs agree in distribution, not draw for draw.

Two differences in how the work is carried out remain, neither a difference in the model:

* cloverleaf runs a pass's batches in parallel, each updating the shared feature table as it
  finishes, so a batch may be computed against embeddings another batch is about to update; this
  trainer runs them one after another.
* With `Negatives.pool(size)`, this trainer embeds the pool once per batch, so every anchor
  scores the same feature sample and dropout mask of a pool node; cloverleaf embeds it per
  anchor, each with its own.  Without `max_features` or dropout the two are identical.

What is the same, by definition:

* **Files and ids.**  Files are read by cloverleaf (`Graph.load`, `FeatureSet.load_into`), so
  nodes, features and their ids are cloverleaf's: nodes numbered in order of first appearance,
  features namespaced by node type (or one shared namespace), and a node without features gets
  its own `("node", id)` feature.  A token repeated on a line counts once (`dedup=True`), and
  edge weights are each node's transition probabilities.  `--shared-namespace NAME` loads with
  `FeatureNamespace.node_type_and_shared(NAME)` and starts the node-type features at zero, as
  offsets from the shared ones.  `--prune-min-count` is cloverleaf's `prune_min_count`.
* **Pooling.**  h(v) pools a node's own features.  With mean pooling h~(v) pools all its sampled
  neighbours' features together, so a feature shared by several neighbours counts once per
  neighbour; with attention each sampled neighbour is pooled from its own features and the
  neighbours averaged by weight.  Attention is multi-head self-attention over a node's features
  with query, key, value and output projections shared by every feature, the node embedding
  being the features' mean plus the projected mean attention context (the output projection
  starts at zero, so training starts from mean pooling).
* **Sampling.**  `max_nodes` neighbours and `max_features` features are drawn without
  replacement: a count, or a fraction (a binomial number of them, at least one), with the
  weights rescaled as cloverleaf's `Sample` does.  `weighted_neighbor_sampling` draws neighbours
  in proportion to edge weight and then averages them equally; `weighted_neighbor_averaging`
  weights the rest by edge weight.  Random negatives are drawn per anchor from every other node,
  or with `negative_types` an allowed type uniformly and then one of its nodes.
  `nearest_negatives` adds the nearest nodes of a per-batch pool (`negative_pool`), other than
  the anchor, its neighbours and types it may not draw; the random negatives are then slots
  of that pool too (ones the anchor may use, uniformly and with replacement), every slot embedded
  once for the batch, unless `random_negatives_from_pool` is False.  `hard_negatives` replaces up to that
  many random negatives with nodes found by short random walks.
* **Losses.**  `EPLoss.margin`, `starspace`, `rank`, `rankspace`, `contrastive`, `ppr`,
  `infonce` and the listwise `listnet`, `listmle`, `approxndcg` and `lambdarank`, each averaging
  or excluding terms as `src/algos/ep/loss.rs` does.  `loss_weighting` divides a node's loss by a
  function of its degree.  A batch's gradient is the sum of its nodes' gradients.
* **Optimisation.**  `Optimizer.adam()`, `adamw(rate)` (decay once per pass), `rowwise_adam()`
  and `rowwise_adagrad()`, all sparse: a feature moves only in updates where it had a gradient.
  "cosine" (20% warmup from alpha/100, then cosine decay to alpha/100) or "constant" rates,
  counted in updates; `update_frequency` "batch" or "epoch" (every batch of a pass computed
  against the same embeddings, their gradients summed and applied once); gradient `noise`;
  `dense_alpha` for the attention weights; "unit" or "glorot" initialisation.
* **Dropout.**  `embedding_dropout` and `attention_dropout`, in training only.

What this trainer adds does not change the model, only how it is stored, placed and watched:

* `precision` ("bf16" autocast for the forward pass by default), `table_dtype` (a bfloat16
  feature table, updated with stochastic rounding), `graph_device` and `table_device`.
* A ranking check reported after every pass (`valid_positives`, `valid_negatives`,
  `valid_edges`), and `keep_best_probe`, which exports the pass that check scored best rather
  than the last.  cloverleaf's trainer has no equivalent of these two, so a run that uses
  `valid_edges` or `keep_best_probe` can't be repeated there.

## Speed and precision

* Each batch looks up every distinct feature once, and attention projects each distinct
  feature's query, key and value once, applying the output projection after pooling.
* `precision` is "bf16" by default: the forward pass runs under bfloat16 autocast while the
  feature table, optimiser state and losses stay float32.  Attention heads are widened to a
  multiple of 8 so the fused attention kernels apply.
* The attention weights train with their own learning rate, `dense_alpha` (1e-3), on the same
  schedule as `alpha`; a rate tuned for sparse feature updates is far too large for dense matrices.
* `examples/profile_step.py` profiles a few training steps.

## Memory

The feature table and its optimiser state dominate GPU memory.  Per feature, with d dims:

| `optimizer` | state | with a float32 table | with `table_dtype bfloat16` |
|---|---|---|---|
| `adam()`, `adamw(rate)` | two full moments | 12d bytes | 10d |
| `rowwise_adam()` | full first moment, one second moment per row | 8d + 4 | 6d + 4 |
| `rowwise_adagrad()` | one accumulated squared gradient per row | 4d + 4 | 2d + 4 |

`rowwise_adagrad()` is the usual choice for large embedding tables (FBGEMM's and TorchRec's
default).  A bfloat16 table's updates are computed in float32 and written back with stochastic
rounding, so steps smaller than bfloat16's spacing still move the weights on average.  The peak
GPU memory of a run is printed when it finishes.

## Large graphs

Node and feature ids are stored as int32 whenever they fit, halving the largest index arrays.
`graph_device cpu` keeps the graph in host memory and samples there, copying each batch's ids
to the GPU; `table_device cpu` keeps the feature table and its optimiser state in pinned host
memory, copying each batch's distinct rows to the GPU and their gradients back.  With both, GPU
memory holds only the dense attention weights and one batch's activations, whatever the graph's
size.

## Losses

* Reconstruction losses compare h~(v) with h(v) and negatives: `margin`, `starspace`, `rank`,
  `rankspace`, `contrastive` and `ppr` (whose h~(v) pools nodes reached by random walks instead
  of neighbours), and `infonce(temperature, negatives, mask_neighbours)`: cross entropy over the
  similarities of h(v) to h~(v) and to the negatives, divided by the temperature.  Its
  negatives are `Negatives.sampled(n)` or `Negatives.pool(size)`, every node of a per-batch pool;
  `mask_neighbours` leaves out negatives that are the anchor's own neighbours.
* `listnet` / `listmle` / `approxndcg` / `lambdarank(temperature, lists, negatives, sample)`: no
  reconstruction.  Each node is scored against its own personalised PageRank list, which
  cloverleaf builds (`cloverleaf.ppr_lists`, from `PprLists(k, walks, steps, beta, compression,
  other_type_only)`), and against the negatives.  `steps` below 1 is the restart probability; a
  whole number is a fixed walk length, and on a bipartite graph an odd one always ends on the
  other side, so no walks are wasted.  `sample=ListSample.by_weight(m)` (or `.uniform(m)`) draws
  that many of each list's entries every time the node is used, so a long list doesn't become a
  fixed set of targets to memorise.  Logits are the space's similarity over the temperature:
  cosine, or negative hyperbolic distance.  ListNet is cross entropy against the list's weights;
  top-k ListMLE is the likelihood of the listed nodes coming first, in order; ApproxNDCG (Qin,
  Liu and Li, 2010) is one minus NDCG, with the list's weights as gains and each listed node's
  rank replaced by the smooth `1 + sum_j sigmoid(l_j - l_i)` over the logits; LambdaRank (Burges
  et al., 2006, as the loss of Wang et al., 2018) is a logistic loss on every pair of a listed
  node and a node of lower gain, weighted by how much swapping the two at their current ranks
  would change NDCG, so pairs near the top of the ranking carry the most gradient.  This trains
  embeddings the way retrieval uses them, node against node.

## Geometry: the Poincaré ball

`geometry="poincare"` (`ep_gpu/geometry.py`) puts the node embeddings in the Poincaré ball of
curvature `-curvature`.  The feature table and pooling don't change: a node's features pool to a
vector, which is read as a tangent vector at the origin and mapped into the ball with the
exponential map, `exp0(v) = tanh(sqrt(c)|v|) v / (sqrt(c)|v|)`.  Pairs are scored by negative
hyperbolic distance, and the margin loss uses that distance; StarSpace, InfoNCE and the listwise
losses use it as their similarity.  Every step is differentiable and the parameters stay
Euclidean, so the optimisers apply unchanged.  Distance grows exponentially towards the ball's
edge, so a node's distance from the origin can encode how general it is: popular, general nodes
end up near the origin, specific ones further out.

* `curvature` (default 1).  Lower curvature is flatter (`c -> 0` is Euclidean); 0.1-1 is the
  useful range.
* `max_tangent_norm` clips the pooled tangent vector before the map, keeping points away from
  the edge, where gradients vanish and float32 loses precision.
* The rank, rankspace and contrastive losses score by dot product or cosine, so they need
  Euclidean space.

Graph reconstruction on a balanced tree (branching 3, depth 6; mean average precision of each
node's neighbours, InfoNCE over distance with one sampled neighbour per reconstruction):

| | 2 dims | 5 dims |
|---|---|---|
| Euclidean, best loss | 0.434 | 0.597 |
| Poincaré | 0.696 | 0.873 |

## Tests

`pytest tests` (CPU; needs cloverleaf).
