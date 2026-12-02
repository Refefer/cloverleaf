"""Trains EP on the GPU and exports the embeddings in cloverleaf's formats.

    python -m ep_gpu.train --edges GRAPH --features FEATURES --out PREFIX [options]

writes PREFIX.node-embeddings (every node, pooled from all its features), PREFIX.feature-embeddings
(the feature table), PREFIX.aggregator (the pooling, for cloverleaf's FeatureAggregator.load, so
cloverleaf's NodeEmbedder embeds new nodes as the model does) and PREFIX.settings.json (how it was
trained).

The settings are cloverleaf's EmbeddingPropagator's, under the same names and with the same
meaning: the two trainers compute the same loss and gradients for the same nodes, and differ only
in their random numbers and in how the feature table is stored and placed (see Config).
"""
import argparse
import json
import math
import time
from dataclasses import dataclass, field, fields

import torch

from . import data, geometry, losses, ppr, sampling, spec
from .spec import EPLoss, LossWeighting, Optimizer
from .validation import RankingProbe, hold_out_edges
from .model import EPModel
from .optim import EpochGradients, SparseTableOptimizer

DEFAULT_SEED = 20222022      # cloverleaf's
DEFAULT_NEGATIVE_POOL = 2048


@dataclass
class Config:
    # cloverleaf.EmbeddingPropagator's settings, with its names and defaults.
    alpha: float = 0.9               # the feature embeddings' learning rate
    loss: EPLoss = field(default_factory=lambda: EPLoss.margin(1.0, 1))
    batch_size: int = 50
    dims: int = 100
    passes: int = 100
    seed: int = DEFAULT_SEED
    max_nodes: float | int | None = None     # neighbours per reconstruction: a count, a fraction
                                             # in (0, 1) or None for all; sampled without replacement
    weighted_neighbor_sampling: bool = False
    weighted_neighbor_averaging: bool = False
    max_features: float | int | None = None  # features per node, likewise
    loss_weighting: LossWeighting | None = None
    valid_pct: float = 0.1           # nodes held out of the anchors; their loss is reported
    hard_negatives: int = 0          # up to this many of the random negatives come from short
                                     # random walks from the anchor instead
    nearest_negatives: int | None = None   # margin, starspace: also the k nodes of a per-batch
                                     # pool nearest h~(v), other than v, its neighbours and
                                     # types it may not draw
    negative_pool: int | None = None  # nearest_negatives' pool size (2048)
    random_negatives_from_pool: bool | None = None  # with nearest_negatives (True): each anchor's
                                     # random negatives are slots of that pool too (ones it may
                                     # use, uniformly, with replacement), and every slot is
                                     # embedded once for the whole batch: far fewer embeddings
                                     # per batch.  False draws each anchor's from the graph
    negative_types: str | None = None  # which node types each anchor type's negatives may be, as
                                     # "query=product;product=product,query"; anchor types left
                                     # out may draw any node
    attention_heads: int | None = None  # None: mean pooling; else attention pooling's heads
    dense_alpha: float = 1e-3        # the attention weights' rate, on alpha's schedule
    noise: float = 0.0               # Gaussian noise added to the gradients, decaying over training
    optimizer: Optimizer = field(default_factory=Optimizer.adam)
    lr_schedule: str = "cosine"      # "cosine" (20% warmup from alpha/100, then cosine back to
                                     # alpha/100) or "constant"
    init: str = "unit"               # "unit" or "glorot"
    update_frequency: str = "batch"  # "batch": an update after every batch; "epoch": every batch
                                     # of a pass computes its gradients against the same
                                     # embeddings, they're summed, and one update applies them
                                     # at the pass's end
    geometry: str = "euclidean"      # "euclidean" or "poincare"
    curvature: float | None = None   # poincare: the ball's curvature is -curvature (1)
    max_tangent_norm: float | None = None  # poincare: clip pooled tangent vectors to this norm
    embedding_dropout: float = 0.0   # in training, dropout on each token's feature vector before
                                     # pooling (every occurrence its own mask)
    attention_dropout: float = 0.0   # in training, dropout on attention's added term

    # How this trainer stores and places things; no effect on what is computed beyond rounding.
    precision: str = "bf16"          # "bf16": the forward pass under bfloat16 autocast; "tf32":
                                     # float32 matrix multiplies on tensor cores; "fp32": exact.
                                     # The feature table, optimiser state and losses stay float32.
    table_dtype: str = "float32"     # "float32" or "bfloat16" (updates stochastically rounded)
    graph_device: str = "same"       # "same" (as device) or "cpu": keep the graph in host memory
    table_device: str = "same"       # "same" or "cpu": keep the feature table in host memory
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # A ranking check reported after each pass (validation.py); this trainer only.
    valid_positives: int = 5         # neighbours per validation node the check scores,
    valid_negatives: int = 1000      # against this many random nodes of each neighbour's type
                                     # (0 turns the check off)
    keep_best_probe: bool = False    # export the pass whose check had the best hr@10
    valid_edges: float = 0.0         # this fraction of edges is removed from training and the
                                     # check scores them instead


LR_SCHEDULES = ("cosine", "constant")
TABLE_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
UPDATE_FREQUENCIES = ("batch", "epoch")
MIN_NOISE = 1e-9


def learning_rate(schedule, alpha, step, total):
    """The rate of update number `step` (from 1) of `total`, as cloverleaf's LRScheduler."""
    if schedule == "constant" or total == 0:
        return alpha
    low, warmup = alpha / 100, total // 5
    if step > warmup:
        decay = total - warmup
        ratio = 1.0 if decay <= 0 else min((step - warmup) / decay, 1.0)
        return low + 0.5 * (alpha - low) * (1 + math.cos(math.pi * ratio))
    return low + step / warmup * (alpha - low)


def noise_scale(noise, step, total):
    """The gradient noise's standard deviation at update `step`: `noise`, decaying
    exponentially to 1e-9 by the last update."""
    if not noise > MIN_NOISE:
        return 0.0
    return noise * math.exp((math.log(MIN_NOISE) - math.log(noise)) / total) ** step


def set_precision(cfg, device):
    if cfg.precision not in ("fp32", "tf32", "bf16"):
        raise ValueError(f"precision must be fp32, tf32 or bf16, got {cfg.precision!r}")
    # Process-wide, as PyTorch's matmul precision is.
    torch.set_float32_matmul_precision("highest" if cfg.precision == "fp32" else "high")


def autocast(cfg, device):
    enabled = cfg.precision == "bf16" and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def listwise(cfg):
    return isinstance(cfg.loss, spec.Listwise)


def negative_pool(cfg):
    return cfg.negative_pool if cfg.negative_pool is not None else DEFAULT_NEGATIVE_POOL


def random_negatives_from_pool(cfg):
    """Whether the random negatives are pool slots: with nearest negatives, unless turned off."""
    return cfg.nearest_negatives is not None and cfg.random_negatives_from_pool is not False


def check(cfg):
    """Raises ValueError for settings that can't train, as EmbeddingPropagation::validate does."""
    loss = cfg.loss
    if not isinstance(loss, EPLoss):
        raise ValueError(f"loss must be an EPLoss, e.g. EPLoss.starspace(1.0, 6), got {loss!r}")
    if not isinstance(cfg.optimizer, Optimizer):
        raise ValueError(f"optimizer must be an Optimizer, e.g. Optimizer.adam(), got {cfg.optimizer!r}")
    if cfg.loss_weighting is not None and not isinstance(cfg.loss_weighting, LossWeighting):
        raise ValueError(f"loss_weighting must be a LossWeighting or None, got {cfg.loss_weighting!r}")
    if not (math.isfinite(cfg.alpha) and cfg.alpha > 0):
        raise ValueError(f"alpha must be finite and positive, got {cfg.alpha}")
    for name in ("dense_alpha", "noise"):
        if not (math.isfinite(getattr(cfg, name)) and getattr(cfg, name) >= 0):
            raise ValueError(f"{name} must be finite and non-negative, got {getattr(cfg, name)}")
    if cfg.dims < 1 or cfg.batch_size < 1:
        raise ValueError(f"dims and batch_size must be positive, got {cfg.dims} and {cfg.batch_size}")
    if not 0 <= cfg.valid_pct < 1:
        raise ValueError(f"valid_pct must be in [0, 1), got {cfg.valid_pct}")
    if cfg.lr_schedule not in LR_SCHEDULES:
        raise ValueError(f"lr_schedule must be one of {', '.join(LR_SCHEDULES)}, got {cfg.lr_schedule!r}")
    if cfg.update_frequency not in UPDATE_FREQUENCIES:
        raise ValueError(f"update_frequency must be one of {', '.join(UPDATE_FREQUENCIES)}, "
                         f"got {cfg.update_frequency!r}")
    if cfg.table_dtype not in TABLE_DTYPES:
        raise ValueError(f"table_dtype must be float32 or bfloat16, got {cfg.table_dtype!r}")
    sampling.check_sample("max_nodes", cfg.max_nodes)
    sampling.check_sample("max_features", cfg.max_features)
    if cfg.geometry not in geometry.GEOMETRIES:
        raise ValueError(f"geometry must be one of {', '.join(geometry.GEOMETRIES)}, got {cfg.geometry!r}")
    if cfg.geometry == "euclidean" and (cfg.curvature is not None or cfg.max_tangent_norm is not None):
        raise ValueError("curvature and max_tangent_norm apply only to geometry 'poincare'")
    if cfg.geometry != "euclidean" and isinstance(loss, (spec.Rank, spec.RankSpace, spec.Contrastive)):
        raise ValueError(f"{spec.text(loss)} scores by dot product or cosine, so it needs geometry 'euclidean'")
    if cfg.hard_negatives < 0:
        raise ValueError(f"hard_negatives must be >= 0, got {cfg.hard_negatives}")
    if cfg.hard_negatives and cfg.nearest_negatives is not None:
        raise ValueError("hard_negatives (random walks) and nearest_negatives can't be combined")
    if cfg.nearest_negatives is None:
        if cfg.negative_pool is not None:
            raise ValueError("negative_pool applies only with nearest_negatives")
        if cfg.random_negatives_from_pool is not None:
            raise ValueError("random_negatives_from_pool applies only with nearest_negatives")
    else:
        if not 1 <= cfg.nearest_negatives <= negative_pool(cfg):
            raise ValueError(f"nearest hard negatives need 1 <= k <= pool, got k {cfg.nearest_negatives} "
                             f"and pool {negative_pool(cfg)}")
        if not isinstance(loss, (spec.Margin, spec.StarSpace)):
            raise ValueError(f"nearest hard negatives need the margin or StarSpace loss, not {spec.text(loss)}")
    if cfg.negative_types is not None:
        sampling.parse_negative_types(cfg.negative_types)
        if cfg.hard_negatives:
            raise ValueError("random-walk hard negatives ignore node types; use nearest_negatives with negative_types")
    if listwise(cfg) and cfg.hard_negatives:
        raise ValueError("the listwise losses don't use hard negatives")
    for name in ("embedding_dropout", "attention_dropout"):
        if not 0 <= getattr(cfg, name) < 1:
            raise ValueError(f"{name} must be in [0, 1), got {getattr(cfg, name)}")
    if cfg.attention_dropout and cfg.attention_heads is None:
        raise ValueError("attention_dropout needs attention pooling (attention_heads)")
    if not 0 <= cfg.valid_edges < 1:
        raise ValueError(f"valid_edges must be in [0, 1), got {cfg.valid_edges}")


def placement(cfg, setting):
    """The device for graph_device or table_device: "same" as cfg.device, or "cpu"."""
    value = getattr(cfg, setting)
    if value not in ("same", "cpu"):
        raise ValueError(f"{setting} must be 'same' or 'cpu', got {value!r}")
    return torch.device(cfg.device if value == "same" else "cpu")


def make_space(cfg):
    return geometry.make(cfg.geometry, 1.0 if cfg.curvature is None else cfg.curvature, cfg.max_tangent_norm)


def build(cfg, num_features, device, generator=None, zero_init=None):
    """The model, the feature table's optimiser and, with attention, an Adam for its weights.
    zero_init: feature ids whose rows start at zero (Graph.zero_init)."""
    model = EPModel(num_features, cfg.dims, cfg.attention_heads, cfg.init, cfg.seed,
                    TABLE_DTYPES[cfg.table_dtype], make_space(cfg), cfg.attention_dropout,
                    cfg.embedding_dropout).to(device)
    if zero_init is not None:
        with torch.no_grad():
            model.features.weight[zero_init.to(model.features.weight.device)] = 0
    model.device = device
    table_device = placement(cfg, "table_device")
    if table_device != device:
        model.features.to(table_device)
        if device.type == "cuda":
            # Pinned, so each batch's rows copy to the GPU asynchronously.
            model.features.weight.data = model.features.weight.data.pin_memory()
        generator = torch.Generator(device=table_device).manual_seed(cfg.seed + 2)
    table_opt = SparseTableOptimizer(model.features.weight, cfg.optimizer, cfg.alpha, generator=generator)
    dense = model.dense_parameters()
    dense_opt = torch.optim.Adam(dense, lr=cfg.dense_alpha) if dense else None
    return model, table_opt, dense_opt


@dataclass
class Context:
    """What a batch's loss needs besides the model and graph, built once per run."""
    lists: object = None            # the PPR lists, for a listwise loss
    keys: torch.Tensor = None       # sampling.edge_keys(graph), where neighbours must be told apart
    negative_types: object = None   # a sampling.NegativeTypes
    degrees: torch.Tensor = None    # each node's degree, for loss_weighting

    @classmethod
    def build(cls, graph, cfg, lists=None):
        loss = cfg.loss
        needs_keys = (cfg.hard_negatives or cfg.nearest_negatives is not None
                      or getattr(loss, "mask_neighbours", False))
        types = None
        if cfg.negative_types is not None:
            types = sampling.NegativeTypes(graph.node_types, sampling.parse_negative_types(cfg.negative_types),
                                           graph.adj_ptr.device)
        return cls(lists, sampling.edge_keys(graph) if needs_keys else None, types,
                   graph.degrees() if cfg.loss_weighting is not None else None)


def _embed_nodes(model, graph, node_ids, cfg, generator, dropout=None):
    """Embeds a (B, K) set of nodes, each from its own (sampled) features: (B, K, d), in the
    model's space."""
    fidx, fmask, _ = sampling.sample_features(graph, node_ids.reshape(-1), cfg.max_features, generator)
    device = model.device
    with autocast(cfg, device):
        pooled, = model.embed_groups([(fidx.to(device, non_blocking=True),
                                       fmask.float().to(device, non_blocking=True))], dropout)
    return model.space.to_space(pooled.float()).view(*node_ids.shape, -1)


def _pool_exclusions(graph, ctx, nodes, pool, mask_neighbours):
    """(B, P): True where a pool node may not be the anchor's negative: the anchor itself, a
    type it may not draw and, with mask_neighbours, its own neighbours."""
    pool_ids = pool[None, :].expand(len(nodes), -1)
    out = pool_ids == nodes[:, None]
    if ctx.negative_types is not None:
        out = out | ~ctx.negative_types.allowed_mask(nodes, pool)
    if mask_neighbours:
        out = out | sampling.are_neighbours(ctx.keys, graph.num_nodes, nodes, pool_ids)
    return out


def listwise_loss(model, graph, nodes, cfg, generator, ctx):
    """Each node's listwise loss, 0 for a node whose PPR list is empty, and which nodes have a
    list."""
    loss = cfg.loss
    pos, pos_w = ctx.lists.nodes[nodes], ctx.lists.weights[nodes]
    if loss.sample is not None and loss.sample.m < pos.shape[1]:
        pos, pos_w = ppr.subsample(pos, pos_w, loss.sample.m, isinstance(loss.sample, spec.WeightedListSample),
                                   generator)
    valid = pos_w > 0
    fidx, fmask, _ = sampling.sample_features(graph, nodes, cfg.max_features, generator)
    pidx, pmask, _ = sampling.sample_features(graph, pos.reshape(-1), cfg.max_features, generator)
    pmask &= valid.reshape(-1, 1)
    pooled = isinstance(loss.negatives, spec.PoolNegatives)
    if pooled:
        neg_nodes = sampling.draw_pool(graph, loss.negatives.size, nodes.device, ctx.negative_types, generator)
        # Every pool node but the anchor, its own positives and types it may not draw.
        clash = _pool_exclusions(graph, ctx, nodes, neg_nodes, False) | (
            (neg_nodes[None, None, :] == pos[:, :, None]) & valid[:, :, None]).any(1)
    else:
        picked = sampling.random_negatives(graph, nodes, loss.negatives.n, ctx.negative_types, generator)
        clash = (picked == nodes[:, None]) | ((picked[:, :, None] == pos[:, None, :]) & valid[:, None, :]).any(2)
        neg_nodes = picked.reshape(-1)
    nidx, nmask, _ = sampling.sample_features(graph, neg_nodes, cfg.max_features, generator)
    device = model.device
    move = lambda x: x.to(device, non_blocking=True)
    fidx, fmask, pidx, pmask, nidx, nmask, pos_w, clash = map(
        move, (fidx, fmask, pidx, pmask, nidx, nmask, pos_w, clash))
    with autocast(cfg, device):
        h, hp, neg = model.embed_groups([(fidx, fmask.float()), (pidx, pmask.float()),
                                         (nidx, nmask.float())])
    space = model.space
    h, hp, neg = (space.to_space(x.float()) for x in (h, hp, neg))
    pos_logits = losses.logits(h, hp.view(len(nodes), pos_w.shape[1], -1), loss.temperature, space)
    if pooled:
        neg_logits = losses.pool_logits(h, neg, loss.temperature, space)
    else:
        neg_logits = losses.logits(h, neg.view(len(nodes), loss.negatives.n, -1), loss.temperature, space)
    neg_logits = neg_logits.masked_fill(clash, losses.MASKED)
    objective = loss.objective
    if isinstance(objective, spec.ListNet):
        per_node = losses.listnet(pos_logits, pos_w, neg_logits, objective.passive)
    elif isinstance(objective, spec.ListMLE):
        per_node = losses.listmle(pos_logits, pos_w, neg_logits)
    elif isinstance(objective, spec.ApproxNdcg):
        per_node = losses.approxndcg(pos_logits, pos_w, neg_logits)
    else:
        per_node = losses.lambdarank(pos_logits, pos_w, neg_logits)
    return per_node, pos_w.sum(1) > 0


def build_lists(edges_path, graph, cfg, directed=False, log=print):
    """The PPR lists a listwise loss trains on, built by cloverleaf from the graph's edge file,
    with the trainer's seed + 1 as cloverleaf's own trainer uses."""
    start = time.time()
    o = cfg.loss.lists
    lists = ppr.ppr_lists(edges_path, graph, o.k, o.walks, o.steps, o.beta, o.compression, o.other_type_only,
                          directed, cfg.seed + 1)
    empty = int((lists.weights.sum(1) == 0).sum())
    log(f"ppr lists in {time.time() - start:.1f}s; {empty} of {graph.num_nodes} nodes reach nothing")
    return lists


def reconstruction_loss(model, graph, nodes, cfg, generator, ctx):
    """Each node's loss against its reconstruction h~(v), and which nodes have one (a node
    without neighbours doesn't, and trains nothing)."""
    loss, space, device = cfg.loss, model.space, model.device
    move = lambda x: x.to(device, non_blocking=True)
    fidx, fmask, _ = sampling.sample_features(graph, nodes, cfg.max_features, generator)
    # h~(v): the neighbours' features, or for the PPR loss those of nodes reached by random walks.
    if isinstance(loss, spec.Ppr):
        around, amask = sampling.walk_positives(graph, nodes, loss.negatives, loss.restart_p, generator)
        around_w = amask.float()
    else:
        around, around_w = sampling.neighbour_weights(graph, nodes, cfg.max_nodes, cfg.weighted_neighbor_sampling,
                                                      cfg.weighted_neighbor_averaging, generator)
    tidx, tmask, _, scale = sampling.node_set_features(graph, around, around_w, cfg.max_features, generator)
    nested = model.attention
    if nested:
        tw = tmask.float()
    else:
        tidx, tw = sampling.flatten_tokens(tidx, tmask, around_w, scale)
    has_positive = move(around_w.sum(dim=1) > 0)
    with autocast(cfg, device):
        h, t = model.embed_groups([(move(fidx), move(fmask.float())), (move(tidx), move(tw))])
        if nested:
            t = model.reconstruct(t.view(len(nodes), around_w.shape[1], -1), move(around_w))
    # Losses in float32: they normalise and take logs.  Pooled vectors become embeddings in the
    # model's space only now (a nested reconstruction already is one).
    h = space.to_space(h.float())
    t = t.float() if nested else space.to_space(t.float())

    if isinstance(loss, spec.InfoNCE) and isinstance(loss.negatives, spec.PoolNegatives):
        pool = sampling.draw_pool(graph, loss.negatives.size, nodes.device, ctx.negative_types, generator)
        exclude = move(_pool_exclusions(graph, ctx, nodes, pool, loss.mask_neighbours))
        hu = _embed_nodes(model, graph, pool[None, :], cfg, generator)[0]
        per_node = losses.infonce(space.similarity(h, t), space.pairwise_similarity(h, hu), loss.temperature, exclude)
        return per_node, has_positive

    count = loss.negatives.n if isinstance(loss, spec.InfoNCE) else loss.negatives
    valid = None
    if cfg.nearest_negatives is None:
        if cfg.hard_negatives:
            neg = sampling.walk_negatives(graph, ctx.keys, nodes, count, cfg.hard_negatives, generator)
        else:
            neg = sampling.random_negatives(graph, nodes, count, ctx.negative_types, generator)
        hu = _embed_nodes(model, graph, neg, cfg, generator)
    else:
        # The pool nodes nearest the reconstruction, leaving out the anchor itself, its own
        # neighbours (the nearest nodes are often real neighbours, and pushing those away would
        # fight the positive term) and types it may not draw.  The pool is embedded without
        # dropout to choose them.
        pool = sampling.draw_pool(graph, negative_pool(cfg), nodes.device, ctx.negative_types, generator)
        unusable = _pool_exclusions(graph, ctx, nodes, pool, False)
        if random_negatives_from_pool(cfg):
            picks, drew = sampling.pick_slots(~unusable, count, generator)
        else:
            neg = sampling.random_negatives(graph, nodes, count, ctx.negative_types, generator)
        with torch.no_grad():
            d = space.pairwise_distance(t, _embed_nodes(model, graph, pool[None, :], cfg, generator, False)[0])
            neighbours = sampling.are_neighbours(ctx.keys, graph.num_nodes, nodes, pool[None, :].expand(len(nodes), -1))
            d = d.masked_fill(move(unusable | neighbours) | ~torch.isfinite(d), float("inf"))
            nearest = d.topk(cfg.nearest_negatives, dim=1, largest=False)
        found = torch.isfinite(nearest.values)
        if random_negatives_from_pool(cfg):
            # Every slot is embedded once for the loss, and each anchor's random and nearest
            # negatives are rows of that one embedding.
            slots = _embed_nodes(model, graph, pool[None, :], cfg, generator)[0]
            hu = torch.cat([slots[move(picks)], slots[nearest.indices]], dim=1)
            valid = torch.cat([move(drew)[:, None].expand(-1, count), found], dim=1)
        else:
            # Each anchor's negatives are embedded for it alone, the chosen pool nodes again.
            neg = torch.cat([neg, pool[nearest.indices.to(pool.device)].to(neg.dtype)], dim=1)
            hu = _embed_nodes(model, graph, neg, cfg, generator)
            valid = torch.cat([torch.ones(len(nodes), count, dtype=torch.bool, device=device), found], dim=1)
    if isinstance(loss, spec.InfoNCE):
        exclude = neg == nodes[:, None]
        if loss.mask_neighbours:
            exclude = exclude | sampling.are_neighbours(ctx.keys, graph.num_nodes, nodes, neg)
        per_node = losses.infonce(space.similarity(h, t), space.similarity(hu, h[:, None, :]), loss.temperature,
                                  move(exclude))
    elif isinstance(loss, (spec.Margin, spec.Ppr)):
        per_node = losses.margin(t, h, hu, loss.gamma, space, valid)
    elif isinstance(loss, spec.StarSpace):
        per_node = losses.starspace(t, h, hu, loss.gamma, space, valid)
    elif isinstance(loss, spec.Rank):
        per_node = losses.rank(t, h, hu, loss.tau, space)
    elif isinstance(loss, spec.RankSpace):
        per_node = losses.rankspace(t, h, hu, loss.tau, space)
    elif isinstance(loss, spec.Contrastive):
        per_node = losses.contrastive(t, h, hu, loss.positive_margin, loss.negative_margin, space)
    else:
        raise ValueError(f"unknown loss {loss!r}")
    return per_node, has_positive


def node_losses(model, graph, nodes, cfg, generator, ctx):
    """Each node's loss, (len(nodes),): 0 for a node that can't train (no neighbours, or for a
    listwise loss no PPR list).  Sampling runs where the graph is (nodes and generator are on its
    device); the embedding and loss run on model.device."""
    per_node, counts = (listwise_loss if listwise(cfg) else reconstruction_loss)(
        model, graph, nodes, cfg, generator, ctx)
    return torch.where(counts, per_node, torch.zeros_like(per_node))


def weigh(per_node, nodes, cfg, ctx):
    """loss_weighting: each node's loss divided by a function of its degree."""
    w = cfg.loss_weighting
    if w is None:
        return per_node
    degree = ctx.degrees[nodes].float().to(per_node.device)
    by = torch.log1p(degree) if isinstance(w, spec.DegreeLog) else degree.pow(w.weight)
    return torch.where(by > 0, per_node / by.clamp(min=1e-30), torch.zeros_like(per_node))


def train(graph, cfg, log=print, lists=None):
    """lists: the PPR lists (build_lists) a listwise loss needs."""
    device = torch.device(cfg.device)
    check(cfg)
    if listwise(cfg) and lists is None:
        raise ValueError(f"{spec.text(cfg.loss)} needs PPR lists; see build_lists")
    set_precision(cfg, device)
    graph_device = placement(cfg, "graph_device")
    g = graph.to(graph_device)
    held_out = None
    if cfg.valid_edges > 0:
        edge_gen = torch.Generator(device=graph_device).manual_seed(cfg.seed + 4)
        g, *held_out = hold_out_edges(g, cfg.valid_edges, edge_gen)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=graph_device).manual_seed(cfg.seed)
    model, table_opt, dense_opt = build(cfg, g.num_features, device,
                                        torch.Generator(device=device).manual_seed(cfg.seed + 2),
                                        graph.zero_init)
    ctx = Context.build(g, cfg, lists.to(graph_device) if lists is not None else None)
    order = torch.randperm(g.num_nodes, device=graph_device, generator=gen)
    n_valid = int(g.num_nodes * cfg.valid_pct)
    valid, anchors = order[:n_valid], order[n_valid:]
    probe = None
    if cfg.valid_negatives > 0:
        if held_out is not None:
            probe = RankingProbe(g, *held_out, cfg.valid_negatives, cfg.seed + 3)
        elif len(valid) and cfg.valid_positives > 0:
            probe = RankingProbe.from_nodes(g, valid, cfg.valid_positives, cfg.valid_negatives, cfg.seed + 3)
    if cfg.keep_best_probe and probe is None:
        raise ValueError("keep_best_probe needs the ranking check: valid_edges or valid_pct, and valid_negatives")
    steps_per_pass = math.ceil(len(anchors) / cfg.batch_size)
    # Epoch updates: the table's gradients are summed here; the attention weights' accumulate in
    # their .grad, which is cleared only once a pass.
    per_pass = cfg.update_frequency == "epoch"
    epoch = EpochGradients(model.features.weight) if per_pass else None
    # Updates are numbered from 1, a batch update each or one per pass; the schedule, the bias
    # corrections and the noise all follow that count.
    total = (1 if per_pass else steps_per_pass) * cfg.passes
    update = 1

    def set_lr(step):
        lr = learning_rate(cfg.lr_schedule, cfg.alpha, step, total)
        table_opt.lr = lr
        if dense_opt is not None:
            for group in dense_opt.param_groups:
                group["lr"] = cfg.dense_alpha * min(max(lr / cfg.alpha, 0.0), 1.0)
        return lr

    best = (-1.0, 0, None)   # (hr@10, pass, model state) with keep_best_probe
    lr = cfg.alpha
    for p in range(cfg.passes):
        start, running = time.time(), 0.0
        perm = anchors[torch.randperm(len(anchors), device=graph_device, generator=gen)]
        model.train()
        if per_pass and dense_opt is not None:
            dense_opt.zero_grad()
        for b in range(steps_per_pass):
            nodes = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            table_opt.zero_grad()
            if not per_pass:
                lr = set_lr(update)
                if dense_opt is not None:
                    dense_opt.zero_grad()
            # The batch's gradient is the sum of its nodes' gradients, and its reported loss
            # their mean, as in cloverleaf.
            per_node = weigh(node_losses(model, g, nodes, cfg, gen, ctx), nodes, cfg, ctx)
            loss = per_node.sum()
            if loss.requires_grad:
                loss.backward()
            if per_pass:
                epoch.add(model.features.weight.grad)
            else:
                table_opt.step(update, noise_scale(cfg.noise, update, total))
                # The attention weights move only when some node had a loss, as the table does.
                if dense_opt is not None and float(loss.detach()) > 0:
                    dense_opt.step()
                update += 1
            running = running + loss.detach() / len(nodes)
        if per_pass:
            lr = set_lr(update)
            table_opt.zero_grad()
            epoch.apply(table_opt, update, noise_scale(cfg.noise, update, total))
            if dense_opt is not None:
                dense_opt.step()
            update += 1
        # Once-per-pass regularisation (AdamW's weight decay), at the schedule's position after
        # the pass's last update.
        last = max(update - 1, 1)
        table_opt.end_pass(min(max(learning_rate(cfg.lr_schedule, cfg.alpha, last, total) / cfg.alpha, 0.0), 1.0))
        message = f"pass {p + 1}/{cfg.passes}: loss {float(running) / max(steps_per_pass, 1):.5f}, lr {lr:.5f}"
        if len(valid):
            # The same random numbers every pass, and no dropout.
            model.eval()
            vgen = torch.Generator(device=graph_device).manual_seed(cfg.seed + 1)
            total_vl = torch.zeros((), device=device)
            with torch.no_grad():
                # In training-sized batches: attention pads every row, so all the held-out nodes
                # at once may not fit.
                for vs in range(0, len(valid), cfg.batch_size):
                    total_vl += node_losses(model, g, valid[vs:vs + cfg.batch_size], cfg, vgen, ctx).sum()
            message += f", valid {float(total_vl) / len(valid):.5f}"
        if probe is not None:
            hr, auc = probe.evaluate(model, g)
            message += f", {'held-out edges' if held_out is not None else 'valid'} hr@10 {hr:.4f} auc {auc:.4f}"
            if cfg.keep_best_probe and hr > best[0]:
                best = (hr, p + 1, {k: v.detach().clone() for k, v in model.state_dict().items()})
        log(f"{message} ({time.time() - start:.1f}s)")
    if best[2] is not None:
        model.load_state_dict(best[2])
        log(f"kept pass {best[1]}, held-out hr@10 {best[0]:.4f}")
    return model


@torch.no_grad()
def node_embeddings(model, graph, batch_size=8192):
    """Every node, pooled from all its features, in the model's space.  Gathered in host memory a batch at a time, so
    exporting needs no GPU memory for the whole set."""
    model.eval()
    out = []
    for s in range(0, graph.num_nodes, batch_size):
        nodes = torch.arange(s, min(s + batch_size, graph.num_nodes), device=graph.adj_ptr.device)
        fidx, fmask, _ = sampling.sample_features(graph, nodes, None)
        out.append(model.embed(fidx.to(model.device), fmask.float().to(model.device)).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def embed_feature_sets(model, feature_index, feature_sets):
    """Embeds nodes that weren't in the graph from their features, e.g. nodes added after
    training, in the model's space.  Features missing from the training vocabulary are skipped; a
    set with none left embeds to zeros (the origin)."""
    model.eval()
    device = model.device
    ids = [[feature_index[f] for f in fs if f in feature_index] for fs in feature_sets]
    width = max((len(x) for x in ids), default=0) or 1
    idx = torch.zeros(len(ids), width, dtype=torch.long, device=device)
    w = torch.zeros(len(ids), width, device=device)
    for i, x in enumerate(ids):
        idx[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        w[i, :len(x)] = 1
    return model.embed(idx, w)


TYPED = ("loss", "optimizer", "loss_weighting")
# The settings that only say how this trainer stores, places and checks things; the rest are
# cloverleaf's EmbeddingPropagator's.
GPU_ONLY = ("precision", "table_dtype", "graph_device", "table_device", "device", "valid_positives",
            "valid_negatives", "keep_best_probe", "valid_edges")


def settings(cfg):
    """The configuration as plain values, in the form cloverleaf's EmbeddingPropagator.settings()
    uses (typed settings as dicts tagged with their "type"; spec.to_json), in two parts: the
    settings both trainers share, and this trainer's own."""
    shared, own = {}, {}
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        (own if f.name in GPU_ONLY else shared)[f.name] = spec.to_json(value) if f.name in TYPED else value
    if cfg.nearest_negatives is not None:
        shared["negative_pool"] = negative_pool(cfg)
        shared["random_negatives_from_pool"] = random_negatives_from_pool(cfg)
    if cfg.geometry == "poincare" and cfg.curvature is None:
        shared["curvature"] = 1.0
    return shared, own


def from_settings(shared, own=None):
    """The Config `settings` describes; either part may leave settings out, and they then take
    their defaults."""
    values = {**shared, **(own or {})}
    known = {f.name for f in fields(Config)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"unknown settings: {', '.join(unknown)}")
    return Config(**{k: spec.from_json(k, v) if k in TYPED and v is not None else v for k, v in values.items()
                     if not (k in TYPED and v is None and k != "loss_weighting")})


def load_settings(path):
    """The Config a PREFIX.settings.json records."""
    with open(path) as f:
        saved = json.load(f)
    return from_settings(saved["settings"], saved.get("gpu"))


def export(model, graph, cfg, prefix):
    """Writes the model as cloverleaf's files: PREFIX.feature-embeddings, PREFIX.aggregator and
    PREFIX.node-embeddings, which cloverleaf loads and embeds new nodes from exactly as the
    model does, and PREFIX.settings.json, how it was trained."""
    shared, own = settings(cfg)
    with open(prefix + ".settings.json", "w") as f:
        json.dump({"trainer": "ep_gpu", "settings": shared, "gpu": own}, f, indent=1)
    data.save_aggregator(prefix + ".aggregator", model)
    data.save_embeddings(prefix + ".feature-embeddings", graph.feature_keys, model.features.weight.float())
    keys = list(zip(graph.node_types, graph.node_names))
    data.save_embeddings(prefix + ".node-embeddings", keys, node_embeddings(model, graph))


def _sample_arg(text):
    return float(text) if "." in text else int(text)


def add_config_arguments(parser):
    """One --flag per Config field.  Typed settings take their constructor as text, e.g.
    --loss "starspace(gamma=1.0, negatives=6)" or --optimizer "rowwise_adagrad()"."""
    defaults = Config()
    for f in fields(Config):
        name, value = f.name, getattr(defaults, f.name)
        flag = "--" + name.replace("_", "-")
        if name in TYPED:
            parser.add_argument(flag, type=lambda t, kind=name: spec.parse(kind, t), default=value,
                                metavar="EXPR", help=None if value is None else f"default: {spec.text(value)}")
        elif isinstance(value, bool):
            parser.add_argument(flag, action="store_true")
        elif name == "random_negatives_from_pool":
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif name in ("max_features", "max_nodes"):
            parser.add_argument(flag, type=_sample_arg, default=None)
        elif name in ("nearest_negatives", "negative_pool", "attention_heads"):
            parser.add_argument(flag, type=int, default=None)
        elif name in ("curvature", "max_tangent_norm"):
            parser.add_argument(flag, type=float, default=None)
        elif name == "negative_types":
            parser.add_argument(flag, type=str, default=None)
        else:
            parser.add_argument(flag, type=type(value), default=value)


def main():
    p = argparse.ArgumentParser(description="Embedding Propagation on the GPU.")
    p.add_argument("--edges", required=True)
    p.add_argument("--features", default=None)
    p.add_argument("--out", default=None, help="Output prefix; required unless --no-export.")
    p.add_argument("--no-export", action="store_true", help="Train only, e.g. to time it.")
    p.add_argument("--graph-cache", default=None,
                   help="Save the parsed graph here and reuse it while the inputs are unchanged.")
    p.add_argument("--directed", action="store_true")
    p.add_argument("--prune-min-count", type=int, default=0,
                   help="Drop features fewer than this many nodes have (cloverleaf's prune_min_count).")
    p.add_argument("--namespace", default="node_type",
                   help="'node_type' namespaces features by node type; anything else is one shared namespace.")
    p.add_argument("--shared-namespace", default=None,
                   help="With --namespace node_type, also give every token a feature in this shared "
                        "namespace; the node-type features start at zero, as offsets from it.")
    add_config_arguments(p)
    args = p.parse_args()
    if args.out is None and not args.no_export:
        p.error("--out is required unless --no-export")
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    try:
        check(cfg)
    except ValueError as e:
        p.error(str(e))
    start = time.time()
    if args.graph_cache:
        graph = data.load_cached(args.graph_cache, args.edges, args.features, args.directed,
                                 args.namespace, args.prune_min_count, args.shared_namespace)
    else:
        graph = data.load(args.edges, args.features, args.directed, args.namespace, args.prune_min_count,
                          args.shared_namespace)
    print(f"loaded in {time.time() - start:.0f}s", flush=True)
    print(f"{graph.num_nodes} nodes, {len(graph.adj_idx)} directed edges, "
          f"{graph.num_features} features; {json.dumps(dict(zip(('settings', 'gpu'), settings(cfg))))}", flush=True)
    log = lambda m: print(m, flush=True)
    lists = build_lists(args.edges, graph, cfg, args.directed, log) if listwise(cfg) else None
    start = time.time()
    model = train(graph, cfg, log=log, lists=lists)
    peak = (f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
            if torch.device(cfg.device).type == "cuda" else "")
    print(f"trained in {time.time() - start:.0f}s{peak}", flush=True)
    if not args.no_export:
        export(model, graph, cfg, args.out)


if __name__ == "__main__":
    main()
