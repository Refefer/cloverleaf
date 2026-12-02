"""Numbers checked against cloverleaf's own implementation, input for input: every loss's value
and gradients in both geometries, every optimiser's updates, the learning rate schedule, and the
settings both trainers read and write.  Sampling uses different random number streams on the two
sides, so it is checked by its distribution elsewhere (test_data_and_sampling.py); everything
downstream of the samples is checked here.
"""
import json
import sys

import pytest
import torch

import cloverleaf as cl

from ep_gpu import Config, EPLoss, ListSample, LossWeighting, Negatives, Optimizer, PprLists
from ep_gpu import geometry, losses, spec
from ep_gpu.optim import SparseTableOptimizer

train = sys.modules["ep_gpu.train"]

GEOMETRIES = [("euclidean", None, None), ("poincare", 0.7, None), ("poincare", 0.3, 1.5)]
DIMS = 6


def space_of(name, curvature, clip):
    return geometry.make(name, 1.0 if curvature is None else curvature, clip)


def vectors(seed, *shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _cl_negatives(n):
    return cl.Negatives.sampled(n["n"]) if n["type"] == "sampled" else cl.Negatives.pool(n["size"])


def _cl_loss(j):
    """The cloverleaf EPLoss with the same settings as an ep_gpu one's spec.to_json."""
    kind = j["type"]
    if kind in ("margin", "starspace"):
        return getattr(cl.EPLoss, kind)(j["gamma"], j["negatives"])
    if kind in ("rank", "rankspace"):
        return getattr(cl.EPLoss, kind)(j["tau"], j["negatives"])
    if kind == "contrastive":
        return cl.EPLoss.contrastive(j["positive_margin"], j["negative_margin"], j["negatives"])
    if kind == "ppr":
        return cl.EPLoss.ppr(j["gamma"], j["negatives"], j["restart_p"])
    if kind == "infonce":
        return cl.EPLoss.infonce(j["temperature"], _cl_negatives(j["negatives"]), mask_neighbours=j["mask_neighbours"])
    lists = cl.PprLists(**j["lists"])
    sample = None if j["sample"] is None else getattr(cl.ListSample, j["sample"]["type"])(j["sample"]["m"])
    extra = {"passive": j["passive"]} if kind == "listnet" else {}
    return getattr(cl.EPLoss, kind)(j["temperature"], lists, _cl_negatives(j["negatives"]), sample=sample, **extra)


def gpu_reconstruction(loss, space, t, h, hu, excluded=None):
    """One node's loss from pooled vectors, as train.reconstruction_loss computes it."""
    ts, hs, hus = space.to_space(t[None]), space.to_space(h[None]), space.to_space(hu)[None]
    if isinstance(loss, (spec.Margin, spec.Ppr)):
        return losses.margin(ts, hs, hus, loss.gamma, space)[0]
    if isinstance(loss, spec.StarSpace):
        return losses.starspace(ts, hs, hus, loss.gamma, space)[0]
    if isinstance(loss, spec.Rank):
        return losses.rank(ts, hs, hus, loss.tau, space)[0]
    if isinstance(loss, spec.RankSpace):
        return losses.rankspace(ts, hs, hus, loss.tau, space)[0]
    if isinstance(loss, spec.Contrastive):
        return losses.contrastive(ts, hs, hus, loss.positive_margin, loss.negative_margin, space)[0]
    exclude = None if excluded is None else torch.tensor([excluded])
    return losses.infonce(space.similarity(hs, ts), space.similarity(hus, hs[:, None, :]), loss.temperature, exclude)[0]


RECONSTRUCTION = [
    EPLoss.margin(1.0, 4), EPLoss.margin(0.2, 4), EPLoss.starspace(0.5, 4), EPLoss.starspace(2.0, 4),
    EPLoss.ppr(1.0, 4, 0.3), EPLoss.rank(1.0, 4), EPLoss.rankspace(1.0, 4), EPLoss.contrastive(0.9, 0.1, 4),
    EPLoss.infonce(0.3, Negatives.sampled(4)), EPLoss.infonce(1.5, Negatives.sampled(4)),
]
EUCLIDEAN_ONLY = (spec.Rank, spec.RankSpace, spec.Contrastive)


@pytest.mark.parametrize("space_args", GEOMETRIES, ids=lambda g: f"{g[0]}-{g[1]}-{g[2]}")
@pytest.mark.parametrize("loss", RECONSTRUCTION, ids=spec.text)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reconstruction_losses_match_cloverleaf(loss, space_args, seed):
    name, curvature, clip = space_args
    if name != "euclidean" and isinstance(loss, EUCLIDEAN_ONLY):
        pytest.skip("Euclidean-only loss")
    space = space_of(*space_args)
    # Scaled so some margins are violated and some aren't, and one negative is past the clip.
    t, h = (0.6 * vectors(10 * seed + i, DIMS) for i in (1, 2))
    hu = 0.6 * vectors(10 * seed + 3, 4, DIMS)
    hu[3] *= 4
    for x in (t, h, hu):
        x.requires_grad_(True)
    excluded = [False, True, False, False] if isinstance(loss, spec.InfoNCE) and seed == 2 else None
    value = gpu_reconstruction(loss, space, t, h, hu, excluded)
    value.backward()
    theirs = _cl_loss(spec.to_json(loss)).value_and_grads(
        t.tolist(), h.tolist(), hu.tolist(), geometry=name, curvature=curvature, max_tangent_norm=clip,
        excluded=excluded)
    # cloverleaf's rank loss uses an approximate exp in its softmax.
    tol = 2e-3 if isinstance(loss, (spec.Rank, spec.RankSpace)) else 2e-4
    assert value.item() == pytest.approx(theirs[0], abs=tol, rel=tol)
    for x, other in ((t, theirs[1]), (h, theirs[2]), (hu, theirs[3])):
        mine = torch.zeros_like(x) if x.grad is None else x.grad
        assert torch.allclose(mine, torch.tensor(other).reshape(mine.shape), atol=10 * tol, rtol=10 * tol), (mine, other)


LISTS = PprLists(k=3, walks=10, steps=3)
LISTWISE = [
    EPLoss.listnet(0.5, LISTS, Negatives.sampled(3)), EPLoss.listnet(0.5, LISTS, Negatives.sampled(3), passive=True),
    EPLoss.listmle(0.5, LISTS, Negatives.sampled(3)), EPLoss.approxndcg(0.2, LISTS, Negatives.sampled(3)),
    EPLoss.lambdarank(0.4, LISTS, Negatives.sampled(3)), EPLoss.lambdarank(2.0, LISTS, Negatives.sampled(3)),
]


def gpu_listwise(loss, space, h, items, weights, excluded):
    """One node's listwise loss from pooled vectors (positives first, then negatives), as
    train.listwise_loss computes it."""
    k = int((weights > 0).sum())
    hs, xs = space.to_space(h[None]), space.to_space(items)[None]
    logits = losses.logits(hs, xs, loss.temperature, space)
    pos, neg = logits[:, :k], logits[:, k:]
    pos_w = weights[None, :k]
    if excluded is not None:
        neg = neg.masked_fill(torch.tensor([excluded[k:]]), losses.MASKED)
    o = loss.objective
    if isinstance(o, spec.ListNet):
        return losses.listnet(pos, pos_w, neg, o.passive)[0]
    if isinstance(o, spec.ListMLE):
        return losses.listmle(pos, pos_w, neg)[0]
    if isinstance(o, spec.ApproxNdcg):
        return losses.approxndcg(pos, pos_w, neg)[0]
    return losses.lambdarank(pos, pos_w, neg)[0]


@pytest.mark.parametrize("space_args", GEOMETRIES, ids=lambda g: f"{g[0]}-{g[1]}-{g[2]}")
@pytest.mark.parametrize("loss", LISTWISE, ids=spec.text)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_listwise_losses_match_cloverleaf(loss, space_args, seed):
    name, curvature, clip = space_args
    space = space_of(*space_args)
    h = 0.6 * vectors(20 * seed + 1, DIMS)
    items = 0.6 * vectors(20 * seed + 2, 6, DIMS)
    weights = torch.tensor([0.5, 0.3, 0.2, 0.0, 0.0, 0.0])
    excluded = [False, False, False, False, True, False] if seed == 2 else None
    for x in (h, items):
        x.requires_grad_(True)
    value = gpu_listwise(loss, space, h, items, weights, excluded)
    value.backward()
    theirs = _cl_loss(spec.to_json(loss)).list_value_and_grads(
        h.tolist(), items.tolist(), weights.tolist(), geometry=name, curvature=curvature, max_tangent_norm=clip,
        excluded=excluded)
    assert value.item() == pytest.approx(theirs[0], abs=2e-4, rel=2e-4)
    assert torch.allclose(h.grad, torch.tensor(theirs[1]), atol=2e-3, rtol=2e-3), (h.grad, theirs[1])
    assert torch.allclose(items.grad, torch.tensor(theirs[2]), atol=2e-3, rtol=2e-3), (items.grad, theirs[2])


OPTIMIZERS = [(Optimizer.adam(), cl.Optimizer.adam), (Optimizer.rowwise_adam(), cl.Optimizer.rowwise_adam),
              (Optimizer.rowwise_adagrad(), cl.Optimizer.rowwise_adagrad),
              (Optimizer.adamw(0.01), lambda: cl.Optimizer.adamw(0.01))]


@pytest.mark.parametrize("ours,theirs", OPTIMIZERS, ids=lambda o: spec.text(o) if isinstance(o, Optimizer) else "")
def test_optimiser_updates_match_cloverleaf(ours, theirs):
    """Five updates of a 4-row table, each touching some of its rows: the bias corrections count
    updates, not how often a row was touched."""
    weights = vectors(5, 4, 3)
    updates = [{0: vectors(6, 3), 2: vectors(7, 3)}, {1: 3 * vectors(8, 3)}, {0: vectors(9, 3), 1: vectors(10, 3)},
               {3: 0.01 * vectors(11, 3)}, {0: vectors(12, 3), 2: vectors(13, 3), 3: vectors(14, 3)}]
    table = weights.clone()
    opt = SparseTableOptimizer(table, ours, lr=0.05)
    for t, update in enumerate(updates, 1):
        rows = torch.tensor(sorted(update))
        opt.update(rows, torch.stack([update[int(r)] for r in rows]), t)
    expected = theirs().apply(weights.tolist(), [{r: g.tolist() for r, g in u.items()} for u in updates], 0.05)
    assert torch.allclose(table, torch.tensor(expected), atol=1e-5, rtol=1e-5), (table, expected)


@pytest.mark.parametrize("schedule", ["cosine", "constant"])
@pytest.mark.parametrize("total", [1, 4, 5, 37, 1000])
def test_the_learning_rate_schedule_matches_cloverleaf(schedule, total):
    for step in sorted({1, 2, total // 5, total // 5 + 1, total // 2, total - 1, total} - {0}):
        assert train.learning_rate(schedule, 0.3, step, total) == pytest.approx(
            cl.learning_rate(schedule, 0.3, step, total), rel=1e-5, abs=1e-7), (step, total)


SETTINGS = [
    {}, {"loss": EPLoss.contrastive(0.9, 0.1, 3), "loss_weighting": LossWeighting.Log()},
    {"loss": EPLoss.ppr(1.0, 3, 0.3), "hard_negatives": 2, "noise": 0.01, "optimizer": Optimizer.adamw(0.01)},
    {"loss": EPLoss.starspace(1.0, 6), "nearest_negatives": 6, "negative_types": "query=product;product=query",
     "geometry": "poincare", "curvature": 0.3, "optimizer": Optimizer.rowwise_adagrad(), "max_nodes": 12,
     "max_features": 0.5, "weighted_neighbor_averaging": True, "embedding_dropout": 0.1},
    {"loss": EPLoss.margin(0.5, 4), "nearest_negatives": 3, "negative_pool": 64, "random_negatives_from_pool": False},
    {"loss": EPLoss.rankspace(0.9, 2), "attention_heads": 4, "attention_dropout": 0.6, "update_frequency": "epoch",
     "lr_schedule": "constant", "init": "glorot", "loss_weighting": LossWeighting.Exponential(0.5),
     "optimizer": Optimizer.rowwise_adam(), "max_features": 5, "weighted_neighbor_sampling": True},
    {"loss": EPLoss.infonce(0.1, Negatives.pool(512), mask_neighbours=True), "geometry": "poincare",
     "max_tangent_norm": 2.0},
    {"loss": EPLoss.lambdarank(0.4, PprLists(k=100, walks=2000, steps=3, beta=0.5, other_type_only=True),
                               Negatives.pool(2048), sample=ListSample.by_weight(10))},
    {"loss": EPLoss.listnet(1.0, PprLists(k=10, walks=100, steps=0.5, compression=0.5), Negatives.sampled(5),
                            passive=True, sample=ListSample.uniform(4))},
    {"loss": EPLoss.listmle(1.0, PprLists(k=10, walks=100, steps=0.5), Negatives.sampled(5))},
    {"loss": EPLoss.approxndcg(0.1, PprLists(k=10, walks=100, steps=0.5), Negatives.sampled(5))},
]


@pytest.mark.parametrize("kwargs", SETTINGS, ids=lambda k: (spec.text(k["loss"]) if "loss" in k else "defaults")
                         + (", own random" if k.get("random_negatives_from_pool") is False else ""))
def test_settings_move_between_the_trainers_unchanged(kwargs):
    """cloverleaf reads the settings this trainer writes and writes them back the same, and this
    trainer reads cloverleaf's: the same names, defaults and typed values on both sides."""
    shared, _ = train.settings(Config(**kwargs))
    shared = json.loads(json.dumps(shared))
    theirs = cl.EmbeddingPropagator.from_settings(shared).settings()
    assert _close(theirs, shared), (theirs, shared)
    assert train.settings(train.from_settings(theirs))[0] == train.settings(Config(**kwargs))[0]


def _close(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and a == pytest.approx(b, rel=1e-6)
    return a == b


def test_the_defaults_are_cloverleafs():
    assert _close(cl.EmbeddingPropagator().settings(), train.settings(Config())[0])
