import math

import pytest
import torch

from ep_gpu import geometry, losses
from ep_gpu.geometry import EUCLIDEAN, Poincare


def mobius_distance(x, y, c):
    """Reference: d(x, y) = 2/sqrt(c) artanh(sqrt(c) |(-x) (+) y|), in float64."""
    x, y = x.double(), y.double()
    xy, xx, yy = (-x * y).sum(-1), (x * x).sum(-1), (y * y).sum(-1)
    num = (1 + 2 * c * xy + c * yy)[..., None] * -x + (1 - c * xx)[..., None] * y
    add = num / (1 + 2 * c * xy + c * c * xx * yy)[..., None]
    return 2 / math.sqrt(c) * torch.atanh(math.sqrt(c) * add.norm(dim=-1))


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_exp_map_lands_in_the_ball_and_inverts(c):
    space = Poincare(c)
    v = torch.randn(64, 7) * torch.logspace(-3, 1, 64)[:, None]
    x = space.to_space(v)
    assert (x.norm(dim=-1) < 1 / math.sqrt(c)).all()
    small = v.norm(dim=-1) < 3
    assert torch.allclose(space.log0(x)[small], v[small], atol=1e-4, rtol=1e-3)
    # Far out, points stop short of the edge rather than reaching it.
    far = space.to_space(torch.full((1, 3), 1e6))
    assert far.norm() < 1 / math.sqrt(c)


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_distance_matches_the_mobius_formula(c):
    space = Poincare(c)
    x, y = space.to_space(torch.randn(50, 5)), space.to_space(torch.randn(50, 5) * 2)
    expected = mobius_distance(x, y, c).float()
    assert torch.allclose(space.distance(x, y), expected, rtol=1e-3, atol=1e-3)
    assert torch.allclose(space.distance(y, x), expected, rtol=1e-3, atol=1e-3)
    assert torch.allclose(space.pairwise_distance(x, y).diagonal(), expected, rtol=1e-3, atol=1e-3)
    assert space.distance(x, x).abs().max() < 1e-3


def test_distance_grows_towards_the_edge():
    """Equal Euclidean steps cover ever more hyperbolic distance near the boundary."""
    space = Poincare()
    r = torch.tensor([[0.0, 0], [0.5, 0], [0.9, 0], [0.99, 0]])
    steps = space.distance(r[:-1], r[1:])
    assert (steps[1:] > steps[:-1]).all()
    assert torch.allclose(space.distance(r[:1], r[1:2]), torch.tensor([2 * math.atanh(0.5)]), atol=1e-5)


def test_gradients_stay_finite_where_points_coincide_or_vanish():
    space = Poincare()
    v = torch.randn(4, 6, requires_grad=True)
    zero = torch.zeros(2, 6, requires_grad=True)
    x = space.to_space(torch.cat([v, zero]))
    pool = torch.cat([x, space.to_space(torch.full((1, 6), 50.0))])   # itself and a near-edge point
    d = space.pairwise_distance(x, pool)
    # Masked out, as a pool slot holding the anchor itself is.
    d = d.masked_fill(torch.eye(len(x), len(pool), dtype=torch.bool), 0.0)
    (d.sum() + space.distance(x, x).sum()).backward()
    assert torch.isfinite(v.grad).all() and torch.isfinite(zero.grad).all()


def test_euclidean_space_keeps_cosine_and_euclidean_scores():
    t, h, hu = torch.randn(3, 4), torch.randn(3, 4), torch.randn(3, 5, 4)
    cos = torch.nn.functional.cosine_similarity
    assert torch.allclose(EUCLIDEAN.similarity(h, t), cos(h, t, dim=-1), atol=1e-6)
    assert torch.allclose(EUCLIDEAN.similarity(hu, h[:, None]), cos(hu, h[:, None], dim=-1), atol=1e-6)
    assert torch.allclose(EUCLIDEAN.pairwise_similarity(h, t), cos(h[:, None], t[None], dim=-1), atol=1e-6)
    assert torch.allclose(EUCLIDEAN.distance(t, h), (t - h).norm(dim=-1))


def test_poincare_losses_score_by_distance():
    space = Poincare()
    t, h, hu = (space.to_space(torch.randn(*s)) for s in [(3, 4), (3, 4), (3, 5, 4)])
    assert torch.allclose(space.similarity(h, t), -space.distance(h, t))
    assert torch.allclose(space.pairwise_similarity(h, t), -space.distance(h[:, None], t[None]), atol=1e-4)
    expected = torch.relu(1.0 + space.distance(t, h)[:, None] - space.distance(t[:, None], hu))
    got = losses.margin(t, h, hu, 1.0, space)
    count = (expected > 0).sum(1).clamp(min=1)
    assert torch.allclose(got, expected.sum(1) / count)


def test_rank_loss_refuses_hyperbolic_space():
    space = Poincare()
    with pytest.raises(ValueError, match="Euclidean"):
        losses.rank(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 3, 2), 0.5, space)


def test_make_rejects_unknown_geometries_and_bad_curvature():
    assert geometry.make("euclidean") is EUCLIDEAN
    with pytest.raises(ValueError, match="geometry"):
        geometry.make("spherical")
    with pytest.raises(ValueError, match="curvature"):
        geometry.make("poincare", 0.0)


def test_poincare_starspace_uses_negative_distance_as_similarity():
    space = Poincare(0.7)
    torch.manual_seed(0)
    t, h, hu = (space.to_space(torch.randn(*s) * 0.5) for s in [(3, 4), (3, 4), (3, 5, 4)])
    expected = torch.relu(0.5 + space.distance(t, h)[:, None] - space.distance(hu, h[:, None]))
    count = (expected > 0).sum(1).clamp(min=1)
    assert torch.allclose(losses.starspace(t, h, hu, 0.5, space), expected.sum(1) / count, atol=1e-5)


def test_tangent_pooling_maps_the_mean_into_the_ball():
    from ep_gpu.model import EPModel, weighted_mean
    space = Poincare(1.0)
    model = EPModel(30, 6, space=space, seed=0)
    ids = torch.randint(0, 30, (8, 5), generator=torch.Generator().manual_seed(0))
    w = (torch.rand(8, 5, generator=torch.Generator().manual_seed(1)) > 0.3).float()
    w[0] = 0                                                       # a row without tokens
    got = model.embed(ids, w)
    expected = space.exp0(weighted_mean(model.features.weight[ids].float(), w))
    assert torch.allclose(got, expected, atol=1e-5)
    assert got[0].abs().max() == 0                                 # the origin


def test_nested_reconstruction_is_the_neighbours_mean_mapped_into_the_ball():
    from ep_gpu.model import EPModel, weighted_mean
    space = Poincare(0.5)
    model = EPModel(10, 4, attention_heads=2, space=space, seed=0)
    torch.manual_seed(0)
    pooled, w = torch.randn(3, 4, 4), torch.tensor([[1., 1., 0., 0.], [2., 1., 1., 1.], [1., 0., 0., 0.]])
    assert torch.allclose(model.reconstruct(pooled, w), space.exp0(weighted_mean(pooled, w)), atol=1e-6)


def test_clipping_bounds_the_distance_from_the_origin():
    space = Poincare(1.0, max_tangent_norm=1.5)
    x = space.to_space(torch.randn(100, 8, generator=torch.Generator().manual_seed(0)) * 10)
    assert space.origin_distance(x).max() <= 2 * 1.5 + 1e-4      # d(0, exp0(v)) = 2|v| at c = 1
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            Poincare(1.0, max_tangent_norm=bad)


def two_cliques(tmp_path):
    from ep_gpu import data
    path = tmp_path / "g.edges"
    with open(path, "w") as f:
        for base in (0, 10):
            for i in range(base, base + 10):
                for j in range(i + 1, base + 10):
                    f.write(f"n\t{i}\tn\t{j}\t1\n")
    return data.load(str(path))


def poincare_cases():
    from ep_gpu import EPLoss, Negatives
    return [
        dict(loss=EPLoss.margin(1.0, 4)),
        dict(loss=EPLoss.starspace(1.0, 2), nearest_negatives=2, negative_pool=16, max_tangent_norm=2.0, curvature=0.3),
        # InfoNCE against the mean of many neighbours has a shortcut in the ball (every node out
        # at the edge, far from everything but an interior mean); one sampled neighbour hasn't.
        dict(loss=EPLoss.infonce(0.5, Negatives.sampled(4)), curvature=0.5, max_nodes=1),
        dict(loss=EPLoss.infonce(0.5, Negatives.pool(12), mask_neighbours=True), max_nodes=1),
        dict(loss=EPLoss.ppr(1.0, 3, 0.5)),
    ]


@pytest.mark.parametrize("case", range(5))
def test_poincare_variants_train_and_separate_two_cliques(tmp_path, case):
    from ep_gpu.train import Config, node_embeddings, train
    graph = two_cliques(tmp_path)
    cfg = Config(dims=8, passes=40, batch_size=4, alpha=0.1, geometry="poincare", valid_pct=0.0, seed=2017,
                 device="cpu", **poincare_cases()[case])
    model = train(graph, cfg, log=lambda m: None)
    X = node_embeddings(model, graph)
    D = model.space.pairwise_distance(X, X)
    same = torch.tensor([[(i < 10) == (j < 10) for j in range(20)] for i in range(20)])
    off = ~torch.eye(20, dtype=torch.bool)
    assert D[same & off].mean() < D[~same].mean()


@pytest.mark.parametrize("bad", [
    dict(geometry="spherical"),
    dict(geometry="euclidean", curvature=0.5),                 # only in the ball
    dict(geometry="euclidean", max_tangent_norm=2.0),
    dict(geometry="poincare", curvature=0.0),
    dict(geometry="poincare", max_tangent_norm=-1.0),
])
def test_geometry_settings_are_validated(tmp_path, bad):
    from ep_gpu.train import Config, train
    with pytest.raises(ValueError):
        train(two_cliques(tmp_path), Config(dims=4, passes=1, device="cpu", **bad), log=lambda m: None)


@pytest.mark.parametrize("loss", ["rank", "rankspace", "contrastive"])
def test_dot_product_and_cosine_losses_need_euclidean_space(loss):
    from ep_gpu import EPLoss
    from ep_gpu.train import Config, check
    made = {"rank": EPLoss.rank(0.5, 1), "rankspace": EPLoss.rankspace(0.5, 1),
            "contrastive": EPLoss.contrastive(0.9, 0.1, 1)}[loss]
    check(Config(loss=made))
    with pytest.raises(ValueError, match="euclidean"):
        check(Config(loss=made, geometry="poincare"))


@pytest.mark.parametrize("kwargs", [
    dict(),
    dict(attention_heads=2),
    dict(geometry="poincare"),
    dict(geometry="poincare", curvature=0.3, max_tangent_norm=2.0),
    dict(geometry="poincare", attention_heads=2, curvature=0.5),
])
def test_export_writes_every_file_for_every_pooling_and_geometry(tmp_path, kwargs):
    import json
    import os
    import cloverleaf as cl
    from ep_gpu import data
    from ep_gpu.train import Config, export, train
    path = tmp_path / "g.edges"
    with open(path, "w") as f:
        for i in range(6):
            f.write(f"n\t{i}\tn\t{(i + 1) % 6}\t1\n")
    graph = data.load(str(path))
    cfg = Config(dims=8, passes=1, batch_size=4, device="cpu", **kwargs)
    model = train(graph, cfg, log=lambda m: None)
    prefix = str(tmp_path / "m")
    export(model, graph, cfg, prefix)
    for suffix in (".settings.json", ".aggregator", ".feature-embeddings", ".node-embeddings"):
        assert os.path.exists(prefix + suffix), suffix
    assert not os.path.exists(prefix + ".pt")
    assert json.load(open(prefix + ".settings.json"))["trainer"] == "ep_gpu"
    cl.FeatureAggregator.load(prefix + ".aggregator")
    assert cl.NodeEmbeddings.load(prefix + ".node-embeddings", cl.Distance.Cosine).dims() == 8
